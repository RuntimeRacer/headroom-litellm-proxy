"""LiteLLM proxy callback adapter — bridges headroom-ai and LiteLLM's CustomLogger interface.

Why this file exists
--------------------
headroom-ai's HeadroomCallback is NOT a CustomLogger subclass and uses a different
async_pre_call_hook signature than the one LiteLLM's proxy callback manager expects.

Specifically, LiteLLM calls:
    async_pre_call_hook(self, user_api_key_dict, cache, data, call_type)

But HeadroomCallback defines:
    async_pre_call_hook(self, user_api_key, data, call_type)          # wrong

It also lacks the ~35 other hook stubs (async_pre_call_success_hook, etc.) that
LiteLLM's callback manager calls at runtime — causing AttributeError on every request.

Fix
---
HeadroomCustomLogger(CustomLogger) inherits all stubs for free and overrides
async_pre_call_hook with the correct signature, delegating to headroom.compress()
directly. No HeadroomCallback instantiation needed.

Additional features
-------------------
- async_post_call_response_headers_hook: injects X-Headroom-* headers into every
  response so callers can see how many tokens were saved on that request.
- Stats persistence: aggregate compression stats are written to
  /data/headroom/stats.json after each compressed call so the stats_server.py
  sidecar can serve them on port 4001.

Reference
---------
LiteLLM CustomLogger interface:
    https://docs.litellm.ai/docs/observability/custom_callback#callback-class
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

from litellm.integrations.custom_logger import CustomLogger

if TYPE_CHECKING:
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.utils import CallTypesLiteral

logger = logging.getLogger(__name__)

_DEFAULT_CLOUD_URL = "https://api.headroomlabs.ai"
_STATS_FILE = Path(os.environ.get("HEADROOM_STATS_FILE", "/data/headroom/stats.json"))
# LiteLLM strips data["metadata"] before forwarding to upstream providers but
# preserves it for callbacks — safe place to bridge pre → post hooks.
_HEADROOM_KEY = "_headroom"  # stored under data["metadata"][_HEADROOM_KEY]


class HeadroomCustomLogger(CustomLogger):
    """CustomLogger adapter that applies Headroom context compression before each LLM call.

    Inheriting CustomLogger gives us all ~35 hook method stubs for free, so
    LiteLLM's callback manager will never hit an AttributeError.

    Two compression modes:
    - Local  (default)  — compresses in-process via headroom.compress()
    - Cloud  (api_key)  — sends to Headroom Cloud API for managed compression

    Response headers (injected via async_post_call_response_headers_hook):
    - X-Headroom-Tokens-Before      — original token count
    - X-Headroom-Tokens-After       — compressed token count
    - X-Headroom-Tokens-Saved       — absolute tokens saved
    - X-Headroom-Compression-Ratio  — ratio as a 0–100 percentage string
    - X-Headroom-Total-Tokens-Saved — cumulative tokens saved since container start

    Stats file:
    - /data/headroom/stats.json (or HEADROOM_STATS_FILE env) is updated after
      every compressed call and consumed by stats_server.py on port 4001.
    """

    def __init__(
        self,
        min_tokens: int = 500,
        model_limit: int = 200_000,
        api_key: str | None = None,
        api_url: str | None = None,
    ) -> None:
        super().__init__()
        self._min_tokens = min_tokens
        self._model_limit = model_limit

        # Aggregate stats — all counters are protected by self._lock
        self._lock = asyncio.Lock()
        self._total_saved: int = 0
        self._total_calls: int = 0
        self._total_compressed_calls: int = 0
        self._tokens_before_total: int = 0
        self._tokens_after_total: int = 0
        self._started_at: float = time.time()

        self._api_key = api_key or os.environ.get("HEADROOM_API_KEY", "").strip() or None
        self._api_url = (
            api_url or os.environ.get("HEADROOM_API_URL", "").strip() or _DEFAULT_CLOUD_URL
        ).rstrip("/")
        self._client: Any = None  # lazy-initialised httpx.AsyncClient

    # ── Core hook — called by LiteLLM before every API call ────────────────────

    async def async_pre_call_hook(
        self,
        user_api_key_dict: "UserAPIKeyAuth",
        cache: "DualCache",
        data: dict,
        call_type: "CallTypesLiteral",
    ) -> Optional[Union[Exception, str, dict]]:
        """Compress the messages in *data* before the upstream LLM call.

        Signature matches litellm.integrations.custom_logger.CustomLogger exactly.
        Returns the (potentially modified) data dict, or None to pass through unchanged.
        Stores compression result in data[_HEADROOM_KEY] to be picked up by
        async_post_call_response_headers_hook.
        """
        if call_type not in ("completion", "acompletion"):
            return data

        # Anthropic: temperature MUST be 1 when extended thinking is enabled.
        #
        # Roo Code and other OpenAI-compatible clients send `reasoning_effort`
        # (OpenAI parameter) rather than the Anthropic `thinking` dict. LiteLLM
        # translates `reasoning_effort` → `thinking` internally AFTER our hook
        # runs, so we check `reasoning_effort` here to catch it early.
        # We also cover the native Anthropic `thinking` param and the
        # extra_body SDK passthrough path for completeness.
        orig_temp = data.get("temperature")
        needs_temp_1 = (
            data.get("reasoning_effort") is not None          # OpenAI / Roo Code path
            or data.get("thinking") is not None               # direct Anthropic param
            or (data.get("extra_body") or {}).get("thinking") is not None  # SDK passthrough
        )
        if needs_temp_1 and orig_temp != 1:
            data["temperature"] = 1
            logger.info(
                "Headroom: forced temperature=1 for thinking/reasoning_effort (was %s)",
                orig_temp,
            )

        messages = data.get("messages", [])
        model = data.get("model", "")

        async with self._lock:
            self._total_calls += 1

        if not messages:
            return data

        compression_result: dict[str, Any] | None = None
        try:
            if self._api_key:
                compression_result = await self._cloud_compress(messages, model)
            else:
                compression_result = self._local_compress(messages, model)

            if (
                compression_result
                and compression_result.get("tokens_saved", 0) > 0
                and "messages" in compression_result
            ):
                data["messages"] = compression_result["messages"]
                tokens_saved = compression_result["tokens_saved"]
                tokens_before = compression_result["tokens_before"]
                tokens_after = compression_result["tokens_after"]
                ratio = compression_result.get("compression_ratio", 0)

                async with self._lock:
                    self._total_saved += tokens_saved
                    self._total_compressed_calls += 1
                    self._tokens_before_total += tokens_before
                    self._tokens_after_total += tokens_after
    
                    # WARNING level — visible in docker logs regardless of LiteLLM's
                    # internal log suppression of INFO from third-party modules.
                    logger.warning(
                        "Headroom%s: %d→%d tokens (saved %d, %.0f%%) [total saved: %d]",
                        " Cloud" if self._api_key else "",
                        tokens_before,
                        tokens_after,
                        tokens_saved,
                        ratio * 100,
                        self._total_saved,
                    )

                # Store result in data["metadata"] — LiteLLM strips metadata
                # before forwarding to upstream, so Anthropic never sees it.
                data.setdefault("metadata", {})[_HEADROOM_KEY] = {
                    "tokens_before": tokens_before,
                    "tokens_after": tokens_after,
                    "tokens_saved": tokens_saved,
                    "compression_ratio_pct": round(ratio * 100, 1),
                    "total_tokens_saved": self._total_saved,
                }

                # Persist aggregate stats to disk asynchronously (non-blocking)
                asyncio.ensure_future(self._persist_stats())

        except Exception as exc:
            logger.warning("Headroom compression failed, using original messages: %s", exc)

        return data

    # ── Response headers hook — injects X-Headroom-* into every response ──────

    async def async_post_call_response_headers_hook(
        self,
        data: dict,
        user_api_key_dict: "UserAPIKeyAuth",
        response: Any,
        request_headers: Optional[Dict[str, str]] = None,
        litellm_call_info: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, str]]:
        """Inject Headroom compression stats as custom response headers.

        Only adds headers when compression actually occurred on this request.
        Always adds X-Headroom-Total-Tokens-Saved (cumulative counter).
        """
        headroom = data.get("metadata", {}).get(_HEADROOM_KEY)
        headers: Dict[str, str] = {
            "X-Headroom-Total-Tokens-Saved": str(self._total_saved),
        }

        if headroom:
            headers.update(
                {
                    "X-Headroom-Tokens-Before": str(headroom["tokens_before"]),
                    "X-Headroom-Tokens-After": str(headroom["tokens_after"]),
                    "X-Headroom-Tokens-Saved": str(headroom["tokens_saved"]),
                    "X-Headroom-Compression-Ratio": f"{headroom['compression_ratio_pct']}%",
                }
            )

        return headers

    # ── Stats persistence ─────────────────────────────────────────────────────

    async def _persist_stats(self) -> None:
        """Write aggregate stats to _STATS_FILE (creates parent dirs if needed)."""
        try:
            async with self._lock:
                stats = self._build_stats_dict()
            _STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = _STATS_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(stats, indent=2))
            tmp.replace(_STATS_FILE)
        except Exception as exc:
            logger.warning("Could not persist Headroom stats: %s", exc)

    def _build_stats_dict(self) -> dict[str, Any]:
        overall_ratio = 0.0
        if self._tokens_before_total > 0:
            overall_ratio = round(
                (1 - self._tokens_after_total / self._tokens_before_total) * 100, 2
            )
        return {
            "uptime_seconds": round(time.time() - self._started_at, 1),
            "total_calls": self._total_calls,
            "compressed_calls": self._total_compressed_calls,
            "tokens_before_total": self._tokens_before_total,
            "tokens_after_total": self._tokens_after_total,
            "tokens_saved_total": self._total_saved,
            "overall_compression_ratio_pct": overall_ratio,
            "cloud_mode": self._api_key is not None,
        }

    def get_stats(self) -> dict[str, Any]:
        """Synchronous stats snapshot — safe to call from HTTP handler."""
        return self._build_stats_dict()

    # ── Compression helpers ────────────────────────────────────────────────────

    def _local_compress(self, messages: list[dict], model: str) -> dict[str, Any] | None:
        from headroom.compress import compress

        result = compress(
            messages=messages,
            model=model or "claude-sonnet-4-5-20250929",
            model_limit=self._model_limit,
        )
        return {
            "messages": result.messages,
            "tokens_before": result.tokens_before,
            "tokens_after": result.tokens_after,
            "tokens_saved": result.tokens_saved,
            "compression_ratio": result.compression_ratio,
        }

    async def _cloud_compress(self, messages: list[dict], model: str) -> dict[str, Any] | None:
        if self._client is None:
            try:
                import httpx
            except ImportError as exc:
                raise ImportError(
                    "httpx is required for Headroom Cloud mode: pip install httpx"
                ) from exc
            self._client = httpx.AsyncClient(timeout=30.0)

        resp = await self._client.post(
            f"{self._api_url}/v1/saas/compress",
            headers={
                "X-Headroom-Key": self._api_key,
                "Content-Type": "application/json",
            },
            content=json.dumps(
                {
                    "messages": messages,
                    "model": model or "claude-sonnet-4-5-20250929",
                    "model_limit": self._model_limit,
                }
            ),
        )

        if resp.status_code != 200:
            logger.warning(
                "Headroom Cloud API error: %d %s", resp.status_code, resp.text[:200]
            )
            return None

        return resp.json()

    # ── Diagnostics ────────────────────────────────────────────────────────────

    @property
    def total_tokens_saved(self) -> int:
        return self._total_saved

    @property
    def cloud_mode(self) -> bool:
        return self._api_key is not None


# LiteLLM config references this via "callbacks.proxy_handler_instance"
proxy_handler_instance = HeadroomCustomLogger()
