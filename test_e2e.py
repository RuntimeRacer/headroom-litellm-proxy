#!/usr/bin/env python3
"""
E2E integration tests for the Headroom + LiteLLM gateway.

Part 1 — Direct provider tests: validates that API keys in .env are functional
           by hitting each provider's API directly (no LiteLLM in the loop).

Part 2 — Gateway tests: sends the same minimal prompts through the LiteLLM
           gateway at http://localhost:4000 to verify end-to-end routing and
           checks X-Headroom-* response headers for compression evidence.

Part 3 — Stats endpoint test: hits http://localhost:4001 to verify the
           headroom-stats sidecar is serving aggregate compression stats.

Run AFTER `docker compose up` (or `docker-compose up`) and after
populating .env with real API keys.

    python test_e2e.py

Exit code 0  → all direct-provider and gateway tests passed.
Exit code 1 → at least one test failed.  See printed results per section.
"""

from __future__ import annotations

import os
import sys
import time
import argparse
import urllib.request
import urllib.error
import httpx
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from openai import APIError as OpenAI_APIError
from openai import RateLimitError, APITimeoutError
import anthropic
from google import genai

# ── Config ──────────────────────────────────────────────────────────────────────

GATEWAY_BASE_URL = os.environ.get("GATEWAY_BASE_URL", "http://localhost:4000")
STATS_BASE_URL = os.environ.get("STATS_BASE_URL", "http://localhost:4001")
TEST_PROMPT = "Say hello in one short sentence."

GATEWAY_MODELS = [
    ("claude-sonnet",      "anthropic/claude-sonnet-4-6"),
    ("claude-opus",        "anthropic/claude-opus-4-6"),
    ("gemini-flash",       "gemini/gemini-3-flash-preview"),
    ("gemini-pro",         "gemini/gemini-3.1-pro-preview"),
    ("openrouter-minimax", "openrouter/minimax/minimax-m2.7"),
]

REQUEST_TIMEOUT_SECONDS = 90

# ── Result dataclass ────────────────────────────────────────────────────────────

@dataclass
class TestResult:
    label: str
    provider: str  # "direct" | "gateway" | "stats"
    passed: bool
    response_text: str = ""
    usage: dict = field(default_factory=dict)
    error: str = ""
    headroom_headers: dict = field(default_factory=dict)  # X-Headroom-* headers

    def status_icon(self) -> str:
        return "✅" if self.passed else "❌"

    def summary_lines(self) -> list[str]:
        if self.passed:
            text = (self.response_text or "").strip().replace("\n", " ")[:80]
            u = self.usage
            lines = [
                f"  → \"{text}\"",
                f"     tokens: {u.get('prompt_tokens', 0):>4} in / "
                f"{u.get('completion_tokens', 0):>4} out / "
                f"{u.get('total_tokens', 0):>4} total",
            ]
            if self.headroom_headers:
                h = self.headroom_headers
                saved = h.get("x-headroom-tokens-saved", "0")
                before = h.get("x-headroom-tokens-before", "?")
                after = h.get("x-headroom-tokens-after", "?")
                ratio = h.get("x-headroom-compression-ratio", "0%")
                total_saved = h.get("x-headroom-total-tokens-saved", "0")
                if saved != "0":
                    lines.append(
                        f"     headroom: {before}→{after} tokens saved {saved} ({ratio})"
                        f" | cumulative saved: {total_saved}"
                    )
                else:
                    lines.append(
                        f"     headroom: no compression (msg too short) | cumulative saved: {total_saved}"
                    )
            return lines
        return [f"  → {self.error}"]


# ── Part 1: Direct provider tests ───────────────────────────────────────────────

def test_direct_anthropic(api_key: str) -> TestResult:
    """Send a minimal message directly to the Anthropic API.

    Explicitly sets base_url to the real Anthropic API so that any
    ANTHROPIC_BASE_URL proxy override in .env doesn't affect the direct test.
    """
    try:
        client = anthropic.Anthropic(
            api_key=api_key,
            base_url="https://api.anthropic.com",
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        message = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=64,
            messages=[{"role": "user", "content": TEST_PROMPT}],
        )
        response_text = ""
        for block in message.content:
            if hasattr(block, "text"):
                response_text = block.text  # type: ignore[attr-defined]
                break
        return TestResult(
            label="Anthropic direct",
            provider="direct",
            passed=True,
            response_text=response_text,
            usage={
                "prompt_tokens":     message.usage.input_tokens,
                "completion_tokens": message.usage.output_tokens,
                "total_tokens":     message.usage.input_tokens + message.usage.output_tokens,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return TestResult(
            label="Anthropic direct",
            provider="direct",
            passed=False,
            error=f"{type(exc).__name__}: {exc}",
        )


def test_direct_gemini(api_key: str) -> TestResult:
    """Send a minimal message directly to the Gemini API."""
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-3-flash-preview",
            contents=TEST_PROMPT,
            config=genai.types.GenerateContentConfig(max_output_tokens=64),
        )
        return TestResult(
            label="Gemini direct",
            provider="direct",
            passed=True,
            response_text=response.text or "",
            usage={"prompt_tokens": -1, "completion_tokens": -1, "total_tokens": -1},
        )
    except Exception as exc:  # noqa: BLE001
        return TestResult(
            label="Gemini direct",
            provider="direct",
            passed=False,
            error=f"{type(exc).__name__}: {exc}",
        )


def test_direct_openrouter(api_key: str) -> TestResult:
    """Send a minimal message directly to OpenRouter."""
    try:
        client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=0,
        )
        resp = client.chat.completions.create(
            model="minimax/minimax-m2.7",
            messages=[{"role": "user", "content": TEST_PROMPT}],
            max_tokens=64,
        )
        text = resp.choices[0].message.content or ""
        u = resp.usage
        return TestResult(
            label="OpenRouter direct",
            provider="direct",
            passed=True,
            response_text=text,
            usage={
                "prompt_tokens":     u.prompt_tokens if u else 0,
                "completion_tokens": u.completion_tokens if u else 0,
                "total_tokens":      u.total_tokens if u else 0,
            },
        )
    except Exception as exc:  # noqa: BLE001
        return TestResult(
            label="OpenRouter direct",
            provider="direct",
            passed=False,
            error=f"{type(exc).__name__}: {exc}",
        )


# ── Part 2: Gateway tests ──────────────────────────────────────────────────────

def test_gateway_model(client: OpenAI, alias: str, prompt: str) -> TestResult:
    """Send a test message through the LiteLLM gateway and capture X-Headroom-* headers."""
    try:
        # Use httpx directly so we can inspect response headers
        master_key = client.api_key
        with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as hx:
            resp = hx.post(
                f"{GATEWAY_BASE_URL}/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {master_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": alias,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 64,
                },
            )

        if resp.status_code != 200:
            body = resp.text[:300]
            return TestResult(
                label=f"Gateway → {alias}",
                provider="gateway",
                passed=False,
                error=f"HTTP {resp.status_code}: {body}",
            )

        data = resp.json()
        choices = data.get("choices", [])
        text = choices[0]["message"]["content"] if choices else ""
        u = data.get("usage", {})

        # Collect X-Headroom-* headers (normalised to lowercase)
        headroom_headers = {
            k.lower(): v
            for k, v in resp.headers.items()
            if k.lower().startswith("x-headroom-")
        }

        return TestResult(
            label=f"Gateway → {alias}",
            provider="gateway",
            passed=True,
            response_text=text,
            usage={
                "prompt_tokens":     u.get("prompt_tokens", 0),
                "completion_tokens": u.get("completion_tokens", 0),
                "total_tokens":      u.get("total_tokens", 0),
            },
            headroom_headers=headroom_headers,
        )

    except httpx.HTTPError as exc:
        return TestResult(
            label=f"Gateway → {alias}",
            provider="gateway",
            passed=False,
            error=f"HTTP error: {exc}",
        )
    except Exception as exc:  # noqa: BLE001
        return TestResult(
            label=f"Gateway → {alias}",
            provider="gateway",
            passed=False,
            error=f"{type(exc).__name__}: {exc}",
        )


# ── Part 3: Stats endpoint test ───────────────────────────────────────────────

def test_stats_endpoint() -> TestResult:
    """Verify the headroom-stats sidecar is running and returns valid JSON."""
    try:
        with httpx.Client(timeout=10) as hx:
            resp = hx.get(f"{STATS_BASE_URL}/")

        if resp.status_code != 200:
            return TestResult(
                label="Stats endpoint",
                provider="stats",
                passed=False,
                error=f"HTTP {resp.status_code}: {resp.text[:200]}",
            )

        stats = resp.json()
        required_keys = {
            "total_calls",
            "compressed_calls",
            "tokens_saved_total",
            "overall_compression_ratio_pct",
        }
        missing = required_keys - set(stats.keys())
        if missing:
            return TestResult(
                label="Stats endpoint",
                provider="stats",
                passed=False,
                error=f"Response missing keys: {missing}",
            )

        # Format a human-readable summary as the "response_text"
        lines = [
            f"total_calls={stats['total_calls']}",
            f"compressed_calls={stats['compressed_calls']}",
            f"tokens_saved={stats['tokens_saved_total']}",
            f"compression_ratio={stats['overall_compression_ratio_pct']}%",
        ]
        return TestResult(
            label="Stats endpoint",
            provider="stats",
            passed=True,
            response_text=" | ".join(lines),
            usage={},
        )

    except Exception as exc:  # noqa: BLE001
        return TestResult(
            label="Stats endpoint",
            provider="stats",
            passed=False,
            error=f"{type(exc).__name__}: {exc}",
        )


# ── Gateway health wait ────────────────────────────────────────────────────────

def wait_for_gateway(base_url: str, timeout: int = 120) -> bool:
    """Poll /health/liveliness until the gateway responds 200 or *timeout* seconds elapse.

    /health requires a master key (401 without it); /health/liveliness is unauthenticated.
    """
    health_url = f"{base_url}/health/liveliness"
    deadline = time.monotonic() + timeout
    print(f"[INFO] Waiting up to {timeout}s for gateway at {base_url} …")
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=5) as r:
                if r.status == 200:
                    print("[INFO] Gateway is healthy.\n")
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(2)
    print(f"[FAIL] Gateway at {base_url} did not become healthy within {timeout}s.")
    return False


# ── Pretty-print helpers ────────────────────────────────────────────────────────

def print_section(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")

def print_result(r: TestResult) -> None:
    print(f"  [{r.status_icon()}] {r.label}")
    for line in r.summary_lines():
        print(line)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="E2E integration tests for Headroom + LiteLLM gateway."
    )
    parser.add_argument(
        "--env", default=".env",
        help="Path to .env file (default: .env in current working directory)",
    )
    parser.add_argument(
        "--skip-health",
        action="store_true",
        help="Skip waiting for the gateway /health endpoint",
    )
    parser.add_argument(
        "--direct-only",
        action="store_true",
        help="Only run direct provider tests (skip gateway and stats tests)",
    )
    parser.add_argument(
        "--gateway-only",
        action="store_true",
        help="Only run gateway tests (skip direct provider tests; still runs stats test)",
    )
    parser.add_argument(
        "--skip-stats",
        action="store_true",
        help="Skip the stats endpoint test",
    )
    args = parser.parse_args()

    # Load .env
    loaded = load_dotenv(args.env, override=True)
    if not loaded:
        print(f"[FAIL] Could not load {args.env}")
        sys.exit(1)

    master_key = os.environ.get("LITELLM_MASTER_KEY", "")
    if not master_key or master_key == "sk-change-me":
        print("[FAIL] LITELLM_MASTER_KEY is not set or still has the placeholder value.")
        sys.exit(1)

    all_results: list[TestResult] = []

    # ── Part 1: Direct provider tests ─────────────────────────────────────────
    if not args.gateway_only:
        print_section("PART 1 — Direct Provider Tests")

        anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if anthropic_key:
            print("[TEST] Anthropic direct …")
            all_results.append(test_direct_anthropic(anthropic_key))
        else:
            print("[SKIP] ANTHROPIC_API_KEY not set — skipping direct Anthropic test.")

        gemini_key = os.environ.get("GEMINI_API_KEY", "")
        if gemini_key:
            print("[TEST] Gemini direct …")
            all_results.append(test_direct_gemini(gemini_key))
        else:
            print("[SKIP] GEMINI_API_KEY not set — skipping direct Gemini test.")

        openrouter_key = os.environ.get("OPENROUTER_API_KEY", "")
        if openrouter_key:
            print("[TEST] OpenRouter direct …")
            all_results.append(test_direct_openrouter(openrouter_key))
        else:
            print("[SKIP] OPENROUTER_API_KEY not set — skipping direct OpenRouter test.")

    # ── Part 2: Gateway tests ─────────────────────────────────────────────────
    if not args.direct_only:
        if not args.skip_health:
            if not wait_for_gateway(GATEWAY_BASE_URL):
                print("[FAIL] Gateway not healthy — aborting gateway tests.")
                sys.exit(1)
        else:
            print("[INFO] Skipping health check, proceeding to gateway tests.\n")

        print_section("PART 2 — Gateway Tests (LiteLLM → upstream)")
        print("       (X-Headroom-* headers show per-request compression stats)\n")

        client = OpenAI(
            api_key=master_key,
            base_url=GATEWAY_BASE_URL,
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=0,
        )

        for alias, _ in GATEWAY_MODELS:
            print(f"[TEST] Gateway → {alias} …")
            all_results.append(test_gateway_model(client, alias, TEST_PROMPT))

    # ── Part 3: Stats endpoint test ───────────────────────────────────────────
    if not args.direct_only and not args.skip_stats:
        print_section("PART 3 — Stats Endpoint (headroom-stats sidecar)")

        print(f"[TEST] Stats endpoint at {STATS_BASE_URL} …")
        all_results.append(test_stats_endpoint())

    # ── Summary ────────────────────────────────────────────────────────────────
    print_section("RESULTS SUMMARY")
    for r in all_results:
        print_result(r)

    passed = sum(1 for r in all_results if r.passed)
    total  = len(all_results)
    print(f"\n{'=' * 70}")
    print(f"  {passed}/{total} tests passed")
    print("  All tests PASSED ✅" if passed == total else "  Some tests FAILED ❌")
    print(f"{'=' * 70}\n")

    sys.exit(1 if passed < total else 0)


if __name__ == "__main__":
    main()
