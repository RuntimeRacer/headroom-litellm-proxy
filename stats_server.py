"""Headroom stats HTTP sidecar — serves compression stats on port 4001.

Runs inside the litellm-headroom container alongside the LiteLLM proxy.
Reads /data/headroom/stats.json (written by callbacks.py after each compressed
call) and exposes it via a minimal HTTP server.

Endpoints
---------
GET /              → 200 JSON  — current aggregate compression stats
GET /health        → 200 JSON  {"status": "ok"}
GET /reset         → 200 JSON  — resets the stats file (dev/test helper)

Start (runs in the background via docker-compose command override):
    python stats_server.py
"""

from __future__ import annotations

import json
import logging
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [stats-server] %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

_STATS_FILE = Path(os.environ.get("HEADROOM_STATS_FILE", "/data/headroom/stats.json"))
_PORT = int(os.environ.get("HEADROOM_STATS_PORT", "4001"))

_EMPTY_STATS: dict = {
    "uptime_seconds": 0,
    "total_calls": 0,
    "compressed_calls": 0,
    "tokens_before_total": 0,
    "tokens_after_total": 0,
    "tokens_saved_total": 0,
    "overall_compression_ratio_pct": 0.0,
    "cloud_mode": False,
    "note": "No compressions yet — stats will appear after the first compressed call.",
}


def _read_stats() -> dict:
    if _STATS_FILE.exists():
        try:
            return json.loads(_STATS_FILE.read_text())
        except Exception as exc:
            logger.warning("Could not read stats file: %s", exc)
    return _EMPTY_STATS


def _reset_stats() -> dict:
    try:
        _STATS_FILE.write_text(json.dumps(_EMPTY_STATS, indent=2))
    except Exception as exc:
        logger.warning("Could not reset stats file: %s", exc)
    return _EMPTY_STATS


class StatsHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        logger.info(format, *args)

    def _send_json(self, status: int, body: dict) -> None:
        encoded = json.dumps(body, indent=2).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0].rstrip("/") or "/"

        if path in ("", "/"):
            stats = _read_stats()
            stats["served_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self._send_json(200, stats)

        elif path == "/health":
            self._send_json(200, {"status": "ok"})

        elif path == "/reset":
            stats = _reset_stats()
            stats["reset_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            self._send_json(200, stats)

        else:
            self._send_json(404, {"error": f"Not found: {self.path}"})


def main() -> None:
    _STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
    server = HTTPServer(("0.0.0.0", _PORT), StatsHandler)
    logger.info("Headroom stats server listening on http://0.0.0.0:%d", _PORT)
    logger.info("Stats file: %s", _STATS_FILE)
    server.serve_forever()


if __name__ == "__main__":
    main()
