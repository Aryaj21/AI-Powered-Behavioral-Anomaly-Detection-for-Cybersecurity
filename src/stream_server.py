"""Small dependency-free polling server for the analyst console.

Run the pipeline first, then:
    python src/stream_server.py

The server replays the generated alert queue one record at a time so the
dashboard exercises the same polling/toast path as a live event source.
"""
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from online_scorer import OnlineScorer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALERTS_PATH = os.path.join(ROOT, "outputs", "alerts.json")
DASHBOARD_DIR = os.path.join(ROOT, "dashboard")
HOST, PORT, RELEASE_SECONDS = "0.0.0.0", 8000, 1.5


class Handler(BaseHTTPRequestHandler):
    alerts = []
    started = time.monotonic()
    scorer = OnlineScorer()

    def _send(self, payload, status=200, content_type="application/json"):
        body = payload if isinstance(payload, bytes) else payload.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._send(json.dumps({"status": "ok", "alerts": len(self.alerts)}))
            return
        if parsed.path == "/api/alerts":
            query = parse_qs(parsed.query)
            try:
                cursor = int(query.get("cursor", [0])[0])
            except ValueError:
                cursor = 0
            available = min(len(self.alerts), int((time.monotonic() - self.started) / RELEASE_SECONDS))
            start = max(0, cursor)
            records = self.alerts[start:available]
            self._send(json.dumps({"alerts": records, "cursor": available}))
            return
        path = "/index.html" if parsed.path in ("", "/") else parsed.path
        candidate = os.path.abspath(os.path.join(DASHBOARD_DIR, path.lstrip("/")))
        if not candidate.startswith(os.path.abspath(DASHBOARD_DIR)) or not os.path.isfile(candidate):
            self._send("Not found", 404, "text/plain")
            return
        with open(candidate, "rb") as f:
            self._send(f.read(), content_type="text/html; charset=utf-8")

    def do_POST(self):  # noqa: N802
        if urlparse(self.path).path != "/api/score":
            self._send("Not found", 404, "text/plain")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            event = json.loads(self.rfile.read(length))
            result = self.scorer.score(event)
            self._send(json.dumps(result), 200)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self._send(json.dumps({"error": str(exc)}), 400)

    def log_message(self, fmt, *args):
        print(f"[stream] {self.address_string()} - {fmt % args}")


def main():
    if not os.path.exists(ALERTS_PATH):
        raise SystemExit("outputs/alerts.json not found; run src/pipeline.py first")
    with open(ALERTS_PATH, encoding="utf-8") as f:
        Handler.alerts = json.load(f)
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Analyst console: http://localhost:{PORT}")
    print(f"Polling API: http://localhost:{PORT}/api/alerts")
    server.serve_forever()


if __name__ == "__main__":
    main()
