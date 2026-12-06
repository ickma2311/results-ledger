"""A small local web page over the Relate store. Standard library only, no API key for browsing.

    python -m ledger.web.server [--port 8000]                  the GSM8K demo; then open http://localhost:8000
    python -m ledger.web.server --topic long-context           a graph built with 'python -m ledger build'
"""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .. import queries as Q

PAGE = Path(__file__).with_name("index.html")


class Handler(BaseHTTPRequestHandler):
    conn = None

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path in ("/", "/index.html"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        routes = {
            "/api/topic": lambda c: Q.topic(c),
            "/api/stats": lambda c: Q.stats(c),
            "/api/datasets": lambda c: Q.datasets(c),
            "/api/conflicts": lambda c: Q.conflicts(c, q.get("dataset") or None, q.get("kind") or None,
                                                    int(q.get("limit", 50))),
            "/api/best": lambda c: Q.best(c, q["dataset"], q.get("metric") or None, int(q.get("limit", 15))),
            "/api/evidence": lambda c: Q.evidence(c, q["method"], q.get("dataset") or None),
            "/api/graph": lambda c: Q.neighborhood(c, q["method"], q["dataset"]),
        }
        fn = routes.get(u.path)
        if not fn:
            return self._send(404, b"not found", "text/plain")
        try:
            data = fn(self.conn)
            self._send(200, json.dumps(data, default=str).encode(), "application/json")
        except (KeyError, ValueError) as e:
            self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")

    def log_message(self, *a) -> None:  # quiet
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--store")
    ap.add_argument("--topic", help="slug of a topic built with 'python -m ledger build'")
    a = ap.parse_args()
    from ..__main__ import store_for
    Handler.conn = Q.connect(store_for(a.topic, a.store))
    print(f"Results Ledger on http://localhost:{a.port}")
    # One thread: a Relate connection works only on the thread that opened it.
    HTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
