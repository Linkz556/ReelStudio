"""Stand-ins for the external programs ReelStudio talks to, so tests run with no GPU."""
from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeLlama:
    """A llama.cpp server: router mode (`--models-preset`) or a plain single-model server."""

    def __init__(self, models=("gemma-4",), router=True, reply='{"ok": true}', reasoning="",
                 finish="stop", health=200):
        self.router, self.health = router, health
        self.state = {m: "unloaded" for m in models}
        self.reply, self.reasoning, self.finish = reply, reasoning, finish
        self.requests: list[tuple[str, dict]] = []
        self.loads: list[str] = []
        self.unloads: list[str] = []
        self.fail_load: set[str] = set()

    def chunks(self):
        r = self.reply
        return [r[i:i + 7] for i in range(0, len(r), 7)] or [""]


@contextmanager
def fake_llama(**kw):
    fake = FakeLlama(**kw)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/health":
                return self._json({"status": "ok"}, fake.health)
            if self.path in ("/models", "/v1/models"):
                if fake.router:
                    return self._json({"data": [{"id": k, "status": {"value": v}} for k, v in fake.state.items()]})
                return self._json({"data": [{"id": k} for k in fake.state]})
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            fake.requests.append((self.path, body))
            if self.path == "/models/load" and fake.router:
                m = body["model"]
                fake.loads.append(m)
                for k in fake.state:                       # --models-max 1
                    fake.state[k] = "unloaded"
                fake.state[m] = "failed" if m in fake.fail_load else "loaded"
                return self._json({"success": True})
            if self.path == "/models/unload" and fake.router:
                fake.unloads.append(body["model"])
                fake.state[body["model"]] = "unloaded"
                return self._json({"success": True})
            if self.path == "/v1/chat/completions":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                def send(delta, finish=None):
                    self.wfile.write(b"data: " + json.dumps(
                        {"choices": [{"delta": delta, "finish_reason": finish}]}).encode() + b"\n\n")
                if fake.reasoning:
                    send({"reasoning_content": fake.reasoning})
                for piece in fake.chunks():
                    send({"content": piece})
                send({}, fake.finish)
                self.wfile.write(b"data: [DONE]\n\n")
                return
            self._json({"error": "not found"}, 404)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    fake.url = f"http://127.0.0.1:{srv.server_address[1]}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield fake
    finally:
        srv.shutdown()
        srv.server_close()
