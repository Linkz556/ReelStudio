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
        self.busy = 0                    # slots answering SOMEBODY ELSE right now (GET /slots)
        self.in_flight = 0               # chat requests being answered at this moment (counted here)
        self.hold = None                 # a threading.Event: a chat answer waits for it before it ends
        self.slot_asks: list[str] = []   # the model every GET /slots asked about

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
            if self.path.split("?")[0] == "/slots":
                model = self.path.partition("model=")[2]
                fake.slot_asks.append(model)
                if fake.router and fake.state.get(model) != "loaded":      # a real router would LOAD it
                    return self._json({"error": "model is not loaded"}, 400)
                n = fake.busy + fake.in_flight
                return self._json([{"id": i, "is_processing": i < n} for i in range(max(4, n))])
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
                fake.in_flight += 1
                try:
                    if fake.reasoning:
                        send({"reasoning_content": fake.reasoning})
                    for piece in fake.chunks():
                        send({"content": piece})
                    if fake.hold is not None:
                        self.wfile.flush()
                        fake.hold.wait(10)
                    send({}, fake.finish)
                    self.wfile.write(b"data: [DONE]\n\n")
                finally:
                    fake.in_flight -= 1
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


# --------------------------------------------------------------------------- pipeline fakes

SENTENCES = ["Running models locally is easier than you think.",
             "First you check how much memory your card has.",
             "Then you pick a model size that fits.",
             "That is all you need to get started today."]


def fake_transcript(duration: float, sentences=SENTENCES) -> dict:
    """What WhisperX would return for `sentences` spread evenly over `duration` seconds."""
    span = (duration - 0.6) / len(sentences)
    segs, t = [], 0.3
    for i, text in enumerate(sentences):
        ws = text.split()
        d = (span - 0.3) / len(ws)
        words = [{"w": w, "s": round(t + k * d, 3), "e": round(t + (k + 1) * d - 0.02, 3)}
                 for k, w in enumerate(ws)]
        segs.append({"id": i, "start": round(t, 3), "end": round(t + span - 0.3, 3), "text": text, "words": words})
        t += span
    return {"language": "en", "duration": duration, "segments": segs}


def fake_transcribe_step(duration: float):
    def run(ctx):
        from app.core import write_json
        write_json(ctx.dir / "transcript.json", fake_transcript(duration))
        (ctx.dir / "transcript.txt").write_text("fake transcript", encoding="utf-8")
        ctx.artifact(ctx.dir / "transcript.json")
    return run


def run_like_the_queue(mp, project, start="ingest", keep=()) -> list[str]:
    """Run a project and everything it queues, one after the other in this thread: the clip up
    to its plots, then the reel of each plot (and the clips of a long recording first).
    Returns the slugs that were queued, in order."""
    from app import pipeline
    from app.core import Project

    class Recorder:
        current = None

        def __init__(self):
            self.todo: list[tuple[str, str]] = []

        def submit(self, slug, start="ingest"):
            Project(slug).update(status="queued")
            self.todo.append((slug, start))
            return True

        def pending(self):
            return [s for s, _ in self.todo]

        def busy(self, slug):
            return False

    rec, ran = Recorder(), []
    mp.setattr(pipeline, "JOBS", rec)
    mp.setattr(pipeline, "jobs", lambda: rec)
    pipeline.run_project(project, start, keep)
    while rec.todo:
        slug, st = rec.todo.pop(0)
        ran.append(slug)
        pipeline.run_project(Project(slug), st)
    return ran


def fake_chat(spec, system, user, **kw):
    """Canned replies for every LLM step, picked by a phrase of that step's system prompt."""
    if "You plan short vertical videos" in system:
        return json.dumps({"topic": "Local AI: getting started in three steps", "plots": [
            {"title": "Local AI is easy", "goal": "learn", "hook": {"id": "H1", "kind": "claim"},
             "middle": [{"point": "check memory, pick a size", "ids": [0, 1, 2]}], "ending": {"ids": [3]},
             "why": "short and concrete"}]})
    if "A stranger scrolling a feed hears ONLY this line" in system:
        return json.dumps({"ok": True, "why": "a complete claim"})
    if "You judge the ENDING" in system:
        return json.dumps({"payoff": "strong", "reason": "it says how to start", "suggested_line": ""})
    if "a call to action" in system:
        return json.dumps({"cta": False})
    if "plan on-screen overlays" in system:
        return json.dumps({"overlays": [
            {"start": 0.6, "end": 3.2, "layout": "top", "kind": "terminal", "label": "START THE SERVER",
             "lines": [{"kind": "cmd", "text": "llama-server --port 8080"}]},
            {"start": 5.6, "end": 8.4, "layout": "top", "kind": "diagram", "label": "PICK YOUR SIZE",
             "spec": {"type": "flow", "heading": "HOW TO START",
                      "steps": ["CHECK MEMORY", "PICK SIZE", "RUN IT"]}}]})
    if "Instagram Reel captions" in system:
        return json.dumps({"caption": "Local AI is easy — réel 🚀", "hashtags": ["localai"]})
    if "TITLE" in system or "titles" in system.lower():
        return json.dumps({"slots": []})
    return json.dumps({"keep": list(range(len(SENTENCES))), "topic": "Local AI: getting started in three steps",
                       "overlays": [], "slots": [], "prompts": []})
