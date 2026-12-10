"""Local web interface (standard library only): http://127.0.0.1:8765"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .memory import Learner
from .tutor import Config, Tutor

STATIC = Path(__file__).resolve().parent / "static"
LOCK = threading.Lock()           # one model call at a time; the local server runs one request anyway
STATE = {}
SESSION_GAP = 30 * 60             # a pause this long starts a new session (reflect, then clear the short-term memory)


def tutor():
    """Return the shared Tutor, building it on first use."""
    if "tutor" not in STATE:
        STATE["tutor"] = Tutor()
    return STATE["tutor"]


def learner(name):
    """Load or create a learner profile; the name keeps only letters, digits, '-' and '_' (40 at most)."""
    name = "".join(ch for ch in (name or "default") if ch.isalnum() or ch in "-_")[:40] or "default"
    return Learner(name)


class Handler(BaseHTTPRequestHandler):
    """HTTP handler for the single-page interface and its JSON routes."""
    def log_message(self, fmt, *args):
        """Silence the default per-request log lines."""
        pass

    def _send(self, code, body, ctype="application/json"):
        """Send a response with the given status code; bytes are sent as they are, anything else as JSON."""
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        """Serve GET / and /index.html (the page), /api/graph (concepts with their prerequisites) and
        /api/learner?name=... (level, concepts, recent turns, summary and misconceptions of a learner)."""
        path, _, query = self.path.partition("?")
        params = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
        if path in ("/", "/index.html"):
            return self._send(200, (STATIC / "index.html").read_bytes(), "text/html")
        if path == "/api/graph":
            t = tutor()
            g = t.graph.to_json()
            for n in g["nodes"]:
                n["prereqs"] = t.graph.prereqs[n["id"]]
            return self._send(200, g)
        if path == "/api/learner":
            lr = learner(params.get("name"))
            return self._send(200, {"name": lr.name, "level": lr.level, "concepts": lr.concepts,
                                    "history": lr.history[-6:], "summary": lr.summary,
                                    "misconceptions": [{"text": e["text"], "concepts": e["concepts"],
                                                        "days_ago": round((time.time() - e["t"]) / 86400, 1)}
                                                       for e in lr.misconceptions()[-6:]]})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        """Serve the JSON POST routes /api/ask, /api/end_session, /api/quiz, /api/grade and /api/known.
        Model calls run one at a time under LOCK; after a pause of SESSION_GAP, /api/ask first ends the
        previous session (learner reflection) and returns that reflection as "session_reflection"."""
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except json.JSONDecodeError:
            return self._send(400, {"error": "bad json"})
        t = tutor()
        try:
            with LOCK:
                if self.path == "/api/ask":
                    lr = learner(body.get("learner"))
                    if body.get("level") in ("beginner", "intermediate"):
                        lr.level = body["level"]
                    cfg = Config(retrieval=body.get("retrieval", "graph"), reflect=body.get("reflect", True))
                    ended = None
                    if lr.history and time.time() - lr.history[-1].get("t", 0) > SESSION_GAP:
                        ended = t.end_session(lr, cfg)
                    out = t.ask(str(body.get("question", ""))[:2000], lr, cfg)
                    out["session_reflection"] = ended
                    return self._send(200, out)
                if self.path == "/api/end_session":
                    return self._send(200, {"reflection": t.end_session(learner(body.get("learner")))})
                if self.path == "/api/quiz":
                    c = body.get("concept")
                    if c not in t.notes:
                        return self._send(400, {"error": "unknown concept"})
                    q, key = t.quiz(c)
                    return self._send(200, {"concept": c, "question": q, "key": key})
                if self.path == "/api/grade":
                    c = body.get("concept")
                    if c not in t.notes:
                        return self._send(400, {"error": "unknown concept"})
                    ok, fb = t.grade(c, body.get("question", ""), body.get("key", ""), str(body.get("reply", ""))[:2000],
                                     learner(body.get("learner")))
                    return self._send(200, {"correct": ok, "feedback": fb})
                if self.path == "/api/known":
                    lr = learner(body.get("learner"))
                    if body.get("concept") in t.notes:
                        lr.mark_known(body["concept"])
                    return self._send(200, {"ok": True})
        except Exception as e:                       # report model-server errors to the page
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        self._send(404, {"error": "not found"})


def serve(port=8765):
    """Build the tutor, then serve the web interface on 127.0.0.1:port until Ctrl-C."""
    tutor()                                          # load notes, thesis and the index before taking requests
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"CommTutor on http://127.0.0.1:{port}  (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
