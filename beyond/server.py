"""Local-only (127.0.0.1) HTTP API and Trace/Memory Inspector HUD for Beyond."""

from __future__ import annotations

from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import secrets
import threading
from typing import Any

from beyond.learning import FeedbackStore
from beyond.safety.redact import redact_text
from beyond.traces import TraceStore

__all__ = ["BeyondLocalServer"]

_HUD_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Beyond HUD &amp; Trace Inspector</title>
<style>
body{margin:0;font-family:system-ui,sans-serif;background:#0b0f17;color:#e2e8f0;padding:24px}
h1{margin:0 0 16px;font-size:20px;color:#38bdf8}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.card{background:#111827;border:1px solid #1f2937;border-radius:10px;padding:16px}
pre{white-space:pre-wrap;font-size:12px;color:#cbd5e1;max-height:300px;overflow:auto}
input,button{padding:8px 12px;border-radius:6px;border:1px solid #334155;background:#0f172a;color:#f8fafc}
button{background:#0284c7;border:none;cursor:pointer}
</style></head><body>
<h1>Beyond Local HUD</h1>
<div class="card" style="margin-bottom:16px">
  <input id="msg" placeholder="Ask Beyond..." style="width:70%">
  <button onclick="sendChat()">Send</button>
  <pre id="reply"></pre>
</div>
<div class="grid">
  <div class="card"><h3>Recent Traces</h3><pre id="traces">Loading...</pre></div>
  <div class="card"><h3>Memories</h3><pre id="memories">Loading...</pre></div>
</div>
<div class="card" style="margin-top:16px">
  <h3>Feedback &amp; Learned Hints</h3>
  <input id="fb-note" placeholder="Feedback note..." style="width:60%">
  <button onclick="sendFeedback(5)">+1 Good</button>
  <button onclick="sendFeedback(-1)">-1 Fix</button>
  <pre id="feedback">Loading...</pre>
</div>
<script>
async function refresh(){
  const t=await (await fetch('/api/traces')).json();
  document.getElementById('traces').textContent=JSON.stringify(t,null,2);
  const m=await (await fetch('/api/memories')).json();
  document.getElementById('memories').textContent=JSON.stringify(m,null,2);
  const f=await (await fetch('/api/feedback')).json();
  document.getElementById('feedback').textContent=JSON.stringify(f,null,2);
}
async function sendChat(){
  const text=document.getElementById('msg').value;
  const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text})});
  document.getElementById('reply').textContent=JSON.stringify(await r.json(),null,2);
  refresh();
}
async function sendFeedback(rating){
  const note=document.getElementById('fb-note').value;
  await fetch('/api/feedback',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({rating,note})});
  document.getElementById('fb-note').value='';
  refresh();
}
refresh();
</script></body></html>"""


class BeyondLocalServer:
    """Loopback-only HTTP API + HTML Trace/Memory inspector."""

    def __init__(
        self,
        *,
        on_chat: Callable[[str], str] | None = None,
        trace_store: TraceStore | None = None,
        feedback_store: FeedbackStore | None = None,
        memory: Any = None,
        host: str = "127.0.0.1",
        port: int = 8765,
        api_token: str | None = None,
    ) -> None:
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("BeyondLocalServer must bind only to loopback.")
        self.host = host
        self.port = int(port)
        self.on_chat = on_chat
        self.trace_store = trace_store or TraceStore()
        self.feedback_store = feedback_store or FeedbackStore()
        self.memory = memory
        self._token = (
            api_token if api_token is not None else os.environ.get("BEYOND_SERVER_TOKEN", "")
        ).strip()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _authorized(self, auth_header: str) -> bool:
        if not self._token:
            return True
        scheme, _, presented = (auth_header or "").partition(" ")
        if scheme.lower() != "bearer" or not presented:
            return False
        return secrets.compare_digest(presented.encode("utf-8"), self._token.encode("utf-8"))

    def start(self) -> int:
        """Start the server in a background daemon thread and return bound port."""
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, payload: Any) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    self._send_json(HTTPStatus.OK, {"status": "ok"})
                    return
                if self.path == "/":
                    html = _HUD_HTML.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return
                if not parent._authorized(self.headers.get("Authorization", "")):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"detail": "Unauthorized"})
                    return
                if self.path.startswith("/api/traces"):
                    traces = [t.to_dict() for t in parent.trace_store.recent()]
                    self._send_json(HTTPStatus.OK, {"traces": traces})
                elif self.path.startswith("/api/memories"):
                    items: list[Any] = []
                    if parent.memory is not None and hasattr(parent.memory, "top_relevant"):
                        try:
                            items = list(parent.memory.top_relevant("", k=20))
                        except Exception:
                            items = []
                    self._send_json(HTTPStatus.OK, {"memories": items})
                elif self.path.startswith("/api/feedback"):
                    self._send_json(HTTPStatus.OK, parent.feedback_store.summary())
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Not found"})

            def do_POST(self) -> None:  # noqa: N802
                if not parent._authorized(self.headers.get("Authorization", "")):
                    self._send_json(HTTPStatus.UNAUTHORIZED, {"detail": "Unauthorized"})
                    return
                if self.path not in {"/api/chat", "/api/feedback"}:
                    self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Not found"})
                    return
                length = min(65536, max(0, int(self.headers.get("Content-Length", "0") or 0)))
                raw = self.rfile.read(length)
                try:
                    data = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"detail": "Invalid JSON"})
                    return
                if self.path == "/api/feedback":
                    rating = int((data or {}).get("rating", 1))
                    note = str((data or {}).get("note", "") or "").strip()
                    turn_id = int((data or {}).get("turn_id", 0) or 0)
                    entry = parent.feedback_store.record(rating=rating, note=note, turn_id=turn_id)
                    self._send_json(HTTPStatus.OK, {"feedback": entry.to_dict()})
                    return
                text = str((data or {}).get("text", "") or "").strip()
                if not text:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"detail": "Missing text"})
                    return
                if parent.on_chat is None:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"detail": "Chat unavailable"})
                    return
                reply = redact_text(str(parent.on_chat(text)))
                parent.trace_store.record(user_text=text, reply=reply)
                self._send_json(HTTPStatus.OK, {"reply": reply})

        self._httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        bound_port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="beyond-local-server",
            daemon=True,
        )
        self._thread.start()
        return bound_port

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
