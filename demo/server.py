"""Pure-stdlib HTTP + SSE server serving static studio UI, REST endpoints, and debug logs."""

from __future__ import annotations

import json
import mimetypes
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .controller import AudioStudioController

STATIC_DIR = Path(__file__).resolve().parent / "static"


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        import sys

        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, BrokenPipeError, TimeoutError, OSError)):
            return
        super().handle_error(request, client_address)


def start_server(ctrl: AudioStudioController, port: int = 8765) -> str:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _json(self, obj: dict[str, Any], code: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _serve_file(self, file_path: Path, content_type: str | None = None) -> None:
            if not file_path.is_file():
                self.send_response(404)
                self.end_headers()
                return
            data = file_path.read_bytes()
            ctype = content_type or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                body = {}

            if self.path == "/api/live/start":
                ctrl.start_live()
                self._json({"ok": True})
            elif self.path == "/api/live/stop":
                ctrl.stop_live()
                self._json({"ok": True})
            elif self.path == "/api/live/reset":
                ctrl.reset_live()
                self._json({"ok": True})
            elif self.path == "/api/live/clear":
                ctrl.clear_live_board()
                self._json({"ok": True})
            elif self.path == "/api/live/text":
                ctrl.send_text(str(body.get("text", "")))
                self._json({"ok": True})
            elif self.path == "/api/board/move":
                ctrl.move_shape(
                    str(body.get("mode", "live")),
                    str(body.get("uid", "")),
                    float(body.get("x", 50.0)),
                    float(body.get("y", 50.0)),
                )
                self._json({"ok": True})
            elif self.path == "/api/ab/start":
                ctrl.start_ab_live()
                self._json({"ok": True})
            elif self.path == "/api/ab/stop":
                ctrl.stop_ab_live()
                self._json({"ok": True})
            elif self.path == "/api/ab/flush":
                ctrl.flush_ab_live()
                self._json({"ok": True})
            elif self.path == "/api/ab/clear":
                ctrl.clear_ab_boards()
                self._json({"ok": True})
            else:
                self._json({"ok": False}, code=404)

        def do_GET(self) -> None:
            clean_path = self.path.split("?", 1)[0]
            if clean_path == "/":
                self._serve_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
            elif clean_path.startswith("/static/"):
                rel = clean_path.removeprefix("/static/")
                target = (STATIC_DIR / rel).resolve()
                if STATIC_DIR.resolve() in target.parents:
                    self._serve_file(target)
                else:
                    self.send_response(403)
                    self.end_headers()
            elif clean_path.startswith("/clips/"):
                rel = clean_path.removeprefix("/clips/")
                clips_root = ctrl.logger.clips_dir.resolve()
                target = (clips_root / rel).resolve()
                if clips_root in target.parents:
                    self._serve_file(target, "audio/wav")
                else:
                    self.send_response(403)
                    self.end_headers()
            elif clean_path == "/api/logs":
                self._json(
                    {
                        "session_dir": str(ctrl.logger.session_dir),
                        "events_path": str(ctrl.logger.events_path),
                        "entries": ctrl.logger.recent_entries(),
                    }
                )
            elif clean_path == "/api/snapshot":
                with ctrl.client_lock:
                    events = [
                        json.loads(line.removeprefix("data: ").strip())
                        for line in ctrl.history
                        if line.startswith("data: ")
                    ]
                self._json({"events": events})
            elif clean_path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q: queue.Queue[str] = queue.Queue(maxsize=256)
                with ctrl.client_lock:
                    replay = list(ctrl.history)
                    ctrl.clients.append(q)
                try:
                    for item in replay:
                        self.wfile.write(item.encode("utf-8"))
                    self.wfile.flush()
                    while True:
                        msg = q.get()
                        self.wfile.write(msg.encode("utf-8"))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with ctrl.client_lock:
                        if q in ctrl.clients:
                            ctrl.clients.remove(q)
            else:
                self.send_response(404)
                self.end_headers()

    server = _QuietThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{port}"
