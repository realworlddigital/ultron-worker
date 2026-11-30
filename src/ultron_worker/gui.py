"""Localhost status GUI, served by the runner process itself.

Bound to a loopback address and Host-checked so a web page elsewhere can't read it through
DNS rebinding. It renders :meth:`StatusBoard.snapshot`, the same state behind the backbone
progress events. The one write is ``POST /api/control`` (the queue / run controls, see
:mod:`ultron_worker.controls`): it needs the per-process token embedded in the page, which
other origins can't read, a JSON body, and a loopback ``Origin`` when one is sent. Everything
else that isn't a GET is 405. The server runs on a daemon thread; if it can't start, or a
browser tab comes and goes, jobs never notice.
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any

from .config import is_loopback_host
from .controls import ControlError
from .state import StatusBoard

Control = Callable[[str, "str | None"], dict[str, Any]]
TOKEN_HEADER = "X-Ultron-Control"

log = logging.getLogger("ultron.gui")
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
}
SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; "
    "style-src 'self'; script-src 'self'; connect-src 'self'; "
    "frame-ancestors 'none'",
}


def _static(name: str) -> bytes:
    return resources.files("ultron_worker").joinpath("gui", "static", name).read_bytes()


def make_handler(
    board: StatusBoard, control: Control | None = None, token: str = ""
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "ultron-gui"
        sys_version = ""

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet: no access log spam
            log.debug("gui: " + fmt, *args)

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in SECURITY_HEADERS.items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _host_ok(self) -> bool:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            return is_loopback_host(host)

        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            if not self._host_ok():
                self._send(403, b"localhost only", "text/plain")
                return
            path = self.path.split("?", 1)[0]
            if path == "/api/state":
                body = json.dumps(board.snapshot()).encode()
                self._send(200, body, "application/json")
            elif path in STATIC:
                name, ctype = STATIC[path]
                body = _static(name)
                if name == "index.html":
                    body = body.replace(b"{{CONTROL_TOKEN}}", token.encode() if control else b"")
                self._send(200, body, ctype)
            else:
                self._send(404, b"not found", "text/plain")

        do_HEAD = do_GET  # noqa: N815

        def _json(self, code: int, obj: Any) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _origin_ok(self) -> bool:
            origin = self.headers.get("Origin")
            if origin is None:
                return True
            host = origin.split("://", 1)[-1].rsplit(":", 1)[0]
            return origin.startswith("http://") and is_loopback_host(host)

        def do_POST(self) -> None:  # noqa: N802 (http.server API)
            if self.path.split("?", 1)[0] != "/api/control" or control is None:
                self._refuse()
                return
            ok = (
                self._host_ok()
                and self._origin_ok()
                and bool(token)
                and secrets.compare_digest(self.headers.get(TOKEN_HEADER, ""), token)
            )
            if not ok:
                self._send(403, b"forbidden", "text/plain")
                return
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                self._send(415, b"JSON only", "text/plain")
                return
            try:
                length = min(int(self.headers.get("Content-Length") or 0), 65536)
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict) or not isinstance(body.get("action"), str):
                    raise ValueError("body must be a JSON object with an action")
                tid = body.get("task_id")
                result = control(body["action"], tid if isinstance(tid, str) else None)
            except ControlError as exc:
                self._json(409, {"ok": False, "error": str(exc)})
                return
            except ValueError as exc:
                self._json(400, {"ok": False, "error": str(exc)})
                return
            except Exception as exc:  # noqa: BLE001 (report, don't kill the server thread)
                log.exception("control %s failed", body)
                self._json(500, {"ok": False, "error": str(exc)})
                return
            log.info("gui control: %s %s -> %s", body["action"], tid or "", result)
            self._json(200, result)

        def _refuse(self) -> None:
            self._send(405, b"the only write is POST /api/control", "text/plain")

        do_PUT = do_PATCH = do_DELETE = _refuse  # noqa: N815

    return Handler


class StatusGui:
    def __init__(
        self,
        board: StatusBoard,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        control: Control | None = None,
    ) -> None:
        if not is_loopback_host(host):
            raise ValueError("the status GUI binds to localhost only")
        self.token = secrets.token_urlsafe(24)
        self.server = ThreadingHTTPServer((host, port), make_handler(board, control, self.token))
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, name="gui", daemon=True)

    @property
    def url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}/"

    def start(self) -> StatusGui:
        self.thread.start()
        return self

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def start_gui(
    board: StatusBoard, host: str, port: int, control: Control | None = None
) -> StatusGui | None:
    """Start the GUI, or log why not; the runner works the same either way."""
    try:
        gui = StatusGui(board, host=host, port=port, control=control).start()
    except (OSError, ValueError) as exc:
        log.warning("status GUI not started (%s); runner continues headless", exc)
        return None
    log.info("status GUI at %s", gui.url)
    return gui
