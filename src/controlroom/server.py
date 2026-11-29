"""The page's HTTP server (docs/DESIGN.md, section 10): the page's four files, its state and the
controls, on 127.0.0.1 only.

Routes: GET / (index.html), /app.css, /app.js and /favicon.svg, from a fixed table (no request
data ever reaches a path); GET /api/state (room.Collector.json: built for the request unless a
recent one is at hand); GET /api/log?id=<card id>&lines=N (the tail of that card's log,
read-only); POST /api/check (whether the page's kept token is the room's), /api/opencode (a
one-time code for `controlroom page --open`), /api/redeem (that code traded for the token) and
/api/act (a control: room.act).

Every request must name this server in its Host header (127.0.0.1:<port> or localhost:<port>),
which keeps DNS-rebinding pages out. GET only reads (building the state settles dead cards and
leases, as every status call does). A POST must also carry the page's own Origin, Content-Type
application/json, a JSON object of at most MAX_BODY bytes and the room's token in X-CR-Token,
compared in constant time; a refused token's answer says so (token_refused), so the page drops it.
The one exception is redeem, which carries a one-time code in its body in place of the token. There
are no CORS headers: OPTIONS and every method but GET and POST get 405, so no other site's page
can send a control. Every response, an error's too, carries SECURITY_HEADERS: it may not be
framed, sniffed, cached or referred from.

Standard library only."""

from __future__ import annotations

import hmac
import json
import subprocess
import time
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl

from controlroom import room as R

WEB = Path(__file__).resolve().parent / "web"
STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/app.css": ("app.css", "text/css; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/favicon.svg": ("favicon.svg", "image/svg+xml")}
POSTS = ("/api/check", "/api/opencode", "/api/redeem", "/api/act")
MAX_BODY = 4096
JSON = "application/json"
SECURITY_HEADERS = (("X-Frame-Options", "DENY"),
                    ("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'"),
                    ("X-Content-Type-Options", "nosniff"),
                    ("Referrer-Policy", "no-referrer"),
                    ("Cache-Control", "no-store"))
# what a control may fail with: a refusal, a bad body, a system call that failed. Said to the page,
# never a dropped connection.
ACT_ERRORS = (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError)


def _say(text: str) -> None:
    """A line of the page's log (the unit appends this output to <state>/room/page.log). Never a
    token or a code."""
    print(f"{time.strftime('%F %T')} {text}", flush=True)


class Handler(BaseHTTPRequestHandler):
    server_version = "controlroom"
    sys_version = ""
    timeout = 30  # a client that stops sending mid-request frees its thread

    def __init__(self, *args, room: R.Room, **kw) -> None:
        self.room = room
        super().__init__(*args, **kw)

    def __getattr__(self, name: str):
        # BaseHTTPRequestHandler answers a method it has no do_<METHOD> for with 501: every
        # method but GET and POST gets 405 here, OPTIONS included
        if name.startswith("do_"):
            return self.not_allowed
        raise AttributeError(name)

    def log_request(self, code="-", size="-") -> None:  # quiet: one line per refusal only
        if str(int(code) if isinstance(code, HTTPStatus) else code).startswith(("4", "5")):
            super().log_request(code, size)

    def end_headers(self) -> None:
        for key, value in SECURITY_HEADERS:
            self.send_header(key, value)
        super().end_headers()

    def send(self, status: int, body: bytes, ctype: str, headers: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, obj: dict, status: int = HTTPStatus.OK) -> None:
        self.send(status, json.dumps(obj, allow_nan=False).encode(), JSON)

    def refuse(self, status: int, error: str, **more) -> None:
        self.send_json({"ok": False, "error": error, **more}, status)

    def host_ok(self) -> bool:
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def not_allowed(self) -> None:
        body = json.dumps({"ok": False, "error": "only GET and POST here"}).encode()
        self.send(HTTPStatus.METHOD_NOT_ALLOWED, body, JSON, {"Allow": "GET, POST"})

    def do_GET(self) -> None:
        if not self.host_ok():
            return self.refuse(HTTPStatus.FORBIDDEN, "bad Host header")
        path, _, query = self.path.partition("?")
        if path in STATIC:
            name, ctype = STATIC[path]
            return self.send(HTTPStatus.OK, (WEB / name).read_bytes(), ctype)
        if path == "/api/state":
            return self.send(HTTPStatus.OK, self.room.collector.json(), JSON)
        if path == "/api/log":
            return self.log_tail(dict(parse_qsl(query)))
        return self.refuse(HTTPStatus.NOT_FOUND, "not found")

    def log_tail(self, query: dict) -> None:
        try:
            lines = R.log_tail(self.room.paths, query.get("id", ""), query.get("lines", "60"))
        except (ValueError, KeyError) as e:
            return self.refuse(HTTPStatus.BAD_REQUEST, str(e.args[0]))
        self.send_json({"ok": True, "lines": lines})

    def do_POST(self) -> None:
        if not self.host_ok():
            return self.refuse(HTTPStatus.FORBIDDEN, "bad Host header")
        if self.path not in POSTS:
            return self.refuse(HTTPStatus.NOT_FOUND, "no such control")
        if self.headers.get("Origin") != f"http://{self.headers['Host']}":
            return self.refuse(HTTPStatus.FORBIDDEN, "bad Origin")
        if self.headers.get("Content-Type") != JSON:
            return self.refuse(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send JSON")
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self.refuse(HTTPStatus.LENGTH_REQUIRED, "say the body's length")
        if not 0 <= size <= MAX_BODY:
            return self.refuse(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                               f"a body of at most {MAX_BODY} bytes")
        try:
            body = json.loads(self.rfile.read(size) or b"{}")
        except ValueError:
            return self.refuse(HTTPStatus.BAD_REQUEST, "the body is not JSON")
        if not isinstance(body, dict):
            return self.refuse(HTTPStatus.BAD_REQUEST, "the body must be a JSON object")
        if self.path == "/api/redeem":
            return self.redeem(body)
        token = self.headers.get("X-CR-Token", "")
        if not hmac.compare_digest(token.encode(), self.room.token.encode()):
            return self.refuse(HTTPStatus.FORBIDDEN, "bad or missing token: run controlroom page "
                               "--open", token_refused=True)
        if self.path == "/api/check":  # does the page's kept token open the room?
            return self.send_json({"ok": True})
        if self.path == "/api/opencode":
            code = self.room.codes.issue()
            _say(f"opencode: a one-time code for controlroom page --open (good once, for "
                 f"{self.room.codes.ttl:.0f} s)")
            return self.send_json({"ok": True, "code": code})
        self.act(body)

    def act(self, body: dict) -> None:
        action = body.get("action")
        try:
            done = R.act(self.room.paths, action, body)
        except ACT_ERRORS as e:
            why = e.args[0] if isinstance(e, KeyError) else e
            _say(f"{action} refused: {why}")
            return self.refuse(HTTPStatus.BAD_REQUEST, str(why))
        target = next((body[k] for k in ("id", "lease", "name", "kind", "key")
                       if isinstance(body.get(k), str)), "")
        _say(f"{action} {target}: {done}")
        self.room.collector.refresh()
        self.send_json({"ok": True, "text": done})

    def redeem(self, body: dict) -> None:
        """A one-time code (controlroom page --open) for the token: good once, while live."""
        code = body.get("code")
        if not isinstance(code, str) or not self.room.codes.redeem(code):
            _say("redeem refused: a one-time code used already, expired or unknown")
            return self.refuse(HTTPStatus.FORBIDDEN, "this link was used already or has "
                               "expired: run controlroom page --open again")
        _say("redeem: a browser was unlocked by its one-time code")
        self.send_json({"ok": True, "token": self.room.token})


def make_server(port: int, room: R.Room) -> ThreadingHTTPServer:
    """The page's server on 127.0.0.1:port (0: a free port); not started."""
    return ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, room=room))
