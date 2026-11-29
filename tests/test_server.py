"""The page's server (src/controlroom/server.py) and the launcher (room.main): who may read and who
may steer. Every test runs a server in this process on a free port of 127.0.0.1 (port 0), on a
scratch state (tests/conftest.py), with a stand-in collector serving the page's own example state
(tests/demo/demo_state.py) and room.act replaced by a recorder, unless the test is about the real
controls. Nothing starts a unit: the launcher's tests run against the in-process server, and the
browser is a stand-in that records its command line.

The locking: a control needs the room's token in X-CR-Token (a refusal says token_refused), the
page's own Origin, the server's own Host, a JSON object of at most 4 KiB; a one-time code is good
once and only while live; OPTIONS and every other method get 405; every response carries the
security headers; only the page's four files are served; no token or code reaches the server's
output or the launcher's (but --url's, which exists to print the link)."""

import http.client
import importlib.util
import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from controlroom import config
from controlroom import queue as G
from controlroom import room as R
from controlroom import server as S

TESTS = Path(__file__).resolve().parent


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DEMO = _load(TESTS / "demo" / "demo_state.py")
FX = _load(TESTS / "fixtures" / "room_inputs.py")
ACT = R.act  # the real one, for the tests that put it back


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class StubCollector:
    """The page's example state, and a count of the refreshes a control asks for."""

    def __init__(self, api: int = R.API) -> None:
        self.state = DEMO.state(time.time()) | {"api": api}
        self.refreshes = 0

    def json(self) -> bytes:
        return json.dumps(self.state).encode()

    def refresh(self) -> None:
        self.refreshes += 1


class Served:
    def __init__(self, room: R.Room, httpd) -> None:
        self.room = room
        self.httpd = httpd
        self.port = httpd.server_address[1]
        self.acts: list[tuple] = []

    @property
    def own(self) -> str:
        return f"127.0.0.1:{self.port}"

    def request(self, method: str, path: str, body: bytes | None = None, *,
                headers: dict | None = None, skip: tuple = ()) -> tuple[int, dict, bytes]:
        """One request with exactly these headers: the page's own Host, Origin and Content-Type
        unless `headers` replaces them or `skip` leaves them out."""
        default = {"Host": self.own, "Origin": f"http://{self.own}",
                   "Content-Type": "application/json"}
        sent = {k: v for k, v in (default | (headers or {})).items() if k not in skip}
        if body is not None and "Content-Length" not in sent and "Content-Length" not in skip:
            sent["Content-Length"] = str(len(body))
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
            for key, value in sent.items():
                conn.putheader(key, value)
            conn.endheaders(body)
            r = conn.getresponse()
            return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
        finally:
            conn.close()

    def post(self, path: str, obj, token: str | None = None, **kw) -> tuple[int, dict]:
        headers = kw.pop("headers", {}) | ({"X-CR-Token": token} if token is not None else {})
        status, _, body = self.request("POST", path, json.dumps(obj).encode(), headers=headers,
                                       **kw)
        return status, json.loads(body)

    def get(self, path: str, **kw) -> tuple[int, dict, bytes]:
        return self.request("GET", path, **kw)


@pytest.fixture
def served(monkeypatch):
    """A server on a free port with the stand-in collector; room.act records its calls and says
    "done"."""
    p = config.paths()
    room = R.Room(p, StubCollector(), R.start_token(False, R.token_path(p)))
    httpd = S.make_server(0, room)
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05},
                              daemon=True)
    thread.start()
    srv = Served(room, httpd)
    monkeypatch.setattr(R, "act", lambda q, action, body: srv.acts.append((q, action, body))
                        or "done")
    yield srv
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=10)
    assert not thread.is_alive()


HOLD = {"action": "hold", "id": "00001-t-a"}


# --- reading -------------------------------------------------------------------------------------


def test_the_server_listens_on_127_0_0_1_only(served):
    assert served.httpd.server_address[0] == "127.0.0.1"


def test_only_the_pages_four_files_are_served(served):
    web = Path(S.__file__).parent / "web"
    for path, name, ctype in (("/", "index.html", "text/html"), ("/app.css", "app.css", "text/css"),
                              ("/app.js", "app.js", "text/javascript"),
                              ("/favicon.svg", "favicon.svg", "image/svg+xml")):
        status, headers, body = served.get(path)
        assert (status, body) == (200, (web / name).read_bytes()), path
        assert headers["content-type"].startswith(ctype)
    for path in ("/index.html", "/web/app.js", "/../server.py", "/app.js/../room.py",
                 "/%2e%2e/room.py", "/..%2fserver.py", "//etc/passwd", "/app.css/", "/APP.JS",
                 "/room.py", "/api", "/api/states", "/favicon.svg/..", "/.."):
        status, _, body = served.get(path)
        assert (status, json.loads(body)) == (404, {"ok": False, "error": "not found"}), path


def test_the_state_needs_no_token_but_the_servers_host(served):
    status, headers, body = served.get("/api/state")
    assert status == 200 and headers["content-type"] == "application/json"
    assert json.loads(body) == served.room.collector.state
    assert served.get("/api/state", headers={"Host": f"localhost:{served.port}"})[0] == 200
    for host in ("evil.example", f"evil.example:{served.port}", "127.0.0.1",
                 f"127.0.0.1:{served.port + 1}", f"localhost.evil.example:{served.port}",
                 f"[::1]:{served.port}"):
        status, _, body = served.get("/api/state", headers={"Host": host})
        assert (status, json.loads(body)["error"]) == (403, "bad Host header"), host
    status, _, _ = served.get("/api/state", skip=("Host",))
    assert status == 403


def test_a_cards_log_tail(served, tmp_path):
    log = tmp_path / "job.log"
    log.write_text("".join(f"line {n}\n" for n in range(100)))
    p = config.paths()
    p.queue.mkdir(parents=True, exist_ok=True)
    G.write_json(G.card_path(p, "00042-a1-x"),
                 FX.stored_card("00042-a1-x", "running", "alpha", G.boot_id(), log=str(log)))
    status, _, body = served.get("/api/log?id=00042-a1-x&lines=2")
    assert (status, json.loads(body)) == (200, {"ok": True, "lines": ["line 98", "line 99"]})
    assert len(json.loads(served.get("/api/log?id=00042-a1-x")[2])["lines"]) == 60
    for query, said in (("id=..%2F..%2Fetc%2Fpasswd", "not a job id"), ("", "not a job id"),
                        ("id=00042-a1-x&lines=-1", "lines"),
                        ("id=00043-a1-none", "00043-a1-none")):
        status, _, body = served.get(f"/api/log?{query}")
        assert status == 400 and said in json.loads(body)["error"], query
    assert served.get("/api/log?id=00042-a1-x", headers={"Host": "evil.example"})[0] == 403


# --- steering ------------------------------------------------------------------------------------


def test_a_control_needs_the_rooms_token(served):
    token = served.room.token
    wrong = token[:-1] + ("A" if token[-1] != "A" else "B")
    for given in (None, "", wrong, token[:-1], token + "x", "é" * len(token)):
        for path in ("/api/act", "/api/check", "/api/opencode"):
            status, out = served.post(path, HOLD, given)
            assert status == 403 and out["token_refused"] is True, (path, given)
            assert "controlroom page --open" in out["error"]
    assert served.acts == [] and served.room.collector.refreshes == 0
    assert served.room.codes.live == []
    assert served.post("/api/check", {}, token) == (200, {"ok": True})
    assert served.post("/api/act", HOLD, token) == (200, {"ok": True, "text": "done"})
    assert served.acts == [(served.room.paths, "hold", HOLD)]
    assert served.room.collector.refreshes == 1  # the page sees the change at once


def test_a_control_needs_the_pages_origin(served):
    token = served.room.token
    for origin in ("http://evil.example", f"http://localhost:{served.port}", "null",
                   f"https://{served.own}", f"http://{served.own}/", f"http://{served.own}.x"):
        status, out = served.post("/api/act", HOLD, token, headers={"Origin": origin})
        assert (status, out) == (403, {"ok": False, "error": "bad Origin"}), origin
    assert served.post("/api/act", HOLD, token, skip=("Origin",))[0] == 403
    status, out = served.post("/api/act", HOLD, token, headers={"Host": "evil.example",
                                                               "Origin": "http://evil.example"})
    assert (status, out["error"]) == (403, "bad Host header")
    # localhost is the server too, when the page was opened there
    local = f"localhost:{served.port}"
    assert served.post("/api/act", HOLD, token, headers={
        "Host": local, "Origin": f"http://{local}"}) == (200, {"ok": True, "text": "done"})
    assert len(served.acts) == 1


def test_a_control_is_a_small_json_object(served):
    token = served.room.token
    auth = {"X-CR-Token": token}
    body = json.dumps(HOLD).encode()
    for ctype in ("text/plain", "application/json; charset=utf-8", "application/x-www-form-urlencoded",
                  "multipart/form-data"):
        status, _, out = served.request("POST", "/api/act", body,
                                        headers=auth | {"Content-Type": ctype})
        assert (status, json.loads(out)["error"]) == (415, "send JSON"), ctype
    assert served.request("POST", "/api/act", body, headers=auth, skip=("Content-Type",))[0] == 415
    # too big: refused before a byte of it is read (so none is sent)
    for size in (S.MAX_BODY + 1, 10**9, -1):
        status, _, out = served.request("POST", "/api/act", None,
                                        headers=auth | {"Content-Length": str(size)})
        assert status == 413 and "4096 bytes" in json.loads(out)["error"], size
    for length in ("ten", ""):
        status, _, _ = served.request("POST", "/api/act", None,
                                      headers=auth | {"Content-Length": length})
        assert status == 411, length
    assert served.request("POST", "/api/act", None, headers=auth, skip=("Content-Length",))[0] == 411
    for raw, said in ((b"hold 00001-t-a", "the body is not JSON"), (b"{\"action\": ", "not JSON"),
                      (b"\xff\xfe", "not JSON"), (b'["hold"]', "a JSON object"),
                      (b'"hold"', "a JSON object"), (b"null", "a JSON object")):
        status, _, out = served.request("POST", "/api/act", raw, headers=auth)
        assert status == 400 and said in json.loads(out)["error"], raw
    assert served.acts == []
    largest = HOLD | {"pad": ""}
    largest["pad"] = "x" * (S.MAX_BODY - len(json.dumps(largest)))
    assert len(json.dumps(largest)) == S.MAX_BODY
    assert served.post("/api/act", largest, token)[0] == 200 and len(served.acts) == 1


def test_options_and_other_methods_get_405_and_no_cors(served):
    for method in ("OPTIONS", "PUT", "DELETE", "PATCH", "TRACE", "PROPFIND"):
        for path in ("/", "/api/act", "/api/state"):
            status, headers, body = served.request(method, path, headers={
                "Origin": "http://evil.example", "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "x-cr-token, content-type"})
            assert status == 405 and headers["allow"] == "GET, POST", (method, path)
            assert not [h for h in headers if h.startswith("access-control-")]
            assert json.loads(body)["ok"] is False
    status, headers, _ = served.request("HEAD", "/")
    assert status == 405 and headers["allow"] == "GET, POST"
    assert served.request("POST", "/api/nothing", b"{}",
                          headers={"X-CR-Token": served.room.token})[0] == 404
    assert served.request("POST", "/", b"{}", headers={"X-CR-Token": served.room.token})[0] == 404
    assert served.acts == []


def test_every_response_carries_the_security_headers(served):
    token = served.room.token
    answers = [served.get("/"), served.get("/app.js"), served.get("/api/state"),
               served.get("/nothing"), served.get("/", headers={"Host": "evil.example"}),
               served.request("OPTIONS", "/api/act"), served.request("PUT", "/"),
               served.request("POST", "/api/act", b"{}"),
               served.request("POST", "/api/act", None, headers={"Content-Length": "99999"}),
               served.request("POST", "/api/act", b"[", headers={"X-CR-Token": token}),
               served.request("POST", "/api/act", json.dumps(HOLD).encode(),
                              headers={"X-CR-Token": token}),
               served.request("POST", "/api/redeem", b'{"code": "nope"}')]
    assert sorted({a[0] for a in answers}) == [200, 400, 403, 404, 405, 413]
    for status, headers, _ in answers:
        for key, value in S.SECURITY_HEADERS:
            assert headers[key.lower()] == value, (status, key)
        assert not [h for h in headers if h.startswith("access-control-")]
    headers = answers[0][1]
    assert headers["content-security-policy"] == "default-src 'self'; frame-ancestors 'none'"
    assert (headers["x-frame-options"], headers["cache-control"]) == ("DENY", "no-store")


def test_a_controls_refusal_is_said_to_the_page(served, monkeypatch):
    token = served.room.token
    for error, said in ((ValueError("00001-t-a is on hold already"), "00001-t-a is on hold already"),
                        (KeyError("00099-t-x: no such card"), "00099-t-x: no such card"),
                        (OSError("No space left on device"), "No space left on device"),
                        (subprocess.CalledProcessError(1, ["systemctl"]), "returned non-zero")):
        def refuse(q, action, body, error=error):
            raise error

        monkeypatch.setattr(R, "act", refuse)
        status, out = served.post("/api/act", HOLD, token)
        assert status == 400 and said in out["error"] and "token_refused" not in out, error
    assert served.room.collector.refreshes == 0


def test_the_controls_reach_room_act(served, monkeypatch):
    """Through the server to room.act on the scratch state: an id it refuses, then a control
    that is done."""
    monkeypatch.setattr(R, "act", ACT)
    monkeypatch.setattr(G, "ensure_dispatcher", lambda p: None)
    p = served.room.paths
    p.queue.mkdir(parents=True, exist_ok=True)
    G.write_json(G.card_path(p, "00001-t-a"),
                 FX.stored_card("00001-t-a", "waiting", "alpha", G.boot_id()))
    token = served.room.token
    status, out = served.post("/api/act", {"action": "hold", "id": "../../x"}, token)
    assert (status, out) == (400, {"ok": False, "error": "not a job id: '../../x'"})
    status, out = served.post("/api/act", HOLD, token)
    assert status == 200 and out["text"].startswith("on hold since")
    assert G.read_card(p, "00001-t-a")["on_hold"] is True
    status, out = served.post("/api/act", {"action": "kill", "id": "00001-t-a", "confirm": "x"},
                              token)
    assert status == 400 and "confirm step" in out["error"]


# --- the one-time code ---------------------------------------------------------------------------


def test_a_one_time_code_opens_the_room_once(served):
    token = served.room.token
    status, out = served.post("/api/opencode", {}, token)
    code = out["code"]
    assert status == 200 and code != token
    # from another page, or to another host: refused, and the code is not used up by it
    status, out = served.post("/api/redeem", {"code": code}, headers={
        "Origin": "http://evil.example"})
    assert (status, out["error"]) == (403, "bad Origin")
    status, out = served.post("/api/redeem", {"code": code}, headers={
        "Host": "evil.example", "Origin": "http://evil.example"})
    assert status == 403
    assert served.post("/api/redeem", {"code": code}) == (200, {"ok": True, "token": token})
    status, out = served.post("/api/redeem", {"code": code})  # once
    assert status == 403 and "used already or has expired" in out["error"]
    assert "token" not in out and "token_refused" not in out
    for body in ({"code": token}, {"code": ""}, {"code": 5}, {"code": [code]}, {}):
        assert served.post("/api/redeem", body)[0] == 403, body


def test_a_one_time_code_expires(served):
    now = [1000.0]
    served.room.codes = R.OpenCodes(ttl=R.OPEN_CODE_S, clock=lambda: now[0])
    _, first = served.post("/api/opencode", {}, served.room.token)
    _, second = served.post("/api/opencode", {}, served.room.token)
    now[0] += R.OPEN_CODE_S - 1
    assert served.post("/api/redeem", {"code": first["code"]})[0] == 200  # within its lifetime
    now[0] += 2
    assert served.post("/api/redeem", {"code": second["code"]})[0] == 403  # past it


def test_no_token_or_code_reaches_the_servers_output(served, capfd):
    token = served.room.token
    _, out = served.post("/api/opencode", {}, token)
    code = out["code"]
    served.post("/api/redeem", {"code": code})
    served.post("/api/redeem", {"code": code})
    served.post("/api/redeem", {"code": token})
    served.post("/api/act", HOLD, token[::-1])
    served.post("/api/act", HOLD | {"note": token}, token, headers={"Origin": "http://x"})
    served.post("/api/act", HOLD, token)
    served.get("/nothing")
    out, err = capfd.readouterr()
    said = out + err
    assert token not in said and code not in said and token[::-1] not in said
    assert "opencode: a one-time code" in out and "redeem: a browser was unlocked" in out
    assert "redeem refused" in out and "hold 00001-t-a: done" in out
    assert '"POST /api/act HTTP/1.1" 403' in err and '"GET /nothing HTTP/1.1" 404' in err
    assert '"GET /' not in err.replace('"GET /nothing', "")  # a good request logs nothing


# --- the launcher --------------------------------------------------------------------------------


@pytest.fixture
def opener(monkeypatch, tmp_path):
    """A stand-in browser: it records its command line in <tmp>/opened.txt and exits with the
    code in <tmp>/opener_exit (0 without it)."""
    script = tmp_path / "opener"
    script.write_text(f"#!{sys.executable}\nimport json, pathlib, sys\n"
                      f"d = pathlib.Path({str(tmp_path)!r})\n"
                      "with open(d / 'opened.txt', 'a') as f:\n"
                      "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
                      "e = d / 'opener_exit'\n"
                      "sys.exit(int(e.read_text()) if e.exists() else 0)\n")
    script.chmod(0o755)
    monkeypatch.setattr(R, "OPENER", (str(script),))

    def opened() -> list[list[str]]:
        path = tmp_path / "opened.txt"
        return [json.loads(ln) for ln in path.read_text().splitlines()] if path.exists() else []

    return opened


def _no_unit(monkeypatch, systemd_run=None) -> list:
    """subprocess.run in room records systemd-run and systemctl and runs neither: systemctl is
    refused (a test failure), systemd-run is answered by `systemd_run(argv)` (refused without
    one)."""
    calls = []
    real = subprocess.run

    def run(argv, *a, **kw):
        if argv[0] in ("systemd-run", "systemctl"):
            calls.append(argv)
            if argv[0] == "systemd-run" and systemd_run is not None:
                return systemd_run(argv)
            raise AssertionError(f"a test ran {argv[0]}")
        return real(argv, *a, **kw)

    monkeypatch.setattr(R.subprocess, "run", run)
    return calls


def _tmp_not_hidden(monkeypatch) -> None:
    """The scratch state is under pytest's /tmp, which a real page unit's sandbox hides, so
    start_unit refuses it at once (test_a_state_under_tmp_is_refused_before_any_unit). A test of
    what comes after, whose systemd-run is _no_unit's stand-in, lifts that check."""
    monkeypatch.setattr(R, "PRIVATE_TMP", ())


def test_a_state_under_tmp_is_refused_before_any_unit(capsys, monkeypatch):
    units = _no_unit(monkeypatch)
    state = config.paths().state.resolve()
    assert state.is_relative_to("/tmp")
    assert R.main(["--port", str(free_port())]) == 1
    out, err = capsys.readouterr()
    assert out == "" and err == (
        f"controlroom page: the state ({state}) is under /tmp, which the page's unit cannot see "
        "(its sandbox has a private /tmp): keep the state elsewhere, or run the page in this "
        "terminal with --foreground\n")
    assert units == [] and not R.token_path(config.paths()).exists()


def test_open_opens_the_page_with_a_one_time_code_only(served, opener, capsys, monkeypatch):
    units = _no_unit(monkeypatch)
    token = served.room.token
    assert R.main(["--open", "--port", str(served.port)]) == 0  # it runs: no unit is started
    [argv] = opener()
    assert len(argv) == 1 and argv[0].startswith(f"http://127.0.0.1:{served.port}/#c=")
    code = argv[0].split("#c=")[1]
    assert token not in argv[0] and code != token
    out = capsys.readouterr().out
    assert "opened http://127.0.0.1" in out and token not in out and code not in out
    assert served.post("/api/redeem", {"code": code}) == (200, {"ok": True, "token": token})
    assert units == []


def test_open_says_when_the_browser_fails_or_the_server_is_another(served, opener, capsys,
                                                                    monkeypatch, tmp_path):
    _no_unit(monkeypatch)
    (tmp_path / "opener_exit").write_text("3")
    assert R.main(["--open", "--port", str(served.port)]) == 1
    out, err = capsys.readouterr()  # out: the in-process server's own log lines only
    assert "controlroom page:" not in out and err.count("\n") == 1
    assert err.startswith("controlroom page: ") and "failed (exit 3)" in err
    assert "controlroom page --url" in err and served.room.token not in out + err
    served.room.collector.state["api"] = R.API + 1
    assert R.main(["--open", "--port", str(served.port)]) == 1
    assert "runs other code than this command" in capsys.readouterr().err
    assert len(opener()) == 1  # the browser was not opened for the other server


def test_url_prints_the_link_with_the_token_and_only_while_it_runs(served, capsys, monkeypatch):
    _no_unit(monkeypatch)
    assert R.main(["--url", "--port", str(served.port)]) == 0
    assert capsys.readouterr().out == f"http://127.0.0.1:{served.port}/#t={served.room.token}\n"
    port = served.port
    served.httpd.shutdown()
    served.httpd.server_close()
    assert R.main(["--url", "--port", str(port)]) == 1
    out, err = capsys.readouterr()
    assert (out, err) == ("", f"controlroom page: nothing listens on 127.0.0.1:{port} (start it: "
                              "controlroom page)\n")


def test_a_start_on_a_taken_port_is_refused_and_prints_no_token(served, capsys, monkeypatch):
    units = _no_unit(monkeypatch)
    with pytest.raises(R.PageError, match=f"127.0.0.1:{served.port} is taken already"):
        R.start_unit(served.port, False, False)
    assert R.main(["--port", str(served.port)]) == 1
    out, err = capsys.readouterr()
    assert out == "" and err == (f"controlroom page: 127.0.0.1:{served.port} is taken already "
                                 "(running? `controlroom page --stop` stops it)\n")
    assert units == []


def test_a_unit_that_does_not_come_up_is_said(capsys, monkeypatch):
    port = free_port()

    def fails(argv):
        raise subprocess.CalledProcessError(1, argv)

    units = _no_unit(monkeypatch, fails)
    _tmp_not_hidden(monkeypatch)
    assert R.main(["--port", str(port), "--no-notify"]) == 1
    out, err = capsys.readouterr()
    assert out == "" and err.startswith("controlroom page: systemd-run could not start unit "
                                        f"controlroom-{R.A.scratch_tag()}page-")
    [argv] = units
    assert argv[0] == "systemd-run" and argv[-4:] == ["--serve", "--port", str(port),
                                                      "--no-notify"]
    # started, but nothing listens: said once LISTEN_WAIT_S has passed
    monkeypatch.setattr(R, "LISTEN_WAIT_S", 0.3)
    _no_unit(monkeypatch, lambda argv: subprocess.CompletedProcess(argv, 0))
    assert R.main(["--port", str(port)]) == 1
    err = capsys.readouterr().err
    assert "started but does not listen after 0.3 s; see " in err and "journalctl --user -u" in err
    token = R.read_token(R.token_path(config.paths()))
    assert token not in err


def test_a_token_others_can_read_is_refused(served, capsys, monkeypatch):
    units = _no_unit(monkeypatch)
    _tmp_not_hidden(monkeypatch)
    path = R.token_path(config.paths())
    path.chmod(0o640)
    for argv in (["--port", str(free_port())], ["--open", "--port", str(free_port())],
                 ["--foreground", "--port", str(free_port())]):
        assert R.main(argv) == 1, argv
        out, err = capsys.readouterr()
        assert out == "" and err == (f"controlroom page: the token file {path} can be read by "
                                     f"others: chmod 600 {path} (and start with --new-token if "
                                     "anyone may have read it)\n"), argv
    assert units == [] and path.stat().st_mode & 0o777 == 0o640  # left as it was: the user's call


# --- the real collector --------------------------------------------------------------------------


def test_the_server_with_the_real_collector(monkeypatch):
    monkeypatch.setattr(G, "ensure_dispatcher", lambda p: None)
    room = R.open_room(notify=False)
    httpd = S.make_server(0, room)
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05},
                              daemon=True)
    thread.start()
    try:
        srv = Served(room, httpd)
        status, _, body = srv.get("/api/state")
        state = json.loads(body)
        assert (status, state["api"], state["error"]) == (200, R.API, None)
        assert srv.post("/api/act", {"action": "pause", "now": False}, room.token)[0] == 200
        assert json.loads(srv.get("/api/state")[2])["pause"]["on"] is True
        # Alert controls go through /api/act with the room token and refresh /api/state at once.
        now = time.time()
        rows = [
            {"key": "queue_empty:1", "kind": "queue_empty", "level": "info", "project": None,
             "title": "The GPU queue ran empty", "text": "empty", "urgent": False,
             "time": now - 40},
            {"key": "failed:00001-a-x:1", "kind": "job_failed", "level": "bad", "project": "alpha",
             "title": "x failed", "text": "exit 1", "urgent": True, "time": now - 20},
            {"key": "failed:00002-b-y:2", "kind": "job_failed", "level": "bad", "project": "beta",
             "title": "y failed", "text": "exit 2", "urgent": True, "time": now - 10},
        ]
        room.paths.room.mkdir(parents=True, exist_ok=True)
        (room.paths.room / "alerts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        room.collector.refresh()
        state = json.loads(srv.get("/api/state")[2])
        assert [a["key"] for a in state["alerts"]] == [
            "failed:00002-b-y:2", "failed:00001-a-x:1", "queue_empty:1"]
        assert state["alerts_hidden"] == []
        # Locked (no token) is refused.
        assert srv.post("/api/act", {"action": "alert_hide", "kind": "queue_empty"})[0] == 403
        # Hide kind, dismiss one, clear remaining, then unhide.
        status, out = srv.post("/api/act", {"action": "alert_hide", "kind": "queue_empty"},
                               room.token)
        assert status == 200 and "hiding GPU queue ran empty" in out["text"]
        state = json.loads(srv.get("/api/state")[2])
        assert state["alerts_hidden"] == ["queue_empty"]
        assert [a["key"] for a in state["alerts"]] == ["failed:00002-b-y:2", "failed:00001-a-x:1"]
        status, out = srv.post("/api/act", {"action": "alert_dismiss", "key": "failed:00001-a-x:1"},
                               room.token)
        assert status == 200 and out["text"] == "dismissed x failed"
        assert [a["key"] for a in json.loads(srv.get("/api/state")[2])["alerts"]] == [
            "failed:00002-b-y:2"]
        status, out = srv.post("/api/act", {"action": "alert_clear"}, room.token)
        assert status == 200 and out["text"] == "cleared 1 alert"
        assert json.loads(srv.get("/api/state")[2])["alerts"] == []
        status, out = srv.post("/api/act", {"action": "alert_unhide", "kind": "queue_empty"},
                               room.token)
        assert status == 200 and "showing GPU queue ran empty" in out["text"]
        state = json.loads(srv.get("/api/state")[2])
        assert state["alerts_hidden"] == []
        assert [a["key"] for a in state["alerts"]] == ["queue_empty:1"]
        assert srv.post("/api/act", {"action": "alert_hide", "kind": "nope"}, room.token)[0] == 400
    finally:
        room.collector.stop.set()  # its watch thread ends
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=10)
