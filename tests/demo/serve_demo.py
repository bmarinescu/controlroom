#!/usr/bin/env python3
"""The real page server (controlroom.server: its routes, request checks, token lock and headers)
over the synthetic state of demo_state.py, for working on the page with no queue behind it:

    tests/demo/serve_demo.py [PORT]      127.0.0.1 only, default port 8791

The token is "demo": http://127.0.0.1:PORT/#t=demo unlocks the controls. Three things are stand-ins
and say so: the state (demo_state.state, read again at every poll), a job's log, and what a
control does (it answers and changes nothing). The state directory is a temp one, so nothing here
can reach the real queue. Standard library only."""

from __future__ import annotations

import importlib
import json
import os
import sys
import tempfile
import time
from functools import partial
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
SCRATCH = tempfile.TemporaryDirectory(prefix="controlroom-demo.")
os.environ["CONTROLROOM_STATE"] = str(Path(SCRATCH.name) / "state")  # before controlroom loads
os.environ["CONTROLROOM_CONFIG"] = str(Path(SCRATCH.name) / "config.json")

import demo_state  # noqa: E402

from controlroom import config, room, server  # noqa: E402

STARTED = time.time()
# Demo only, never part of the page: /?click=<css selector> clicks that element once it exists, and
# /?only=<css selector> hides everything outside those cards, so headless screenshots can show an
# open dialog or a cropped panel without external image tools.
DEMO_JS = b"""(() => {
  const q = new URLSearchParams(location.search);
  const only = q.get('only');
  if (only) {
    const keep = new Set(document.querySelectorAll(only));
    for (const s of ['header.top', '#banners', '#machine', '#project', '#foot']) {
      const el = document.querySelector(s);
      if (el) el.hidden = true;
    }
    for (const c of document.querySelectorAll('.cols .card')) {
      if (!keep.has(c)) c.hidden = true;
    }
    let cols = 0;
    for (const col of document.querySelectorAll('.cols .col')) {
      const has = [...col.querySelectorAll('.card')].some((c) => !c.hidden);
      if (!has) col.hidden = true;
      else cols += 1;
    }
    const main = document.querySelector('main');
    if (main) main.style.padding = '8px';
    const grid = document.querySelector('.cols');
    if (grid && cols === 1) grid.style.gridTemplateColumns = 'minmax(0, 1fr)';
  }
  const sel = q.get('click');
  if (sel) {
    const t = setInterval(() => {
      const el = document.querySelector(sel);
      if (el && !el.disabled) { clearInterval(t); el.click(); }
    }, 100);
  }
})();
"""


class DemoCollector:
    """Stands in for room.Collector: the synthetic state, built for every request."""

    def json(self) -> bytes:
        importlib.reload(demo_state)  # an edit to the demo shows at the next poll
        return json.dumps(demo_state.state(time.time()) | {"started": STARTED}).encode()

    def refresh(self) -> None:
        pass


class DemoHandler(server.Handler):
    def do_GET(self) -> None:
        path = self.path.partition("?")[0]
        if not self.host_ok():
            return super().do_GET()
        if path == "/" and ("click=" in self.path or "only=" in self.path):
            page = (server.WEB / "index.html").read_bytes()
            page = page.replace(b"</body>", b'<script src="/demo-helper.js"></script></body>')
            return self.send(HTTPStatus.OK, page, "text/html; charset=utf-8")
        if path == "/demo-helper.js":
            return self.send(HTTPStatus.OK, DEMO_JS, "text/javascript; charset=utf-8")
        if path == "/api/log":
            lines = [f"step {n * 100}  loss {2.1 - n * 0.01:.3f}" for n in range(40)]
            return self.send_json({"ok": True, "lines": lines})
        super().do_GET()

    def act(self, body: dict) -> None:  # reached only with the token, as in the real server
        self.send_json({"ok": True, "text": f"demo: {body.get('action')} (nothing was changed)"})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8791
    demo = room.Room(config.paths(), DemoCollector(), "demo")
    ThreadingHTTPServer(("127.0.0.1", port), partial(DemoHandler, room=demo)).serve_forever()
