#!/usr/bin/env python3
"""One headless screenshot of the page:
    tests/demo/shot.py [--scale N] URL OUT.png [WIDTH] [HEIGHT]

Nothing is drawn on the desktop, and the browser reaches 127.0.0.1 only: every other name fails to
resolve, background networking is off, and the profile is a throwaway directory. $CHROME names the
browser (default google-chrome-stable). --scale sets --force-device-scale-factor (default 1; pass 2
for crisp 2x captures). Standard library only."""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path


def shot(url: str, out: Path, width: int = 1600, height: int = 1800, scale: float = 1.0) -> None:
    chrome = os.environ.get("CHROME", "google-chrome-stable")
    # The profile goes where the caller's $SHOT_TMP says; the browser's own socket stays under the
    # default temp dir, as a unix socket's path must be short.
    with tempfile.TemporaryDirectory(prefix="controlroom-shot.",
                                     dir=os.environ.get("SHOT_TMP")) as profile:
        cmd = [chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
               "--disable-background-networking",
               "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
               f"--user-data-dir={profile}", f"--window-size={width},{height}",
               "--virtual-time-budget=6000", f"--screenshot={out}"]
        if scale != 1.0:
            cmd.append(f"--force-device-scale-factor={scale:g}")
        cmd.append(url)
        subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
    if not out.exists() or out.stat().st_size == 0:
        raise SystemExit(f"no screenshot was written: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=float, default=1.0, help="device scale factor (default 1)")
    ap.add_argument("url")
    ap.add_argument("out", type=Path)
    ap.add_argument("width", type=int, nargs="?", default=1600)
    ap.add_argument("height", type=int, nargs="?", default=1800)
    a = ap.parse_args()
    shot(a.url, a.out, a.width, a.height, a.scale)
