"""`controlroom resume`: pick the work up after an unexpected reboot (docs/REFERENCE.md).

It prints the plan: the jobs the reboot interrupted (with each one's last log line, newest
checkpoint and how it will rerun), the jobs that were queued, what holds the GPU lock outside the
queue, and the user's pause. Then it asks once. On yes it requeues the interrupted jobs, releases
the queued ones, and starts the dispatcher and the page as transient user units, which are gone at
the next reboot. Nothing here, or anywhere in the queue, starts at boot.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from controlroom import config
from controlroom import queue as G

# The fields that tell whether a card is still as the plan showed it.
PLANNED = ("state", "boot_id", "on_hold", "pid", "attempts")


def _when(t: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(t))


def _who(c: dict) -> str:
    return f"{c['project']}/{c['agent']}"


def _span(s: float) -> str:
    s = int(s)
    if s >= 86400:
        return f"{s // 86400}d{s % 86400 // 3600:02d}h"
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def plan(p: G.Paths) -> dict:
    """What the reboot left: interrupted and held jobs, what runs or waits now, the pause."""
    G.clean(p)  # running cards from the earlier boot become interrupted
    all_cards = G.cards(p)
    disp = G.dispatcher_info(p)
    return {
        "interrupted": [c for c in all_cards if c["state"] == "interrupted"],
        "held": [c for c in all_cards if G.is_held(c) and G.held_by(c) == "reboot"],
        "on_hold": [c for c in all_cards if G.is_held(c) and G.held_by(c) == "hold"],
        "running": [c for c in all_cards if c["state"] == "running"],
        "waiting": G.waiting_order(p, all_cards),
        "paused": G.flag(p.paused),
        "legacy": G.legacy(p, all_cards, disp),
        "dispatcher": disp,
    }


def describe(pl: dict, p: G.Paths) -> list[str]:
    lines = [f"controlroom resume: this boot began {_when(G.boot_time())} "
             f"(boot id {G.boot_id()[:8]})", ""]
    if pl["interrupted"]:
        lines.append("Interrupted jobs (each goes back to its old place in the queue):")
        for c in pl["interrupted"]:
            ran = _span(c["ended"] - c["started"]) if c["started"] and c["ended"] else "?"
            lines.append(f"  {c['id']} ({_who(c)}): started {_when(c['started'])}, ran {ran}; "
                         f"{c['note']}")
            lines.append(f"      last line: {c['last_line'] or '-'}")
            if c["checkpoint"]:
                ck = Path(c["checkpoint"])
                when = _when(ck.stat().st_mtime) if ck.exists() else "gone"
                lines.append(f"      newest checkpoint: {c['checkpoint']} ({when})")
            lines.append(f"      -> {G.requeue_action(c)}")
    else:
        lines.append("No interrupted jobs.")
    if pl["held"]:
        lines.append("Queued before the reboot (released on yes; they run in queue order):")
        for c in sorted(pl["held"], key=lambda c: (-c["prio"], c["order"])):
            lines.append(f"  {c['id']} ({_who(c)}) prio {c['prio']}, est {c['est_min']:g} min,"
                         f" queued {_when(c['submitted'])}")
    for c in pl["on_hold"]:
        lines.append(f"On hold (stays on hold; `gpujob release` lets it run): {c['id']}")
    for c in pl["running"]:
        lines.append(f"Running now: {c['id']} ({_who(c)}) since {_when(c['started'])}")
    for c in pl["waiting"]:
        lines.append(f"Queued this boot: {c['id']} ({_who(c)})")
    for u in pl["legacy"]:
        lines.append(f"GPU lock {u['role']} outside the queue: pid {u['pid']} {u['cmdline'][:100]}")
    pause = pl["paused"]
    if pause is not None:
        first = (pause["text"].strip().splitlines() or ["(empty)"])[0][:100]
        lines += ["", f"The user's pause is ON ({p.paused}, {_when(pause['mtime'])}): queued jobs "
                  "wait until you lift it with gpujob unpause (it requeues the job the pause "
                  f"interrupted; deleting the file skips that). Not touched here. It says: {first}"]
    return lines


def apply(p: G.Paths, pl: dict, page: bool, port: int) -> list[str]:
    """Carry out the plan the user agreed to. A card that changed since the plan was shown (an
    agent or the page requeued, released or cancelled it meanwhile) is left as it is, and one the
    queue refuses to requeue is reported; either way the rest of the plan runs."""
    done = []
    for c in pl["interrupted"] + pl["held"]:
        with G.locked(p):
            now = G.read_card(p, c["id"])
        if [now[k] for k in PLANNED] != [c[k] for k in PLANNED]:
            done.append(f"{c['id']}: changed since the plan (now {now['state']}"
                        f"{', held' if G.is_held(now) else ''}): left as it is")
            continue
        try:
            done.append(f"{c['id']}: {G.requeue(p, c['id'])}")
        except ValueError as e:  # the queue refused: say why, go on with the rest
            done.append(f"{c['id']}: not requeued: {e}")
    unit = G.ensure_dispatcher(p)
    if unit:
        done.append(f"dispatcher: started (unit {unit}; log {p.logs / 'dispatcher.log'})")
    else:
        done.append("dispatcher: one " + ("runs already" if G.dispatcher_running(p)
                                          else "was started seconds ago"))
    if page:
        from controlroom import room  # room.py is the page's launcher

        done.append(room.launch(port))
    return done


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="controlroom resume", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-page", action="store_true", help="do not start the page")
    port = config.load()["port"]
    ap.add_argument("--port", type=int, default=port, help=f"the page's port (default {port})")
    a = ap.parse_args(argv)
    p = G.default_paths()
    pl = plan(p)
    print("\n".join(describe(pl, p)))
    print()
    try:
        answer = input("Requeue and release the jobs above, and start the dispatcher"
                       + ("" if a.no_page else " and the page") + "? [y/N] ")
    except EOFError:
        answer = ""
        print("(no answer)")
    if answer.strip().lower() in ("y", "yes"):
        for line in apply(p, pl, not a.no_page, a.port):
            print(f"  {line}")
    else:
        print("Nothing changed.")
    return 0
