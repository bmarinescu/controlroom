"""The front door: `controlroom COMMAND`. The GPU job queue's commands go to queue.main (as
`gpujob`), the broker's to broker.main (as `broker`), and a few are the front door's own: the
status of both in one screen, the projects, the kinds, where things are, starting what has work,
the page and resume. Standard library only."""

from __future__ import annotations

import argparse
import importlib
import json
import sys

from controlroom import broker as B
from controlroom import config, projects
from controlroom import queue as G

EXIT_USAGE = 64  # a bad command line, or a refusal (EX_USAGE, as the broker's)
EXIT_FAILED = 70  # a config that cannot be used, a failing system (EX_SOFTWARE, as the broker's)
STATUS_LINES = 40  # `controlroom status` fits a screen

# The commands that go on to the queue's and the broker's own command lines. A name both have
# (status) is the front door's; `controlroom queue status` and `controlroom broker status` reach
# each one's.
QUEUE = ("submit", "wait", "list", "cancel", "bump", "requeue", "release", "hold", "interrupt",
         "pause", "unpause", "lane", "limits", "note", "dispatch")
BROKER = ("run", "lease", "renew", "end", "window", "room", "limit", "stop", "settings", "guard")
# Modules a command hands its whole command line to, imported only when it runs.
MODULES = {"page": "room", "resume": "resume"}

USAGE = """controlroom: one front door for heavy work on this machine (docs/AGENTS_QUICKSTART.md)
  status [--json]          the GPU queue and the machine's resources, in one screen
  up                       start the dispatcher and the guard if they have work
GPU jobs (`controlroom queue CMD` and `gpujob CMD` are the same):
  submit [--agent A] [--project P] --name N --est-min M [...] [--detach] -- COMMAND...
  wait ID   list [--all]   cancel ID [--kill]   bump ID   hold ID   release ID
  requeue ID   interrupt ID   lane ID LANE   limits ID   note TEXT
  pause [--now] [--note TEXT]   unpause   dispatch
the machine's RAM, CPU and GPU (`controlroom broker CMD` and `broker CMD` are the same):
  run [--kind K] [--ram-gib N ...] -- COMMAND...   wait for room, run it in its own scope
  lease ...   renew ID   end ID     reserve with no process, for longer, end it
  room on|off   limit ID ...   stop ID   settings   guard
  window ...                        gone: no job needs one (accepted, says so, exit 0)
projects, kinds and the page:
  project [NAME [--weight W] [--tier -1|0|1] [--hold NOTE | --release] [--color N]]
  kinds                    what a job may declare (--kind), its class and the class's slots
  page [--open|--url|--stop]   the page that shows and steers it all
  resume                   after a reboot: requeue, release and start what is needed
  where state|config|bin   where this machine keeps them
Each command's --help says more; docs/REFERENCE.md has every option. ID: a job's id or number.
Exit codes: a job's own for submit, wait and run; otherwise 0 done, non-zero refused or failed
(stderr says why; docs/REFERENCE.md lists the codes)."""


class _Parser(argparse.ArgumentParser):
    """argparse, but a bad command line exits 64, as a refusal does."""

    def error(self, message: str):
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def _fit(lines: list[str], n: int, more: str) -> list[str]:
    """At most n lines; the last says how many were left out and where they are."""
    if len(lines) <= n:
        return lines
    return lines[: n - 1] + [f"  ... {len(lines) - n + 1} more lines: controlroom {more}"]


def status(rest: list[str]) -> int:
    ap = _Parser(prog="controlroom status",
                 description="The GPU queue and the machine's resources, in one screen.")
    ap.add_argument("--json", action="store_true",
                    help='{"queue": what `gpujob status --json` prints, "broker": what '
                    "`broker status --json` prints}")
    a = ap.parse_args(rest)
    p = G.default_paths()
    snap = G.snapshot(p)
    panel = B.panel(p, G.cards(p), B.recent_gpu_reading(p))
    if a.json:
        print(json.dumps({"queue": snap, "broker": panel}, indent=1))
        return 0
    queue_lines = G.format_status(snap).splitlines()
    broker_lines = B.format_status(panel).splitlines()
    if len(queue_lines) + len(broker_lines) + 1 > STATUS_LINES:  # share the screen
        broker_lines = _fit(broker_lines, min(len(broker_lines), 15), "broker status")
        queue_lines = _fit(queue_lines, STATUS_LINES - 1 - len(broker_lines), "queue status")
    print("\n".join([*queue_lines, "", *broker_lines]))
    return 0


def _hold_text(row: dict) -> str:
    hold = row["hold"]
    if hold is None:
        return "-"
    return f"on hold by {hold['by']}" + (f": {hold['note']}" if hold["note"] else "")


def _row_line(name: str, row: dict) -> str:
    return (f"{name}: weight {row['weight']:g}, tier {row['tier']} ({projects.TIERS[row['tier']]})"
            f", {'not on hold' if row['hold'] is None else _hold_text(row)}, colour "
            f"{row['color']}")


def project(rest: list[str]) -> int:
    ap = _Parser(prog="controlroom project", description="The projects: with no name a table; "
                 "with a name its settings, changed by the options given.")
    ap.add_argument("name", nargs="?")
    ap.add_argument("--weight", type=float,
                    help=f"its share of the GPU queue, {projects.WEIGHT[0]:g} to "
                    f"{projects.WEIGHT[1]:g} (1: an equal one)")
    ap.add_argument("--tier", type=int, help="-1 background, 0 normal, 1 front: a whole "
                    "priority class down or up")
    held = ap.add_mutually_exclusive_group()
    held.add_argument("--hold", metavar="NOTE", help="start nothing new of it (what runs, runs "
                      "on); the note says why")
    held.add_argument("--release", action="store_true", help="lift its hold")
    ap.add_argument("--color", type=int, help=f"its colour on the page: a palette slot, 1 to "
                    f"{projects.SLOTS} ({projects.HUES + 1}-{projects.SLOTS}: the hues hatched)")
    a = ap.parse_args(rest)
    p = G.default_paths()
    changes = {key: value for key, value in (("weight", a.weight), ("tier", a.tier),
                                             ("color", a.color)) if value is not None}
    if a.hold is not None:
        changes["hold"] = a.hold
    if a.release:
        changes["hold"] = None
    if a.name is None:
        if changes:
            ap.error("name the project to change")
        table = projects.read(p)
        all_cards = G.cards(p)
        print(f"{'project':<20} {'weight':>6}  {'tier':<10} {'waiting':>7} {'running':>7}  "
              f"{'colour':>6}  hold")
        for name in sorted(table):
            row = table[name]
            mine = [c for c in all_cards if c["project"] == name]
            print(f"{name:<20} {row['weight']:>6g}  {projects.TIERS[row['tier']]:<10} "
                  f"{sum(c['state'] == 'waiting' for c in mine):>7} "
                  f"{sum(c['state'] == 'running' for c in mine):>7}  {row['color']!s:>6}  "
                  f"{_hold_text(row)}")
        if not table:
            print("(none yet: a project is put on file by its first job, note or change)")
        return 0
    if not changes:
        print(_row_line(a.name, projects.get(p, projects.check_name(a.name))))
        return 0
    by = projects.agent(None) or "the command line"
    print(_row_line(a.name, projects.change(p, a.name, by, **changes)))
    return 0


def _gib(mib: int) -> str:
    return f"{mib / config.GIB:g}"


def kinds(rest: list[str]) -> int:
    _Parser(prog="controlroom kinds", description="The kinds a job may declare (broker run "
            "--kind), their classes and the classes' slots.").parse_args(rest)
    rows = config.kinds()
    print("kind        RAM GiB  limit  swap  CPUs  VRAM MiB  gpu  class   nice  what")
    for name, row in rows.items():
        gpu = "yes" if row["gpu"] else "-"
        more = "".join(text for text, on in (
            (f" (on CPUs {row['affinity']})", row["affinity"] is not None),
            (" (no scope: no limits)", not row["scoped"]),
            (" (the broker's own)", name in B.INNER_KINDS)) if on)
        print(f"{name:<11} {_gib(row['ram']):>7} {_gib(row['max']):>6} {_gib(row['swap']):>5} "
              f"{row['cpus']:>5} {row['vram']:>9}  {gpu:<4} {row['cls'] or '-':<6} "
              f"{'-' if row['nice'] is None else row['nice']:>5}  {row['about']}{more}")
    print("classes (a class's slots: how many of its jobs run at once): " + ", ".join(
        f"{name} {row['slots']}" for name, row in config.classes().items()))
    print(f"the config ({config.config_path()}) may change a kind or add one: \"kinds\", "
          "\"classes\"")
    return 0


def where(rest: list[str]) -> int:
    ap = _Parser(prog="controlroom where", description="Where this machine keeps the state, "
                 "the config and the commands.")
    ap.add_argument("what", nargs="?", choices=("state", "config", "bin"))
    a = ap.parse_args(rest)
    found = {"state": config.state_dir(), "config": config.config_path(), "bin": config.BIN}
    if a.what is not None:
        print(found[a.what])
    else:
        print("\n".join(f"{what:<6} {path}" for what, path in found.items()))
    return 0


def up(rest: list[str]) -> int:
    _Parser(prog="controlroom up", description="Start the queue's dispatcher if a job waits for "
            "this machine's GPU, and the broker's guard if it has something to guard (a lease, "
            "the user's room, a pause with an owner).").parse_args(rest)
    p = G.default_paths()
    G.clean(p)
    done = []
    due = [c for c in G.cards(p)
           if c["state"] == "waiting" and G.runs_here(c) and not G.is_held(c)]
    if due and not G.dispatcher_running(p):
        unit = G.ensure_dispatcher(p)
        if unit is not None:
            done.append(f"started the dispatcher ({unit}): {len(due)} job(s) wait for this "
                        "machine's GPU")
    if B.anything_to_guard(p) and not B.guard_running(p):
        unit = B.ensure_guard(p)  # says on stderr if it could not
        if unit is not None:
            done.append(f"started the guard ({unit}): {len(B.read_leases(p))} lease(s) live")
    print("\n".join(done) or "nothing to start")
    return 0


def _module(name: str):
    def route(rest: list[str]) -> int:
        return importlib.import_module(f"controlroom.{MODULES[name]}").main(rest)

    return route


ROUTES = (
    {name: (lambda rest, name=name: G.main([name, *rest])) for name in QUEUE}
    | {name: (lambda rest, name=name: B.main([name, *rest])) for name in BROKER}
    | {name: _module(name) for name in MODULES}
    | {"queue": lambda rest: G.main(rest), "broker": lambda rest: B.main(rest), "status": status,
       "project": project, "kinds": kinds, "where": where, "up": up}
)


def _code(e: SystemExit) -> int:
    """The exit code a SystemExit stands for; its message, if it carries one, on stderr."""
    if e.code is None:
        return 0
    if isinstance(e.code, int):
        return e.code
    print(e.code, file=sys.stderr)
    return 1


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE)
        return 0
    route = ROUTES.get(argv[0])
    if route is None:
        print(f"controlroom: no command {argv[0]!r}\n{USAGE}", file=sys.stderr)
        return EXIT_USAGE
    try:
        return route(argv[1:])
    except projects.Refused as e:
        print(f"controlroom {argv[0]}: {e}", file=sys.stderr)
        return EXIT_USAGE
    except (ValueError, OSError) as e:  # the config cannot be used; a file or a tool failed
        print(f"controlroom {argv[0]}: {e}", file=sys.stderr)
        return EXIT_FAILED
    except SystemExit as e:
        return _code(e)


def entry() -> None:
    """The console script (pyproject's [project.scripts])."""
    sys.exit(main(sys.argv[1:]))
