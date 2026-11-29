"""Projects (docs/DESIGN.md, section 7): whose a job is, and how the machine is shared between
them. A project is a name. What the user sets for it lives in <state>/projects.json and changes
from the page or `controlroom project`: its weight (its share of the GPU queue's turns), its tier
(a whole priority class up or down), a hold (nothing new of it starts) and its colour on the
page (a slot of the page's palette). Standard library only."""

from __future__ import annotations

import contextlib
import fcntl
import fnmatch
import json
import os
import re
import time
from pathlib import Path

from controlroom import config

WEIGHT = (0.25, 8.0)  # the bounds of a weight
TIERS = {-1: "background", 0: "normal", 1: "front"}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,39}")
OTHER = "other"  # the project of a job that names none, started outside every known directory
# A project's colour is a slot of the page, 1 to SLOTS. web/app.css holds eight hues, each a light
# and a dark step validated as a set (adjacent slots stay apart for colour-blind readers); slots
# 1-8 are those hues solid, 9-16 the same hues hatched, since a ninth hue would not be told apart
# from one of the eight. New projects take the free slots in order; past the last one a project
# shares the slot fewest projects have. No project is grey.
HUES = 8
SLOTS = 2 * HUES
DEFAULT = {"weight": 1.0, "tier": 0, "hold": None, "color": None}


class Refused(ValueError):
    """The change cannot be made: its message says why."""


def check_name(name: str) -> str:
    if not NAME.fullmatch(name):
        raise Refused(f"not a project name: {name!r} (letters, digits, _ . -; at most 40)")
    return name


def project_of(cwd: str) -> str:
    """The project a working directory belongs to: the config's `projects` whose path holds it
    (the longest match; a path may be a pattern, "~/Projects/kiln-*", so every such
    directory is the one project), else, inside a linked git worktree, its main checkout's
    project, else the first directory below one of `projects_dirs`, else OTHER."""
    cfg = config.load()
    here = Path(cwd).resolve()
    found = _by_paths(here, cfg)
    if found is None:
        main = main_checkout(here)
        if main is not None:
            found = _by_paths(main, cfg) or _by_dirs(main, cfg)
    return found or _by_dirs(here, cfg) or OTHER


def _by_paths(here: Path, cfg: dict) -> str | None:
    best: tuple[int, str] | None = None
    for name, row in cfg["projects"].items():
        for raw in row.get("paths", []):
            if any(ch in raw for ch in "*?["):
                pattern = str(Path(raw).expanduser())
                roots = [d for d in (here, *here.parents) if fnmatch.fnmatchcase(str(d), pattern)]
            else:
                roots = [Path(raw).expanduser().resolve()]
            for root in roots:
                if here == root or root in here.parents:
                    depth = len(root.parts)
                    if best is None or depth > best[0]:
                        best = (depth, name)
    return None if best is None else best[1]


def _by_dirs(here: Path, cfg: dict) -> str | None:
    for raw in cfg["projects_dirs"]:
        root = Path(raw).expanduser().resolve()
        if root in here.parents:
            # A directory's name is not always a project name ("My Game"): what does not fit
            # becomes "-", so a job started there still has a project instead of a refusal.
            name = re.sub(r"[^A-Za-z0-9_.-]+", "-", here.relative_to(root).parts[0]).strip("-.")
            return name[:40] if name else OTHER
    return None


def main_checkout(here: Path) -> Path | None:
    """The main checkout of the git worktree that holds `here`, or None outside one. A linked
    worktree's top has a `.git` file, "gitdir: <main>/.git/worktrees/<name>"; the nearest `.git`
    decides, so a plain checkout (a `.git` directory) or a submodule (a `.git` file pointing
    elsewhere) is not one. Read from the file, no git run: a job's start must stay cheap."""
    for d in (here, *here.parents):
        dot = d / ".git"
        if dot.is_dir():
            return None
        if dot.is_file():
            try:
                line = dot.read_text(errors="replace").splitlines()[0]
            except (OSError, IndexError):
                return None
            if not line.startswith("gitdir:"):
                return None
            gitdir = (d / line[len("gitdir:"):].strip()).resolve()
            if gitdir.parent.name == "worktrees" and gitdir.parent.parent.name == ".git":
                return gitdir.parent.parent.parent
            return None
    return None


def resolve(project: str | None, cwd: str) -> str:
    """A job's project: named, else $CONTROLROOM_PROJECT, else its directory's."""
    return check_name(project or os.environ.get("CONTROLROOM_PROJECT") or project_of(cwd))


def agent(named: str | None) -> str | None:
    """A job's agent: named, else $CONTROLROOM_AGENT, else None (the caller decides whether one is
    required)."""
    return named or os.environ.get("CONTROLROOM_AGENT") or None


@contextlib.contextmanager
def _locked(p: config.Paths):
    p.state.mkdir(parents=True, exist_ok=True)
    with open(p.state / ".projects.lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _write(p: config.Paths, table: dict) -> None:
    tmp = p.projects.with_name(f".{p.projects.name}.{os.getpid()}.tmp")
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(table, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p.projects)


def read(p: config.Paths) -> dict[str, dict]:
    """The projects on file, each with every field."""
    if not p.projects.exists():
        return {}
    return {name: DEFAULT | row for name, row in json.loads(p.projects.read_text()).items()}


def get(p: config.Paths, name: str, table: dict[str, dict] | None = None) -> dict:
    """One project's settings: those on file, else the defaults. Reads nothing new onto disk."""
    table = read(p) if table is None else table
    return table.get(name) or dict(DEFAULT)


def weight(p: config.Paths, name: str, table: dict[str, dict] | None = None) -> float:
    return get(p, name, table)["weight"]


def tier(p: config.Paths, name: str, table: dict[str, dict] | None = None) -> int:
    return get(p, name, table)["tier"]


def hold_why(p: config.Paths, name: str, table: dict[str, dict] | None = None) -> str | None:
    """Why nothing new of this project starts, or None."""
    hold = get(p, name, table)["hold"]
    if hold is None:
        return None
    note = f": {hold['note']}" if hold["note"] else ""
    return f"project {name} is on hold (by {hold['by']}{note})"


def _color(table: dict[str, dict], name: str) -> int:
    """The config's slot for the project, else the first slot no project has, else the slot the
    fewest projects have (the lowest of those)."""
    own = config.load()["projects"].get(name, {}).get("color")
    if own is not None:
        return own
    count = {n: 0 for n in range(1, SLOTS + 1)}
    for row in table.values():
        if row["color"] in count:
            count[row["color"]] += 1
    return min(count, key=lambda n: (count[n], n))


def ensure(p: config.Paths, name: str) -> dict:
    """The project's row, put on file with its colour the first time the project is seen (a
    submit, a run, a note): the page then shows it in the same colour for good."""
    check_name(name)
    table = read(p)
    if name in table and table[name]["color"] is not None:
        return table[name]
    with _locked(p):
        table = read(p)
        row = table.get(name) or dict(DEFAULT)
        if row["color"] is None:
            row["color"] = _color(table, name)
            table[name] = row
            _write(p, table)
        return row


def change(p: config.Paths, name: str, by: str, **changes) -> dict:
    """Set a project's weight, tier, colour or hold (hold: a note, "" for none, to put it on hold;
    None to release it). Refuses numbers out of bounds. Returns the new row."""
    check_name(name)
    unknown = sorted(set(changes) - set(DEFAULT))
    if unknown:
        raise Refused(f"no such project setting: {', '.join(unknown)}")
    with _locked(p):
        table = read(p)
        row = table.get(name) or dict(DEFAULT)
        if row["color"] is None:
            row["color"] = _color(table, name)
        if "weight" in changes:
            try:
                w = float(changes["weight"])
            except (TypeError, ValueError) as e:
                raise Refused(f"weight: not a number: {changes['weight']!r}") from e
            if not WEIGHT[0] <= w <= WEIGHT[1]:
                raise Refused(f"weight must be from {WEIGHT[0]:g} to {WEIGHT[1]:g}: got {w:g}")
            row["weight"] = w
        if "tier" in changes:
            if changes["tier"] not in TIERS:
                raise Refused(f"tier must be one of {', '.join(map(str, TIERS))}: "
                              f"got {changes['tier']!r}")
            row["tier"] = changes["tier"]
        if "color" in changes:
            if changes["color"] not in range(1, SLOTS + 1):
                raise Refused(f"color must be a palette slot, 1 to {SLOTS}: "
                              f"got {changes['color']!r}")
            row["color"] = changes["color"]
        if "hold" in changes:
            note = changes["hold"]
            if note is None:
                row["hold"] = None
            elif not isinstance(note, str) or len(note) > 200:
                raise Refused("a hold's note must be text of at most 200 characters")
            else:
                row["hold"] = {"by": by, "note": note, "since": time.time()}
        table[name] = row
        _write(p, table)
        return row
