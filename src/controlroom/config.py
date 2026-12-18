"""Where controlroom keeps its state, and what this machine is like (docs/DESIGN.md, sections 2,
4 and 6). Nothing about a particular machine is in the code: the state directory follows XDG, and
an optional JSON file overrides DEFAULTS. Standard library only."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]  # the checkout: bin/ lives here
BIN = ROOT / "bin"
GIB = 1024  # MiB

# kind: what a job declares unless it says otherwise, in MiB (docs/DESIGN.md, "Kinds").
#   gpu: it touches the GPU, so its VRAM is counted.   cls: the class whose slot it takes.
#   scoped: it runs in a cgroup scope under limits.    nice, affinity: applied to its command.
_KIND = {"ram": 0, "max": 0, "swap": 0, "cpus": 0, "vram": 0, "gpu": False, "cls": None,
         "scoped": True, "nice": None, "affinity": None, "about": ""}
KINDS = {
    "script": {"ram": 4 * GIB, "max": 8 * GIB, "swap": 2 * GIB, "cpus": 4,
               "about": "the default: anything that declares nothing"},
    "small": {"ram": 4 * GIB, "max": 6 * GIB, "swap": 2 * GIB, "cpus": 1, "cls": "small",
              "nice": 19, "about": "a quick CPU job: at most 4 GiB and about 15 min"},
    "suite": {"ram": 12 * GIB, "max": 18 * GIB, "swap": 6 * GIB, "cpus": 4, "cls": "suite",
              "nice": 15, "about": "a big CPU job: a test suite, a smoke, a CPU training run"},
    "build": {"ram": 5 * GIB, "max": 8 * GIB, "swap": 3 * GIB, "cpus": 8, "about": "a compile"},
    "headless": {"ram": 3 * GIB, "max": 4608, "swap": 1536, "cpus": 4,
                 "about": "an engine or a sim with no GPU"},
    "commandlet": {"ram": 5 * GIB, "max": 8 * GIB, "swap": 2560, "cpus": 6,
                   "about": "an editor commandlet with no GPU (-nullrhi)"},
    "bake": {"ram": 6 * GIB, "max": 9 * GIB, "swap": 3 * GIB, "cpus": 8, "about": "an asset bake"},
    "render": {"ram": 5 * GIB, "max": 8 * GIB, "swap": 2560, "cpus": 6, "vram": 3900,
               "gpu": True, "about": "an offscreen render"},
    "editor": {"ram": 12 * GIB, "max": 18 * GIB, "swap": 4 * GIB, "cpus": 12, "vram": 3900,
               "gpu": True, "cls": "editor",
               "about": "a whole GPU editor, its shader compilers included"},
    "card": {"ram": 17 * GIB, "max": 26 * GIB, "swap": 8 * GIB, "cpus": 6, "vram": 7000,
             "gpu": True, "about": "a queued job (controlroom submit)"},
    "game": {"gpu": True, "scoped": False,
             "about": "the user's own: never waits, never limited, never shed"},
}
# The machine's rule: never a second GPU editor (its one slot), whatever the VRAM would allow.
CLASSES = {"suite": {"slots": 1}, "small": {"slots": 2}, "editor": {"slots": 1}}

DEFAULTS = {
    "port": 8770,
    # A job's project, when it names none, is the first directory of its working directory under
    # one of these (config.projects' paths come first).
    "projects_dirs": ["~/Projects"],
    "projects": {},  # name -> {"paths": [directories], "color": palette slot 1-8}
    "gpu": {"adapter": "nvidia",  # or "none": a machine without one; GPU jobs are then refused
            "oom_marks": ["RESOURCE_EXHAUSTED", "CUDA_ERROR_OUT_OF_MEMORY", "CUDA out of memory"]},
    "notify": {"adapter": "notify-send", "app_name": "controlroom"},  # or "none"
    "unit_prefix": "controlroom",  # transient units: <prefix>-dispatch-*, -guard-*, -page-*
    "slice": "controlroom.slice",  # every brokered job's scope lives in it
    "kinds": {},  # name -> fields: overrides of KINDS' rows, or new kinds
    "classes": {},  # name -> {"slots": N}
    "watch_locks": [],  # [{"path", "label"}]: lock files of tools outside controlroom, for the page
    "disks": ["/"],  # mount points the machine panel shows
    "job_env": {},  # set in every card's job unless the submitter's environment has it
    "project_env": {},  # project -> the same, for that project's cards
    "checkpoint_globs": ["resume/step_*", "checkpoints/*", "*.ckpt", "*.pt", "*.eqx"],
    # Directories the dispatcher trims after each card, oldest files first, once one holds more
    # than max_gib (down to 80 % of it): a compilation cache, say. [{"path", "max_gib"}]
    "prune": [],
    # The remote lane (docs/REMOTE_LANE.md): pythonpath is added to sys.path before hold_hook, a
    # "package.module:function" called as f(paths, card, all_cards) -> why the card waits | None.
    "remote": {"pythonpath": [], "hold_hook": None},
}


def default_state_dir() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "controlroom"


def state_dir() -> Path:
    named = os.environ.get("CONTROLROOM_STATE")
    return Path(named) if named else default_state_dir()


def scratch() -> bool:
    """Whether $CONTROLROOM_STATE points this process at a state other than the user's own: the
    tests' and demos' scratch states. Only there do the test variables count, so a stray value in
    a shell never reaches the real queue; and there no notification reaches the desktop."""
    named = os.environ.get("CONTROLROOM_STATE")
    return bool(named) and Path(named).resolve() != default_state_dir().resolve()


def test_var(name: str) -> str | None:
    """A variable the tests set: honoured only on a scratch state."""
    return os.environ.get(name) if scratch() else None


def config_path() -> Path:
    named = os.environ.get("CONTROLROOM_CONFIG")
    if named:
        return Path(named)
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "controlroom" / "config.json"


_loaded: dict[Path, tuple[tuple | None, dict]] = {}  # config path -> (its stamp, the config)


def _stamp(path: Path) -> tuple | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_ino, st.st_mtime_ns, st.st_size


NESTED = ("gpu", "notify", "remote")  # the settings made of settings: merged one level deep


def load() -> dict:
    """DEFAULTS with the config file's keys over them (one level deep for the NESTED ones, whose
    keys are DEFAULTS' too: remote's are the core's own, pythonpath and hold_hook). Read again
    only once the file changed. A file that is not a JSON object, a NESTED key whose value is
    not one, or a key DEFAULTS lacks at either level, is an error: a typo must not pass for a
    setting."""
    path = config_path()
    stamp = _stamp(path)
    last = _loaded.get(path)
    if last is not None and last[0] == stamp:
        return last[1]
    own = {} if stamp is None else json.loads(path.read_text())
    if not isinstance(own, dict):
        raise ValueError(f"{path}: not a JSON object")
    unknown = sorted(set(own) - set(DEFAULTS))
    for key in NESTED:
        if key not in own:
            continue
        if not isinstance(own[key], dict):
            raise ValueError(f"{path}: {key}: not a JSON object")
        unknown += sorted(f"{key}.{k}" for k in set(own[key]) - set(DEFAULTS[key]))
    if unknown:
        raise ValueError(f"{path}: no such setting: {', '.join(unknown)}")
    cfg = dict(DEFAULTS)
    for key, value in own.items():
        cfg[key] = DEFAULTS[key] | value if key in NESTED else value
    _loaded[path] = (stamp, cfg)
    return cfg


def kinds() -> dict[str, dict]:
    """Every kind with every field: KINDS, then the config's rows over them."""
    rows = {name: dict(row) for name, row in KINDS.items()}
    for name, row in load()["kinds"].items():
        unknown = sorted(set(row) - set(_KIND))
        if unknown:
            raise ValueError(f"{config_path()}: kind {name}: no such field: {', '.join(unknown)}")
        rows[name] = rows.get(name, {}) | row
    return {name: _KIND | row for name, row in rows.items()}


def classes() -> dict[str, dict]:
    return {name: dict(row) for name, row in (CLASSES | load()["classes"]).items()}


@dataclass(frozen=True)
class Paths:
    """Every file of one state directory."""

    state: Path

    @property
    def queue(self) -> Path:
        return self.state / "queue"

    @property
    def qlock(self) -> Path:
        return self.queue / ".lock"

    @property
    def ticket(self) -> Path:
        return self.queue / ".ticket"

    @property
    def dispatch_lock(self) -> Path:
        return self.queue / ".dispatch.lock"

    @property
    def dispatcher(self) -> Path:
        return self.queue / "dispatcher.json"

    @property
    def spawned(self) -> Path:
        return self.queue / ".dispatch.spawned"

    @property
    def logs(self) -> Path:
        return self.queue / "logs"

    @property
    def notes(self) -> Path:
        return self.queue / "notes"

    @property
    def fair(self) -> Path:
        return self.queue / "fair.json"

    @property
    def gpu(self) -> Path:
        return self.queue / "gpu.json"

    @property
    def broker(self) -> Path:
        return self.state / "broker"

    @property
    def paused(self) -> Path:
        return self.state / "paused_user.txt"

    @property
    def locks(self) -> Path:
        return self.state / "locks"

    @property
    def gpu_lock(self) -> Path:
        return self.locks / "gpu.lock"

    @property
    def projects(self) -> Path:
        return self.state / "projects.json"

    @property
    def room(self) -> Path:
        return self.state / "room"

    def slot_lock(self, cls: str, n: int) -> Path:
        return self.locks / f"{cls}.{n}.lock"


def paths() -> Paths:
    return Paths(state_dir())


def parse_jsonl_line(line: str) -> dict | None:
    """Parse one JSONL line as a JSON object, or None if it is blank or damaged.

    NUL bytes are removed first: a power cut can extend a file with zero blocks and leave the next
    appended row glued after NULs on the same line, so removing them salvages that row.
    """
    cleaned = line.replace("\0", "").strip()
    if not cleaned:
        return None
    try:
        row = json.loads(cleaned)
    except ValueError:
        return None
    return row if isinstance(row, dict) else None


def read_jsonl(path: Path) -> list[dict]:
    """Read every valid JSON object line from `path`, skipping blank and damaged lines."""
    try:
        text = path.read_text(errors="replace")
    except FileNotFoundError:
        return []
    rows: list[dict] = []
    for line in text.splitlines():
        row = parse_jsonl_line(line)
        if row is not None:
            rows.append(row)
    return rows


def append_jsonl(path: Path, *rows: dict) -> None:
    """Append one or more JSON object rows to `path`, starting on a fresh line if the existing
    file is non-empty and does not end with a newline (so a torn last line or trailing NUL run
    cannot swallow the next good row)."""
    if not rows:
        return
    payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
    with open(path, "a+b") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        if size > 0:
            f.seek(size - 1)
            if f.read(1) != b"\n":
                payload = b"\n" + payload
            f.seek(0, os.SEEK_END)
        f.write(payload)
