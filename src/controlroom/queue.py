"""The shared GPU job queue (docs/REFERENCE.md). Every agent submits GPU work through
`gpujob submit`, so the order everyone sees is the order jobs run in. Everything the queue knows
lives on disk in the state directory (config.paths(): <state>/queue/, and the GPU lock and the
user's pause beside it), so it survives a reboot, and nothing of it starts at boot.

A job is a card: one JSON file per job in <state>/queue/. Cards are written atomically and durably
(temp file, fsync, rename, fsync of the directory), so after a crash or a power cut each card is
the old version or the new one, never a torn mix. A card changes only under the queue lock,
<state>/queue/.lock. Every card has every field: there is one card format.

Who does what:
  * `submit` writes the card, makes sure a dispatcher runs (if this machine's GPU runs the card:
    see lanes below), and, unless --detach, waits for the job and exits with its code. A signal
    to a waiting submit cancels its job.
  * The dispatcher (`gpujob dispatch`) starts the jobs one at a time. At most one runs: it holds
    the flock <state>/queue/.dispatch.lock. It runs as a transient user unit (adapters.spawn_unit:
    systemd-run --user, gone at the next reboot) and exits when nothing is left to run; the next
    submit starts another. After a reboot only `controlroom resume` starts it.
  * Each job runs under a small wrapper, a fork of the dispatcher (so it runs the dispatcher's
    code, never a newer file on disk), that leads the job's own session (pgid = the wrapper's
    pid). The wrapper writes the job's exit code to the card, so a result lands even if the
    dispatcher dies meanwhile.
  * The broker (broker.py) owns the machine's RAM, CPU and VRAM. It has the last word on the card
    whose turn it is (pick), and a local card runs in a scope of its own, under its limits, with
    the pid and process group it would have had anyway.
  * A rented host's worker (a project's own, docs/REMOTE_LANE.md) runs the cards whose lane sends
    them there (below), each under a runner that is the card's pid and pgid, as a wrapper is, and
    names the host on the card. It calls this module's functions (lanes, pools, fair queuing,
    the card's file), so their names and signatures are kept.
  * The dispatcher restarts itself between jobs when one of the package's modules changes
    (WATCHED), so a new turn order takes effect without disturbing a running job. It restarts
    only into a version that has stood unchanged for SETTLE_S and passes a start check in child
    processes (`gpujob --help`, and an import of every module); a version that fails keeps the
    running one going, is logged and notified once, and is checked again after the next job.
    Still, install a new version only by an atomic rename, after checking that it imports
    (docs/REFERENCE.md).

The rules:
  * Turn order: effective priority class first (the card's prio, 2 high, 1 normal, 0 low,
    plus its project's tier, -1 to +1: projects.py). Within a class, bumped cards first (`bump`),
    then fair queuing by least service (below): the project that has had the fewest GPU minutes
    for its weight goes next, within it the agent with the fewest, so one agent queueing 14 jobs
    at once cannot hold the GPU for hours, and an agent's own cards run requeued ones first, then
    in submission order. A project on hold starts nothing new: its cards wait at the end of their
    pool. The queue starts one card at a time on this machine's GPU; what else runs there
    beside it (a render, an editor) is the broker's to judge, by the VRAM each declared.
  * Lanes: a card's optional lane says which GPU runs it: none (the default: this machine's,
    or a rented host whose worker was started with --any), "local" (this machine's only),
    "remote" (any rented host) or "remote:<tag>" (a host of that name or GPU). The dispatcher
    runs only cards with no lane or lane "local". A job running on a rented host (its card's
    host set) never holds this machine's GPU: not the GPU lock, not its VRAM. Fair queuing
    runs apart in two pools: this machine's GPU (cards with no lane or lane "local") and the
    rented hosts (the remote lanes), each with its own usages, so minutes on rented hosts never
    count against a share of this machine's GPU. A host takes the first card in its pool's order
    that it may run.
  * The hold hook: the config's remote.hold_hook may hold a card this machine's GPU would run
    (a run dir whose newest copy is still on a rented host, say): pick() asks it about each card
    (_unpulled). A hook that does not import, or fails, holds every card, with why.
  * The GPU lock: before it starts a job the dispatcher takes a blocking flock on
    <state>/locks/gpu.lock, so the queue and legacy runners that take the lock directly exclude
    each other. The lock's descriptor passes to the wrapper and the job, so the lock lives as
    long as the job does.
  * The user's pause (<state>/paused_user.txt) holds this machine's GPU only: no job starts here
    while it exists. Rented hosts go on (a paused rented host would bill idle). The dispatcher
    checks before it picks a job and after it takes the GPU lock, and the wrapper checks right
    before it starts the command. Waiting jobs stay queued and start once the pause ends.
    `pause` writes it, with its mode: "after_job" lets the running job finish, "now" also
    interrupts it (below), and the file names that job, so `unpause` requeues it, and no other
    card, before it deletes the file. A pause file written by hand holds the GPU the same way.
  * Interrupt: `interrupt ID` stops a job running on this machine's GPU (SIGTERM to its process
    group, SIGKILL after KILL_GRACE_S, as `cancel --kill`) and leaves its card interrupted, not
    cancelled: `requeue` puts it back at its place, a resumable job continuing from its newest
    checkpoint. A job that ends on its own before the signal keeps its own result. Asked again
    while the job still runs (its caller died during the grace, say), it sends the signals
    again. Only a job whose wrapper stamped the card (wrapper_api) can be interrupted: a wrapper
    that did not would record the stopped job as failed.
  * VRAM: a card is a GPU job like any other. It declares the VRAM it needs (--vram-mib, else
    the `card` kind's), and the broker starts it when that fits beside what runs, with the
    headroom and under the cap on GPU jobs that hold for every GPU job (docs/DESIGN.md, section
    5). The dispatcher hands the broker a recent reading of the GPU (broker.shared_gpu_reading)
    each round while a card is due, and the wrapper reads it anew right before it starts the
    command. If the GPU cannot be read, the broker starts no GPU job until it can.
  * Crowded out: a job that exits nonzero with an out-of-memory error (the config's
    gpu.oom_marks) in its output, while less GPU memory is free than it declared, did not fail
    on its own. Its attempt is recorded as interrupted and it goes back to its place in the
    queue, to start again once its VRAM fits. An out-of-memory error with the GPU otherwise
    free is a failure, but for an early one (below).
  * Early OOM: a job that dies of an out-of-memory error within early_oom_s() of its start, with
    the GPU otherwise free, goes back to its place in the queue once, automatically, as a
    `requeue --failed` would put it (its attempt recorded as failed, with early_oom_rerun). Such
    a job typically ran out while it warmed up: a cold compile whose autotuning grew the job's
    own memory pool, say, which a rerun on warm caches gets past. A card reruns so at most once;
    a second early OOM, or an OOM later in a run, is a failure.
  * The job's environment: the submitter's, minus secret-looking variables (listed on the card),
    plus GPUJOB_ID=<id>, CONTROLROOM_PROJECT=<its project> and CONTROLROOM_AGENT=<its agent>;
    and, unless the card sets them, the config's project_env for its project and job_env.
  * Reboots and dead jobs: a card records its boot (/proc/sys/kernel/random/boot_id). A running
    card from an earlier boot, or whose wrapper died without writing an exit code, becomes
    interrupted, with the log's last line and the newest checkpoint. A waiting card from an earlier
    boot is held until `controlroom resume` (or `gpujob requeue`) releases it. `requeue` puts an
    interrupted job back at its old place in the queue: a resumable card reruns its command with
    --resume appended; any other reruns from scratch, after its old run dir is renamed
    <run_dir>.interrupted-<time>. `requeue --failed` reruns a failed job the same way (only its
    agent or the orchestrator asks for it); its old log is kept as <log>.<attempt>. Pids are
    matched with their start time, so a reused pid is never taken for a job's.

Pure standard library: system python3 and the venv's python both run it.
"""

from __future__ import annotations

import contextlib
import ctypes
import fcntl
import functools
import importlib
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
import traceback
from pathlib import Path

from controlroom import adapters as A
from controlroom import config, projects
from controlroom.adapters import spawn_unit  # the remote worker calls it here
from controlroom.config import Paths

ROOT = config.ROOT  # controlroom's checkout: the units' working directory
SCRIPT = config.BIN / "gpujob"  # what a dispatcher unit runs
# The modules whose change restarts the dispatcher between jobs (code_version).
WATCHED = ("queue.py", "broker.py", "adapters.py", "config.py", "projects.py")
STATES = ("waiting", "running", "done", "failed", "cancelled", "interrupted")
PRIOS = (0, 1, 2)  # 2 high, 1 normal (default), 0 low
EXIT_INTERRUPTED = 75  # EX_TEMPFAIL: the job died without an exit code; requeue it
EXIT_CANCELLED = 125
EXIT_NOT_STARTED = 126  # the job could not be started: its log could not be opened, or its
#                         wrapper failed START_TRIES times before taking the card
START_TRIES = 3
QUEUE_CODES = (EXIT_INTERRUPTED, EXIT_CANCELLED, EXIT_NOT_STARTED)
KILL_GRACE_S = 30.0
KILL_WAIT_S = 5.0  # how long clean() waits for a killed orphan job to go
SPAWN_GAP_S = 3.0  # a waiting submit starts at most one dispatcher per this many seconds
TMP_MAX_AGE_S = 600.0  # an older temp card is a crashed writer's
SETTLE_S = 30.0  # the dispatcher restarts into a new version of its code only once it is this old
CHECK_TIMEOUT_S = 60.0  # the new version's start check
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
# A card's optional lane (docs/REMOTE_LANE.md): None, the default (this machine's GPU runs it, and
# a rented host's worker started with --any may take it), "local" (this machine's GPU only),
# "remote" (any rented host) or "remote:<tag>" (a host of that name or GPU, as remote:a100).
# A card's "host" names the rented host that runs it, or ran it (None: this machine).
LANES = ("local", "remote")
POOLS = ("local", "remote")  # fair queuing's pools of GPUs (pool()), each with its own usages
POOL_NAMES = {"local": "this machine's GPU", "remote": "rented hosts"}
# Card fields that may be None: min_free_mib (the VRAM the card declares, --vram-mib, under the
# name the field has had on file since it was a threshold; None: the `card` kind's), lane and host
# (above), setup_s (a rented host's setup before the job's start, in seconds), wrapper_api (the
# API of the wrapper that runs the card: WRAPPER_API; None while no wrapper of this queue runs
# it) and ram_mib, max_mib, swap_mib and cpus (what the card declares to the broker; None: the
# `card` kind's). interrupt_requested: interrupt() asked the job's wrapper to
# stop it and record it interrupted. order: the ticket, or for a bumped card (bumped) the time of
# its bump.
WRAPPER_API = 2  # run_job stamps it on the card it starts: it records an interruption
# The user's pause file (Paths.paused), as `pause` writes it: a first line for people, then these
# key lines: its mode, its time (epoch seconds), the job it interrupted, and what owns it, if
# anything: `room` or a broker lease, whose end lifts the pause (lift_ownerless_pause).
PAUSE_MODES = ("now", "after_job")
PAUSE_KEYS = {"mode": re.compile("|".join(PAUSE_MODES)), "since": re.compile(r"\d+(\.\d+)?"),
              "interrupted": re.compile(r"\d{5,}-[A-Za-z0-9_.-]+"),
              "owner": re.compile(r"room|\d{6}-[A-Za-z0-9_.-]+")}
SECRET_ENV = re.compile(
    r"(^|_)(TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?|COOKIE|AUTH|KEY|APIKEY)(_|$)"
    r"|^(CLAUDE|ANTHROPIC)"
)
WRAPPER_TAG = "[gpujob]"  # the wrapper's own lines in a job's log
PR_SET_NAME = 15  # prctl(2): set the calling thread's name (/proc/<pid>/comm)
OOM_SCAN_BYTES = 65536  # how much of the end of an attempt's output is searched for OOM marks
ORCHESTRATOR = "orchestrator"  # the agent name that may requeue any agent's failed job
LIMIT_FIELDS = ("ram_mib", "max_mib", "swap_mib", "cpus")  # a card's numbers for the broker
PRUNE_KEEP = 0.8  # prune() trims a directory past its max_gib down to this share of it


def default_paths() -> Paths:
    """The state directory's files (config.paths(): $CONTROLROOM_STATE, else XDG's). The state
    directory is the queue: the commands that write make its directories on first use, and a
    look at a state that does not exist yet makes nothing."""
    return config.paths()


def broker():
    """The resource broker. It imports this module, so it is imported late. The dispatcher imports
    it at its start: a wrapper, its fork, never reads a newer copy."""
    from controlroom import broker as module

    return module


def poll_s() -> float:
    return float(os.environ.get("CONTROLROOM_POLL", "2"))


def idle_s() -> float:
    """How long a dispatcher with nothing to run stays before it exits."""
    return float(os.environ.get("CONTROLROOM_IDLE_S", "60"))


def early_oom_s() -> float:
    """How long after its start a job's out-of-memory death counts as early: its one automatic
    rerun (run_job). A cold compile of the larger programs takes ~10 s, XLA's allocator waits
    10 s more before it gives up, and the job's own setup comes on top."""
    return float(os.environ.get("CONTROLROOM_EARLY_OOM_S", "60"))


@functools.cache
def _kernel_boot_id() -> str:
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()  # one per process's life


def boot_id() -> str:
    """This boot's id. On a scratch state CONTROLROOM_BOOT_ID overrides it (tests fake a reboot
    with it); the real state ignores the variable, so a stray value in a shell changes nothing.
    (is_held asks for every card: the variable is looked at before the state's path is.)"""
    return ((os.environ.get("CONTROLROOM_BOOT_ID") and config.test_var("CONTROLROOM_BOOT_ID"))
            or _kernel_boot_id())


def boot_time() -> float:
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("btime "):
            return float(line.split()[1])
    raise RuntimeError("/proc/stat has no btime line")


# --- processes -----------------------------------------------------------------------------------


def proc_start(pid: int) -> int | None:
    """The process's start time (clock ticks after boot), or None if it is gone or a zombie."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    fields = stat[stat.rindex(")") + 2 :].split()
    if fields[0] == "Z":
        return None
    return int(fields[19])


def alive(pid: int | None, start: int | None) -> bool:
    return pid is not None and start is not None and proc_start(pid) == start


def wrapper_alive(card: dict) -> bool:
    """The card's wrapper lives: its pid with the card's pid_start, on the card's boot (a pid
    and start time from an earlier boot may be a process of this one)."""
    return card["boot_id"] == boot_id() and alive(card["pid"], card["pid_start"])


def cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return ""
    return " ".join(part.decode(errors="replace") for part in raw.split(b"\0") if part)


# --- cards ---------------------------------------------------------------------------------------


def write_atomic(path: Path, data: bytes) -> None:
    """Readers see the old file or the new one, and after a power cut one of them survives whole:
    temp file, fsync, rename, fsync of the directory. Mode 0600 (a card holds the job's env)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def write_json(path: Path, obj: dict) -> None:
    write_atomic(path, json.dumps(obj, indent=1, sort_keys=True).encode())


def card_path(p: Paths, job: str) -> Path:
    return p.queue / f"{job}.json"


def read_card(p: Paths, job: str) -> dict:
    path = card_path(p, job)
    if not path.exists():
        raise KeyError(f"no job {job!r} in {p.queue}")
    return json.loads(path.read_text())


def cards(p: Paths) -> list[dict]:
    """Every card, oldest ticket first (card files start with the 5-digit ticket)."""
    if not p.queue.exists():
        return []
    return [json.loads(f.read_text()) for f in sorted(p.queue.glob("[0-9]*.json"))]


def public(card: dict) -> dict:
    """A card for display: without the job's environment, with its pool (pool())."""
    return {k: v for k, v in card.items() if k != "env"} | {"pool": pool(card)}


@contextlib.contextmanager
def locked(p: Paths):
    """The queue lock, with the stop signals held back so no card is left half-changed."""
    p.queue.mkdir(mode=0o700, parents=True, exist_ok=True)
    old = signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
    try:
        with open(p.qlock, "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)


def update(p: Paths, job: str, **fields) -> dict:
    """Change fields of a card (call under `locked`); returns the new card."""
    card = read_card(p, job) | fields
    write_json(card_path(p, job), card)
    return card


def is_held(card: dict) -> bool:
    """A waiting card that may not start: put on hold (`gpujob hold`), or from an earlier boot
    (`controlroom resume` releases those). `release` lifts either."""
    return card["state"] == "waiting" and (card["on_hold"] or card["boot_id"] != boot_id())


def held_by(card: dict) -> str:
    """Why a held card waits: "hold" (put on hold) or "reboot" (queued before the reboot)."""
    return "hold" if card["on_hold"] else "reboot"


def check_lane(lane: str | None) -> None:
    """Refuse (ValueError) a lane other than None, "local", "remote" and "remote:<tag>"."""
    if lane is not None and lane not in LANES and not (
            lane.startswith("remote:") and len(lane) > len("remote:")):
        raise ValueError(f"--lane must be local, remote or remote:<host or GPU tag>, not {lane!r}")


def runs_here(card: dict) -> bool:
    """Whether this machine's GPU may run the card: no lane, or lane "local"."""
    return card["lane"] in (None, "local")


def pool(card: dict) -> str:
    """The card's own pool of GPUs, whose order it waits in: "local" (this machine's GPU may run
    it: runs_here) or "remote" (only rented hosts may)."""
    return "local" if runs_here(card) else "remote"


def ran_in(card: dict) -> str:
    """The pool of the GPU that runs or ran the card: "remote" while a rented host's runner has
    it (its host set), else "local"."""
    return "local" if card["host"] is None else "remote"


def eff_prio(card: dict, table: dict[str, dict]) -> int:
    """The card's effective priority class: its prio plus its project's tier (table: the
    projects on file, projects.read)."""
    return card["prio"] + projects.tier(None, card["project"], table)


def project_hold(card: dict, table: dict[str, dict]) -> str | None:
    """Why the card's project starts nothing new (projects.hold_why), or None."""
    return projects.hold_why(None, card["project"], table)


def waiting_order(p: Paths, all_cards: list[dict]) -> list[dict]:
    """The waiting cards of this boot that are not held, in the order they will run: this
    machine's pool, then the rented hosts' (pool(): each has its own usages, so the two never
    interleave). Within a pool, the cards whose project is on hold come last (pick() passes them
    over); the others go by effective class (eff_prio), highest first, then within a class the
    bumped cards (oldest bump first), then the fair turn by least service (fair queuing,
    below)."""
    table = projects.read(p)
    fair = read_fair(p)
    out = []
    for which in POOLS:
        mine = [c for c in all_cards
                if c["state"] == "waiting" and not is_held(c) and pool(c) == which]
        free = [c for c in mine if project_hold(c, table) is None]
        on_hold = [c for c in mine if project_hold(c, table) is not None]
        usage = _synced(fair[which], _active(all_cards, which, table),
                        _running(all_cards, which), table)
        out += _fair_turns(free, usage, table)
        out += sorted(on_hold, key=lambda c: (-eff_prio(c, table), c["ticket"]))
    return out


# --- fair queuing --------------------------------------------------------------------------------
#
# Least service, in GPU minutes, kept apart for each pool of GPUs (pool()): this machine's
# ("local": cards with no lane or lane local) and the rented hosts' ("remote"), so minutes on one
# never count against a share of the other. <state>/queue/fair.json holds, for each pool,
#     {"projects": {P: usage}, "agents": {P: {A: usage}}, "active": {P: [A, ...]}}
# usage in minutes, a project's divided by its weight (projects.weight), and "active": the
# projects and agents that had an active card (_active: running in the pool, or waiting in it,
# not held, its project not on hold) when the usages were last brought up to date (_synced).
# Within a priority class the turn goes to the project with the least usage, in it to the agent
# with the least, then to that agent's cards, requeued ones first, then by ticket; the order of
# the rest is simulated by charging each turn's estimate and taking the next (_fair_turns). A
# start charges the estimate (_fair_started); the stop corrects it to the minutes the card ran
# (_fair_stopped). A project, or an agent within its project, that becomes active again is raised
# to the least usage among the ones that stayed active, less the estimates of their cards still
# running (charged at the start, not yet served): it banks no credit while it had nothing queued,
# was on hold or held, and owes none for a card that started before it came (as a start tag
# would: a card that comes while another agent's long card runs is next, not after that agent's
# next card). When no card of the pool stays active, its usages start over:
# nobody carries a debt over an idle spell. A weight or a tier is read at each pick, so a change
# counts from the next one. No card carries anything of it. A card a rented host takes from the
# local pool (a worker started with --any) is charged to the pool that runs it (ran_in()).


def read_fair(p: Paths) -> dict:
    """The usages of each pool (fair queuing, above): every pool present, a pool with none yet
    empty."""
    fair = json.loads(p.fair.read_text()) if p.fair.exists() else {}
    return {which: fair.get(which) or {"projects": {}, "agents": {}, "active": {}}
            for which in POOLS}


def _active(all_cards: list[dict], which: str, table: dict[str, dict]) -> dict[str, set[str]]:
    """{project: {agent}} of the cards active in pool `which`: running there (ran_in()), or
    waiting in it (pool()), not held and their project not on hold."""
    active: dict[str, set[str]] = {}
    for c in all_cards:
        if ((c["state"] == "running" and ran_in(c) == which)
                or (c["state"] == "waiting" and not is_held(c) and pool(c) == which
                    and project_hold(c, table) is None)):
            active.setdefault(c["project"], set()).add(c["agent"])
    return active


def _running(all_cards: list[dict], which: str) -> list[dict]:
    """The cards running in pool `which` (ran_in()): their estimates are charged, not yet
    served."""
    return [c for c in all_cards if c["state"] == "running" and ran_in(c) == which]


def _raised(usage: dict[str, float], active: set[str], before: set[str],
            running: dict[str, float]) -> dict[str, float]:
    """The usages of `active` names (projects, or one project's agents), each that was not active
    `before` raised to the least usage among those that stayed active, less what their running
    cards were charged (`running`, by name); every name starts over at 0 when none stayed. Names
    no longer active keep theirs."""
    stayed = active & before
    if not stayed:
        return dict.fromkeys(active, 0.0)
    floor = min(usage[n] - running.get(n, 0.0) for n in stayed)
    return usage | {n: max(usage.get(n, 0.0), floor) for n in active - before}


def _synced(entry: dict, active: dict[str, set[str]], running: list[dict],
            table: dict[str, dict]) -> dict:
    """A pool's usages brought up to date with what is active in it now (fair queuing, above;
    running: the pool's running cards, _running): a new entry; `entry` is left as it was."""
    before = {name: set(agents) for name, agents in entry["active"].items()}
    if not set(active) & set(before):  # the pool went idle meanwhile: everyone starts level
        projects_u, agents_u, before = {}, {}, {}
    else:
        projects_u = dict(entry["projects"])
        agents_u = {name: dict(row) for name, row in entry["agents"].items()}
    charged: dict[str, float] = {}  # what the running cards were charged, by project ...
    by_agent: dict[str, dict[str, float]] = {}  # ... and by agent within it
    for c in running:
        name, agent = c["project"], c["agent"]
        charged[name] = charged.get(name, 0.0) + c["est_min"] / projects.weight(None, name, table)
        row = by_agent.setdefault(name, {})
        row[agent] = row.get(agent, 0.0) + c["est_min"]
    projects_u = _raised(projects_u, set(active), set(before), charged)
    for name, agents in active.items():
        agents_u[name] = _raised(agents_u.get(name, {}) if name in before else {}, agents,
                                 before.get(name, set()), by_agent.get(name, {}))
    return {"projects": projects_u, "agents": agents_u,
            "active": {name: sorted(agents) for name, agents in sorted(active.items())}}


def _charge(entry: dict, card: dict, minutes: float, table: dict[str, dict]) -> None:
    """Add `minutes` of the card's to its project's usage (divided by the project's weight) and
    to its agent's, in a pool's entry (changed in place)."""
    name, agent = card["project"], card["agent"]
    entry["projects"][name] += minutes / projects.weight(None, name, table)
    entry["agents"][name][agent] += minutes


def _fair_turns(waiting: list[dict], usage: dict, table: dict[str, dict]) -> list[dict]:
    """The order in which the waiting cards of one pool, none of them on a held project, get
    their turns: by effective class, highest first; in a class the bumped cards first, oldest
    bump first (their "order" is their bump's time); then, turn by turn, the card of the
    least-served project's least-served agent, its requeued cards first, then by ticket, with
    each turn's estimate charged before the next (ties: the earlier ticket). `usage`, the pool's
    entry as _synced makes it, is charged as the simulation goes (changed in place)."""
    out = []
    for cls in sorted({eff_prio(c, table) for c in waiting}, reverse=True):
        mine = [c for c in waiting if eff_prio(c, table) == cls]
        rest = [c for c in mine if not c["bumped"]]
        for c in sorted((c for c in mine if c["bumped"]), key=lambda c: (c["order"], c["ticket"])):
            out.append(c)
            _charge(usage, c, c["est_min"], table)
        while rest:
            def first(cards: list[dict]) -> int:
                return min(c["ticket"] for c in cards)

            name = min({c["project"] for c in rest}, key=lambda n: (
                usage["projects"][n], first([c for c in rest if c["project"] == n])))
            theirs = [c for c in rest if c["project"] == name]
            agent = min({c["agent"] for c in theirs}, key=lambda a: (
                usage["agents"][name][a], first([c for c in theirs if c["agent"] == a])))
            card = min((c for c in theirs if c["agent"] == agent),
                       key=lambda c: (not c["attempts"], c["ticket"]))
            out.append(card)
            rest.remove(card)
            _charge(usage, card, card["est_min"], table)
    return out


def _fair_sync(p: Paths, all_cards: list[dict] | None = None, also: dict | None = None,
               unpaid: dict | None = None) -> dict:
    """Bring every pool's usages up to date with the cards as they are now and write them if they
    changed (call under the queue lock, after a card's state, hold, lane or project hold
    changed). also: a card to count as active in the pool it ran in, whatever its state (the
    card that just stopped, until its correction is booked); unpaid: a running card whose
    estimate is not charged yet (the one starting). Returns the usages."""
    table = projects.read(p)
    all_cards = cards(p) if all_cards is None else all_cards
    old = read_fair(p)
    fair = {}
    for which in POOLS:
        active = _active(all_cards, which, table)
        if also is not None and ran_in(also) == which:
            active.setdefault(also["project"], set()).add(also["agent"])
        running = [c for c in _running(all_cards, which)
                   if unpaid is None or c["id"] != unpaid["id"]]
        fair[which] = _synced(old[which], active, running, table)
    if fair != old:
        write_json(p.fair, fair)
    return fair


def _fair_started(p: Paths, card: dict) -> None:
    """A card started (call under the queue lock, its state "running" and its host on it): the
    pool that runs it (ran_in()) charges its estimate to its project and agent."""
    fair = _fair_sync(p, unpaid=card)
    _charge(fair[ran_in(card)], card, card["est_min"], projects.read(p))
    write_json(p.fair, fair)


def _fair_stopped(p: Paths, card: dict, ended: float) -> None:
    """A card stopped running (call under the queue lock, after its state changed): the pool that
    ran it corrects the charge from its estimate to the minutes it ran, then the usages are
    brought up to date (the pool may have gone idle)."""
    fair = _fair_sync(p, also=card)
    _charge(fair[ran_in(card)], card, (ended - card["started"]) / 60 - card["est_min"],
            projects.read(p))
    write_json(p.fair, fair)
    _fair_sync(p)


def slug(s: str) -> str:
    out = re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")[:40]
    if not out:
        raise ValueError(f"{s!r} has no usable characters for a job id")
    return out


def next_ticket(p: Paths) -> int:
    """The next ticket number (call under `locked`)."""
    n = int(p.ticket.read_text()) + 1 if p.ticket.exists() else 1
    write_atomic(p.ticket, str(n).encode())
    return n


def job_env(environ: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """The submitter's environment for the job: (kept, names dropped as secret-looking)."""
    dropped = sorted(k for k in environ if SECRET_ENV.search(k))
    return {k: v for k, v in environ.items() if k not in dropped}, dropped


# --- flags ---------------------------------------------------------------------------------------


def flag(path: Path) -> dict | None:
    """{path, text, mtime, stale}; stale: last written before the current boot."""
    try:
        st = path.stat()
        text = path.read_text(errors="replace")
    except FileNotFoundError:
        return None
    return {"path": str(path), "text": text, "mtime": st.st_mtime,
            "stale": st.st_mtime < boot_time()}


def paused_text(p: Paths) -> str | None:
    """The user's pause note, when the pause is on (stale or not: only the user lifts it)."""
    f = flag(p.paused)
    return None if f is None else (f["text"].strip() or "(empty pause file)")


def pause_info(p: Paths) -> dict | None:
    """The user's pause, when it is on: {text (its first line), mode, since, interrupted, owner,
    stale}. One that `pause` wrote has its key lines (PAUSE_KEYS); one written by hand has
    none: mode, interrupted and owner None, since its file's time."""
    f = flag(p.paused)
    if f is None:
        return None
    lines = f["text"].splitlines()
    keys = {}
    for line in lines[1:]:
        key, sep, value = line.partition(": ")
        if sep and key in PAUSE_KEYS and PAUSE_KEYS[key].fullmatch(value):
            keys[key] = value
    return {"text": (lines[0].strip() if lines else "") or "(empty pause file)",
            "mode": keys.get("mode"),
            "since": float(keys["since"]) if "since" in keys else f["mtime"],
            "interrupted": keys.get("interrupted"), "owner": keys.get("owner"),
            "stale": f["stale"]}


def lift_ownerless_pause(p: Paths) -> None:
    """Lift a pause whose owner (`room`, or a broker lease) has ended, requeueing the job it
    stopped: no pause outlives its owner. A pause with no owner is the user's own and stays, and
    one from an earlier boot is left to `controlroom resume`: nothing starts on its own after a
    reboot.
    One whose job is still stopping, or with the user's game running, is lifted by a later call.
    A pause that changed since it was read (a user's upgrade made it theirs) is not touched."""
    info = pause_info(p)
    if info is None or info["owner"] is None or info["stale"]:
        return
    if broker().pause_needed(p, info["owner"]):
        return
    try:
        unpause(p, only=info)
    except (ValueError, OSError):
        # ValueError: still stopping, or changed meanwhile. OSError: a sandboxed caller (a page)
        # cannot rename a run dir; the guard, which runs outside it, comes within a second.
        return
    except subprocess.SubprocessError as e:  # lifted; the next submit or requeue starts one
        print(f"gpujob: the pause is lifted, but no dispatcher started: {e}", file=sys.stderr,
              flush=True)


# --- the GPU's memory ----------------------------------------------------------------------------


def measure(p: Paths, since: float | None = None) -> dict:
    """Read the GPU (adapters.gpu_reading: the reading the broker judges, which card_why is
    handed) and publish the reading in <state>/queue/gpu.json, where status, waiting submitters
    and the page see the GPU as the dispatcher last saw it. since: the reading may be the state's
    latest if taken then or later (broker.shared_gpu_reading); None: one taken now, as a card
    starts on it."""
    mem = broker().shared_gpu_reading(p, time.time() if since is None else since)
    write_json(p.gpu, mem)
    return mem


def published_gpu(p: Paths) -> dict | None:
    """The latest reading the dispatcher or a wrapper took, if any."""
    return json.loads(p.gpu.read_text()) if p.gpu.exists() else None


def reading(p: Paths, all_cards: list[dict]) -> dict | None:
    """A recent reading of the GPU to judge the card that is due with (measure), or None when no
    card is due: the GPU is looked at only then. The card's wrapper reads it anew before the card
    starts."""
    due, _ = pick(p, all_cards, None, machine=False)
    return None if due is None else measure(p, time.time() - broker().GPU_SHARE_S)


# --- the state of the jobs -----------------------------------------------------------------------


def _tail_lines(path: Path, nbytes: int = 65536) -> list[str]:
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - nbytes))
        data = f.read().decode(errors="replace")
    lines = data.splitlines()
    return lines[1:] if size > nbytes else lines  # the first may be cut


def last_line(card: dict) -> str | None:
    """The job's last line of output (the wrapper's own lines skipped)."""
    log = Path(card["log"])
    if not log.exists():
        return None
    lines = [ln for ln in _tail_lines(log) if ln.strip() and not ln.startswith(WRAPPER_TAG)]
    return lines[-1][:300] if lines else None


def newest_checkpoint(card: dict) -> str | None:
    """The checkpoint a rerun would start from, as far as the queue can tell: the newest entry
    (by modification time) of the card's run dir that matches one of the config's
    checkpoint_globs, else None. An entry with a hidden name on its path (a temp file or
    directory a writer has not renamed into place yet) is never one. Shown, never used: the job
    itself finds its checkpoint when it reruns."""
    if card["run_dir"] is None or not Path(card["run_dir"]).is_dir():
        return None
    run = Path(card["run_dir"])
    found = {}
    for pattern in config.load()["checkpoint_globs"]:
        for entry in run.glob(pattern):
            if not any(part.startswith(".") for part in entry.relative_to(run).parts):
                with contextlib.suppress(FileNotFoundError):  # removed since the glob
                    found[entry] = entry.stat().st_mtime
    return str(max(found, key=found.get)) if found else None


def clean(p: Paths) -> list[str]:
    """Settle the running cards whose job is gone: from an earlier boot, or whose wrapper died
    without writing an exit code. They become interrupted (cancelled, if a cancel was asked);
    returns their ids. A job whose wrapper died is killed first (its processes would run on,
    holding the GPU lock, and a requeue would run it twice). Also removes temp cards that crashed
    writers left, ends the broker's dead leases and lifts a pause whose owner has gone. A state
    with no queue yet has no card to settle, and nothing is made for it: a look creates nothing."""
    settled = _settle_cards(p) if p.queue.exists() else []
    broker().settle(p)
    lift_ownerless_pause(p)
    return settled


def _settle_cards(p: Paths) -> list[str]:
    """clean()'s part on the cards and the temp files of the queue."""
    boot = boot_id()
    settled = []
    with locked(p):
        for c in cards(p):
            if c["state"] != "running":
                continue
            if c["boot_id"] == boot and alive(c["pid"], c["pid_start"]):
                continue
            if c["boot_id"] != boot:
                why = "the machine rebooted while it ran"
            else:
                why = f"its wrapper (pid {c['pid']}) died without writing an exit code"
                orphans = kill_job(c)
                if orphans:
                    why += f"; its job's processes ({', '.join(map(str, orphans))}) were killed"
            log = Path(c["log"])
            ended = log.stat().st_mtime if log.exists() else time.time()  # its last sign of life
            state = "cancelled" if c["cancel_requested"] else "interrupted"
            note = (f"{c['note']}; {why}" if state == "interrupted" and c["interrupt_requested"]
                    else f"{state}: {why}")
            update(p, c["id"], state=state, ended=ended, note=note,
                   last_line=last_line(c), checkpoint=newest_checkpoint(c))
            _fair_stopped(p, c, ended)
            settled.append(c["id"])
        for tmp in p.queue.glob(".*.tmp"):
            try:
                if time.time() - tmp.stat().st_mtime > TMP_MAX_AGE_S:
                    tmp.unlink()
            except FileNotFoundError:  # its writer renamed it since the glob
                pass
    return settled


def job_processes(card: dict, suspects: bool = False) -> list[int]:
    """The live processes of a card's job, the ones a kill may hit: members of its process group
    (card pgid) whose environment holds GPUJOB_ID=<id>. A member of the user's whose environment
    cannot be read (a non-dumpable process, such as kwin_wayland, systemd --user or a firejailed
    program; or any process outside a sandbox's user namespace, such as a sandboxed page's
    unit, seen from inside it) counts only while the group's leader is the card's own wrapper:
    pid == pgid, alive with the card's pid_start, on the card's boot. Without that leader the
    group's number may belong to another program of the user's by now (pids wrap), so such a
    member is never taken for the job's and never killed. suspects: for a refusal only, never
    for a kill: also count such members of a leaderless group that started on the card's boot
    between its wrapper's start and its end (now, while it has none): they may be the job's, and
    a rerun beside them could run it twice."""
    if card["pgid"] is None:
        return []
    mark = f"GPUJOB_ID={card['id']}".encode()
    this_boot = card["boot_id"] == boot_id()
    led = card["pid"] == card["pgid"] and wrapper_alive(card)
    window = None  # (first, last) start time in clock ticks after boot
    if suspects and this_boot and card["pid_start"] is not None:
        end = time.time() if card["ended"] is None else card["ended"]
        # + 1 s: the boot time (btime) is whole seconds
        window = (card["pid_start"], (end - boot_time() + 1) * os.sysconf("SC_CLK_TCK"))
    found = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
            fields = stat[stat.rindex(")") + 2 :].split()
            if int(fields[2]) != card["pgid"]:
                continue
            try:
                env = (d / "environ").read_bytes()
            except PermissionError:  # unreadable: see above (or another user's)
                started = int(fields[19])
                if d.stat().st_uid == os.getuid() and (
                        led or window is not None and window[0] <= started <= window[1]):
                    found.append(int(d.name))
                continue
            if mark in env.split(b"\0"):
                found.append(int(d.name))
        except (FileNotFoundError, ProcessLookupError):
            continue  # gone meanwhile
    return found


def kill_job(card: dict) -> list[int]:
    """SIGKILL the job's process group if a process of the job lives in it, and wait (up to
    KILL_WAIT_S) for them to go; returns the pids that were found."""
    found = job_processes(card)
    if not found:
        return []
    with contextlib.suppress(ProcessLookupError):  # they all exited meanwhile
        os.killpg(card["pgid"], signal.SIGKILL)
    end = time.time() + KILL_WAIT_S
    while job_processes(card) and time.time() < end:
        time.sleep(0.05)
    return found


def pick(p: Paths, all_cards: list[dict], gpu: dict | None,
         machine: bool = True) -> tuple[dict | None, str | None]:
    """The job to start now on this machine's GPU, or why none can: (None, reason). (None,
    None): nothing waits for it. A job running on a rented host (its card's host set) does not
    hold this GPU. While the config cannot be used (config_trouble), none starts. A card whose
    project is on hold is passed over, and so is one the hold hook holds (_unpulled). `gpu`: a
    reading of the GPU's memory for the broker to judge the card's VRAM with (None: VRAM is left
    unjudged). machine: the broker's say too (RAM, CPU, VRAM, the user's room); False asks only
    whose turn it is."""
    order = [c for c in waiting_order(p, all_cards) if runs_here(c)]
    if not order:
        return None, None
    running = [c for c in all_cards if c["state"] == "running" and c["host"] is None]
    if running:
        return None, f"running job {running[0]['id']}"
    pause = paused_text(p)
    if pause is not None:
        return None, f"paused: {pause.splitlines()[0][:100]}"
    trouble = config_trouble()  # the hold hook and the broker read it: nothing starts on a guess
    if trouble is not None:
        return None, trouble
    table = projects.read(p)
    free = [c for c in order if project_hold(c, table) is None]
    if not free:  # every one waits on its project's hold: the head's says why
        return None, f"{order[0]['id']} waits: {project_hold(order[0], table)}"
    order = free
    held = _unpulled(p, order, all_cards)
    if len(held) == len(order):
        return None, f"{order[0]['id']} waits: {held[order[0]['id']]}"
    order = [c for c in order if c["id"] not in held]
    never = broker().unfit_cards(p, order)
    if len(never) == len(order):
        return None, f"{order[0]['id']} waits: {never[order[0]['id']]}"
    order = [c for c in order if c["id"] not in never]
    why = broker().card_why(p, order[0], gpu) if machine else None
    return (None, why) if why else (order[0], None)


# Why the latest _unpulled could not ask the hold hook (None: it could, or there is none): the
# dispatcher says and notifies each new one once.
hook_trouble: str | None = None


def _note_unfit(p: Paths, all_cards: list[dict]) -> None:
    """A card whose need can never fit is passed over: it says why (call under the queue lock)."""
    order = [c for c in all_cards if c["state"] == "waiting" and runs_here(c)]
    notes = {c["id"]: c["note"] for c in order}
    for job, why in broker().unfit_cards(p, order).items():
        if notes[job] != why:
            update(p, job, note=why)


def hold_hook(spec: str, pythonpath: list[str]):
    """The function a config's remote.hold_hook names ("package.module:function"), imported after
    the remote.pythonpath entries are added to the end of sys.path (never ahead of the standard
    library). Raises what its import raises."""
    for entry in pythonpath:
        entry = str(Path(entry).expanduser())
        if entry not in sys.path:
            sys.path.append(entry)
    module, sep, name = spec.partition(":")
    if not sep or not module or not name:
        raise ValueError(f"remote.hold_hook must be package.module:function, not {spec!r}")
    return getattr(importlib.import_module(module), name)


def _unpulled(p: Paths, order: list[dict], all_cards: list[dict]) -> dict[str, str]:
    """{id: why} of the cards in `order` this GPU may not run yet, as the config's hold hook
    (remote.hold_hook, docs/REMOTE_LANE.md) says: called as f(paths, card, all_cards), it returns
    why the card waits, or None (a project's hook may hold a card that reads or writes a run dir
    whose newest copy is on a rented host). With no hook configured no card is held. If the hook
    does not import (a broken or half-written save, a module or function renamed), or fails
    (one that no longer fits this module), every card waits, with the error (hook_trouble): this
    GPU runs nothing it cannot check, and the dispatcher stays up (each pick tries again)."""
    global hook_trouble
    remote = config.load()["remote"]
    if remote["hold_hook"] is None:
        hook_trouble = None
        return {}
    try:
        hook = hold_hook(remote["hold_hook"], remote["pythonpath"])
    except Stop:
        raise
    except Exception as e:  # fail safe: hold every card, with why
        hook_trouble = (f"the hold hook {remote['hold_hook']} does not import: "
                        f"{type(e).__name__}: {e}")
        return {c["id"]: hook_trouble for c in order}
    try:
        held = {c["id"]: why for c in order if (why := hook(p, c, all_cards)) is not None}
    except Stop:
        raise
    except Exception as e:  # the hook holds a card on its own failures: this one misfits
        hook_trouble = f"the hold hook {remote['hold_hook']} fails: {type(e).__name__}: {e}"
        return {c["id"]: hook_trouble for c in order}
    hook_trouble = None
    return held


# --- submit and wait -----------------------------------------------------------------------------


class Stop(Exception):
    """A stop signal to a waiting submit or to the dispatcher."""

    def __init__(self, signum: int) -> None:
        super().__init__(signal.Signals(signum).name)
        self.signum = signum


def _raise(signum, frame):
    raise Stop(signum)


def submit(
    p: Paths,
    agent: str,
    name: str,
    command: list[str],
    *,
    est_min: float,
    prio: int = 1,
    cwd: str | None = None,
    log: str | None = None,
    progress_file: str | None = None,
    total_steps: int | None = None,
    run_dir: str | None = None,
    resumable: bool = False,
    min_free_mib: int | None = None,
    lane: str | None = None,
    limits: dict | None = None,
    detach: bool = False,
    project: str | None = None,
    out=print,
) -> int:
    """Queue `command` and, if this machine's GPU runs it (runs_here), make sure a dispatcher
    runs; a card whose lane sends it to a rented host waits for that host's worker. Detached:
    returns 0 at once. Otherwise waits and returns the job's exit code (75 interrupted, 125
    cancelled while waiting, 128 + n: this process got signal n; see `wait`). limits: what the
    job declares to the broker: any of ram_mib, max_mib, swap_mib, cpus. project: the card's
    project (projects.resolve: given, else $CONTROLROOM_PROJECT, else the job's directory's).

    The stop signals are held back from before the card is written until `wait` handles them,
    so a signal in between cancels or detaches the job as it would later, never leaving a card
    nobody owns. If no dispatcher can be started, the new card is cancelled before the error
    goes up (a retry must not queue the job twice)."""
    if not command:
        raise ValueError("no command after --")
    if est_min <= 0:
        raise ValueError("--est-min must be positive")
    if prio not in PRIOS:
        raise ValueError(f"--prio must be one of {PRIOS}")
    if (progress_file is None) != (total_steps is None):
        raise ValueError("--progress-file and --total-steps go together")
    if total_steps is not None and total_steps <= 0:
        raise ValueError("--total-steps must be positive")
    if min_free_mib is not None and min_free_mib < 1:
        raise ValueError("--vram-mib must be above 0: a GPU job declares the VRAM it needs")
    check_lane(lane)
    declared = dict.fromkeys(LIMIT_FIELDS) | (limits or {})
    numbers = broker().card_limits(declared)
    broker().check_limits(numbers)
    broker().check_fit(p, numbers)
    cwd = str(Path(cwd or os.getcwd()).resolve())
    project = projects.resolve(project, cwd)
    progress_file = str(Path(cwd, progress_file)) if progress_file else None
    if run_dir is not None:
        run_dir = str(Path(cwd, run_dir))
    elif progress_file is not None:
        run_dir = str(Path(progress_file).parent)
    if run_dir is not None:
        check_run_dir(p, run_dir, cwd)
    if log is not None:
        try:
            Path(cwd, log).parent.mkdir(parents=True, exist_ok=True)
            with open(Path(cwd, log), "ab"):
                pass
        except OSError as e:
            raise ValueError(f"--log {log}: the job's log cannot be opened: {e}") from e
    env, dropped = job_env(dict(os.environ))
    projects.ensure(p, project)  # its colour on the page, from its first card on
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)
    try:
        job = _queue(p, project, agent, name, command, est_min, prio, cwd, env, dropped, log,
                     progress_file, total_steps, run_dir, resumable, min_free_mib, lane, declared)
        out(f"gpujob: queued {job}" + (f" ({len(dropped)} secret-looking env variables not "
                                       "passed: env_dropped on the card)" if dropped else ""),
            flush=True)
        if runs_here(read_card(p, job)):
            try:
                ensure_dispatcher(p)
            except BaseException as e:
                try:
                    cancel(p, job, kill=False, why=f"no dispatcher could be started: {e!r}")
                except ValueError as not_waiting:  # a running dispatcher took it meanwhile
                    out(f"gpujob: {job} left as it is: {not_waiting}", flush=True)
                raise
        elif detach:
            out(f"gpujob: lane {lane}: a rented host's worker runs it (docs/REMOTE_LANE.md)",
                flush=True)
        else:  # whether a worker runs is not checked here
            out(f"gpujob: lane {lane}: waiting for a rented host's worker to run it; none starts "
                "on its own (docs/REMOTE_LANE.md)", flush=True)
        if detach:
            out(f"gpujob: detached; `gpujob wait {job}` for its exit code", flush=True)
            return 0
        return wait(p, job, owner=True, out=out)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)


def check_run_dir(p: Paths, run_dir: str, cwd: str) -> None:
    """Refuse a run dir that is, or holds, the queue's state directory, the job's working
    directory or controlroom's checkout: a requeue renames a non-resumable job's run dir."""
    rd = Path(run_dir).resolve()
    for what, guarded in (("the queue's state directory", p.state),
                          ("the job's working directory", cwd), ("controlroom's checkout", ROOT)):
        g = Path(guarded).resolve()
        if rd == g or rd in g.parents:
            raise ValueError(f"run dir {run_dir} is {what} ({g}) or holds it: a requeue would "
                             "rename it; give the job a run dir of its own (--run-dir)")


def _queue(p: Paths, project: str, agent: str, name: str, command: list[str], est_min: float,
           prio: int, cwd: str, env: dict, dropped: list[str], log: str | None,
           progress_file: str | None, total_steps: int | None, run_dir: str | None,
           resumable: bool, min_free_mib: int | None, lane: str | None, declared: dict) -> str:
    """Write a new waiting card; returns its id."""
    with locked(p):
        ticket = next_ticket(p)
        job = f"{ticket:05d}-{slug(agent)}-{slug(name)}"
        p.logs.mkdir(parents=True, exist_ok=True)
        card = {
            "id": job, "ticket": ticket, "order": ticket, "project": project, "agent": agent,
            "name": name,
            "command": command, "cwd": cwd, "env": env, "env_dropped": dropped,
            "est_min": est_min, "prio": prio, "state": "waiting", "boot_id": boot_id(),
            "submitted": time.time(), "started": None, "setup_s": None, "ended": None,
            "pid": None, "pid_start": None, "pgid": None, "exit_code": None,
            "log": str(Path(cwd, log) if log else p.logs / f"{job}.log"),
            "progress_file": progress_file, "total_steps": total_steps,
            "run_dir": run_dir, "resumable": resumable, "min_free_mib": min_free_mib,
            "lane": lane, "host": None, "bumped": False, "on_hold": False,
            "note": "", "cancel_requested": False, "interrupt_requested": False,
            "wrapper_api": None, "last_line": None, "checkpoint": None, "attempts": [],
            **declared,
        }
        write_json(card_path(p, job), card)
        _fair_sync(p)  # a project or agent that had nothing active starts at the least usage
    return job


def result_code(card: dict) -> int:
    """What `wait` returns for a finished card. The queue's own codes (75 interrupted, 125
    cancelled before it ran, 126 not started) mean only that: a job that itself exits with one
    of them is reported as 1 (`wait` says so; the card keeps the job's own code)."""
    if card["state"] == "interrupted":
        return EXIT_INTERRUPTED
    if card["state"] == "failed" and card["started"] is None:
        return EXIT_NOT_STARTED
    if card["exit_code"] in QUEUE_CODES:
        return 1
    if card["exit_code"] is not None:
        return card["exit_code"]
    return EXIT_CANCELLED  # cancelled before it started, or killed with no exit code


def wait_line(p: Paths, card: dict, all_cards: list[dict]) -> str:
    """Where a waiting or running job stands, in one line."""
    job = card["id"]
    if card["state"] == "running":
        where = "" if card["host"] is None else f" on remote {card['host']}"
        return f"gpujob: {job} running{where} (pgid {card['pgid']}, log {card['log']})"
    if is_held(card):
        if held_by(card) == "hold":
            return f"gpujob: {job} on hold: `gpujob release {job}` lets it run"
        return f"gpujob: {job} held from before the reboot: `controlroom resume` releases it"
    order = [c["id"] for c in waiting_order(p, all_cards) if pool(c) == pool(card)]
    if runs_here(card):
        nxt, why = pick(p, all_cards, published_gpu(p))
        stand = why or ("starting" if nxt["id"] == job else f"{nxt['id']} goes first")
    else:
        stand = f"lane {card['lane']}: a rented host's worker takes it"
    return (f"gpujob: {job} waiting, {order.index(job) + 1} of {len(order)} for "
            f"{POOL_NAMES[pool(card)]}; {stand}")


def wait(p: Paths, job: str, *, owner: bool, out=print) -> int:
    """Wait for a job to finish and return its exit code, keeping a dispatcher alive meanwhile
    (for a card this machine's GPU runs; a rented host's worker runs the others).
    A stop signal ends the wait with 128 + n. For the owner (the submitting process), SIGINT
    (ctrl-c) also cancels the job; SIGTERM and SIGHUP (a logout, a shutdown, a closed terminal)
    leave it to the queue, so a reboot finds it interrupted or held, as a detached job. A signal
    ignored when the process started (nohup's SIGHUP) stays ignored."""
    for sig in STOP_SIGNALS:
        if signal.getsignal(sig) is not signal.SIG_IGN:
            signal.signal(sig, _raise)
    poll, shown = poll_s(), None
    try:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP_SIGNALS)  # one held back by submit lands
        while True:
            clean(p)
            all_cards = cards(p)
            card = next((c for c in all_cards if c["id"] == job), None)
            if card is None:
                raise KeyError(f"no job {job!r} in {p.queue}")
            if card["state"] not in ("waiting", "running"):
                code = result_code(card)
                tail = f": {card['note']}" if card["note"] else ""
                if code != card["exit_code"] and card["exit_code"] in QUEUE_CODES:
                    tail += (f" (the job's own exit code {card['exit_code']} is one of the "
                             "queue's own codes: reported as 1)")
                out(f"gpujob: {job} {card['state']} (exit {code}){tail}", flush=True)
                return code
            line = wait_line(p, card, all_cards)
            if line != shown:
                out(line, flush=True)
                shown = line
            if card["state"] == "waiting" and not is_held(card) and runs_here(card):
                ensure_dispatcher(p)
            time.sleep(poll)
    except Stop as stop:
        if owner and stop.signum == signal.SIGINT:
            signal.pthread_sigmask(signal.SIG_BLOCK, STOP_SIGNALS)  # a second signal waits
            out(f"gpujob: got {stop}: cancelling {job}", flush=True)
            with contextlib.suppress(ValueError):  # it finished meanwhile
                cancel(p, job, kill=True, why=f"its submitter got {stop}")
        elif owner:
            out(f"gpujob: got {stop}: leaving {job} to the queue (`gpujob wait {job}` "
                "for its exit code, `gpujob cancel` to stop it)", flush=True)
        return 128 + stop.signum


# --- the dispatcher and the job wrapper ----------------------------------------------------------


def dispatcher_running(p: Paths) -> bool:
    """Whether a dispatcher holds <state>/queue/.dispatch.lock (probed with a shared lock, which a
    starting dispatcher's retries ride out). No lock file: no dispatcher ever started here."""
    if not p.dispatch_lock.exists():
        return False
    with open(p.dispatch_lock, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def dispatcher_info(p: Paths) -> dict | None:
    """The live dispatcher's record {pid, since, status, unit, ...}, or None."""
    if not dispatcher_running(p) or not p.dispatcher.exists():
        return None
    return json.loads(p.dispatcher.read_text())


def dispatcher_starting(p: Paths) -> bool:
    """Whether a dispatcher was spawned during this boot in the last SPAWN_GAP_S and has not
    started yet (dispatch removes the mark once it holds the dispatch lock)."""
    if not p.spawned.exists():
        return False
    last = json.loads(p.spawned.read_text())
    return last["boot_id"] == boot_id() and time.time() - last["time"] < SPAWN_GAP_S


def ensure_dispatcher(p: Paths) -> str | None:
    """Start a dispatcher unless one runs or one was started in the last SPAWN_GAP_S (it may
    still be starting); returns the new unit's name, else None."""
    with locked(p):
        if dispatcher_running(p) or dispatcher_starting(p):
            return None
        write_atomic(p.spawned, json.dumps({"boot_id": boot_id(), "time": time.time()}).encode())
    p.logs.mkdir(parents=True, exist_ok=True)
    try:
        return spawn_unit(A.unit("dispatch"), [sys.executable, "-u", str(SCRIPT), "dispatch"],
                          p.logs / "dispatcher.log", ROOT)
    except BaseException:  # nothing is starting: the next caller must try again at once
        with locked(p):  # gone if the unit started after all: its dispatcher deletes the mark
            p.spawned.unlink(missing_ok=True)
        raise


def config_trouble() -> str | None:
    """Why the machine's config cannot be used (it does not parse, names a setting or a kind's
    field that does not exist, or cannot be read), or None. The dispatcher starts nothing while
    it can't (its record's "trouble" says why), and stays up."""
    try:
        config.load()
        config.kinds()
        config.classes()
    except (OSError, ValueError) as e:  # json's JSONDecodeError is a ValueError
        return f"the config {config.config_path()} cannot be used: {type(e).__name__}: {e}"
    return None


def prune(entries: list[dict]) -> list[tuple[Path, int, int]]:
    """Trim each directory of the config's prune list ({"path", "max_gib"}): once its files hold
    more than max_gib, delete the oldest (by modification time) until they hold at most
    PRUNE_KEEP of it. The dispatcher calls it after each card, while no card of the queue runs:
    a compilation cache, say, whose deleted entries the next job that needs them makes again. A
    directory that does not exist yet is skipped. Returns (directory, files deleted, bytes left)
    for each directory it trimmed."""
    done = []
    for entry in entries:
        root = Path(entry["path"]).expanduser()
        if not root.is_dir():
            continue
        files = []
        for f in root.rglob("*"):
            with contextlib.suppress(FileNotFoundError):  # deleted during the walk
                st = f.lstat()
                if stat.S_ISREG(st.st_mode):  # a link's target is not the directory's to trim
                    files.append((st.st_mtime, st.st_size, f))
        files.sort()
        limit = entry["max_gib"] * 2**30
        left = sum(size for _, size, _ in files)
        if left <= limit:
            continue
        gone = 0
        for _, size, f in files:
            if left <= PRUNE_KEEP * limit:
                break
            with contextlib.suppress(FileNotFoundError):  # its owner deleted it first
                f.unlink()
                gone += 1
            left -= size
        done.append((root, gone, left))
    return done


def code_version() -> tuple[int, ...]:
    """The modification times of the files whose change restarts the dispatcher (WATCHED)."""
    return tuple(Path(__file__).with_name(name).stat().st_mtime_ns for name in WATCHED)


def dispatch(p: Paths, out=print) -> int:
    """Start the queue's jobs one at a time, by the rules; exits after idle_s() with nothing to
    run, or on a stop signal (a running job runs on: its wrapper writes its result)."""
    p.queue.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        broker().ensure_slice(p)
    except ValueError as e:  # each job's own limits still hold, and the queue must run
        out(f"gpujob dispatch: the limits on all jobs together are not set: {e}", flush=True)
    lockf = open(p.dispatch_lock, "a")
    for _ in range(20):  # a probe holds a shared lock for microseconds
        try:
            fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            time.sleep(0.05)
    else:
        lockf.close()
        out("gpujob dispatch: another dispatcher runs", flush=True)
        return 0
    with locked(p):  # started: from now on dispatcher_running() answers, and once this one
        p.spawned.unlink(missing_ok=True)  # exits, the next waiting card starts another at once
    for sig in STOP_SIGNALS:
        signal.signal(sig, _raise)
    me = {"pid": os.getpid(), "pid_start": proc_start(os.getpid()), "boot_id": boot_id(),
          "since": time.time(), "unit": A.unit_name(), "status": None, "trouble": None}

    def status(text: str) -> None:
        if text != me["status"]:
            me["status"] = text
            write_json(p.dispatcher, me | {"updated": time.time()})

    def release() -> None:  # the record first: once the lock is free it is the next one's
        status("exited")
        lockf.close()

    out(f"gpujob dispatch: pid {os.getpid()} started {time.strftime('%F %T')} "
        f"(nice {os.nice(0)})", flush=True)
    poll, idle_since = poll_s(), None
    running = code_version()  # the version this process runs
    failed = told = None  # a new version that failed its check (retried after the next job)
    told_hook = None  # the hook_trouble said and notified last
    told_config = None  # the config_trouble() said last
    tries: dict[str, int] = {}  # a card's wrapper failures before it took the card
    try:
        while True:
            new = code_version()  # between jobs: run a new, settled version
            if new not in (running, failed) and time.time() - max(new) / 1e9 >= SETTLE_S:
                error = start_check()
                if error is None and code_version() == new:
                    release()
                    out(f"gpujob dispatch: {Path(__file__).parent} changed; restarting",
                        flush=True)
                    os.execv(sys.executable, [sys.executable, "-u", str(SCRIPT), "dispatch"])
                if error is not None:
                    failed = new
                    out(f"gpujob dispatch: {Path(__file__).parent} changed but fails its start "
                        f"check; running on (checked again after the next job): {error}",
                        flush=True)
                    if told != new:
                        told = new
                        A.notify("controlroom: gpujob dispatcher kept its old code",
                                 f"The new code in {Path(__file__).parent} fails its start check: "
                                 f"{error}", True, out)
            trouble = config_trouble()
            if trouble != told_config:  # said once per new trouble; the record shows it
                told_config = me["trouble"] = trouble
                write_json(p.dispatcher, me | {"updated": time.time()})
                out(f"gpujob dispatch: {trouble}; nothing new starts until it is fixed"
                    if trouble else "gpujob dispatch: the config is usable again", flush=True)
            if trouble is not None:  # wait it out; a running job runs on
                with locked(p):
                    due = any(c["state"] == "waiting" and runs_here(c) and not is_held(c)
                              for c in cards(p))
                    idle_since = None if due else idle_since or time.time()
                    if not due and time.time() - idle_since >= idle_s():
                        release()
                        out(f"gpujob dispatch: nothing to run; exiting {time.strftime('%F %T')}",
                            flush=True)
                        return 0
                status(f"holding: {trouble}" if due else "idle")
                time.sleep(poll)
                continue
            try:
                clean(p)
                mem = reading(p, cards(p))  # outside the queue lock: nvidia-smi takes a moment
                with locked(p):
                    card, why = pick(p, cards(p), mem)
                    # the card starting, or the one only the broker holds back, keeps its place
                    held = None if card or not why else pick(p, cards(p), mem, machine=False)[0]
                    broker().keep_place(p, card or held)
                    _note_unfit(p, cards(p))
                    if card is None and why is None:
                        idle_since = idle_since or time.time()
                        if time.time() - idle_since >= idle_s():
                            # inside the queue lock: a submit either came before (and its card
                            # is seen) or comes after the release (and starts a new dispatcher)
                            release()
                            out(f"gpujob dispatch: nothing to run; exiting "
                                f"{time.strftime('%F %T')}", flush=True)
                            return 0
                if hook_trouble != told_hook:  # said and notified once per new trouble
                    told_hook = hook_trouble
                    if hook_trouble is None:
                        out("gpujob dispatch: the hold hook checks the cards again", flush=True)
                    else:
                        out(f"gpujob dispatch: every card waits: {hook_trouble}", flush=True)
                        A.notify("controlroom: gpujob holds every card",
                                 f"{hook_trouble}. No job starts on this machine's GPU until that "
                                 "is fixed. An import that failed is tried again at each pick; a "
                                 "module that imported stays loaded until the dispatcher restarts "
                                 f"(`touch {__file__}` restarts it between jobs once its start "
                                 "check passes).", True, out)
                if card is None and why is None:
                    status("idle")
                elif card is None:
                    idle_since = None
                    status(f"holding: {why}")
                else:
                    idle_since = None
                    job, outcome = _start(p, card["id"], status, out)
                    failed = None
                    if outcome == "ran":
                        for path, gone, left in prune(config.load()["prune"]):
                            out(f"gpujob dispatch: pruned {gone} files from {path}: "
                                f"{left / 2**30:.2f} GiB left", flush=True)
                        continue
                    if outcome == "wrapper failed":
                        tries[job] = tries.get(job, 0) + 1
                        if tries[job] >= START_TRIES:
                            with locked(p):
                                _not_started(p, job, f"its wrapper failed {START_TRIES} times "
                                             "before starting it (tracebacks in its log)")
                            out(f"gpujob dispatch: {job}: failed, not started", flush=True)
            except ValueError:
                if config_trouble() is None:
                    raise
                continue  # the config broke during the round: the next one says so
            time.sleep(poll)  # never straight back after a job that did not start
    except Stop as stop:
        out(f"gpujob dispatch: stopped by {stop}; a running job runs on", flush=True)
        return 128 + stop.signum
    finally:
        if not lockf.closed:
            release()


def start_check() -> str | None:
    """Start this checkout's gpujob in a child process (`gpujob --help`: it imports this file
    as it is now on disk), then import every module of the package in another: this one imports
    the broker only late (broker()), and the broker the rest, so `--help` alone would pass a
    broken broker.py, under which the new dispatcher would stop at its first card. None if both
    work, else the error (stderr's last line). The hold hook is not the package's: a broken one
    holds the cards (_unpulled), it never stops the dispatcher."""
    src = str(SCRIPT.parents[1] / "src")  # as bin/gpujob puts it on sys.path
    modules = ", ".join(f"controlroom.{Path(name).stem}" for name in WATCHED)
    for what, argv in (("`gpujob --help`", [sys.executable, str(SCRIPT), "--help"]),
                       (f"`import {modules}`",
                        [sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
                         f"import {modules}", src])):
        try:
            r = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                               timeout=CHECK_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return f"{what} did not exit within {CHECK_TIMEOUT_S:.0f} s"
        except OSError as e:  # the interpreter cannot start (gone, or no file descriptors left)
            return f"{what} did not start: {e}"
        if r.returncode != 0:
            return (r.stderr.strip().splitlines() or [f"{what} exited {r.returncode}"])[-1]
    return None


def _start(p: Paths, job: str, status, out) -> tuple[str, str]:
    """Take the GPU lock, check the turn again (the queue and the GPU may change while the lock
    blocks) and run the job that is due under its wrapper, until the wrapper exits. Returns (the
    job, how it went): "ran" (the wrapper took the card), "skipped" (nothing due after all, or
    the wrapper left the card waiting: paused, held, the GPU busy), "log failed" (the card
    failed: its log cannot be opened) or "wrapper failed" (the wrapper died before taking the
    card)."""
    status(f"waiting for the GPU lock to start {job}")
    p.locks.mkdir(parents=True, exist_ok=True)
    fd = os.open(p.gpu_lock, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)  # blocks while a legacy runner holds it
        mem = reading(p, cards(p))
        with locked(p):
            card, why = pick(p, cards(p), mem)
        if card is None:
            return job, "skipped"
        job, log = card["id"], Path(card["log"])
        try:
            log.parent.mkdir(parents=True, exist_ok=True)
            f = open(log, "ab")
        except OSError as e:  # one bad card must not stop the queue behind it
            with locked(p):
                _not_started(p, job, f"its log {log} cannot be opened: {e}")
            out(f"gpujob dispatch: {job}: failed, its log cannot be opened: {e}", flush=True)
            return job, "log failed"
        status(f"running {job}")
        broker().ensure_guard(p)
        with f:
            pid = _fork_wrapper(p, job, fd, f.fileno())
        out(f"gpujob dispatch: {job}: wrapper pid {pid}", flush=True)
        code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    finally:
        os.close(fd)
    clean(p)  # a wrapper that died without writing the result
    after = read_card(p, job)
    # the wrapper took the card if its pid is on it, or on its last attempt (crowded out of
    # the GPU's memory, the job went back to the queue)
    took = pid in (after["pid"], after["attempts"][-1]["pid"] if after["attempts"] else None)
    back = f" again: {after['note']}" if took and after["state"] == "waiting" else ""
    out(f"gpujob dispatch: {job}: {after['state']}{back}", flush=True)
    if took:
        return job, "ran"
    return job, ("skipped" if code == 0 else "wrapper failed")


def _not_started(p: Paths, job: str, why: str) -> None:
    """A waiting card that cannot start fails (call under the queue lock). It was never charged."""
    card = read_card(p, job)
    if card["state"] != "waiting":
        return
    update(p, job, state="failed", ended=time.time(), exit_code=EXIT_NOT_STARTED,
           note=f"failed, not started: {why}")
    _fair_sync(p)


def _fork_wrapper(p: Paths, job: str, lock_fd: int, log_fd: int) -> int:
    """Start the job's wrapper as a fork of the dispatcher, so it runs the code the dispatcher
    runs and never a newer gpujob.py on disk, which may not start. Set up as Popen would with
    start_new_session: its own session, stdin /dev/null, stdout and stderr to the job's log, every
    other descriptor closed but the GPU lock's. Returns its pid."""
    pid = os.fork()
    if pid:
        return pid
    code = 70  # EX_SOFTWARE: the wrapper failed (traceback in the job's log); clean() sees it
    try:
        for sig in STOP_SIGNALS:  # as in a fresh process, until run_job sets its own
            signal.signal(sig, signal.SIG_DFL)
        os.setsid()
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        os.dup2(log_fd, 1)
        os.dup2(log_fd, 2)
        # its command line stays the dispatcher's; the name tells it apart (ps -o comm, top)
        if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_NAME, b"gpujob-wrapper", 0, 0, 0):
            print(f"{WRAPPER_TAG} {job}: could not name the wrapper: "
                  f"{os.strerror(ctypes.get_errno())}", flush=True)
        os.closerange(3, lock_fd)
        os.closerange(lock_fd + 1, os.sysconf("SC_OPEN_MAX"))
        code = run_job(p, job, lock_fd)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
    finally:
        os._exit(code)  # never back into the dispatcher's loop


def run_env(p: Paths, card: dict, job: str) -> dict[str, str]:
    """The job's environment: the config's job_env, then its project_env for the card's project
    over it, then the card's own env over both, then the three the queue always sets: GPUJOB_ID
    (how the job's processes are recognised: job_processes), CONTROLROOM_PROJECT and
    CONTROLROOM_AGENT, the card's."""
    cfg = config.load()
    return (cfg["job_env"] | cfg["project_env"].get(card["project"], {}) | card["env"]
            | {"GPUJOB_ID": job, "CONTROLROOM_PROJECT": card["project"],
               "CONTROLROOM_AGENT": card["agent"]})


def runnable(command: list[str], cwd: str, env: dict[str, str]) -> bool:
    """Whether exec would find the command: through its scope, a command that cannot start would
    be systemd-run's failure, not the job's."""
    program = str(Path(cwd, command[0])) if "/" in command[0] else command[0]
    return shutil.which(program, path=env.get("PATH", os.defpath)) is not None


def run_job(p: Paths, job: str, lock_fd: int) -> int:
    """The wrapper (a fork of the dispatcher): leads the job's session, runs the command in the
    scope of the card's broker lease, writes the result to the card. Its stdout is the job's
    log."""
    got = []
    for sig in STOP_SIGNALS:  # stays to write the result; the job itself keeps default handlers
        signal.signal(sig, lambda signum, frame: got.append(signum))
    trouble = config_trouble()
    if trouble is not None:  # the card stays waiting; the dispatcher says why
        print(f"{WRAPPER_TAG} {job}: not started: {trouble}", flush=True)
        return 0
    mem = measure(p)
    with locked(p):
        card = read_card(p, job)
        if card["state"] != "waiting":
            print(f"{WRAPPER_TAG} {job} is {card['state']}: not started", flush=True)
            return 0
        # the turn again, right before the exec: a pause, a hold, a bump, the hold hook or
        # another program's GPU memory may have landed since the dispatcher picked this card
        nxt, why = pick(p, cards(p), mem)
        if nxt is None or nxt["id"] != job:
            reason = why or (f"{nxt['id']} goes first" if nxt else "held")
            print(f"{WRAPPER_TAG} {job}: no longer due ({reason}), left waiting", flush=True)
            return 0
        # this machine's GPU runs it: no host, whatever an earlier attempt or an older copy of
        # gpujob left on the card
        env = run_env(p, card, job)  # read before the card is taken: the config may break
        card = update(p, job, state="running", started=time.time(), ended=None, exit_code=None,
                      boot_id=boot_id(), pid=os.getpid(), pid_start=proc_start(os.getpid()),
                      pgid=os.getpgid(0), host=None, setup_s=None, wrapper_api=WRAPPER_API,
                      interrupt_requested=False)  # an older gpujob's requeue may leave it set
        _fair_started(p, card)
        lease = broker().claim_card(p, card)
    attempt = len(card["attempts"]) + 1
    print(f"{WRAPPER_TAG} {job} attempt {attempt} start {time.strftime('%F %T')} "
          f"boot {card['boot_id'][:8]} pgid {os.getpgid(0)} nice {os.nice(0)}: "
          f"{' '.join(card['command'])}", flush=True)
    since = Path(card["log"]).stat().st_size  # this attempt's output starts here
    if got:  # a cancel's SIGTERM reached the group before the command started
        code = 128 + got[0]
    else:
        print(f"{WRAPPER_TAG} {job}: broker lease {lease['id']}: need "
              f"{broker().gib(lease['ram_mib'])} GiB, limit {broker().gib(lease['max_mib'])} GiB, "
              f"swap {broker().gib(lease['swap_mib'])} GiB", flush=True)
        try:
            if not runnable(card["command"], card["cwd"], env):
                raise FileNotFoundError(f"no such program, or not executable: {card['command'][0]}")
            child = subprocess.Popen(broker().scope_argv(lease, card["command"]), cwd=card["cwd"],
                                     env=broker().scope_env(env, lease),
                                     stdin=subprocess.DEVNULL, pass_fds=(lock_fd,),
                                     preexec_fn=broker().job_setup(lease))  # its kind's nice, CPUs
        except OSError as e:  # no such program, or not executable: a failure, as a shell says
            print(f"{WRAPPER_TAG} {job}: the command could not start: {e}", flush=True)
            code = 127
        else:
            if got:  # the SIGTERM came while the child was being created
                child.terminate()
            code = child.wait()
            code = code if code >= 0 else 128 - code  # killed by signal n: 128 + n
    stopped = bool(got)  # a stop signal reached the job's group (the wrapper too) before it ended
    # an out-of-memory death: was the job crowded out by other programs' GPU memory, or is it
    # an early one, with the GPU otherwise free (its one automatic rerun)?
    oom = measure(p) if code != 0 and not stopped and _says_oom(card, since) else None
    began = card
    with locked(p):
        card = read_card(p, job)
        result = {"ended": time.time(), "exit_code": code, "last_line": last_line(card),
                  "checkpoint": newest_checkpoint(card)}
        if card["state"] == "running" and card["pid"] == os.getpid():
            crowded = (oom is not None and "error" not in oom
                       and oom["total"] - oom["used"] < lease["vram_mib"]
                       and not card["cancel_requested"]
                       and not job_processes(card, suspects=True))
            lived = result["ended"] - card["started"]
            # an early OOM with the GPU otherwise free: one automatic rerun per card, ever
            early = (not crowded and oom is not None and lived <= early_oom_s()
                     and not card["cancel_requested"] and not card["interrupt_requested"]
                     and not any(a.get("early_oom_rerun") for a in card["attempts"])
                     and not job_processes(card, suspects=True))
            if crowded:  # back to its place in the queue, to start again once its VRAM fits
                why = (f"OOM while {oom['used']} MiB was held by others ({_free(oom)}, it "
                       f"declared {lease['vram_mib']})")
                _fair_stopped(p, card, result["ended"])
                _requeue(p, card, _attempt(card | result, "interrupted", why),
                         f"interrupted ({why})")
                state = f"interrupted ({why}), back in the queue"
            elif early:  # back to its place in the queue, as `requeue --failed` puts it
                why = (f"early OOM {lived:.0f} s after its start; {_free(mem)} at its start, "
                       f"{_free(oom)} after it")
                _fair_stopped(p, card, result["ended"])
                how = _requeue(p, card, _attempt(card | result, "failed", why)
                               | {"early_oom_rerun": True},
                               "requeued automatically, once, after an early OOM")
                state = f"failed ({why}); {how}"
            else:
                # a cancel or an interrupt stopped the job only if its signal came before the
                # job ended; one that lands as the job ends leaves the job's own result, with a
                # note
                cancelled = card["cancel_requested"] and stopped
                interrupted = card["interrupt_requested"] and stopped and not cancelled
                state = ("cancelled" if cancelled else "interrupted" if interrupted
                         else "done" if code == 0 else "failed")
                late = (card["cancel_requested"] or card["interrupt_requested"]) and not stopped
                card = update(p, job, state=state, **result,
                              **({"note": f"{card['note']}; it had ended by then"} if late
                                 else {}))
                _fair_stopped(p, card, card["ended"])
        else:  # settled meanwhile (taken for dead): the result goes to the attempts only
            state = f"ended after the queue settled the card as {card['state']}"
            attempt = {k: began[k] for k in ("started", "boot_id", "pid", "command")} | result
            update(p, job, attempts=[*card["attempts"], attempt | {"note": state}])
    killed = broker().end_card(p, lease, read_card(p, job)["state"], code)
    if killed:
        with locked(p):
            update(p, job, note=killed)
    print(f"{WRAPPER_TAG} {job} {state} exit {code} at {time.strftime('%F %T')}", flush=True)
    if killed:
        print(f"{WRAPPER_TAG} {job}: {killed}", flush=True)
    return code


def _free(mem: dict) -> str:
    """A reading of the GPU (measure()) as the words "N MiB free", or why there is none."""
    return (f"no reading ({mem['error']})" if "error" in mem
            else f"{mem['total'] - mem['used']} MiB free")


def _says_oom(card: dict, since: int) -> bool:
    """Whether the end of this attempt's output (its log from byte `since`) holds an
    out-of-memory error (adapters.oom_marks)."""
    with open(card["log"], "rb") as f:
        size = f.seek(0, os.SEEK_END)
        f.seek(max(since, size - OOM_SCAN_BYTES))
        tail = f.read()
    return any(mark in tail for mark in A.oom_marks())


def kill_group(pgid: int) -> None:
    """SIGTERM the process group, SIGKILL it after KILL_GRACE_S if it is still there."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    end = time.time() + KILL_GRACE_S
    while time.time() < end:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.2)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)


# --- commands on the queue -----------------------------------------------------------------------


def cancel(p: Paths, job: str, kill: bool, why: str = "") -> str:
    """Cancel a waiting job, drop an interrupted one (killing any of its processes still alive),
    or with kill stop a running one (its process group gets SIGTERM, then SIGKILL), even if its
    wrapper is gone."""
    with locked(p):
        card = read_card(p, job)
        if card["state"] in ("waiting", "interrupted"):
            what = ("cancelled while waiting" if card["state"] == "waiting"
                    else "dropped after its interruption")
            if card["state"] == "interrupted":
                sure = job_processes(card)
                doubt = [pid for pid in job_processes(card, suspects=True) if pid not in sure]
                if doubt:
                    raise ValueError(
                        f"{job}: pids {', '.join(map(str, doubt))} in its old process group "
                        f"{card['pgid']} may be its job's, but their environment cannot be read "
                        f"here: nothing dropped or killed. Run `gpujob cancel {job}` "
                        "from a shell; if it refuses there too, check them (ps -o "
                        f"pid,lstart,args -g {card['pgid']}) and stop them first")
                orphans = kill_job(card)
                if orphans:
                    what += f" (its processes {', '.join(map(str, orphans))} killed)"
            update(p, job, state="cancelled", ended=time.time(),
                   note=f"{what}{': ' + why if why else ''}")
            _fair_sync(p)  # a waiting card was never charged; its pool may be idle now
            return what
        if card["state"] != "running":
            raise ValueError(f"{job} is {card['state']}: nothing to cancel")
        if not kill:
            raise ValueError(f"{job} is running: pass --kill to stop it")
        update(p, job, cancel_requested=True,
               note=f"cancelled with --kill{': ' + why if why else ''}")
    sent = wrapper_alive(card) or bool(job_processes(card))
    if sent:
        broker().thaw_card(p, job)
        kill_group(card["pgid"])
    clean(p)  # if the wrapper was killed too, settle the card now
    if sent:
        return "running job killed"
    return f"nothing left to kill (it had ended): {read_card(p, job)['state']}"


def interruptible(card: dict) -> str | None:
    """Why `interrupt` refuses the card, or None when it may stop it."""
    job = card["id"]
    if card["state"] != "running":
        return f"{job} is {card['state']}: only a running job is interrupted"
    if card["host"] is not None:
        return (f"{job} runs on the rented host {card['host']}: interrupt stops only this "
                "machine's GPU's job")
    if card["cancel_requested"]:
        return f"{job} is being cancelled already"
    if card["wrapper_api"] is None:  # its wrapper would record the stopped job as failed
        return (f"{job} started before interrupts existed (an older gpujob runs it): it can "
                "only finish, or be killed (cancel --kill)")
    return None


def interrupt(p: Paths, job: str, why: str) -> str:
    """Stop the job running on this machine's GPU, as `cancel --kill` does (its process group
    gets SIGTERM, then SIGKILL after KILL_GRACE_S), but leave its card interrupted, at its place
    in the queue: `requeue` reruns it, a resumable job from its newest checkpoint. A job that
    ends on its own before the signal keeps its own result. Asked again while the job still
    runs (the first caller died during the grace, say), it sends the signals again. Refused
    (ValueError) when interruptible() says why. Returns what was done."""
    with locked(p):
        card = read_card(p, job)
        refused = interruptible(card)
        if refused is not None:
            raise ValueError(refused)
        again = card["interrupt_requested"]
        if not again:
            update(p, job, interrupt_requested=True,
                   note=f"interrupted {time.strftime('%m-%d %H:%M')} ({why})")
    sent = wrapper_alive(card) or bool(job_processes(card))
    if sent:
        broker().thaw_card(p, job)  # frozen, it would hold SIGTERM back and save nothing
        kill_group(card["pgid"])
    clean(p)  # if the wrapper was killed too, settle the card now
    card = read_card(p, job)
    head = ("interrupt re-sent (it was asked before, and the job still ran); " if again and sent
            else "")
    if card["state"] == "interrupted":
        return f"{head}interrupted; requeue reruns it: {requeue_action(card)}"
    if card["state"] == "running":  # its wrapper got SIGKILL, or writes its own end, just now
        return (f"{head}killed; the queue settles it as interrupted" if sent
                else "it is ending on its own: the queue settles it")
    return f"{head}it ended on its own first: {card['state']}"


def pause(p: Paths, now: bool, who: str, note: str, owner: str | None = None,
          expect: str | None = None) -> str:
    """Pause this machine's GPU (the user's pause file, Paths.paused): no job starts on it until
    `unpause`. now: also interrupt the job it runs (`interrupt`). The file names that job from
    the start, so that an `unpause` after it has stopped requeues it (one before is refused); a
    job that ends on its own, or is cancelled, first leaves the file. Without now that job
    finishes. Refused (ValueError) while a pause is on, except that now upgrades a pause made
    after the current job; and with now, when the running job cannot be interrupted
    (interruptible()). owner: what ends this pause when it ends (lift_ownerless_pause). The broker
    keeps a pause's owner when it calls again; a call with no owner is the user's, which makes the
    pause the user's: it stays until `unpause`, also when it was on already. expect: the only job
    this call may stop; refused (ValueError) if another runs, or none, so that a job nobody judged
    is never stopped. Returns what was done."""
    note = " ".join(note.split())  # one line: the file's next lines are its keys
    mode = "now" if now else "after_job"
    with locked(p):
        info = pause_info(p)
        take = owner is None and info is not None and info["owner"] is not None
        if info is not None and not (now and info["mode"] == "after_job"):
            if take:
                _write_pause(p, info | {"owner": None, "text": f"{info['text']}; kept by {who}"})
                return f"paused already: it no longer ends with {info['owner']}: it stays yours"
            raise ValueError(f"the GPU is paused already: {info['text']}")
        running = next((c for c in cards(p) if c["state"] == "running" and c["host"] is None),
                       None)
        if expect is not None and (running is None or running["id"] != expect):
            raise ValueError(f"{expect} no longer runs on this machine's GPU: nothing stopped")
        if now and running is not None:
            refused = interruptible(running)
            if refused is not None:
                if take:
                    _write_pause(p, info | {"owner": None,
                                            "text": f"{info['text']}; kept by {who}"})
                raise ValueError(f"{refused}: " + ("the pause stays after it" if info is not None
                                                   else "pause after it instead")
                                 + (", and it stays yours" if take else ""))
        stamp = time.strftime("%Y-%m-%d %H:%M")
        if info is None:
            how = "now" if now else "after the current job"
            # since, to full precision: lock 3 below tells this pause from a later one by it
            info = {"text": f"user: paused {stamp} from {who}, {how}{': ' + note if note else ''}",
                    "since": time.time(), "owner": owner}
        else:
            info["text"] += f"; now from {who} {stamp}{': ' + note if note else ''}"
            if owner is None:
                info["owner"] = None
        info |= {"mode": mode, "interrupted": running["id"] if now and running else None}
        _write_pause(p, info)
    if running is None:
        return "paused: nothing runs on this machine's GPU"
    if not now:
        return f"paused: {running['id']} runs on to its end, then nothing starts"
    try:
        done = interrupt(p, running["id"], f"the user paused the GPU from {who}")
    except ValueError as e:  # it ended, or was cancelled, since the pause was written
        done = f"was not interrupted: {e}"
    with locked(p):
        card = read_card(p, running["id"])
        current = pause_info(p)
        same = current is not None and current["since"] == info["since"]
        stopped = card["state"] == "interrupted" or (  # running: killed, being settled
            card["state"] == "running" and card["interrupt_requested"]
            and not card["cancel_requested"])
        if same and not stopped:  # it ended, or is being cancelled: nothing for unpause to requeue
            _write_pause(p, current | {"interrupted": None})
    if same:
        return f"paused; {card['id']} {done}" + ("; unpause requeues it" if stopped else "")
    if stopped:
        return (f"paused; {card['id']} {done}; the pause was lifted meanwhile: requeue it "
                f"(gpujob requeue {card['id']})")
    return f"paused; {card['id']} {done}; the pause was lifted meanwhile"


def _write_pause(p: Paths, info: dict) -> None:
    """Write the user's pause file from pause_info()'s fields (call under the queue lock)."""
    text = f"{info['text']}\nmode: {info['mode']}\nsince: {info['since']!r}\n"  # exact
    if info["interrupted"] is not None:
        text += f"interrupted: {info['interrupted']}\n"
    if info["owner"] is not None:
        text += f"owner: {info['owner']}\n"
    write_atomic(p.paused, text.encode())


def unpause(p: Paths, only: dict | None = None) -> str:
    """Lift the user's pause: requeue the job that `pause` interrupted (the one the file names,
    no other), then delete the file. A job already requeued (its agent may have done it), ended
    otherwise, or gone from the queue is left as it is. Refused (ValueError) while no pause is
    on, or while this machine's GPU's job is still being interrupted (unpause_refused). only: a
    pause_info(): lift that pause, unchanged, or refuse. Starts a dispatcher if none runs. Returns
    what was done."""
    with locked(p):
        info = pause_info(p)
        if info is None:
            raise ValueError("the GPU is not paused")
        if only is not None and (info["since"], info["owner"]) != (only["since"], only["owner"]):
            raise ValueError("the pause changed meanwhile")
        job = info["interrupted"]
        busy = unpause_refused(cards(p), info)
        if busy is not None:
            raise ValueError(busy)
        if job is None:
            done = "resumed"
        elif not card_path(p, job).exists():  # a hand edit: nothing to requeue
            done = f"resumed: {job}, which the pause named, is not in the queue: nothing requeued"
        else:
            card = read_card(p, job)
            if card["state"] == "interrupted":
                _no_leftovers(card)
                done = (f"resumed: {job} "
                        + _requeue(p, card, _attempt(card, "interrupted", card["note"]),
                                   "requeued"))
            elif card["state"] in ("waiting", "running"):
                done = f"resumed: {job} already requeued"
            else:
                done = f"resumed: {job} is {card['state']}, left as it is"
        p.paused.unlink()
    started = ensure_dispatcher(p)
    return done + ("; started a dispatcher" if started else "")


def unpause_refused(all_cards: list[dict], info: dict) -> str | None:
    """Why `unpause` refuses to lift the pause `info` (pause_info) now, or None: this machine's
    GPU's job is still being interrupted (one asked to stop, or the one the pause names while it
    still runs here: no job starts here during a pause, so that one is the pause's own, not
    stopped yet)."""
    busy = [c["id"] for c in all_cards if c["state"] == "running" and c["host"] is None
            and (c["interrupt_requested"] or c["id"] == info["interrupted"])]
    if not busy:
        return None
    return (f"{busy[0]} is still being interrupted: unpause once it has stopped (to send its "
            f"signals again: gpujob interrupt {busy[0]})")


def bump(p: Paths, job: str) -> dict:
    """Move a waiting job to the front of its pool's queue (behind a running job): it leaves the
    fair turns and goes first in the head's effective class, after the cards bumped before it.
    Its prio rises as far as that takes, within PRIOS: a card of a project whose tier is below
    the head's may stay a class behind it (its project's tier, not a bump, changes that)."""
    with locked(p):
        all_cards = cards(p)
        card = next((c for c in all_cards if c["id"] == job), None)
        if card is None:
            raise KeyError(f"no job {job!r}")
        if card["state"] != "waiting":
            raise ValueError(f"{job} is {card['state']}: only a waiting job can be bumped")
        if is_held(card):
            raise ValueError(f"{job} is held ({held_by(card)}): release it first "
                             "(gpujob release)")
        order = [c for c in waiting_order(p, all_cards) if pool(c) == pool(card)]
        table = projects.read(p)
        head = order[0]
        prio = max(card["prio"], min(max(PRIOS), eff_prio(head, table)
                                     - projects.tier(None, card["project"], table)))
        return update(p, job, prio=prio, order=card["order"] if card["bumped"] else time.time(),
                      bumped=True, note=f"bumped {time.strftime('%H:%M')}")


def hold(p: Paths, job: str, who: str) -> str:
    """Keep a waiting job from starting (it keeps its place); `release` lifts the hold."""
    with locked(p):
        card = read_card(p, job)
        if card["state"] != "waiting":
            raise ValueError(f"{job} is {card['state']}: only a waiting job can be held")
        if card["on_hold"]:
            raise ValueError(f"{job} is on hold already")
        note = f"on hold since {time.strftime('%m-%d %H:%M')} ({who})"
        update(p, job, on_hold=True, note=note)
        _fair_sync(p)
    return note


def release(p: Paths, job: str, who: str) -> str:
    """Lift a job's hold, or release a job held since a reboot (as `controlroom resume` does). An
    interrupted job is requeued (`requeue`)."""
    with locked(p):
        card = read_card(p, job)
        if card["state"] == "waiting" and card["on_hold"]:
            note = f"released {time.strftime('%m-%d %H:%M')} ({who})"
            update(p, job, on_hold=False, note=note)
            if card["boot_id"] == boot_id():
                _fair_sync(p)
                return note
    return requeue(p, job)


def set_lane(p: Paths, job: str, lane: str | None, who: str) -> str:
    """Set the lane of a waiting job, held or not (None: no lane), so another GPU may run it.
    Returns the text it adds to the card's note: "lane <new> (was <old>) <time> (<who>)". A card
    that changes pool (pool()) waits in the new pool's order, its project and agent there raised
    as newcomers if they had nothing active in it. Refused (ValueError) for a running or
    finished job, for the lane the card has, and for a bad lane. A card that this machine's GPU
    now runs needs a dispatcher (ensure_dispatcher)."""
    check_lane(lane)
    with locked(p):
        card = read_card(p, job)
        if card["state"] != "waiting":
            raise ValueError(f"{job} is {card['state']}: only a waiting or held job's lane "
                             "changes")
        if card["lane"] == lane:
            raise ValueError(f"{job} has lane {lane or 'none'} already")
        added = (f"lane {lane or 'none'} (was {card['lane'] or 'none'}) "
                 f"{time.strftime('%m-%d %H:%M')} ({who})")
        fields = {"lane": lane, "note": f"{card['note']}; {added}" if card["note"] else added}
        update(p, job, **fields)
        _fair_sync(p)
    return added


def limits(p: Paths, job: str, changes: dict) -> str:
    """Change what a waiting or interrupted card declares to the broker (a running job's limits
    change with `broker limit`); returns its limits."""
    with locked(p):
        card = read_card(p, job)
        new = card | {k: v for k, v in changes.items() if v is not None}
        numbers = broker().card_limits(new)
        if any(v is not None for v in changes.values()):
            if card["state"] not in ("waiting", "interrupted"):
                raise ValueError(f"{job} is {card['state']}: only a waiting or interrupted card's "
                                 "limits change here (a running one: `broker limit`)")
            broker().check_limits(numbers)
            broker().check_fit(p, numbers)
            said = broker().unfit_cards(p, [card]).get(job)
            freed = said is not None and said == card["note"]
            update(p, job, **{k: new[k] for k in LIMIT_FIELDS},
                   **({"note": "its need was lowered, so it can start"} if freed else {}))
    return (f"need {broker().gib(numbers['ram_mib'])} GiB, limit "
            f"{broker().gib(numbers['max_mib'])} GiB, swap {broker().gib(numbers['swap_mib'])} "
            f"GiB, {numbers['cpus']} CPU threads")


def requeue_action(card: dict) -> str:
    """What `requeue` will do with an interrupted card."""
    if card["resumable"]:
        return "rerun with --resume appended (it restarts from its saved state, or fresh)"
    if card["run_dir"] is not None and Path(card["run_dir"]).exists():
        return f"rerun from scratch after renaming {card['run_dir']} to .interrupted-<time>"
    if card["run_dir"] is not None:
        return f"rerun from scratch (its run dir {card['run_dir']} does not exist)"
    return "rerun from scratch (no run dir on the card: outputs are overwritten in place)"


def requeue(p: Paths, job: str) -> str:
    """Put an interrupted job back at its old place in the queue, or release a waiting job held
    from an earlier boot; returns what was done (also the card's note)."""
    with locked(p):
        card = read_card(p, job)
        if card["state"] == "waiting" and card["boot_id"] != boot_id():
            note = f"released after the reboot {time.strftime('%Y-%m-%d %H:%M')}"
            update(p, job, boot_id=boot_id(), note=note)
            return note
        if card["state"] != "interrupted":
            more = " (a failed one: `requeue --failed`)" if card["state"] == "failed" else ""
            raise ValueError(f"{job} is {card['state']}: only an interrupted or held job "
                             f"requeues{more}")
        _no_leftovers(card)
        return _requeue(p, card, _attempt(card, "interrupted", card["note"]), "requeued")


def requeue_failed(p: Paths, job: str, agent: str) -> str:
    """Rerun a failed job, as `requeue` reruns an interrupted one: the same command, cwd, env
    and estimate, at its old place in the queue, still its agent's. Only its agent or the
    orchestrator asks for it. Its old log is kept as <log>.<attempt>, so the rerun starts a
    fresh one. Returns what was done (also the card's note)."""
    with locked(p):
        card = read_card(p, job)
        if card["state"] != "failed":
            raise ValueError(f"{job} is {card['state']}: --failed requeues only a failed job")
        if agent not in (card["agent"], ORCHESTRATOR):
            raise ValueError(f"{job} is {card['agent']}'s job: only {card['agent']} or the "
                             f"orchestrator (--agent {ORCHESTRATOR}) requeues it")
        _no_leftovers(card)
        attempt = _attempt(card, "failed", card["note"])
        log = Path(card["log"])
        if log.exists():
            kept = log.with_name(f"{log.name}.{len(card['attempts']) + 1}")
            if kept.exists():
                raise ValueError(f"{kept} exists: keeping {log} there would overwrite it")
            os.rename(log, kept)
            attempt["log"] = str(kept)
        return _requeue(p, card, attempt, f"requeued by {agent} after it failed")


def _no_leftovers(card: dict) -> None:
    """Refuse to rerun a job whose processes still live, or may (job_processes' suspects): it
    would run twice."""
    alive_now = job_processes(card, suspects=True)
    if alive_now:
        raise ValueError(f"{card['id']}: its job still runs (pids "
                         f"{', '.join(map(str, alive_now))}); requeue it once they are gone")


def _attempt(card: dict, state: str, note: str) -> dict:
    """The record of a run that ended, for the card's attempts. The wrapper adds
    early_oom_rerun (True) to the attempt it requeued for its early OOM (run_job)."""
    kept = ("started", "setup_s", "ended", "boot_id", "pid", "exit_code", "last_line",
            "checkpoint", "command", "host")
    return {k: card[k] for k in kept} | {"state": state, "note": note}


def _requeue(p: Paths, card: dict, attempt: dict, what: str) -> str:
    """Put a card back at its old place in the queue for a rerun (call under the queue lock);
    `attempt`, the run that ended, joins its attempts. A resumable job reruns with --resume
    appended, any other from scratch after its run dir is renamed <run_dir>.<state>-<time>
    (the attempt's state). Its place: first among its agent's waiting cards (a requeued card goes
    before the agent's others: _fair_turns). Its lane stays; the host it ran on goes with the
    attempt. Returns the card's new note."""
    job = card["id"]
    command = card["command"]
    if card["resumable"]:
        command = command if "--resume" in command else [*command, "--resume"]
        how = "rerun with --resume"
    elif card["run_dir"] is not None and Path(card["run_dir"]).exists():
        check_run_dir(p, card["run_dir"], card["cwd"])
        old = f"{card['run_dir']}.{attempt['state']}-{time.strftime('%Y%m%d-%H%M%S')}"
        os.rename(card["run_dir"], old)
        how = f"fresh rerun; the old run dir is {old}"
    elif card["run_dir"] is not None:
        how = f"fresh rerun (its run dir {card['run_dir']} does not exist)"
    else:
        how = "fresh rerun (no run dir on the card: outputs are overwritten in place)"
    note = f"{what} {time.strftime('%Y-%m-%d %H:%M')}: {how}"
    update(p, job, state="waiting", command=command, boot_id=boot_id(), started=None,
           ended=None, pid=None, pid_start=None, pgid=None, exit_code=None,
           cancel_requested=False, interrupt_requested=False, wrapper_api=None,
           attempts=[*card["attempts"], attempt], note=note, host=None, setup_s=None)
    _fair_sync(p)
    return note


def note(p: Paths, agent: str, text: str, project: str | None = None) -> None:
    """An agent's status line on the page, for one project (projects.resolve: given, else
    $CONTROLROOM_PROJECT, else the working directory's): the latest per (project, agent), in
    <state>/queue/notes/<agent>@<project>.json, plus a history in notes.jsonl."""
    project = projects.resolve(project, os.getcwd())
    projects.ensure(p, project)
    with locked(p):
        p.notes.mkdir(parents=True, exist_ok=True)
        row = {"project": project, "agent": agent, "text": text, "time": time.time()}
        write_json(p.notes / f"{slug(agent)}@{project}.json", row)
        with open(p.queue / "notes.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")


def notes(p: Paths) -> list[dict]:
    if not p.notes.exists():
        return []
    rows = [json.loads(f.read_text()) for f in p.notes.glob("*.json")]
    return sorted(rows, key=lambda r: -r["time"])


# --- progress and the lock's legacy users --------------------------------------------------------


def progress(card: dict, now: float | None = None) -> dict:
    """{step, total, frac, rate (steps/s), eta_s, source}: from the job's metrics.jsonl when it
    has one, else elapsed against the estimate."""
    now = time.time() if now is None else now
    out = {"step": None, "total": card["total_steps"], "frac": None, "rate": None,
           "eta_s": None, "source": "estimate"}
    if card["state"] != "running" or card["started"] is None:
        return out
    pf = card["progress_file"]
    if pf and Path(pf).exists():
        rows = []
        for line in _tail_lines(Path(pf)):
            with contextlib.suppress(json.JSONDecodeError):  # a line still being written
                row = json.loads(line)
                if isinstance(row, dict) and isinstance(row.get("step"), int | float):
                    rows.append(row)
        if rows:
            step = max(r["step"] for r in rows)
            rate = next((r["steps_per_s"] for r in reversed(rows) if r.get("steps_per_s")), None)
            if rate is None:
                timed = [r for r in rows if isinstance(r.get("wall_s"), int | float)]
                if len(timed) >= 2 and timed[-1]["wall_s"] > timed[0]["wall_s"]:
                    rate = (timed[-1]["step"] - timed[0]["step"]) / (
                        timed[-1]["wall_s"] - timed[0]["wall_s"])
            total = card["total_steps"]
            out.update(step=step, frac=min(1.0, step / total), rate=rate,
                       eta_s=(total - step) / rate if rate else None, source="metrics")
            return out
    elapsed = now - card["started"]
    est = card["est_min"] * 60
    out.update(frac=min(1.0, elapsed / est), eta_s=max(0.0, est - elapsed))
    return out


def _lock_key(path: Path) -> str:
    """How /proc/locks names the file: MAJOR:MINOR (hex) : inode."""
    st = os.stat(path)
    return f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"


def lock_users(p: Paths) -> list[dict]:
    """Processes holding or blocked on the GPU lock. Waiters come from /proc/locks. Holders
    are the processes with an open descriptor that carries the lock (fdinfo `lock:`): the
    process that took a flock may be gone while its children hold the inherited descriptor,
    and /proc/locks still names the dead pid."""
    if not p.gpu_lock.exists():
        return []
    key = _lock_key(p.gpu_lock)
    waiters = set()
    for line in Path("/proc/locks").read_text().splitlines():
        tok = line.split()
        if tok[1] == "->" and tok[6] == key:
            waiters.add(int(tok[5]))
    target = str(p.gpu_lock.resolve())
    holders = set()
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            fds = list((d / "fd").iterdir())
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            continue  # another user's process, or one that just exited
        for fd in fds:
            try:
                if os.readlink(fd) != target:
                    continue
                info = (d / "fdinfo" / fd.name).read_text()
            except (FileNotFoundError, ProcessLookupError):
                continue  # closed or exited during the scan
            except PermissionError:
                break  # a process we may list but not inspect (not dumpable): not ours
            if any(ln.startswith("lock:") and f" {key} " in f"{ln} " and "->" not in ln
                   for ln in info.splitlines()):
                holders.add(int(d.name))
    users = []
    for pid in sorted(holders | waiters):
        start = proc_start(pid)
        if start is None:
            continue
        users.append({"pid": pid, "role": "holder" if pid in holders else "waiter",
                      "cmdline": cmdline(pid), "start": start, "pgid": _pgid(pid)})
    return users


def _pgid(pid: int) -> int | None:
    try:
        return os.getpgid(pid)
    except ProcessLookupError:
        return None


def legacy(p: Paths, all_cards: list[dict], disp: dict | None) -> list[dict]:
    """Lock users that are not the queue's: neither the dispatcher nor in a running job's
    process group (the wrapper and the job hold the dispatcher's descriptor)."""
    groups = {c["pgid"] for c in all_cards if c["state"] == "running"}
    ours = {disp["pid"]} if disp is not None else set()
    return [u for u in lock_users(p) if u["pid"] not in ours and u["pgid"] not in groups]


def snapshot(p: Paths, recent: int = 12) -> dict:
    """Everything the status page shows, as JSON-ready data (no job environments). Every card
    carries its lane, host and pool. "running" holds this machine's job (host None) and the
    rented hosts' jobs. "waiting" is waiting_order(): this machine's pool, then the rented
    hosts'; "pools" counts each pool's waiting cards and minutes, and "queued_min" all of them.
    "next" and "holding" are about this machine's GPU ("holding": why its head waits, the
    config's trouble included). Each waiting card carries eff_prio and project_hold, each held one
    held_by; "fair" is fair.json's usages (read_fair), "notes" the notes (project, agent, text,
    time)."""
    clean(p)
    all_cards = cards(p)
    now = time.time()
    disp = dispatcher_info(p)
    nxt, why = pick(p, all_cards, published_gpu(p))
    waiting = waiting_order(p, all_cards)
    table = projects.read(p)
    finished = sorted((c for c in all_cards if c["state"] not in ("waiting", "running")),
                      key=lambda c: -(c["ended"] or 0))[:recent]
    return {
        "time": now,
        "boot": {"id": boot_id(), "time": boot_time()},
        "dispatcher": disp,
        "next": None if nxt is None else nxt["id"],
        "holding": why,
        "paused": paused_text(p),
        "pause": pause_info(p),
        "flags": {"paused": flag(p.paused)},
        "running": [public(c) | {"progress": progress(c, now)}
                    for c in all_cards if c["state"] == "running"],
        "waiting": [public(c) | {"eff_prio": eff_prio(c, table),
                                 "project_hold": project_hold(c, table)} for c in waiting],
        "queued_min": sum(c["est_min"] for c in waiting),
        "pools": {which: {"waiting": len(mine), "queued_min": sum(c["est_min"] for c in mine)}
                  for which in POOLS for mine in [[c for c in waiting if pool(c) == which]]},
        "held": [public(c) | {"held_by": held_by(c)} for c in all_cards if is_held(c)],
        "interrupted": [public(c) for c in all_cards if c["state"] == "interrupted"],
        "legacy": legacy(p, all_cards, disp),
        "fair": read_fair(p),
        "recent": [public(c) for c in finished],
        "notes": notes(p),
    }


# --- the command line ----------------------------------------------------------------------------


def _ago(t: float | None, now: float) -> str:
    if t is None:
        return "-"
    s = int(now - t)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def _clock(t: float) -> str:
    return time.strftime("%m-%d %H:%M", time.localtime(t))


def _eta(prog: dict) -> str:
    parts = []
    if prog["step"] is not None:
        parts.append(f"step {prog['step']}/{prog['total']}")
    if prog["frac"] is not None:
        parts.append(f"{100 * prog['frac']:.0f}%")
    if prog["rate"]:
        parts.append(f"{prog['rate']:.2f} it/s")
    if prog["eta_s"] is not None:
        parts.append(f"ETA {prog['eta_s'] / 60:.0f} min ({prog['source']})")
    return ", ".join(parts)


def format_status(s: dict) -> str:
    now = s["time"]
    lines = [f"boot: {_clock(s['boot']['time'])} (id {s['boot']['id'][:8]})"]
    pz = s["pause"]
    if pz is None:
        lines.append("pause: no")
    else:
        how = {"now": "now", "after_job": "after the current job", None: "by hand"}[pz["mode"]]
        lines.append(f"pause: YES since {_clock(pz['since'])} ({how}): {pz['text'][:100]}"
                     + (f"; {pz['interrupted']} interrupted, unpause requeues it"
                        if pz["interrupted"] else "") + " (gpujob unpause lifts it)")
    d = s["dispatcher"]
    if d is None:
        lines.append("dispatcher: none")
    elif d["trouble"]:  # it starts nothing new, whether a job waits or not
        lines.append(f"dispatcher: pid {d['pid']}, starts nothing new: {d['trouble']}")
    else:
        lines.append(f"dispatcher: pid {d['pid']}, {d['status']}")
    for c in s["running"]:
        where = "GPU" if c["host"] is None else f"remote {c['host']}"
        lines.append(f"{where}: {c['id']} ({c['project']}/{c['agent']}) running "
                     f"{_ago(c['started'], now)}; "
                     f"{_eta(c['progress'])}")
    for u in s["legacy"]:
        lines.append(f"legacy lock {u['role']}: pid {u['pid']} {u['cmdline'][:110]}")
    if (not any(c["host"] is None for c in s["running"])
            and not any(u["role"] == "holder" for u in s["legacy"])):
        lines.append("GPU: no job")
    here, hosts = s["pools"]["local"], s["pools"]["remote"]
    lines.append(f"queue: {here['waiting']} waiting for this machine's GPU, "
                 f"{here['queued_min'] / 60:.1f} h estimated"
                 + (f"; holding: {s['holding']}" if s["holding"] else ""))
    if here["waiting"] and d is None:
        lines.append("  no dispatcher runs: start one with `gpujob dispatch`")
    for which in POOLS:
        if which == "remote" and hosts["waiting"]:
            lines.append(f"rented hosts: {hosts['waiting']} waiting, "
                         f"{hosts['queued_min'] / 60:.1f} h estimated, for a rented host's worker "
                         "(docs/REMOTE_LANE.md)")
        for i, c in enumerate((c for c in s["waiting"] if c["pool"] == which), 1):
            lines.append(f"  {i}. {c['id']} ({c['project']}) prio {c['prio']}"
                         + (f" (class {c['eff_prio']})" if c["eff_prio"] != c["prio"] else "")
                         + f" est {c['est_min']:g} min, waited {_ago(c['submitted'], now)}"
                         + (f", lane {c['lane']}" if c["lane"] else "")
                         + (f"; {c['project_hold']}" if c["project_hold"] else ""))
    for c in s["held"]:
        why = ("on hold (gpujob release)" if held_by(c) == "hold"
               else "held from before the reboot (controlroom resume)")
        lines.append(f"{why}: {c['id']}" + (f", lane {c['lane']}" if c["lane"] else ""))
    for c in s["interrupted"]:
        lines.append(f"interrupted: {c['id']} {_clock(c['ended'])}; last line: "
                     f"{(c['last_line'] or '-')[:80]} (controlroom resume or gpujob requeue)")
    for n in s["notes"]:
        lines.append(f"note {n['project']}/{n['agent']} ({_ago(n['time'], now)} ago): "
                     f"{n['text'][:120]}")
    return "\n".join(lines)


def format_list(all_cards: list[dict]) -> str:
    """One row per card. The lane column: the card's lane, and @host when a rented host runs
    or ran it."""
    rows = [f"{'id':<40} {'project':<14} {'state':<12} {'prio':>4} {'est':>6} {'exit':>5}  "
            f"{'lane':<14} note"]
    for c in all_cards:
        code = "" if c["exit_code"] is None else str(c["exit_code"])
        state = f"held:{held_by(c)}" if is_held(c) else c["state"]
        lane = (c["lane"] or "") + ("" if c["host"] is None else f"@{c['host']}")
        rows.append(f"{c['id']:<40} {c['project']:<14} {state:<12} {c['prio']:>4} "
                    f"{c['est_min']:>6g} {code:>5}  {lane:<14} {c['note'][:60]}")
    return "\n".join(rows)


def job_id(p: Paths, ref: str) -> str:
    """The job a command line names: its id, or its number (its ticket, the id's leading digits:
    00118 or 118). Exits with a message when no card has it, or when the number names more than
    one card (a ticket drawn twice: only a lost <state>/queue/.ticket would do it)."""
    ids = [f.stem for f in p.queue.glob("[0-9]*.json")]
    if ref in ids:
        return ref
    if re.fullmatch(r"[0-9]+", ref):  # compared as digits: int() refuses 4301 digits and more
        found = sorted(i for i in ids if i.split("-", 1)[0].lstrip("0") == ref.lstrip("0"))
        if len(found) > 1:
            raise SystemExit(f"gpujob: number {ref} names {len(found)} cards in {p.queue} "
                             f"({', '.join(f'{i}.json' for i in found)}): give the full id")
        if found:
            return found[0]
    raise SystemExit(f"gpujob: no job {ref[:60]!r}{'...' if len(ref) > 60 else ''} in "
                     f"{p.queue} (give its id, or its number: 00118 or 118)")


USAGE = """gpujob: the shared GPU job queue (docs/REFERENCE.md)
  gpujob submit [--agent A] [--project P] --name N --est-min M [--prio 0|1|2] [--log PATH]
                [--progress-file runs/x/metrics.jsonl --total-steps S] [--run-dir DIR]
                [--resumable] [--vram-mib N] [--lane local|remote|remote:TAG]
                [--ram-gib N] [--max-gib N] [--swap-gib N] [--cpus N]
                [--detach] -- COMMAND...
  gpujob wait ID               wait for a job; exit with its code
  gpujob status [--json]       the GPU, the queue in run order, held/interrupted jobs, notes
  gpujob list [--all]          cards (waiting and running; --all: every card)
  gpujob cancel ID [--kill]    a waiting or interrupted job; --kill also stops a running one
  gpujob bump ID               move a waiting job to the front of the queue
  gpujob requeue ID            rerun an interrupted job (or release one held since a reboot)
  gpujob requeue --failed ID --agent A   rerun a failed job (A: its agent, or orchestrator)
  gpujob limits ID [--ram-gib N] [--max-gib N] [--swap-gib N] [--cpus N]
                               what a waiting or interrupted card declares to the broker
  gpujob hold ID / release ID  keep a waiting job from starting / let it run again
  gpujob interrupt ID          stop the job this machine's GPU runs; it waits for requeue
  gpujob pause [--now] [--note TEXT]   pause this machine's GPU after its job (--now: interrupt
                               the job; unpause requeues it)
  gpujob unpause               lift the pause, requeueing the job it interrupted
  gpujob lane ID LANE|none     set a waiting job's lane: local, remote, remote:TAG
                               (docs/REMOTE_LANE.md)
  gpujob note [--agent A] [--project P] TEXT   your status line on the page
  gpujob dispatch              run the queue (submit starts one; you rarely need this)
ID: a job's id, or its number (the id's leading digits: 00118 or 118). --agent: by default
$CONTROLROOM_AGENT (one is needed); --project: $CONTROLROOM_PROJECT, else the directory's.
exit codes of submit and wait: the job's own; 75 interrupted (requeue it); 125 cancelled before
it ran; 126 not started; 128+n submit got signal n (SIGINT cancelled the job)."""


def _limit_options(ap) -> None:
    ap.add_argument("--ram-gib", type=float, help="peak memory need (docs/REFERENCE.md)")
    ap.add_argument("--max-gib", type=float, help="memory limit; default 1.5 x need")
    ap.add_argument("--swap-gib", type=float, help="swap allowance; default need / 2")
    ap.add_argument("--cpus", type=int, help="CPU threads it wants")


def _limit_values(a) -> dict:
    mib = {k: None if v is None else int(v * 1024)
           for k, v in (("ram_mib", a.ram_gib), ("max_mib", a.max_gib), ("swap_mib", a.swap_gib))}
    return mib | {"cpus": a.cpus}


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        return 0
    p = default_paths()
    cmd, rest = argv[0], argv[1:]
    if cmd == "dispatch":  # the dispatcher's own failures keep their tracebacks, in its log
        return dispatch(p)
    try:
        return _command(p, cmd, rest)
    except ValueError as e:  # a refusal (a held job's bump, a bad lane, a project name): said
        print(f"gpujob {cmd}: {e}", file=sys.stderr)
        return 1


def _command(p: Paths, cmd: str, rest: list[str]) -> int:
    import argparse

    if cmd == "submit":
        if "--" not in rest:
            raise SystemExit("gpujob submit: put the command after --")
        cut = rest.index("--")
        ap = argparse.ArgumentParser(prog="gpujob submit")
        ap.add_argument("--agent", help="default: $CONTROLROOM_AGENT; one of them is required")
        ap.add_argument("--project", help="default: $CONTROLROOM_PROJECT, else the directory's")
        ap.add_argument("--name", required=True)
        ap.add_argument("--est-min", type=float, required=True)
        ap.add_argument("--prio", type=int, default=1, choices=PRIOS)
        ap.add_argument("--log")
        ap.add_argument("--progress-file")
        ap.add_argument("--total-steps", type=int)
        ap.add_argument("--run-dir")
        ap.add_argument("--resumable", action="store_true")
        ap.add_argument("--vram-mib", "--min-free-mib", dest="min_free_mib", type=int,
                        help="the VRAM it needs (default: the card kind's)")
        ap.add_argument("--lane",
                        help="local, remote or remote:<host or GPU tag> (docs/REMOTE_LANE.md)")
        ap.add_argument("--detach", action="store_true")
        _limit_options(ap)
        a = ap.parse_args(rest[:cut])
        agent = projects.agent(a.agent)
        if agent is None:
            ap.error("say who submits: --agent A, or $CONTROLROOM_AGENT")
        return submit(p, agent, a.name, rest[cut + 1 :], est_min=a.est_min, prio=a.prio,
                      log=a.log, progress_file=a.progress_file, total_steps=a.total_steps,
                      run_dir=a.run_dir, resumable=a.resumable, min_free_mib=a.min_free_mib,
                      lane=a.lane, limits=_limit_values(a), detach=a.detach,
                      project=a.project)
    ap = argparse.ArgumentParser(prog=f"gpujob {cmd}")
    if cmd == "wait":
        ap.add_argument("id")
        return wait(p, job_id(p, ap.parse_args(rest).id), owner=False)
    if cmd == "status":
        ap.add_argument("--json", action="store_true")
        a = ap.parse_args(rest)
        s = snapshot(p)
        print(json.dumps(s, indent=1) if a.json else format_status(s))
    elif cmd == "list":
        ap.add_argument("--all", action="store_true")
        a = ap.parse_args(rest)
        clean(p)
        shown = [public(c) for c in cards(p) if a.all or c["state"] in ("waiting", "running")]
        print(format_list(shown))
    elif cmd == "cancel":
        ap.add_argument("id")
        ap.add_argument("--kill", action="store_true")
        a = ap.parse_args(rest)
        job = job_id(p, a.id)
        print(f"gpujob: {job}: {cancel(p, job, a.kill)}")
    elif cmd == "bump":
        ap.add_argument("id")
        job = job_id(p, ap.parse_args(rest).id)
        card = bump(p, job)
        print(f"gpujob: {job} is next (prio {card['prio']})")
    elif cmd in ("requeue", "release"):
        ap.add_argument("id")
        if cmd == "requeue":
            ap.add_argument("--failed", action="store_true")
            ap.add_argument("--agent")
        a = ap.parse_args(rest)
        job = job_id(p, a.id)
        if cmd == "release":
            done = release(p, job, "gpujob release")
        elif a.failed:
            if a.agent is None:
                raise SystemExit("gpujob requeue --failed: say who asks: --agent <the card's "
                                 f"agent> or --agent {ORCHESTRATOR}")
            done = requeue_failed(p, job, a.agent)
        else:
            done = requeue(p, job)
        print(f"gpujob: {job}: {done}")
        if runs_here(read_card(p, job)) and ensure_dispatcher(p):
            print("gpujob: started a dispatcher")
    elif cmd == "hold":
        ap.add_argument("id")
        job = job_id(p, ap.parse_args(rest).id)
        print(f"gpujob: {job}: {hold(p, job, 'gpujob hold')}")
    elif cmd == "interrupt":
        ap.add_argument("id")
        job = job_id(p, ap.parse_args(rest).id)
        print(f"gpujob: {job}: {interrupt(p, job, 'gpujob interrupt')}")
    elif cmd == "pause":
        ap.add_argument("--now", action="store_true")
        ap.add_argument("--note", default="")
        a = ap.parse_args(rest)
        print(f"gpujob: {pause(p, a.now, 'the command line', a.note)}")
    elif cmd == "unpause":
        ap.parse_args(rest)
        print(f"gpujob: {unpause(p)}")
    elif cmd == "lane":
        ap.add_argument("id")
        ap.add_argument("lane", help="local, remote, remote:<host or GPU tag>, or none")
        a = ap.parse_args(rest)
        job = job_id(p, a.id)
        lane = None if a.lane == "none" else a.lane
        print(f"gpujob: {job}: {set_lane(p, job, lane, 'gpujob lane')}")
        card = read_card(p, job)
        if runs_here(card) and not is_held(card) and ensure_dispatcher(p):
            print("gpujob: started a dispatcher")
    elif cmd == "limits":
        ap.add_argument("id")
        _limit_options(ap)
        a = ap.parse_args(rest)
        job = job_id(p, a.id)
        print(f"gpujob: {job}: {limits(p, job, _limit_values(a))}")
    elif cmd == "note":
        ap.add_argument("--agent", help="default: $CONTROLROOM_AGENT; one of them is required")
        ap.add_argument("--project", help="default: $CONTROLROOM_PROJECT, else the directory's")
        ap.add_argument("text")
        a = ap.parse_args(rest)
        agent = projects.agent(a.agent)
        if agent is None:
            ap.error("say whose note it is: --agent A, or $CONTROLROOM_AGENT")
        note(p, agent, a.text, a.project)
    else:
        print(USAGE, file=sys.stderr)
        return 2
    return 0
