"""The machine's resource broker (docs/REFERENCE.md): one source of truth for RAM, CPU, VRAM and
the GPU on a PC that several projects and the user's games share. A job states what it needs; the
broker admits it or queues it with a reason, runs it in a cgroup scope whose limits the kernel
enforces, and frees everything when its owner goes. Nothing of it starts at boot.

Who does what:
  * `broker run` waits in the line, runs the command in its own scope under the slice
    (adapters.slice_name: the config's), and stays outside the scope as a small supervisor. The
    queue's wrapper does the same for a card (claim_card, scope_argv, end_card), so a card is a
    lease like any other job.
  * A lease is one file in <state>/broker/leases/, its state waiting or running. It ends with its
    owner: the supervisor gone and the scope empty, an --owner-pid gone, a TTL passed, or a reboot.
    settle() ends dead leases: every broker call, every queue clean() and the guard run it, and
    queue.lift_ownerless_pause then lifts a pause whose lease is gone, so no pause outlives its
    owner.
  * The guard (`broker guard`, a transient user unit started on demand, gone when idle) reads
    MemAvailable every second, stops a job at 97 % of its MemoryMax, and sheds jobs below the soft
    and hard lines. It never stops a card that cannot resume: it warns instead. The kernel's limits
    hold without it; the machine's floor needs it.
  * systemd may be slow or refuse. A job's end, the guard and the dispatcher go on regardless:
    every call to it goes through adapters (systemctl, unit_result), and only Failed comes out.
  * What a job is comes from its kind (config.kinds(): the table plus the config file's rows), and
    whose it is from its project and agent (projects). The line is review(): RAM, CPU, the GPU
    rule (docs/DESIGN.md, section 5: every GPU job's VRAM counts for its whole life, as the larger
    of what it declared and what it is measured holding), class slots (section 6: each slot a
    lock file that a running job holds a flock on), round robin across projects and project holds
    (section 7).

Lock order: the queue lock (queue.locked) before the broker lock (locked), never the other way.
This module imports the queue; the queue imports this module late (queue.broker()), and the
dispatcher imports it at its start, so a wrapper, a fork of the dispatcher, never runs a newer
copy.

Standard library only: the system python and the venv's both run it."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from controlroom import adapters as A
from controlroom import config, projects, timing
from controlroom import queue as G
from controlroom.adapters import Failed, systemctl

SCRIPT = config.BIN / "broker"  # what a guard unit runs
EXIT_WAITED = 75  # waited --wait-s, the command never started
EXIT_USAGE = 64
EXIT_FAILED = 70  # the broker itself failed
PRIOS = {"low": 0, "normal": 1, "high": 2}
USER = 3  # the user's own: never waits, never limited, never shed (kind game)
CPU_WEIGHT = {0: 25, 1: 100, 2: 200}  # a scope's CPUWeight within the slice
GIB = 1024  # MiB
REAPER_GIB = 4.0  # Claude Code reaps background shells below this MemAvailable (docs/REFERENCE.md)
LIMIT_STOP = 0.97  # the guard stops a job at this share of its MemoryMax: no kernel kill
STOP_GRACE_S = 5  # a scope's TimeoutStopSec: SIGTERM, then SIGKILL
THROTTLED_FULL = 10.0  # memory.pressure "full avg10" (%) past its need: the job is crawling
# A job that declared no GPU and is measured holding this much VRAM is a GPU job from then on: a
# CUDA context alone takes ~100 MiB, and nothing that draws or computes holds less.
UNDECLARED_MIB = 64
GPU_LOOK_S = 10.0  # the guard reads the GPU this often while a job that declared none runs
# A look at the GPU that admits no GPU job takes the state's latest reading if it is at most this
# old (shared_gpu_reading): every waiter looks each poll, and nvidia-smi contends in the driver.
GPU_SHARE_S = 2.0
WAITER_STALE_S = 30.0  # a waiter untouched this long (stopped, frozen) is passed over
SAY_EVERY_S = 60.0  # a waiter repeats why it waits this often
SHED_COOL_S = 3.0  # the guard waits this long for a shed to show in MemAvailable
THAW_EVERY_S = 5.0  # it thaws one job per this long
WARN_EVERY_S = 600.0  # it names what holds memory outside the broker this often
NEAR_LIMIT = "near limit"  # the kind of its warning that a job which cannot resume is at its limit
SPAWN_GAP_S = 3.0  # at most one guard is started per this many seconds
HISTORY_KEEP = 200  # rows kept in history.jsonl
HISTORY_MAX_BYTES = 2**20  # it is cut back to HISTORY_KEEP past this
SHOWN_ENDED = 12  # rows of the history on the page
OOM_READ_S = 1.5  # systemd hears of a kernel kill a moment after the job's parent does
FREEZE_MAX_S = 1800.0  # a guard's freeze ends after this: thawed, or stopped if memory stays short
STOP_RETRY_S = 60.0  # a stop not done by then (a card's grace is 30 s) may be tried again
RATE_GAP_S = 30.0  # a CPU rate measured over a longer gap between two looks is not shown
# refusals, a failing system, and a card whose file has gone (read_card's KeyError)
ENV_ERRORS = (ValueError, KeyError, OSError, subprocess.SubprocessError)

# The kinds are config.kinds() (docs/DESIGN.md, section 4). Two names mean something to the code
# itself: `card` (a queued job's lease: claim_card), which no command line names, and `game` (the
# user's own: never waits, never limited, never shed).
INNER_KINDS = ("card",)

SETTINGS = {
    "floor_gib": 10.0,  # admission keeps MemAvailable, after promises, above this
    "soft_gib": 8.0,  # below this the guard freezes the next victim
    "hard_gib": 6.0,  # below this it stops the next victim
    "slice_high_gib": 48.0,  # the slice: all brokered jobs, in the kernel, no guard needed
    "slice_max_gib": 52.0,
    "slice_swap_gib": 24.0,
    "slice_cpu_weight": 50,  # against app.slice's 100
    "cpu_budget": 30,  # base thread budget
    "overbook_pct": 50,  # extra threads and share of idle RAM promises; 0: strict admission
    # kept free beside a GPU job's VRAM need, of the memory programs can really have (the
    # reading's total leaves the driver's own reservation out, some 335 MiB of a 10 GiB card)
    "vram_headroom_mib": 500,
    "room_target_gib": 16.0,  # the MemAvailable `room on` works for
    "room_hours": 6.0,  # room ends by itself after this long
    # GPU jobs at once, whatever their kind (a queued card is one) and whatever the VRAM reading
    # says at the moment: a job's VRAM shows in the reading only once it has loaded its work
    "gpu_max_jobs": 2,
}
SETTING_BOUNDS = {  # the lines' lower ends: check_settings
    "floor_gib": (REAPER_GIB, 32.0), "slice_high_gib": (8.0, 64.0), "slice_max_gib": (8.0, 64.0),
    "slice_swap_gib": (1.0, 128.0), "slice_cpu_weight": (10, 1000), "cpu_budget": (4, 96),
    "vram_headroom_mib": (0, 4096), "room_target_gib": (6.0, 48.0), "room_hours": (0.25, 24.0),
    "gpu_max_jobs": (1, 4), "overbook_pct": (0, 50),
}


class Refused(ValueError):
    """The request cannot be done: its message says why (the CLI's exit 64, the page's refusal)."""


def poll_s() -> float:
    return float(os.environ.get("CONTROLROOM_BROKER_POLL", "1"))


def guard_idle_s() -> float:
    """How long a guard with nothing to guard stays before it exits."""
    return float(os.environ.get("CONTROLROOM_GUARD_IDLE_S", "60"))


def gib(mib: float) -> str:
    return f"{mib / GIB:.1f}".removesuffix(".0")


def declared() -> list[str]:
    """The kinds a job may name (--kind): the table's, but card."""
    return [k for k in config.kinds() if k not in INNER_KINDS]


def kind_row(kind: str) -> dict:
    """A kind's every field. An unknown kind is refused with the list of kinds."""
    rows = config.kinds()
    if kind not in rows:
        raise Refused(f"no kind {kind!r}: the kinds are {', '.join(declared())}")
    return rows[kind]


def cpu_list(text: str) -> set[int]:
    """A CPU list as taskset -c takes it ("12-23", "0,2,4-7") -> the CPUs. Refused for anything
    else, and for a CPU this machine lacks."""
    cpus: set[int] = set()
    for part in text.split(","):
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", part)
        if m is None or (m.group(2) is not None and int(m.group(2)) < int(m.group(1))):
            raise Refused(f"affinity: not a CPU list (as 12-23 or 0,2,4-7): {text!r}")
        cpus.update(range(int(m.group(1)), int(m.group(2) or m.group(1)) + 1))
    if max(cpus) >= os.cpu_count():
        raise Refused(f"affinity {text}: this machine has CPUs 0 to {os.cpu_count() - 1}")
    return cpus


# --- files ---------------------------------------------------------------------------------------


def leases_dir(p: G.Paths) -> Path:
    return p.broker / "leases"


def lease_path(p: G.Paths, lease: str) -> Path:
    return leases_dir(p) / f"{lease}.json"


@contextlib.contextmanager
def locked(p: G.Paths):
    """The broker lock, with the stop signals held back so that no lease is left half-changed.
    Take it after the queue lock, never before."""
    leases_dir(p).mkdir(mode=0o700, parents=True, exist_ok=True)
    old = signal.pthread_sigmask(signal.SIG_BLOCK, G.STOP_SIGNALS)
    try:
        with open(p.broker / ".lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)


def read_lease(p: G.Paths, lease: str) -> dict | None:
    try:
        return json.loads(lease_path(p, lease).read_text())
    except FileNotFoundError:
        return None


def read_leases(p: G.Paths) -> list[dict]:
    """Every lease, oldest request first. One that ends meanwhile is skipped."""
    if not leases_dir(p).exists():
        return []
    found = (read_lease(p, f.stem) for f in leases_dir(p).glob("[0-9]*.json"))
    return sorted((c for c in found if c is not None), key=lambda c: (c["requested"], c["id"]))


def write_lease(p: G.Paths, lease: dict) -> None:
    G.write_json(lease_path(p, lease["id"]), lease)


def update(p: G.Paths, lease: str, **fields) -> dict | None:
    """Change a lease (under the lock); None if it has ended."""
    now = read_lease(p, lease)
    if now is None:
        return None
    now |= fields
    write_lease(p, now)
    return now


def settings(p: G.Paths) -> dict:
    path = p.broker / "settings.json"
    return SETTINGS | (json.loads(path.read_text()) if path.exists() else {})


def _setting(key: str, value) -> float | int:
    try:
        return type(SETTINGS[key])(value)
    except (TypeError, ValueError, OverflowError) as e:
        raise Refused(f"{key}: not a number: {value!r}") from e


def check_settings(new: dict) -> None:
    """Refuse numbers the machine could not run on. The lines must stay in order, above the point
    where the reaper fires: reaper < hard < soft < floor."""
    if not REAPER_GIB < new["hard_gib"] < new["soft_gib"] < new["floor_gib"]:
        raise Refused(f"the lines must keep {REAPER_GIB:g} (the reaper) < hard < soft < floor: "
                      f"got hard {new['hard_gib']:g}, soft {new['soft_gib']:g}, floor "
                      f"{new['floor_gib']:g}")
    for key, (low, high) in SETTING_BOUNDS.items():
        if not low <= new[key] <= high:
            raise Refused(f"{key} must be from {low:g} to {high:g}: got {new[key]:g}")
    if new["slice_high_gib"] > new["slice_max_gib"]:
        raise Refused("slice_high_gib must not pass slice_max_gib")
    if new["room_target_gib"] < new["floor_gib"]:
        raise Refused("room_target_gib must not be under floor_gib")


def set_settings(p: G.Paths, **changes) -> dict:
    """Change machine settings and apply them to the slice. Applied first, saved after: numbers
    systemd refuses are never kept."""
    unknown = set(changes) - set(SETTINGS)
    if unknown:
        raise Refused(f"no such setting: {', '.join(sorted(unknown))}")
    new = settings(p) | {k: _setting(k, v) for k, v in changes.items()}
    check_settings(new)
    ensure_slice(p, new)
    with locked(p):
        G.write_json(p.broker / "settings.json", new)
    return new


def file_stamp(path: Path) -> tuple[int, int, int] | None:
    """What changes whenever a file or directory is written: (inode, mtime in ns, size), or None
    while it does not exist. A rename into a directory (queue.write_atomic) changes the
    directory's. Take it before reading the file: a write after the stamp then shows in the next
    one (on ext4 since Linux 6.13, a write right after a stat gets a fine-grained mtime)."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_ino, st.st_mtime_ns, st.st_size


_history_read: dict[Path, tuple[tuple, list[dict]]] = {}  # path -> (file_stamp, its rows)


def history(p: G.Paths, keep: int = HISTORY_KEEP) -> list[dict]:
    """How leases ended, oldest first. A power cut can leave NULs before a row, or half a row: the
    NULs are removed and a line that still does not read as a JSON object is skipped, so one bad
    line cannot take down `broker status` and the page. The file is parsed again only once it
    changed (file_stamp): the page asks every few seconds."""
    path = p.broker / "history.jsonl"
    stamp = file_stamp(path)
    if stamp is None:
        return []
    last = _history_read.get(path)
    if last is not None and last[0] == stamp:
        return last[1][-keep:]
    rows = config.read_jsonl(path)
    _history_read[path] = (stamp, rows)
    return rows[-keep:]


def _record(p: G.Paths, row: dict) -> None:
    path = p.broker / "history.jsonl"
    config.append_jsonl(path, row)
    if path.stat().st_size > HISTORY_MAX_BYTES:
        G.write_atomic(path, "".join(json.dumps(r) + "\n" for r in history(p)).encode())


# --- the machine ---------------------------------------------------------------------------------


def meminfo(p: G.Paths) -> dict:
    """The machine's memory in MiB. /proc/meminfo's MemAvailable is the number the reaper reads."""
    text = Path(config.test_var("CONTROLROOM_MEMINFO") or "/proc/meminfo").read_text()
    kib = {k: int(v.split()[0]) for k, v in (ln.split(":", 1) for ln in text.splitlines())}
    return {"total": kib["MemTotal"] // 1024, "available": kib["MemAvailable"] // 1024,
            "swap_total": kib["SwapTotal"] // 1024, "swap_free": kib["SwapFree"] // 1024}


def shared_gpu_reading(p: G.Paths, since: float) -> dict:
    """A reading of the GPU (adapters.gpu_reading) taken at `since` or later, shared by every
    process of the state. <state>/broker/gpu_reading.json holds the latest; a caller that finds
    it older reads the GPU under <state>/broker/.gpu.lock and puts its reading there, and those
    that waited for that lock take that reading if it is recent enough for them. So however many
    waiters, guards, pages and dispatchers look, nvidia-smi runs one at a time, and only for a
    look that asks for a reading newer than the latest: a look that only needs a recent one
    (since = now - GPU_SHARE_S) reuses it, a GPU admission asks for one taken during its own pass
    (since = when the pass began). A reading that failed is shared like any other: the GPU jobs
    wait, and it is tried again once it is too old. One dated after now (the clock stepped back)
    is too old. A state with no broker yet has no waiter to share with: the reading is not kept,
    and a look creates nothing."""
    if not p.broker.exists():
        return A.gpu_reading()
    path = p.broker / "gpu_reading.json"

    def recent() -> dict | None:
        if not path.exists():
            return None
        got = json.loads(path.read_text())
        return got if since <= got["at"] <= time.time() else None

    got = recent()
    if got is not None:
        return got
    with open(p.broker / ".gpu.lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        got = recent()
        if got is None:
            got = A.gpu_reading()
            G.write_json(path, got)
    return got


def recent_gpu_reading(p: G.Paths) -> dict:
    """A reading of the GPU at most GPU_SHARE_S old (shared_gpu_reading): enough for every look
    that admits no GPU job."""
    return shared_gpu_reading(p, time.time() - GPU_SHARE_S)


def read_kv(path: Path) -> dict[str, int]:
    return {k: int(v) for k, v in (ln.split() for ln in path.read_text().splitlines())}


def usage(cg: Path) -> dict | None:
    """What a cgroup holds now, in MiB, or None once it is gone. private: anon + shmem, what it
    owes the machine (its page cache counts as available)."""
    try:
        stat = read_kv(cg / "memory.stat")
        current = int((cg / "memory.current").read_text())
        peak = int((cg / "memory.peak").read_text())
        swap = int((cg / "memory.swap.current").read_text())
        cpu = read_kv(cg / "cpu.stat")["usage_usec"]
        full = (cg / "memory.pressure").read_text().splitlines()[1]
        frozen = read_kv(cg / "cgroup.events")["frozen"] == 1
    except OSError:  # it went: no such file, or ENODEV from one being removed
        return None
    stalled = float(re.search(r"avg10=([\d.]+)", full).group(1))
    return {"current": current >> 20, "peak": peak >> 20, "swap": swap >> 20,
            "private": (stat["anon"] + stat["shmem"]) >> 20, "cpu_usec": cpu, "stalled": stalled,
            "frozen": frozen}


def scope_usage(lease: dict) -> dict | None:
    return usage(A.scope_dir(lease["scope"])) if lease["scope"] else None


def populated(scope: str) -> bool:
    try:
        return read_kv(A.scope_dir(scope) / "cgroup.events")["populated"] == 1
    except OSError:
        return False


def owner_alive(lease: dict) -> bool:
    return lease["owner_pid"] is not None and G.alive(lease["owner_pid"], lease["owner_start"])


def lease_live(lease: dict, now: float | None = None) -> bool:
    """Whether a lease still stands. A running job's lease stands while its scope has processes,
    even after a SIGKILL of its supervisor: its memory is still in use. A reservation stands while
    its owner lives and its TTL has not passed. A lease from an earlier boot is over."""
    if lease["boot_id"] != G.boot_id():
        return False
    if lease["state"] == "running" and lease["scope"] and populated(lease["scope"]):
        return True
    if lease["ttl_s"] is not None:
        if (now or time.time()) - lease["renewed"] >= lease["ttl_s"]:
            return False
        if lease["owner_pid"] is None:
            return True
    return owner_alive(lease)


def pause_owner_alive(p: G.Paths, owner: str) -> bool:
    """Whether what owns a pause still stands (queue.lift_ownerless_pause): `room`, or a lease
    (whose end lifts the pause)."""
    if owner == "room":
        return room(p)["on"]
    lease = read_lease(p, owner)
    return lease is not None and lease_live(lease)


def pause_needed(p: G.Paths, owner: str) -> bool:
    """Whether a pause must stay: its owner stands, or the user's game runs, which a card must not
    join."""
    return pause_owner_alive(p, owner) or any(
        c["kind"] == "game" and c["state"] == "running" for c in read_leases(p))


# --- admission -----------------------------------------------------------------------------------


def promise_mib(lease: dict, used: dict | None) -> int:
    """What a job has promised and not yet taken: its need less what it holds, in RAM or swap."""
    if used is None:
        return lease["ram_mib"]
    return max(0, lease["ram_mib"] - used["private"] - used["swap"])


# --- elastic admission (docs/DESIGN.md, section 7) -----------------------------------------------

WARM_S = 60.0  # one load-average window; starts, including those in this pass, cost full price
GUARD_FRESH_S = 3.0
STANDBY_RECOVERY_S = 5.0
PRESSURE_PCT = 1.0  # memory PSI some avg10: any task waiting on reclaim


def _forecast(p: G.Paths, c: dict, now: float) -> tuple[int, float]:
    """Recent RAM high-water mark with margin and typical heavy machine load during this
    workload. Zero means unknown. These estimates can withhold credit, never create it.
    Keep the sample local to one project, name and kind; no command or env log."""
    peaks, loads = [], []
    pressure = False
    for row in reversed(history(p)):
        ended = row.get("ended")
        if (type(ended) not in (int, float) or not now - 30 * 86400 <= ended <= now
                or any(row.get(k) != c[k] for k in ("project", "kind", "name"))
                or row.get("card") or not row.get("started")):
            continue
        if row.get("how") in ("oom", "limit", "shed", "throttled") and len(peaks) < 8:
            # One recent pressure failure is stronger evidence than censored low peaks.
            pressure = True
        if row.get("how") != "done" or row.get("was_standby"):
            continue
        peak = row.get("peak_mib")
        if len(peaks) < 8 and row.get("scoped") and type(peak) is int and 0 < peak < 2**31:
            peaks.append(peak)
        load = row.get("peak_load")
        if len(loads) < 8 and type(load) in (float, int) and 0 <= load < 2**31:
            loads.append(load)
        if len(peaks) == len(loads) == 8:
            break
    ram = math.ceil(max(peaks) * 1.25) if len(peaks) >= 3 else 0
    if pressure:
        ram = max(ram, c["ram_mib"])
    busy = sorted(loads)[math.ceil(len(loads) * 0.75) - 1] if len(loads) >= 3 else 0
    return ram, busy


def _ordinary(c: dict) -> bool:
    """Only an ordinary scoped CPU run can be asked to wait mid-job."""
    return (c["scoped"] and not c["gpu"] and not c["card"]
            and not c.get("no_standby") and c["prio"] != USER)


def _thread_ceiling(budget: int, promised: int, cold: int, load: float | None, pct: int) -> int:
    """Extra seats only on a quiet machine. Count every start not yet reflected in load in
    full (even if that double-counts some work). Never raise a single job's size limit."""
    if not pct or load is None or not 0 <= load < budget * 0.6:
        return budget
    return max(budget, min(budget + budget * pct // 100,
                           promised + budget - math.ceil(load) - cold))


def _guard_ready(p: G.Paths, now: float) -> bool:
    """A single-borrower guard cannot protect a cohort, even with a fresh heartbeat."""
    try:
        age = now - (p.broker / ".standby-v2").stat().st_mtime
        return 0 <= age < GUARD_FRESH_S and guard_running(p)
    except OSError:
        return False


def _slice_room(st: dict) -> int | None:
    """MiB remaining to the slice's throttle, ignoring reclaimable file cache. No lending
    under pressure or without the actual kernel backstops, even if ensure_slice was tried."""
    cg = A.manager_cgroup() / A.slice_name()
    try:
        for path in (Path("/proc/pressure/memory"), cg / "memory.pressure"):
            m = re.search(r"^some avg10=([\d.]+)", path.read_text(), re.M)
            if not m or float(m[1]) >= PRESSURE_PCT:
                return None
        high = int((cg / "memory.high").read_text()) >> 20
        limit = int((cg / "memory.max").read_text()) >> 20
        if not 0 < high <= limit <= st["slice_max_gib"] * GIB:
            return None
        stat = read_kv(cg / "memory.stat")
        return min(high, int(st["slice_high_gib"] * GIB)) - (
            (stat["anon"] + stat["shmem"] + stat["kernel"]) >> 20)
    except (OSError, ValueError, KeyError):  # missing controller, 'max', incomplete telemetry
        return None


# Reserve a separate burst margin per running borrower, not one for the entire cohort.
STANDBY_PAD = GIB // 2


def _growth(u: dict | None, target: int) -> int:
    """Extra RAM from now to target. Resident pages already reduce MemAvailable; swapped
    pages have to be able to come back, even for a frozen scope."""
    return target if not u else max(u["swap"], target - u["private"])


def _capacity(p: G.Paths, st: dict, mem: dict, running: list[dict], uses: dict,
              room_mib: int, now: float) -> tuple[int, int, int, float]:
    """Room after ordinary commitments, lendable idle RAM, cold threads and peak load.
    Standby costs its *actual* pages here (including swap-ins); callers budget its growth
    separately. A borrower never lends its own unused promise, even after warming up."""
    left = min(room_mib, mem["available"] - int(st["floor_gib"] * GIB))
    cold = idle = 0
    expected_load = 0
    for c in running:
        u = uses[c["id"]]
        if c.get("standby_mib") and _ordinary(c):
            left -= u["swap"] if u else 0
            cold += c["cpus"]
            continue
        left -= _growth(u, c["ram_mib"])
        if (not u or not _ordinary(c) or c["stop"] or c["frozen_by"] or u["frozen"]
                or u["stalled"] >= PRESSURE_PCT or now - c["started"] < WARM_S):
            cold += c["cpus"]
        else:
            peak, busy = _forecast(p, c, now)
            idle += min(promise_mib(c, u), max(0, c["ram_mib"] - peak))
            expected_load = max(expected_load, busy)
    return left, idle, cold, expected_load


def _credit(idle: int, pct: int, mem: dict) -> int:
    """Never use swap to grow the budget. A thin swap reserve further limits exposure."""
    return min(idle * pct // 100, max(0, mem["swap_free"] - GIB))


def _pending(c: dict, u: dict | None) -> int:
    """Growth still possible under the temporary high, beyond pages already counted."""
    held = u["private"] + u["swap"] if u else 0
    return max(0, c["standby_mib"] - held)


def _local_extra(p: G.Paths, st: dict, mem: dict, running: list[dict], uses: dict,
                 cpus: int, now: float) -> tuple[int, int, int, int]:
    """Thread ceiling, largest individual request, unloaned runway and shared credit.
    Each standby request must be plausible on its own; its throttle and margin spend
    actual capacity across the whole cohort, even if its scope has not appeared yet."""
    budget, pct = st["cpu_budget"], st["overbook_pct"]
    strict = budget, 0, 0, 0
    if not pct or not running or mem["swap_free"] < GIB:
        return strict
    if any(c.get("no_standby") or c["frozen_by"] or c["stop"]
           for c in running):
        return strict
    if not _guard_ready(p, now) or (room_mib := _slice_room(st)) is None:
        return strict
    for c in running:
        u = uses[c["id"]]
        if u and (u["stalled"] >= PRESSURE_PCT or u["frozen"]):
            return strict
        if c.get("standby_mib") and (not _ordinary(c) or not c.get("standby_pct")
                                     or c.get("standby_changing")
                                     or (u and _near_high(c, u))):
            return strict  # don't build a cohort around a legacy or struggling borrower
        if c.get("standby_mib") and not u and populated(c["scope"]):
            return strict  # not a new scope: we lost visibility into a live borrower
    left, idle, cold, expected_load = _capacity(p, st, mem, running, uses, room_mib, now)
    credit = _credit(idle, pct, mem)
    largest = left + credit - STANDBY_PAD
    runway = left - STANDBY_PAD
    for c in running:
        if c.get("standby_mib"):
            runway -= _pending(c, uses[c["id"]]) + STANDBY_PAD
    if runway + credit < GIB:
        return strict
    try:
        load = max(os.getloadavg()[0], expected_load)
    except OSError:
        load = None
    ceiling = _thread_ceiling(budget, cpus, cold, load, pct)
    return ceiling, largest, runway, credit


def _near_high(c: dict, u: dict) -> bool:
    return u["private"] + u["swap"] >= c["standby_mib"] * 0.85 or u["stalled"] >= PRESSURE_PCT


def _standby_high(need: int, runway: int, expected: int) -> int:
    """Start small when all spare RAM is lent. Leave space above the forecast for the
    85% brake. A job needing more than half its declaration should wait for a normal seat."""
    return min(need // 2, max(2 * GIB, runway, math.ceil(expected * 1.25)))


def _scope_of(pid: int, scopes: dict[str, dict]) -> dict | None:
    """The lease whose scope holds the process (its cgroup is the scope or below it), or None."""
    cg = A.pid_cgroup(pid)
    return None if cg is None else next((scopes[d] for d in cg.split("/") if d in scopes), None)


def _owned_by(pid: int, owners: dict[int, dict]) -> dict | None:
    """The lease whose owner process is this one or one of its ancestors, or None."""
    while pid is not None and pid > 1:
        if pid in owners:
            return owners[pid]
        pid = A.pid_parent(pid)
    return None


def measured(gpu: dict, leases: list[dict]) -> dict[str, int]:
    """meas (docs/DESIGN.md, section 5): {lease id: MiB} of the reading's processes that are a
    running job's. A process is a lease's when its cgroup is the lease's scope or below it (a
    card's job runs in its lease's scope like any other); for a lease with no scope (the user's
    game, a reservation), when it descends from the lease's owner. What is nobody's stays in the
    reading's `used`: other programs' (gpu_use)."""
    if "error" in gpu:
        return {}
    on = [c for c in leases if c["state"] == "running"]
    scopes = {c["scope"]: c for c in on if c["scope"]}
    owners = {c["owner_pid"]: c for c in on if not c["scope"] and owner_alive(c)}
    found: dict[str, int] = {}
    for proc in gpu["processes"]:
        if not proc["mib"]:
            continue
        c = _scope_of(proc["pid"], scopes) or (_owned_by(proc["pid"], owners) if owners else None)
        if c is not None:
            found[c["id"]] = found.get(c["id"], 0) + proc["mib"]
    return found


def gpu_use(gpu: dict, leases: list[dict]) -> dict:
    """The GPU rule's numbers for a reading that did not fail (docs/DESIGN.md, section 5), MiB:
      meas   {lease: measured}, for every running job (measured)
      held   {lease: max(declared, measured)}, for the running GPU jobs: for their whole life,
             so a job counts before its VRAM shows in the reading, and as much as it grows to
      other  what is in use and no GPU job's: the desktop, games, browsers, and the jobs that
             declared no GPU and hold less than UNDECLARED_MIB
      free   total - other - sum(held): what a new GPU job may have"""
    on = [c for c in leases if c["state"] == "running" and c["gpu"]]
    meas = measured(gpu, leases)
    held = {c["id"]: max(c["vram_mib"], meas.get(c["id"], 0)) for c in on}
    other = max(0, gpu["used"] - sum(meas.get(c["id"], 0) for c in on))
    return {"total": gpu["total"], "used": gpu["used"], "meas": meas, "held": held,
            "other": other, "free": gpu["total"] - other - sum(held.values())}


def _undeclared_candidate(c: dict) -> bool:
    """A running job that declared no GPU, whose VRAM the guard looks for."""
    return c["state"] == "running" and not c["gpu"] and bool(c["scope"] or c["owner_pid"])


def mark_undeclared(p: G.Paths, gpu: dict) -> list[str]:
    """A running job that declared no GPU and is measured holding UNDECLARED_MIB or more becomes a
    GPU job from then on (docs/DESIGN.md, section 5): it counts in the rule like any other, is
    flagged gpu_undeclared, and is said once, in a [broker] line and a history row the page alerts
    on. It is not stopped. Returns the names of those marked now."""
    with locked(p):
        leases = read_leases(p)
        meas = measured(gpu, leases)
        marked = []
        for c in leases:
            mib = meas.get(c["id"], 0)
            if not _undeclared_candidate(c) or mib < UNDECLARED_MIB:
                continue
            update(p, c["id"], gpu=True, gpu_undeclared=True)
            text = (f"{c['name']} holds {mib} MiB of VRAM but declared no GPU: it counts as a GPU "
                    "job from now on (it is not stopped); declare it next time (--vram-mib N, or "
                    "a GPU kind)")
            _record(p, {"id": f"{c['id']}-gpu", "name": c["name"], "kind": c["kind"],
                        "project": c["project"], "agent": c["agent"], "card": c["card"],
                        "how": "gpu undeclared", "code": None, "ram_mib": c["ram_mib"],
                        "max_mib": c["max_mib"], "peak_mib": c["peak_mib"],
                        "started": c["started"], "ended": time.time(),
                        "available_mib": meminfo(p)["available"], "text": text})
            print(f"[broker] {text}", file=sys.stderr, flush=True)
            marked.append(c["name"])
    return marked


def _lock_users(path: Path, leases: list[dict], ours: set[int] = frozenset()) -> list[dict]:
    """Who holds flocks on a lock file: per flock, {"pid": the process to name (the one that took
    it, else a holder), "leases": the ids of the leases its holders are part of, "ours": whether
    any is (a lease's, or one of `ours`)}. A holder is a lease's when it lives in the lease's
    scope, or is its owner: the `run` process, waiting (a legacy `flock <path> broker run ...`
    hands it the lock) or supervising (it took the lock for its job)."""
    scopes = {c["scope"]: c for c in leases if c["scope"]}
    owners = {c["owner_pid"]: c for c in leases if owner_alive(c)}
    users = []
    for lock in A.flocks(path):
        holders = lock["holders"] or [lock["pid"]]
        hit = {c["id"] for pid in holders if (c := owners.get(pid) or _scope_of(pid, scopes))}
        shown = lock["pid"] if lock["pid"] in holders else holders[0]
        users.append({"pid": shown, "leases": hit,
                      "ours": bool(hit) or any(pid in ours for pid in holders)})
    return users


def gpu_lock_why(p: G.Paths, leases: list[dict]) -> str | None:
    """Why a GPU job must wait for the GPU lock (<state>/locks/gpu.lock), or None: a process
    outside the tool holds it (e.g. `flock <gpu.lock> ...`). The tool's own holders are the
    queue's dispatcher, which takes it before a card starts, and the card's wrapper and job,
    which inherit it; and this process."""
    disp = G.dispatcher_info(p)
    ours = {os.getpid()} | ({disp["pid"]} if disp else set())
    for u in _lock_users(p.gpu_lock, leases, ours):
        if not u["ours"]:
            return (f"the GPU lock is held from outside by pid {u['pid']} "
                    f"({G.cmdline(u['pid'])[:40]})")
    return None


def room_frozen_card(p: G.Paths) -> dict | None:
    """The lease of a card Make room has frozen."""
    return next((c for c in read_leases(p) if c["card"] and c["frozen_by"] == "room"), None)


def vram_left(p: G.Paths) -> str | None:
    """What a card frozen by Make room leaves of the GPU, or None with no such card: it runs
    nothing, but it keeps its VRAM, which the user's game must fit beside."""
    frozen = room_frozen_card(p)
    if frozen is None:
        return None
    gpu = recent_gpu_reading(p)
    free = gpu["error"] if "error" in gpu else f"{gpu['total'] - gpu['used']} MiB of VRAM free"
    return f"{frozen['card']} is frozen for you and keeps its VRAM: {free}"


def line(p: G.Paths, waiters: list[dict]) -> list[dict]:
    """The waiters in line order (docs/DESIGN.md, section 7). The user's own first; then by
    priority class, the job's prio plus its project's tier, highest first; within a class, round
    robin across projects: k, a waiter's index among its own project's waiters in arrival order,
    divided by the project's weight, lowest first, so a project that queues fifty jobs cannot push
    another project's one behind them, and one of weight 2 has two turns to another's one; then
    arrival."""
    table = projects.read(p)
    nth: dict[str, int] = {}
    keys = {}
    for c in sorted(waiters, key=lambda c: (c["requested"], c["id"])):
        k = nth.get(c["project"], 0)
        nth[c["project"]] = k + 1
        rank = (USER + max(projects.TIERS) + 1 if c["prio"] == USER
                else c["prio"] + projects.tier(p, c["project"], table))
        keys[c["id"]] = (-rank, k / projects.weight(p, c["project"], table), c["requested"],
                         c["id"])
    return sorted(waiters, key=lambda c: keys[c["id"]])


def review(p: G.Paths, extra: dict | None = None, gpu: dict | None = None) -> dict[str, str | None]:
    """{lease id: why it waits, or None if it may start now}, for every waiter in line order
    (line), and for `extra`, a lease not on file, where it would stand. One rule for every job,
    a queued card like a render: it starts when what it declared fits beside what runs. A job that
    lacks RAM blocks every later job, as RAM is everyone's: a big job is never starved by small
    ones. One that lacks the CPU blocks the later jobs that declare threads, one that lacks the
    GPU the later GPU jobs. It keeps a place only for what could start it: while the GPU or its
    class's slot holds it back, it sets no RAM and no threads aside, so a job that needs neither
    is not kept waiting behind it; and short of VRAM that other programs hold (a game, the
    desktop), it holds no GPU job back either, as none stands in its way. One whose need can
    never fit, or whose project is on hold, blocks nobody: it is told so. gpu: a reading
    (adapters.gpu_reading); None leaves VRAM unjudged, and the rest of the GPU rule stands. Call
    it under the lock, with settled leases."""
    return _review(p, extra, gpu)[0]


def _review(p: G.Paths, extra: dict | None,
            gpu: dict | None) -> tuple[dict[str, str | None], dict[str, int], dict[str, int]]:
    """One pass over the line: wait reasons, assigned class slots and standby throttles."""
    standby: dict[str, int] = {}
    now = time.time()
    st = settings(p)
    mem = meminfo(p)
    leases = read_leases(p)
    running = [c for c in leases if c["state"] == "running"]
    waiters = line(p, [c for c in leases if c["state"] == "waiting"] + ([extra] if extra else []))
    everyone = leases + ([extra] if extra else [])
    table = projects.read(p)
    uses = {c["id"]: scope_usage(c) for c in running}
    promised = sum(promise_mib(c, uses[c["id"]]) for c in running)
    free = mem["available"] - promised - int(st["floor_gib"] * GIB)
    cpus = sum(c["cpus"] for c in running)
    protected = any(c.get("no_standby") for c in running)
    most = most_ram(p)
    held = room(p)
    ceiling, largest, runway, credit = _local_extra(p, st, mem, running, uses, cpus, now)
    if held["on"]:
        ceiling, largest = st["cpu_budget"], 0
    # A guarded timing run needs physical headroom, not the general overbooking
    # ceiling. Long-idle services still pay full RAM; only their CPU charge can fall.
    window = None
    if (not held["on"] and (protected or any(c.get("no_standby") for c in waiters))
            and _guard_ready(p, now)):
        window = timing.room(p.broker, st["cpu_budget"], st["overbook_pct"],
                             running, uses, now - WARM_S, USER)
    siblings = 0  # extra physical room reserved for protected starts in this pass
    latest_request = max((j["requested"] for j in running if j["cpus"]), default=0)
    # The GPU rule (docs/DESIGN.md, section 5): the jobs on the GPU and what is free beside them.
    # A job admitted earlier in this pass counts as running for the later ones, with its declared
    # VRAM and as one more GPU job.
    on_gpu = [c["name"] for c in running if c["gpu"]]
    use = None if gpu is None or "error" in gpu else gpu_use(gpu, leases)
    vram = None if use is None else use["free"]
    held_mib = 0 if use is None else sum(use["held"].values())
    lock: list[str | None] = []  # the GPU lock's verdict, looked up once, when first needed
    # The class slots (docs/DESIGN.md, section 6): (class, n) -> who holds it, running or
    # admitted in this pass; the lock files' outside holders, looked up once each.
    taken = {(c["cls"], c["slot"]): c["name"] for c in running if c["cls"] is not None}
    files: dict[tuple[str, int], list[dict]] = {}
    slots: dict[str, int] = {}
    blocked: dict[str, str] = {}  # a resource -> the first job waiting for it
    out = {}

    def admit(c: dict, high: int = 0) -> None:
        nonlocal free, cpus, vram, held_mib, runway, largest, ceiling
        nonlocal protected, siblings
        out[c["id"]] = None
        if c.get("no_standby"):
            siblings += c["cpus"]
        if c["cpus"] and "backfill" in blocked:
            blocked["cpu"] = blocked["backfill"]
        protected = protected or bool(c.get("no_standby"))
        if protected or c["prio"] == USER:
            ceiling, largest = st["cpu_budget"], 0
        if high:
            standby[c["id"]] = high
            runway -= high + STANDBY_PAD
        else:
            runway -= c["ram_mib"]
            largest -= c["ram_mib"]
        free -= c["ram_mib"]
        cpus += c["cpus"]
        if c["gpu"]:
            on_gpu.append(c["name"])
            held_mib += c["vram_mib"]
            if vram is not None:
                vram -= c["vram_mib"]

    def slot_for(c: dict) -> tuple[int | None, str | None]:
        """c's slot, or (None, why all are taken): the one whose flock c's own process holds
        already (handed down by a legacy `flock` around it: it must not take a second), else the
        first free one. A slot is free when no running job holds it and nobody outside the tool
        holds a flock on its file."""
        count = config.classes()[c["cls"]]["slots"]
        names, pids = [], []
        free_n = None
        for n in range(count):
            if (c["cls"], n) in taken:
                names.append(taken[(c["cls"], n)])
                continue
            if (c["cls"], n) not in files:
                files[(c["cls"], n)] = _lock_users(p.slot_lock(c["cls"], n), everyone)
            if any(c["id"] in u["leases"] for u in files[(c["cls"], n)]):
                return n, None
            others = [u for u in files[(c["cls"], n)] if c["id"] not in u["leases"]]
            if not others:
                free_n = n if free_n is None else free_n
                continue
            for u in others:
                if u["leases"]:
                    names += [o["name"] for o in everyone if o["id"] in u["leases"]]
                else:
                    pids.append(str(u["pid"]))
        if free_n is not None:
            return free_n, None
        by = "; ".join(([f"by {', '.join(names)}"] if names else [])
                       + ([f"from outside by pid {', '.join(pids)}"] if pids else []))
        return None, f"{c['cls']}: {count} of {count} slots taken ({by})"

    for c in waiters:
        if c["prio"] == USER:
            admit(c)
            continue
        if now - c["touched"] > WAITER_STALE_S:  # stopped or frozen: it does not hold the line
            out[c["id"]] = f"passed over: its waiter has not looked for {WAITER_STALE_S:.0f} s"
            continue
        never = unfit(c["ram_mib"], most)
        if never:
            out[c["id"]] = never
            continue
        hold = projects.hold_why(p, c["project"], table)
        if hold:
            out[c["id"]] = hold
            continue
        why, lacks = [], []
        if held["on"]:
            why.append(f"the user asked for room (since {G._clock(held['since'])})")
            lacks.append("room")
        borrow = _ordinary(c) and c["ram_mib"] <= largest and "backfill" not in blocked
        expected = high = 0
        if borrow and c["ram_mib"] > free:
            expected, _ = _forecast(p, c, now)
            high = _standby_high(c["ram_mib"], runway, expected)
            borrow = GIB <= high <= runway + credit and expected <= high * 0.8
        if c["ram_mib"] > free and not borrow:
            why.append(f"RAM: needs {gib(c['ram_mib'])} GiB, {gib(max(0, free))} GiB free above "
                       f"the {st['floor_gib']:g} GiB floor ({gib(mem['available'])} available, "
                       f"{gib(promised)} promised)")
            if expected:
                why.append(f"standby: recent runs need about {gib(expected)} GiB, "
                           f"only {gib(max(0, min(high, runway + credit)))} GiB backed")
            lacks.append("ram")
        elif "ram" in blocked:
            why.append(f"behind {blocked['ram']}, which waits for RAM")
        strict = protected or c.get("no_standby") or "backfill" in blocked
        base = st["cpu_budget"]
        cpu_max = ceiling if borrow and not strict else base
        if strict and window:
            cpu_max = window.ceiling - (siblings if window.smt else 0)
        if cpus and (c["cpus"] or strict) and cpus + c["cpus"] > cpu_max:
            reason = ""
            if strict and window:
                reason = (f" (no standby; {window.idle} idle promises, "
                          f"{window.busy} of {window.threads} busy, "
                          f"{max(0, cpu_max - cpus)} fit now)")
            why.append(f"CPU: {cpus} of {base} threads promised, needs {c['cpus']}{reason}")
            lacks.append("cpu")
        elif c["cpus"] and "cpu" in blocked:
            why.append(f"behind {blocked['cpu']}, which waits for CPU")
        gpu_why = []  # (the resource it lacks and keeps a place for, if any; why)
        gpu_held = False  # the GPU holds it back: a shortage of its own, or its turn in the line
        if c["gpu"]:
            if gpu is not None and "error" in gpu:  # fail closed
                gpu_why.append(("gpu", f"GPU: {gpu['error']}"))
            if len(on_gpu) >= st["gpu_max_jobs"]:
                gpu_why.append(("gpu", f"{len(on_gpu)} of {st['gpu_max_jobs']} GPU jobs run "
                                       f"({', '.join(on_gpu)})"))
            room_for = c["vram_mib"] + st["vram_headroom_mib"]
            if vram is not None and room_for > vram:
                # a place only if it would fit with no GPU job running: not behind other programs
                place = "vram" if room_for <= vram + held_mib else None
                gpu_why.append((place, f"VRAM: needs {c['vram_mib']} MiB + "
                                       f"{st['vram_headroom_mib']} headroom, {max(0, vram)} of "
                                       f"{use['total']} MiB free ({use['other']} MiB in other "
                                       f"programs, {held_mib} held by GPU jobs)"))
            if not c["card"]:  # the dispatcher takes the GPU lock itself before a card starts
                if not lock:
                    lock.append(gpu_lock_why(p, everyone))
                if lock[0]:
                    gpu_why.append(("gpu", lock[0]))
            if gpu_why:
                why += [text for _, text in gpu_why]
                lacks += [resource for resource, _ in gpu_why if resource]
            elif "vram" in blocked:
                why.append(f"behind {blocked['vram']}, which waits for VRAM")
            elif "gpu" in blocked:
                why.append(f"behind {blocked['gpu']}, which waits for the GPU")
            gpu_held = bool(gpu_why) or "vram" in blocked or "gpu" in blocked
        slot = slot_why = None
        if c["cls"] is not None:
            slot, slot_why = slot_for(c)
            if slot_why:
                why.append(slot_why)
        if why:
            out[c["id"]] = "; ".join(why)
            # a place only for what could start it: RAM and threads set aside for a job that the
            # GPU or its slot still holds back would stand idle
            # A wide timing request should not strand a usable hole. Only one
            # younger CPU job may be in flight behind it; the head goes first
            # again on every pass. Never skip RAM, GPU or class blockers.
            if (strict and window and window.idle and lacks == ["cpu"] and len(why) == 1
                    and latest_request < c["requested"] and "cpu" not in blocked):
                blocked.setdefault("backfill", c["name"])
                continue
            elsewhere = slot_why is not None or gpu_held
            for resource in lacks:
                if not (elsewhere and resource in ("ram", "cpu")):
                    blocked.setdefault(resource, c["name"])
            continue
        admit(c, high)
        if slot is not None:
            taken[(c["cls"], slot)] = c["name"]
            slots[c["id"]] = slot
    return out, slots, standby


def limits_of(kind: str, ram_mib: int | None, max_mib: int | None, swap_mib: int | None,
              cpus: int | None) -> dict:
    """A job's numbers: what it declared, else what follows from its need (limit 1.5 x need, swap
    half of it), else its kind's."""
    d = kind_row(kind)
    own = ram_mib is not None
    ram = ram_mib if own else d["ram"]
    return {"ram_mib": ram,
            "max_mib": max_mib if max_mib is not None else int(ram * 1.5) if own else d["max"],
            "swap_mib": swap_mib if swap_mib is not None else ram // 2 if own else d["swap"],
            "cpus": d["cpus"] if cpus is None else cpus}


def check_limits(n: dict) -> None:
    """Refuse limits that would hang a job: MemoryHigh with no swap allowance stalls it for ever
    instead of ending it (docs/REFERENCE.md)."""
    if n["ram_mib"] <= 0 or n["max_mib"] < n["ram_mib"]:
        raise Refused(f"the limit ({gib(n['max_mib'])} GiB) must be at least the need "
                      f"({gib(n['ram_mib'])} GiB), which must be positive")
    if n["swap_mib"] <= 0:
        raise Refused("the swap allowance must be positive: past its need a job with none hangs "
                      "instead of ending (docs/REFERENCE.md)")


def most_ram(p: G.Paths) -> int:
    """The most one job can ever be admitted with: what the floor leaves of the machine, within
    what all jobs together may hold."""
    st = settings(p)
    return min(meminfo(p)["total"] - int(st["floor_gib"] * GIB), int(st["slice_max_gib"] * GIB))


def unfit(ram_mib: int, most: int) -> str | None:
    """Why a need can never be admitted, or None. most: most_ram()."""
    if ram_mib <= most:
        return None
    return (f"RAM: needs {gib(ram_mib)} GiB, and at most {gib(most)} GiB can ever be free for a "
            "job here: it can never start, so lower its need")


def check_fit(p: G.Paths, n: dict) -> None:
    why = unfit(n["ram_mib"], most_ram(p))
    if why:
        raise Refused(why)


def unfit_cards(p: G.Paths, cards: list[dict]) -> dict[str, str]:
    """{id: why} of the cards that can never start, as the machine's numbers or the card's changed
    since it was submitted: the dispatcher passes over them, and `gpujob limits` frees them."""
    most = most_ram(p)
    return {c["id"]: why for c in cards if (why := unfit(card_limits(c)["ram_mib"], most))}


def new_lease(p: G.Paths, *, kind: str, name: str, project: str, prio: int,
              agent: str | None = None, note: str | None = None, ram_mib: int | None = None,
              max_mib: int | None = None, swap_mib: int | None = None, cpus: int | None = None,
              cpu_limit: float | None = None, vram_mib: int | None = None, gpu: bool = False,
              nice: int | None = None, classed: bool = False, no_standby: bool = False,
              owner_pid: int | None = None, ttl_s: float | None = None, card: str | None = None,
              scoped: bool = True, resumable: bool = False) -> dict:
    """A lease's record, filled in from its kind: unwritten, under no lock. A GPU job is one
    whose kind says so, that declares VRAM, or says --gpu. classed: it takes a
    slot of its kind's class (a `run` job; a card or a reservation takes none). nice: the job's
    own, else its kind's (run checks it)."""
    k = kind_row(kind)
    numbers = limits_of(kind, ram_mib, max_mib, swap_mib, cpus)
    scoped = scoped and k["scoped"]
    if scoped:
        check_limits(numbers)
    vram = k["vram"] if vram_mib is None else vram_mib
    if vram < 0:
        raise Refused(f"a VRAM need must be 0 or more: got {vram}")
    cls = k["cls"] if classed else None
    if cls is not None and cls not in config.classes():
        raise Refused(f"kind {kind}: no class {cls} (the classes are "
                      f"{', '.join(config.classes())})")
    if k["affinity"] is not None:
        cpu_list(k["affinity"])
    owner_start = None if owner_pid is None else G.proc_start(owner_pid)
    if owner_pid is not None and owner_start is None:
        raise Refused(f"owner {owner_pid}: no such process")
    now = time.time()
    return numbers | {
        "id": None, "kind": kind, "name": name, "project": project, "agent": agent, "note": note,
        "prio": prio, "card": card, "state": "waiting", "boot_id": G.boot_id(), "requested": now,
        "touched": now, "started": None, "renewed": now, "ttl_s": ttl_s, "owner_pid": owner_pid,
        "owner_start": owner_start, "scope": None, "scoped": scoped, "cpu_limit": cpu_limit,
        "vram_mib": vram, "gpu": k["gpu"] or vram > 0 or gpu, "cls": cls,
        "exclusive": False, "window": False, "no_standby": no_standby,
        "slot": None, "gpu_undeclared": False, "nice": k["nice"] if nice is None else nice,
        "affinity": k["affinity"], "why": None, "peak_mib": 0, "frozen_by": None,
        "frozen_at": None, "stop": None, "stop_at": None, "resumable": resumable,
    }


def check_job(lease: dict) -> None:
    """Refuse a job the GPU rule could never judge right: a GPU job states its VRAM (one that
    declares 0 would be admitted beside anything), and a machine whose
    config names no GPU adapter can never read its GPU, so a GPU job would wait for ever. The
    user's game is never judged: it is let be."""
    if not lease["gpu"] or lease["kind"] == "game":
        return
    if lease["vram_mib"] <= 0:
        raise Refused("a GPU job declares its VRAM: --vram-mib N")
    if A.gpu_adapter() is None:
        raise Refused(f"{lease['name']} is a GPU job, and the config names no GPU adapter "
                      "(gpu.adapter none): it could never start here")


def _number(p: G.Paths) -> int:
    path = p.broker / ".ticket"
    n = int(path.read_text()) + 1 if path.exists() else 1
    G.write_atomic(path, str(n).encode())
    return n


def enter(p: G.Paths, lease: dict) -> dict:
    """Give a new lease its id and put it on file (under the lock)."""
    lease["id"] = f"{_number(p):06d}-{G.slug(lease['name'])}"
    if lease["scoped"]:
        lease["scope"] = A.scope_unit(lease["id"])
    write_lease(p, lease)
    return lease


def start(p: G.Paths, lease: str, slot: int | None = None, standby_mib: int | None = None) -> dict:
    """A waiter that may start becomes running (under the lock), with its class slot if any."""
    # A pre-upgrade protected process has no cookie. Give *new* neighbours
    # a distinct one instead; never modify a process already running.
    legacy = any(j["state"] == "running" and j.get("no_standby")
                 and not j.get("smt_guard") for j in read_leases(p))
    current = read_lease(p, lease)
    smt_guard = bool(current and current["scoped"] and (current.get("no_standby") or legacy))
    return update(p, lease, state="running", started=time.time(), why=None, slot=slot,
                  smt_guard=smt_guard,
                  standby_mib=standby_mib, was_standby=bool(standby_mib),
                  standby_pct=settings(p)["overbook_pct"] if standby_mib else 0)


def settle(p: G.Paths) -> None:
    """End every lease that no longer stands. Call it under no lock. No leases directory: no
    lease, and a look creates nothing."""
    if not leases_dir(p).exists():
        return
    with locked(p):
        now = time.time()
        for c in read_leases(p):
            if not lease_live(c, now):
                finish(p, c, "owner gone")


def _kernel_killed(lease: dict, code: int | None) -> bool:
    """Whether the kernel killed the job at its limit, by its scope's Result. systemd hears of the
    kill a moment after the job's parent does, so a SIGKILL with no stop of ours gets OOM_READ_S to
    show. A scope that ended badly is cleared for the next look."""
    scope = lease["scope"]
    result = A.unit_result(scope)
    wait = code == 128 + signal.SIGKILL and not lease["stop"]
    end = time.time() + OOM_READ_S
    while wait and result == "success" and time.time() < end:
        time.sleep(0.1)
        result = A.unit_result(scope)
    if result in (None, "success"):
        return False
    try:
        systemctl("reset-failed", scope)
    except Failed as e:
        print(f"[broker] {e}", file=sys.stderr, flush=True)
    return result == "oom-kill"


def finish(p: G.Paths, lease: dict, how: str, code: int | None = None) -> dict:
    """End a lease (under the lock): record how, with the job's name and limit, and remove it. A
    kernel kill shows in the scope's Result; the broker's own stop in the lease. Returns the row."""
    if lease["stop"]:
        how = lease["stop"]
    if lease["scope"] and _kernel_killed(lease, code):
        how = "oom"
    row = {"id": lease["id"], "name": lease["name"], "kind": lease["kind"],
           "project": lease["project"], "agent": lease["agent"], "card": lease["card"],
           "how": how, "code": code,
           "ram_mib": lease["ram_mib"], "max_mib": lease["max_mib"], "peak_mib": lease["peak_mib"],
           "started": lease["started"], "ended": time.time(),
           "available_mib": meminfo(p)["available"]}
    row["scoped"] = lease["scoped"]
    if lease.get("was_standby"):
        row["was_standby"] = True
    if "peak_load" in lease:
        row["peak_load"] = lease["peak_load"]
    row["text"] = ended_text(row)
    _record(p, row)
    lease_path(p, lease["id"]).unlink(missing_ok=True)
    return row


def ended_text(row: dict) -> str:
    """How a job ended, as the page and its supervisor say it. A stop at a limit names the job and
    the limit, and says the machine is fine: KDE's alert for the same kill says the opposite."""
    name, top = row["name"], gib(row["max_mib"])
    free = f"{gib(row['available_mib'])} GiB available"
    how = row["how"]
    if how == "limit":
        return (f"{name} stopped at its {top} GiB limit (peak {gib(row['peak_mib'])} GiB); "
                f"{free}: the machine is fine")
    if how == "oom":
        return (f"{name} killed by the kernel at its {top} GiB limit; {free}: the job hit its "
                "own limit and the machine is fine, whatever KDE's alert says")
    if how == "shed":
        return f"{name} stopped by the guard: memory was short ({free})"
    if how == "room":
        return f"{name} stopped to make room for the user"
    if how == "user":
        return f"{name} stopped by hand"
    if how == "owner gone":
        return f"{name} ended with its owner"
    return f"{name} {how}" + (f", exit {row['code']}" if row["code"] else "")


def end(p: G.Paths, lease: str) -> str:
    """End a reservation now; a pause it owns goes with it."""
    with locked(p):
        c = read_lease(p, lease)
        if c is None:
            raise Refused(f"no lease {lease}")
        if c["scope"] and populated(c["scope"]):
            raise Refused(f"{lease} still runs: stop it (broker stop {lease})")
        finish(p, c, "ended")
    G.lift_ownerless_pause(p)
    return f"{lease} ended"


def renew(p: G.Paths, lease: str, ttl_min: float | None) -> str:
    with locked(p):
        c = read_lease(p, lease)
        if c is None:
            raise Refused(f"no lease {lease}")
        if c["ttl_s"] is None:
            raise Refused(f"{lease} ends with its owner: it has no TTL to renew")
        ttl = c["ttl_s"] if ttl_min is None else ttl_min * 60
        update(p, lease, renewed=time.time(), ttl_s=ttl)
    return f"{lease} good for {ttl / 60:g} min more"


# --- scopes --------------------------------------------------------------------------------------


def ensure_slice(p: G.Paths, st: dict | None = None) -> None:
    """Set the slice's limits: every brokered job together, in the kernel, with no guard running.
    Runtime properties, gone at the next reboot. A scratch state sets its own slice only if a
    test named one (CONTROLROOM_SLICE). st: the settings, if not those on file."""
    if config.scratch() and not config.test_var("CONTROLROOM_SLICE"):
        return
    st = st or settings(p)
    systemctl("set-property", "--runtime", A.slice_name(),
              f"CPUWeight={st['slice_cpu_weight']}",
              f"MemoryHigh={int(st['slice_high_gib'] * GIB)}M",
              f"MemoryMax={int(st['slice_max_gib'] * GIB)}M",
              f"MemorySwapMax={int(st['slice_swap_gib'] * GIB)}M")


def scope_argv(lease: dict, command: list[str]) -> list[str]:
    """The command in the lease's own scope (adapters.scope_argv): its pid, process group,
    session, descriptors, environment and directory are the caller's. OOMPolicy=kill takes the
    whole group down at MemoryMax. The description names the job and its limit, as KDE's alert
    may show it (docs/REFERENCE.md)."""
    high = lease.get("standby_mib") or lease["ram_mib"]
    props = [f"MemoryHigh={high}M", f"MemoryMax={lease['max_mib']}M",
             f"MemorySwapMax={lease['swap_mib']}M", f"CPUWeight={CPU_WEIGHT[lease['prio']]}",
             "OOMPolicy=kill", f"TimeoutStopSec={STOP_GRACE_S}"]
    if lease["cpu_limit"]:
        props.append(f"CPUQuota={int(lease['cpu_limit'] * 100)}%")
    return A.scope_argv(lease["scope"], f"{lease['name']} (limit {gib(lease['max_mib'])} GiB)",
                        props, command)


def scope_env(env: dict[str, str], lease: dict) -> dict[str, str]:
    """A job's environment in a scope: BROKER_LEASE for a nested `broker run`, whose it is as
    CONTROLROOM_PROJECT and CONTROLROOM_AGENT (when known), and what systemd-run needs to reach
    the user manager (a card's environment may lack it)."""
    own = {"CONTROLROOM_PROJECT": lease["project"]}
    if lease["agent"]:
        own["CONTROLROOM_AGENT"] = lease["agent"]
    return env | own | {"BROKER_LEASE": lease["id"],
                        "XDG_RUNTIME_DIR": env.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")}


def job_setup(lease: dict):
    """What the job's first process does before it runs the command (a Popen preexec_fn), or
    None: nice, CPU affinity and the timing cookie. All pass through systemd-run --scope to the
    command. The scope cannot carry them: systemd-run refuses Nice= for a scope ("Unknown
    assignment"), and AllowedCPUs= needs the cpuset controller, which the user manager is not
    given (measured, systemd 262). A job may lower its priority, never raise it: a caller already
    nicer than the kind keeps its own."""
    nice = lease["nice"]
    cpus = None if lease["affinity"] is None else cpu_list(lease["affinity"])
    smt_guard = lease.get("smt_guard")
    if nice is None and cpus is None and not smt_guard:
        return None

    def apply() -> None:
        if nice is not None and nice > os.getpriority(os.PRIO_PROCESS, 0):
            os.setpriority(os.PRIO_PROCESS, 0, nice)
        if cpus is not None:
            os.sched_setaffinity(0, cpus)
        if smt_guard:
            err = A.set_core_cookie()
            if err is not None:
                print(f"[broker] {lease['name']}: could not set core-scheduling cookie "
                      f"(--no-standby): {err}; running without it", file=sys.stderr, flush=True)

    return apply


def limit_risk(c: dict, new: dict, u: dict | None) -> str | None:
    """What lowering a running job's limits would do to it at once, or None. The page says the
    same before it sends them."""
    if u is None:
        return None
    held = u["private"] + u["swap"]
    if new["max_mib"] < c["max_mib"] and u["private"] >= LIMIT_STOP * new["max_mib"]:
        return (f"it holds {gib(u['private'])} GiB, so a limit of {gib(new['max_mib'])} GiB stops "
                "or kills it at once")
    if new["ram_mib"] < c["ram_mib"] and held > new["ram_mib"]:
        return f"it holds {gib(held)} GiB, so a need of {gib(new['ram_mib'])} GiB slows it at once"
    if new["swap_mib"] < c["swap_mib"] and u["swap"] > new["swap_mib"]:
        return (f"it has {gib(u['swap'])} GiB in swap, more than an allowance of "
                f"{gib(new['swap_mib'])} GiB")
    return None


def set_limits(p: G.Paths, lease: str, ram_mib: int | None = None, max_mib: int | None = None,
               swap_mib: int | None = None, cpu_limit: float | None = None,
               confirm: bool = False) -> str:
    """Change a job's limits, live: a throttled job speeds up at once. cpu_limit 0 lifts its cap.
    A card keeps them for its next attempt. Limits that would hurt the job at once (limit_risk)
    need confirm, as a stop does. systemd is asked under no lock: it may take its time."""
    c = read_lease(p, lease)
    if c is None:
        raise Refused(f"no lease {lease}")
    if c.get("standby_mib"):
        raise Refused(f"{c['name']} is on RAM standby: wait for its full need before changing limits")
    new = {"ram_mib": c["ram_mib"] if ram_mib is None else ram_mib,
           "max_mib": c["max_mib"] if max_mib is None else max_mib,
           "swap_mib": c["swap_mib"] if swap_mib is None else swap_mib}
    check_limits(new)
    check_fit(p, new)
    cpu = c["cpu_limit"] if cpu_limit is None else (cpu_limit or None)
    if c["state"] == "running" and c["scope"]:
        risk = limit_risk(c, new, scope_usage(c))
        if risk and not confirm:
            raise Refused(f"{c['name']}: {risk}: this needs the confirm step (broker limit --yes, "
                          "or the page's second click)")
        systemctl("set-property", "--runtime", c["scope"], f"MemoryHigh={new['ram_mib']}M",
                  f"MemoryMax={new['max_mib']}M", f"MemorySwapMax={new['swap_mib']}M",
                  f"CPUQuota={int(cpu * 100)}%" if cpu else "CPUQuota=")
    with locked(p):
        update(p, lease, cpu_limit=cpu, **new)
    if c["card"]:
        with G.locked(p):
            G.update(p, c["card"], **new)
    return (f"{c['name']}: need {gib(new['ram_mib'])} GiB, limit {gib(new['max_mib'])} GiB, swap "
            f"{gib(new['swap_mib'])} GiB" + (f", at most {cpu:g} CPU threads" if cpu else ""))


def freeze(p: G.Paths, lease: dict, by: str) -> None:
    """Freeze a running job: it stops growing at once and keeps its memory. Under no lock: systemd
    may take its time."""
    systemctl("freeze", lease["scope"])
    with locked(p):
        update(p, lease["id"], frozen_by=by, frozen_at=time.time())


def thaw(p: G.Paths, lease: dict) -> None:
    systemctl("thaw", lease["scope"])
    with locked(p):
        update(p, lease["id"], frozen_by=None, frozen_at=None)


def thaw_card(p: G.Paths, job: str) -> None:
    """Thaw a frozen card before a stop signal: it would hold SIGTERM back, and SIGKILL would land
    with no checkpoint saved. The stop goes on whatever this does."""
    frozen = next((c for c in read_leases(p) if c["card"] == job and c["frozen_by"]), None)
    if frozen is None:
        return
    try:
        thaw(p, frozen)
    except Failed as e:
        print(f"[broker] {job} stays frozen, so it cannot save: {e}", file=sys.stderr, flush=True)


def _stopping(c: dict, now: float) -> bool:
    """Whether a stop of this job is in hand. One that took too long may be tried again."""
    return bool(c["stop"]) and now - c["stop_at"] < STOP_RETRY_S


def _forget_stop(p: G.Paths, lease: dict) -> None:
    """A stop that did not happen: the job can be stopped again, and a card shed in it stays out of
    the requeue list. Left marked, it would be exempt from stops for good."""
    with locked(p):
        update(p, lease["id"], stop=None, stop_at=None)
        if lease["card"] in _to_requeue(p):
            _write_requeue(p, [c for c in _to_requeue(p) if c != lease["card"]])


def stop(p: G.Paths, lease: dict, how: str, why: str, background: bool = False) -> None:
    """Stop a running job: SIGTERM, SIGKILL after STOP_GRACE_S; not an OOM, so KDE raises no alert.
    A frozen job is thawed first: a frozen scope ignores `systemctl stop` (systemd 262, measured)
    and a frozen process holds SIGTERM back. A card goes through `gpujob interrupt`, which takes
    up to its 30 s grace, so the guard does that on the side (background). A card shed for memory
    goes back to its gate once it has stopped; any other stays interrupted: one at its limit
    would only hit it again. A stop that fails leaves no mark, and a job thawed for it frozen
    again. Under no lock: systemd may take its time, and a card's stop takes the queue lock."""
    with locked(p):
        fresh = update(p, lease["id"], stop=how, stop_at=time.time())
    if fresh is None:
        return
    thawed = False
    try:
        if fresh["card"]:  # first, as a stop on the side could not say so: the next job goes
            refused = G.interruptible(G.read_card(p, fresh["card"]))
            if refused is not None:
                raise Failed(refused)
        if fresh["frozen_by"]:
            thaw(p, fresh)
            thawed = True
        if not fresh["card"]:
            systemctl("stop", "--no-block", fresh["scope"])
            return
        if how == "shed":
            with locked(p):
                _write_requeue(p, sorted({*_to_requeue(p), fresh["card"]}))
        if not background:
            G.interrupt(p, fresh["card"], why)
    except ENV_ERRORS:
        _forget_stop(p, fresh)
        if thawed:
            _refreeze(p, fresh)
        raise
    if background:
        threading.Thread(target=_interrupt, args=(p, fresh, why), daemon=True).start()


def _refreeze(p: G.Paths, lease: dict) -> None:
    """A job thawed for a stop that failed goes back as it was. If that fails too, room's guard
    tries again for room's jobs; another's is said, and stays thawed."""
    try:
        freeze(p, lease, lease["frozen_by"])
    except Failed as e:
        print(f"[broker] {e}", file=sys.stderr, flush=True)
        if lease["frozen_by"] == "room":
            _keep_pending(p, [*room(p)["pending"], lease["id"]])


def _interrupt(p: G.Paths, lease: dict, why: str) -> None:
    try:
        G.interrupt(p, lease["card"], why)
    except ENV_ERRORS as e:  # it ended, or is being cancelled: the card's own end stands
        print(f"guard: {lease['card']} not interrupted: {e}", flush=True)
        _forget_stop(p, lease)


def _to_requeue(p: G.Paths) -> list[str]:
    """The cards the guard shed, this boot: after a reboot they are `controlroom resume`'s to
    offer, as nothing starts by itself then."""
    path = p.broker / "requeue.json"
    if not path.exists():
        return []
    kept = json.loads(path.read_text())
    return kept["cards"] if kept["boot_id"] == G.boot_id() else []


def _write_requeue(p: G.Paths, cards: list[str]) -> None:
    G.write_json(p.broker / "requeue.json", {"boot_id": G.boot_id(), "cards": cards})


def requeue_stopped(p: G.Paths) -> None:
    """Put the cards the guard shed back in the queue, once each has stopped: they wait at their
    gate. One that ended otherwise is left. One whose dispatcher did not start is tried again."""
    settled = []
    for job in _to_requeue(p):
        try:
            card = G.read_card(p, job)
        except KeyError:  # its file has gone: nothing to requeue, nothing to keep the guard for
            settled.append(job)
            continue
        if card["state"] == "running":
            continue
        if card["state"] == "interrupted":
            try:
                G.requeue(p, job)
            except ValueError:
                # The queue checks again under its lock. Another caller may have
                # requeued it since our read; finish that transition, or retain
                # the marker if its processes are still going.
                if G.read_card(p, job)["state"] != "waiting":
                    continue
        if G.read_card(p, job)["state"] == "waiting":
            G.ensure_dispatcher(p)
        settled.append(job)
    if settled:
        with locked(p):
            _write_requeue(p, [c for c in _to_requeue(p) if c not in settled])


# --- a card as a lease (the queue's dispatcher and wrapper) ---------------------------------------


def card_limits(card: dict) -> dict:
    """A card's numbers; one that declares nothing gets the `card` kind's."""
    return limits_of("card", card["ram_mib"], card["max_mib"], card["swap_mib"], card["cpus"])


def _card_lease(p: G.Paths, card: dict, owner: int) -> dict:
    """A card's lease: whose the card is, its limits, and the VRAM it declares (its --vram-mib,
    else its kind's)."""
    return new_lease(p, kind="card", name=card["id"], project=card["project"],
                     agent=card["agent"], prio=card["prio"], owner_pid=owner, card=card["id"],
                     vram_mib=card["min_free_mib"], resumable=card["resumable"],
                     **card_limits(card))


def _card_numbers(p: G.Paths, card: dict) -> dict:
    """What a card's lease takes from the card now: `gpujob limits` may have changed it."""
    fresh = _card_lease(p, card, os.getpid())
    return {k: fresh[k] for k in ("ram_mib", "max_mib", "swap_mib", "cpus", "vram_mib", "prio",
                                  "resumable")}


def _card_waiter(p: G.Paths, job: str) -> dict | None:
    return next((c for c in read_leases(p) if c["card"] == job and c["state"] == "waiting"), None)


def card_why(p: G.Paths, card: dict, gpu: dict | None) -> str | None:
    """Why the broker holds a due card back, or None. It reads only: its place in the line is
    keep_place's. The card is judged like any waiter (docs/DESIGN.md, section 5): a GPU job
    that starts beside an editor or a render when its VRAM, RAM and threads fit. gpu: the queue's
    reading (None: VRAM unjudged). Called under the queue lock (pick)."""
    with locked(p):
        place = _card_waiter(p, card["id"])
        c = place or _card_lease(p, card, os.getpid()) | {"id": f"card-{card['id']}"}
        return review(p, None if place else c, gpu)[c["id"]]


def keep_place(p: G.Paths, due: dict | None) -> None:
    """The dispatcher's card in the broker's line while the broker alone holds it back or it is
    starting, so that jobs behind it wait and it is not starved. due None: no card keeps a place.
    Called under the queue lock."""
    with locked(p):
        for c in read_leases(p):
            if c["card"] and c["state"] == "waiting" and (due is None or c["card"] != due["id"]):
                lease_path(p, c["id"]).unlink(missing_ok=True)
        if due is None:
            return
        place = _card_waiter(p, due["id"])
        if place is None:
            enter(p, _card_lease(p, due, os.getpid()))
        else:
            update(p, place["id"], touched=time.time(), **_card_numbers(p, due))


def claim_card(p: G.Paths, card: dict) -> dict:
    """The card's lease as it starts, owned by its wrapper (this process). Called under the queue
    lock."""
    with locked(p):
        place = _card_waiter(p, card["id"]) or enter(p, _card_lease(p, card, os.getpid()))
        return update(p, place["id"], owner_pid=os.getpid(), owner_start=G.proc_start(os.getpid()),
                      state="running", started=time.time(), why=None, touched=time.time(),
                      **_card_numbers(p, card))


def end_card(p: G.Paths, lease: dict, state: str, code: int) -> str | None:
    """A card's job has ended, its card now `state`: end its lease; returns what to note on the
    card if the kernel killed it at its limit. A stop by the guard is on the card already."""
    with locked(p):
        now = read_lease(p, lease["id"])
        if now is None:
            return None
        row = finish(p, now, "back in the queue" if state == "waiting" else state, code)
    return row["text"] if row["how"] == "oom" else None


# --- running a job -------------------------------------------------------------------------------


def _inside(lease: str) -> bool:
    """Whether this process runs in that lease's scope (BROKER_LEASE alone proves nothing: a
    variable can leak to a process started elsewhere)."""
    return f"/{A.scope_unit(lease)}" in A.own_cgroup()


def _take_slot(p: G.Paths, lease: dict, n: int | None) -> tuple[int | None, str | None]:
    """Take the flock of the lease's class slot n, before its job starts (under the broker lock):
    (the descriptor, which the job inherits, so the lock lives as long as any process of the job,
    or None, None), or (None, why it cannot) when someone outside took it since review looked.
    A flock this process already holds (a legacy `flock <path> broker run ...` handed it down) is
    the job's already. No class: nothing to take. The files are made on demand."""
    if lease["cls"] is None:
        return None, None
    path = p.slot_lock(lease["cls"], n)
    p.locks.mkdir(parents=True, exist_ok=True)
    if any(os.getpid() in f["holders"] for f in A.flocks(path)):
        return None, None
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        who = ", ".join(str(f["pid"]) for f in A.flocks(path)) or "a process gone since"
        return None, f"{lease['cls']}: slot {n} was taken from outside just now (by pid {who})"
    return fd, None


def wait_for_room(p: G.Paths, lease: dict, wait_s: float,
                  out) -> tuple[dict, int | None] | None:
    """Wait in the line until the lease may start; returns it running with the descriptor of its
    class slot's flock (None: no class), or None after wait_s. Never starts without the slot's
    flock: one taken from outside meanwhile sends it back to waiting. Says why it waits at the
    start, on any change and every SAY_EVERY_S."""
    began = said_at = time.time()
    said = None
    fresh = False  # the next pass reads the GPU anew: this GPU job may start
    while True:
        asked = time.time()
        settle(p)
        # A reading whenever a GPU job waits in the line, this one or another: a pass that cannot
        # judge VRAM counts a GPU waiter ahead as started, and would hold that job's RAM and
        # threads against this one for as long as it waits for VRAM. The state's recent reading
        # serves (shared_gpu_reading), but a GPU job starts only on one taken during its own
        # pass, as the GPU may have filled since. Read outside the lock: it takes a moment.
        with locked(p):
            gpu_waits = lease["gpu"] or any(c["gpu"] and c["state"] == "waiting"
                                            for c in read_leases(p))
        gpu = (None if not gpu_waits else shared_gpu_reading(p, asked) if fresh
               else recent_gpu_reading(p))
        with locked(p):
            if update(p, lease["id"], touched=time.time()) is None:
                out(f"[broker] {lease['name']}: its lease was ended while it waited")
                return None
            whys, slots, standby = _review(p, None, gpu)
            why = whys[lease["id"]]
            fresh = why is None and lease["gpu"] and gpu["at"] < asked
            if fresh:  # judged on an older reading: judge it again on a new one, at once
                continue
            if why is None:
                fd, why = _take_slot(p, lease, slots.get(lease["id"]))
                if why is None:
                    return start(p, lease["id"], slots.get(lease["id"]), standby.get(lease["id"])), fd
            update(p, lease["id"], why=why)
        now = time.time()
        waited = now - began
        if why != said or now - said_at >= SAY_EVERY_S:
            out(f"[broker] {lease['name']}: waiting {waited:.0f} s: {why}")
            said, said_at = why, now
        if waited >= wait_s:
            with locked(p):
                lease_path(p, lease["id"]).unlink(missing_ok=True)
            out(f"[broker] {lease['name']}: gave up after {waited:.0f} s: {why}")
            return None
        time.sleep(poll_s())


FROZEN_BY = {"standby": "the guard while RAM is tight (standby)",
             "guard": f"the guard, as memory is short (at most {FREEZE_MAX_S / 60:.0f} min)",
             "room": "Make room, until the user gives it back", "user": "hand, until it is thawed"}


def _supervise(p: G.Paths, lease: dict, argv: list[str], out, slot_fd: int | None = None) -> int:
    """Run the job and wait for it, keeping its peak on the lease and saying when it is frozen, as
    it would look hung otherwise, and once if it turns out to use the GPU undeclared. Stop
    signals go on to the job. slot_fd: its class slot's flock, which the job inherits. Returns
    its exit code."""
    got: list[int] = []
    child: subprocess.Popen | None = None

    def forward(signum, frame):
        if child is None:
            got.append(signum)
        else:
            child.send_signal(signum)

    for sig in G.STOP_SIGNALS:
        signal.signal(sig, forward)
    child = subprocess.Popen(argv, env=scope_env(dict(os.environ), lease),
                             pass_fds=() if slot_fd is None else (slot_fd,),
                             preexec_fn=job_setup(lease))
    for sig in got:
        child.send_signal(sig)
    said, said_at = None, 0.0
    told_gpu = False
    while True:
        try:
            code = child.wait(timeout=poll_s())
            break
        except subprocess.TimeoutExpired:
            used = scope_usage(lease)
            now = read_lease(p, lease["id"])
            if used is not None and now and used["peak"] > now["peak_mib"]:
                with locked(p):
                    update(p, lease["id"], peak_mib=used["peak"])
            if now and now.get("standby_mib") and not guard_running(p):
                ensure_guard(p)  # a parked job must not be stranded by a guard restart
            if now and now["gpu_undeclared"] and not told_gpu:
                out(f"[broker] {lease['name']}: it uses the GPU but declared none, so it counts "
                    "as a GPU job from now on: declare it next time (--vram-mib N, or a GPU kind)")
                told_gpu = True
            by = now["frozen_by"] if now else None
            clock = time.time()
            if by and (by != said or clock - said_at >= SAY_EVERY_S):
                out(f"[broker] {lease['name']}: frozen by {FROZEN_BY[by]}: it keeps its memory "
                    "and does not run")
                said_at = clock
            elif said and not by:
                out(f"[broker] {lease['name']}: thawed: it runs again")
            said = by
    return code if code >= 0 else 128 - code


def run(p: G.Paths, command: list[str], *, kind: str, name: str | None, project: str | None,
        agent: str | None = None, note: str | None = None, prio: str, ram_mib: int | None,
        max_mib: int | None, swap_mib: int | None, cpus: int | None, cpu_limit: float | None,
        vram_mib: int | None, gpu: bool = False, nice: int | None = None, no_standby: bool = False,
        wait_s: float,
        out) -> int:
    """`broker run`. Exit code: the command's own; EXIT_WAITED if it never started."""
    if not command:
        raise Refused("nothing to run: put the command after --")
    if shutil.which(command[0]) is None:
        raise Refused(f"{command[0]}: no such program")
    nested = os.environ.get("BROKER_LEASE")
    if nested and _inside(nested):  # inside a lease: same limits, no line, no new scope
        if no_standby:
            outer = read_lease(p, nested)
            if not outer or outer.get("standby_mib"):
                raise Refused("cannot guarantee no standby inside this lease: pass --no-standby "
                              "to the outer run")
        os.execvp(command[0], command)
    who = name or Path(command[0]).name
    floor = kind_row(kind)["nice"] or 0
    if nice is not None and not floor <= nice <= 19:
        raise Refused(f"--nice must be from {floor} to 19: a job may lower its priority, never "
                      "raise it" + (f" (kind {kind} runs at nice {floor})" if floor else ""))
    lease = new_lease(p, kind=kind, name=who, project=projects.resolve(project, os.getcwd()),
                      agent=projects.agent(agent), note=note,
                      prio=USER if kind == "game" else PRIOS[prio], ram_mib=ram_mib,
                      max_mib=max_mib, swap_mib=swap_mib, cpus=cpus, cpu_limit=cpu_limit,
                      vram_mib=vram_mib, gpu=gpu, nice=nice, classed=True, no_standby=no_standby,
                      owner_pid=os.getpid())
    check_job(lease)
    if lease["scoped"]:
        A.check_session()
    check_fit(p, lease)
    projects.ensure(p, lease["project"])
    with locked(p):
        enter(p, lease)
    try:
        ensure_slice(p)
    except Failed as e:  # its own limits still hold
        out(f"[broker] the limits on all jobs together are not set: {e}")
    ensure_guard(p)
    got = wait_for_room(p, lease, wait_s, out)
    if got is None:
        return EXIT_WAITED
    held, slot_fd = got
    if held["scoped"]:
        out(f"[broker] {who}: started as {held['id']}: need {gib(held['ram_mib'])} GiB, limit "
            f"{gib(held['max_mib'])} GiB, swap {gib(held['swap_mib'])} GiB"
            + (f", {held['cls']} slot {held['slot']}" if held["cls"] else ""))
    if held.get("standby_mib"):
        out(f"[broker] {who}: RAM standby, throttle at {gib(held['standby_mib'])} GiB; "
            "may pause when memory is tight")
    left = vram_left(p) if kind == "game" else None
    if left:
        out(f"[broker] {left}")
    try:
        code = _supervise(p, held, scope_argv(held, command) if held["scoped"] else command, out,
                          slot_fd)
    finally:  # before the lease ends: the slot is never free on file while this process holds it
        if slot_fd is not None:
            os.close(slot_fd)
    try:
        with locked(p):
            now = read_lease(p, held["id"])
            row = finish(p, now, "done" if code == 0 else "failed", code) if now else None
    except ENV_ERRORS as e:  # it has run: its exit code stands, and settle() ends the lease
        out(f"[broker] {who}: its lease is not closed yet: {e}")
        return code
    if row and row["how"] not in ("done", "failed"):
        out(f"[broker] {row['text']}")
    return code


def reserve(p: G.Paths, *, kind: str, name: str, project: str | None, agent: str | None = None,
            note: str | None = None, prio: str, ram_mib: int | None, cpus: int | None,
            vram_mib: int | None, gpu: bool = False, owner_pid: int | None,
            ttl_min: float | None, wait_s: float, out) -> str | None:
    """`broker lease`: wait in the line, then hold resources with no process of its own, until
    its owner goes or its TTL passes (an interactive editor session, a long GPU hold). It waits
    as this process: the owner and TTL take over at its start. A reservation takes no class
    slot. Returns its id; None after wait_s."""
    if owner_pid is None and ttl_min is None:
        raise Refused("a lease needs --owner-pid or --ttl-min: nothing would ever end it")
    owner_start = None if owner_pid is None else G.proc_start(owner_pid)
    if owner_pid is not None and owner_start is None:
        raise Refused(f"owner {owner_pid}: no such process")
    lease = new_lease(p, kind=kind, name=name, project=projects.resolve(project, os.getcwd()),
                      agent=projects.agent(agent), note=note, prio=PRIOS[prio], ram_mib=ram_mib,
                      cpus=cpus, vram_mib=vram_mib, gpu=gpu,
                      owner_pid=os.getpid(), scoped=False)
    check_job(lease)
    check_fit(p, lease)
    projects.ensure(p, lease["project"])
    with locked(p):
        enter(p, lease)
    ensure_guard(p)
    got = wait_for_room(p, lease, wait_s, out)
    if got is None:
        return None
    held = got[0]
    with locked(p):
        update(p, held["id"], owner_pid=owner_pid, owner_start=owner_start, renewed=time.time(),
               ttl_s=None if ttl_min is None else ttl_min * 60)
    return held["id"]


# --- the user comes first ------------------------------------------------------------------------


def local_card(p: G.Paths) -> dict | None:
    """The card running on this machine's GPU, if any."""
    return next((c for c in G.cards(p) if c["state"] == "running" and c["host"] is None), None)


def _owns_pause(p: G.Paths, owner: str) -> bool:
    info = G.pause_info(p)
    return info is not None and info["owner"] == owner


def room(p: G.Paths) -> dict:
    """Whether room is being made for the user, and what was done. It ends with the boot."""
    path = p.broker / "room.json"
    state = {"on": False, "since": None, "until": None, "by": None, "did": [], "pending": [],
             "ended": None, "boot_id": None} | (json.loads(path.read_text()) if path.exists()
                                                else {})
    return state | {"on": state["on"] and state["boot_id"] == G.boot_id()}


def _say_room(p: G.Paths, text: str) -> None:
    with locked(p):
        state = room(p)
        G.write_json(p.broker / "room.json",
                     state | {"did": [*state["did"], {"time": time.time(), "text": text}]})


def _roommates(p: G.Paths, skip: str | None) -> list[dict]:
    """The jobs room freezes: every running job not yet frozen for it, but the user's, one being
    stopped, and the card `skip`, which is being stopped by the pause."""
    now = time.time()
    return [c for c in read_leases(p)
            if c["state"] == "running" and c["scope"] and c["prio"] != USER
            and not _stopping(c, now) and c["frozen_by"] in (None, "guard")
            and (skip is None or c["card"] != skip)]


def room_on(p: G.Paths, by: str) -> str:
    """Make room for the user, at once: the GPU paused before anything else, so that no card can
    start whatever goes wrong after; no new admissions; every job frozen; then a resumable card
    stopped (it takes up to its 30 s grace, so last). A card that cannot resume is frozen, never
    stopped, and keeps its VRAM: freezing costs it no work, and frees the CPU and the GPU's compute.
    A job with no scope yet, or one that would not freeze, is left to the guard, which tries again.
    The guard stops frozen jobs, largest first, while MemAvailable is short of room_target_gib,
    never a card. Everything done is listed in `did`."""
    st = settings(p)
    now = time.time()
    with locked(p):
        if room(p)["on"]:
            raise Refused("room is already being made: give it back first")
        G.write_json(p.broker / "room.json",
                     {"on": True, "since": now, "until": now + st["room_hours"] * 3600, "by": by,
                      "did": [], "pending": [], "ended": None, "boot_id": G.boot_id()})
    ensure_guard(p)
    settle(p)
    note = "make room for the user"
    pause = G.pause_info(p)
    if pause is not None:
        _say_room(p, f"the GPU was already paused: {pause['text'][:100]}")
    else:
        try:
            _say_room(p, G.pause(p, False, by, note, owner="room"))
        except ValueError as e:  # a pause came first: the GPU is paused all the same
            _say_room(p, str(e))
    pause = G.pause_info(p)
    card = local_card(p)
    mode = pause["mode"] if pause else "after_job"
    stopping = card is not None and mode == "now"  # that pause is stopping it: freezing would block
    stoppable = (card is not None and mode == "after_job" and card["resumable"]
                 and G.interruptible(card) is None)
    jobs = _roommates(p, card["id"] if stoppable or stopping else None)
    frozen, starting, refused = [], [], []
    for c in jobs:
        try:
            if c["frozen_by"]:
                with locked(p):
                    update(p, c["id"], frozen_by="room")
            else:
                freeze(p, c, "room")
            frozen.append(c)
        except Failed as e:
            (refused if scope_usage(c) else starting).append(c)
            print(f"[broker] {e}", file=sys.stderr, flush=True)
    _keep_pending(p, [c["id"] for c in starting + refused])
    if frozen:
        held = sum((scope_usage(c) or {"private": 0})["private"] for c in frozen)
        _say_room(p, f"froze {', '.join(c['name'] for c in frozen)}: their CPU is free now; they "
                     f"hold {gib(held)} GiB, which the kernel can swap out")
    elif not jobs:
        _say_room(p, "no job to freeze")
    if starting:
        _say_room(p, f"{', '.join(c['name'] for c in starting)} still starting: frozen as soon as "
                     "it runs")
    if refused:
        _say_room(p, f"could not freeze {', '.join(c['name'] for c in refused)}: the guard tries "
                     "again")
    if stoppable:
        try:
            _say_room(p, G.pause(p, True, by, note, owner="room", expect=card["id"]))
        except ValueError as e:  # it ended, or another took its place: nothing of ours to stop
            _say_room(p, f"{card['id']} was not stopped: {e}")
    elif stopping:
        _say_room(p, f"{card['id']} is being stopped by the pause already on")
    elif card is not None:
        why = ("it cannot resume" if not card["resumable"] else G.interruptible(card)
               or "the pause already on was written by hand, so the broker cannot raise it")
        _say_room(p, f"{card['id']} was not stopped ({why}): it keeps its VRAM")
    gpu = recent_gpu_reading(p)
    vram = "" if "error" in gpu else f", {gpu['total'] - gpu['used']} MiB of VRAM free"
    _say_room(p, f"{gib(meminfo(p)['available'])} GiB of RAM available{vram}")
    return "; ".join(d["text"] for d in room(p)["did"])


def _keep_pending(p: G.Paths, leases: list[str]) -> None:
    """The jobs room has yet to freeze. A job the user thawed by hand is not among them: it stays
    thawed."""
    with locked(p):
        G.write_json(p.broker / "room.json", room(p) | {"pending": leases})


def _thaw_room(p: G.Paths) -> list[str]:
    """Thaw what room froze; a job whose scope has gone has nothing to thaw. Returns the names of
    those that stay frozen: the guard tries again."""
    stuck = []
    for c in read_leases(p):
        if c["frozen_by"] != "room":
            continue
        try:
            thaw(p, c)
        except Failed as e:
            if scope_usage(c) is None:
                with locked(p):
                    update(p, c["id"], frozen_by=None, frozen_at=None)
            else:
                stuck.append(c["name"])
                print(f"[broker] {e}", file=sys.stderr, flush=True)
    return stuck


def room_off(p: G.Paths, why: str = "the user gave it back") -> str:
    """Give the machine back: room ends first, whatever a thaw then does; thaw, lift the pause,
    requeue the card. A card still stopping is requeued when the pause lifts, and a job that would
    not thaw is thawed, by the next call that tries (the guard, within seconds)."""
    settle(p)
    with locked(p):
        state = room(p)
        if not state["on"]:
            raise Refused("no room is being made")
        G.write_json(p.broker / "room.json", state | {"on": False, "ended": time.time()})
    stuck = _thaw_room(p)
    G.lift_ownerless_pause(p)
    done = why
    if _owns_pause(p, "room"):
        games = [c["name"] for c in read_leases(p) if c["kind"] == "game"]
        done += (f"; the GPU stays paused until {', '.join(games)} ends" if games
                 else "; the card resumes once it has stopped")
    if stuck:
        done += f"; could not thaw {', '.join(stuck)}: the guard tries again"
    _say_room(p, done)
    return done


def next_room_stop(p: G.Paths, st: dict, available: int) -> dict | None:
    """The job `room` stops next while MemAvailable is short of its target: the largest frozen."""
    if available >= int(st["room_target_gib"] * GIB):
        return None
    now = time.time()
    frozen = [c for c in read_leases(p) if c["frozen_by"] == "room" and not c["card"]
              and not _stopping(c, now)]
    sized = [(u["private"], c["id"], c) for c in frozen if (u := scope_usage(c))]
    return max(sized, key=lambda x: x[:2])[2] if sized else None


# --- the guard -----------------------------------------------------------------------------------


def _unstoppable(c: dict) -> bool:
    """A card that cannot resume: stopping it loses its work, and it would rerun from scratch. The
    guard and Make room leave it alone and warn; only the user's own stop reaches it."""
    return bool(c["card"]) and not c["resumable"]


def victims(leases: list[dict], used: dict[str, dict]) -> list[dict]:
    """Who goes first when memory is short: lowest priority, jobs before cards, furthest past
    their declared need, then the newest. Never the user's, nor a card that cannot resume, nor a
    job with no scope yet: there is nothing to stop, and it holds nothing."""
    now = time.time()

    def over(c: dict) -> int:
        u = used[c["id"]]
        return u["private"] + u["swap"] - c["ram_mib"]

    alive = [c for c in leases if c["state"] == "running" and c["prio"] != USER and c["scope"]
             and c["id"] in used and not _stopping(c, now) and not _unstoppable(c)]
    return sorted(alive, key=lambda c: (c["prio"], bool(c["card"]), -over(c), -c["started"]))


def others(n: int = 5) -> list[dict]:
    """The largest memory holders outside the broker: {name, mib}. Each terminal tab counts by
    itself: on 2026-10-30 one tab held 100 GiB."""
    found = []
    for top in ("app.slice", "session.slice", "background.slice"):
        for d in (A.manager_cgroup() / top).glob("*"):
            if not d.is_dir():
                continue
            for c in [c for c in d.glob("*.scope") if c.is_dir()] or [d]:
                u = usage(c)
                if u is not None:
                    found.append({"name": pretty_cgroup(c.name), "mib": u["private"] + u["swap"]})
    return sorted(found, key=lambda x: -x["mib"])[:n]


def pretty_cgroup(name: str) -> str:
    """app-org.kde.konsole-4996.scope -> org.kde.konsole; tab(18756).scope -> terminal tab 18756."""
    tab = re.fullmatch(r"tab\((\d+)\)\.scope", name)
    if tab:
        return f"terminal tab {tab.group(1)}"
    return re.sub(r"(-\d+)?(@[0-9a-f]+)?\.(scope|service|slice)$", "", name).removeprefix("app-")


def _settle_step(p: G.Paths, memo: dict) -> None:
    settle(p)
    G.lift_ownerless_pause(p)


def _requeue_step(p: G.Paths, memo: dict) -> None:
    requeue_stopped(p)


def _room_step(p: G.Paths, memo: dict) -> None:
    """Room's end by time; then what room_on and room_off could not do at once: a job that had no
    scope yet or would not freeze, one that would not thaw."""
    st = settings(p)
    state = room(p)
    now = time.time()
    if state["on"] and now >= state["until"]:
        room_off(p, f"room ended by itself after {st['room_hours']:g} h")
        return
    if now - memo.get("room", 0) < THAW_EVERY_S:
        return
    memo["room"] = now
    if not state["on"]:
        _thaw_room(p)
        return
    still = []
    for lease in state["pending"]:
        c = read_lease(p, lease)
        if c is None or c["state"] != "running" or c["frozen_by"]:
            continue
        if scope_usage(c) is None:
            still.append(lease)
            continue
        try:
            freeze(p, c, "room")
            _say_room(p, f"froze {c['name']}, which was starting")
        except Failed as e:
            still.append(lease)
            print(f"guard: {e}", flush=True)
    if still != state["pending"]:
        _keep_pending(p, still)


def _limit_step(p: G.Paths, memo: dict) -> None:
    """Peaks, and a job at its limit: stopped before the kernel would kill it. A card that cannot
    resume stays: the user can still raise its limit, and it may never reach it."""
    now = time.time()
    for c in read_leases(p):
        u = scope_usage(c)
        if u is None or _stopping(c, now):
            continue
        if u["peak"] > c["peak_mib"]:
            with locked(p):
                update(p, c["id"], peak_mib=u["peak"])
        if u["private"] < LIMIT_STOP * c["max_mib"]:
            continue
        top = gib(c["max_mib"])
        if _unstoppable(c):
            _warn(p, memo, f"limit-{c['id']}", c["name"], meminfo(p)["available"],
                  f"{c['name']} holds {gib(u['private'])} GiB, at its {top} GiB limit, and cannot "
                  "resume, so the guard leaves it: raise its limit (broker limit), or the kernel "
                  "kills it there", kind=NEAR_LIMIT, project=c["project"], agent=c["agent"])
            continue
        try:
            stop(p, c, "limit", f"reached its {top} GiB memory limit", background=True)
        except ENV_ERRORS as e:  # the next job's limit still counts, and the next tick tries again
            print(f"guard: {e}", flush=True)


def _stop_first(p: G.Paths, order: list[dict], how: str, why: str) -> dict | None:
    """Stop the first of `order` that can be: one that fails does not spare the rest."""
    for c in order:
        try:
            stop(p, c, how, why, background=True)
            return c
        except ENV_ERRORS as e:
            print(f"guard: {e}", flush=True)
    return None


def _park_standby(p: G.Paths, jobs: list[dict]) -> None:
    """One bounded systemctl call for the whole surge, newest first. Multi-unit freeze
    can partly succeed (e.g. a scope exited). Record observed successes, report the error
    and retry the others next tick. Never assume a freeze gives the machine pages back."""
    succeeded = False
    try:
        systemctl("freeze", *(c["scope"] for c in jobs))
        succeeded = True
    finally:
        with locked(p):
            for c in jobs:
                if not succeeded and not (scope_usage(c) or {}).get("frozen"):
                    continue
                current = read_lease(p, c["id"])
                if current and not current["frozen_by"] and not current["stop"]:
                    update(p, c["id"], frozen_by="standby", frozen_at=time.time())


def _standby_step(p: G.Paths, memo: dict) -> None:
    """Protect the entire cohort on every tick. Park newest first; only one oldest
    eligible job gets to spend restored headroom after a fresh stable interval."""
    now = time.time()
    running = [c for c in read_leases(p) if c["state"] == "running"]
    jobs = sorted((c for c in running if c.get("standby_mib")),
                  key=lambda c: (c["started"], c["id"]))
    if not jobs or room(p)["on"]:
        memo.pop("recovery", None)
        memo.pop("runway", None)
        return
    uses = {c["id"]: scope_usage(c) for c in running}
    st, mem = settings(p), meminfo(p)
    room_mib = _slice_room(st)
    pressure = room_mib is None or mem["swap_free"] < GIB
    left, idle, _, _ = _capacity(p, st, mem, running, uses, room_mib or 0, now)
    # Reserve for another sampling interval if headroom is falling quickly. No lending
    # against an older guard's jobs; a setting change affects new admissions only.
    raw = min(room_mib or 0, mem["available"] - int(st["floor_gib"] * GIB))
    last, previous = memo.get("runway", (now, raw))
    memo["runway"] = now, raw
    if 0 < now - last < GUARD_FRESH_S:
        left -= max(0, previous - raw)
    pct = max(c.get("standby_pct", 0) for c in jobs)
    credit = _credit(idle, pct, mem)

    # Private pages and swapped-out bytes are charged even for parked jobs. Reserve
    # growth to the throttle only while running, with half the launch cushion as a brake.
    active = {}
    park = set()
    for c in jobs:
        cid = c["id"]
        u = uses[cid]
        if not _ordinary(c) or (c["frozen_by"] == "standby" and not c["stop"] and u):
            continue
        active[cid] = _pending(c, u) + STANDBY_PAD // 2
        if c["frozen_by"] or c["stop"]:
            continue
        if not u:
            if populated(c["scope"]):
                park.add(cid)
        elif pressure or _near_high(c, u):
            park.add(cid)
    left -= sum(active.values())
    deficit = -left - credit - sum(active[cid] for cid in park)
    for c in reversed(jobs):
        if deficit <= 0:
            break
        cid = c["id"]
        if cid in active and not c["frozen_by"] and not c["stop"] and uses[cid] and cid not in park:
            park.add(cid)
            deficit -= active[cid]
    if park:
        memo.pop("recovery", None)
        _park_standby(p, [c for c in reversed(jobs) if c["id"] in park])
        return

    # Promote against strict headroom, not idle credit. Otherwise a small job can
    # resume capped, but not one that grew into the brake (no thaw/reclaim loop).
    for c in jobs:
        cid = c["id"]
        u = uses[cid]
        if pressure or not u or c["stop"] or c["frozen_by"] not in (None, "standby"):
            continue
        held = u["private"] + u["swap"]
        # A newly detected GPU job already costs its full need in _capacity.
        growth = max(0, c["ram_mib"] - held) if _ordinary(c) else 0
        promote = left + active.get(cid, 0) >= growth + STANDBY_PAD
        resume = (_ordinary(c) and c["frozen_by"] == "standby" and held < c["standby_mib"] * 0.65
                  and left + credit >= _pending(c, u) + STANDBY_PAD
                  and u["stalled"] < PRESSURE_PCT)
        if promote or resume:
            break
    else:
        memo.pop("recovery", None)
        return
    key = cid, promote
    prev, since, last = memo.get("recovery", (None, now, now))
    if prev != key or not 0 <= now - last < GUARD_FRESH_S:
        since = now
    memo["recovery"] = key, since, now
    if now - since < STANDBY_RECOVERY_S:
        return

    # Do not let a concurrent loan spend the same headroom while systemd raises the
    # throttle. Never hold the lock over a bus call. A failed operation stays marked.
    with locked(p):
        current = read_lease(p, cid)
        live = {j["id"] for j in read_leases(p) if j["state"] == "running"}
        if (not current or current["frozen_by"] != c["frozen_by"] or current["stop"]
                or _ordinary(current) != _ordinary(c) or room(p)["on"] or live != set(uses)):
            memo.pop("recovery", None)
            return
        update(p, cid, standby_changing=True)
    target = c["ram_mib"] if promote else c["standby_mib"]
    systemctl("set-property", "--runtime", c["scope"], f"MemoryHigh={target}M")
    if c["frozen_by"] == "standby":
        current = read_lease(p, cid)
        if not current or current["frozen_by"] != "standby" or current["stop"]:
            return
        thaw(p, current)
    with locked(p):
        update(p, cid, standby_changing=False, standby_mib=None if promote else target)
    memo.pop("recovery", None)


def _memory_step(p: G.Paths, memo: dict) -> None:
    """Below the lines, shed one job and wait for the effect; above the floor, thaw. A guard's
    freeze is bounded: after FREEZE_MAX_S the job is thawed, or stopped if memory is still short."""
    now = time.time()
    if now - memo.get("shed", 0) < SHED_COOL_S:
        return
    st = settings(p)
    available = meminfo(p)["available"]
    hard, soft, floor = (int(st[k] * GIB) for k in ("hard_gib", "soft_gib", "floor_gib"))
    leases = read_leases(p)
    used = {c["id"]: u for c in leases if (u := scope_usage(c)) is not None}
    order = victims(leases, used)
    long_frozen = [c for c in leases if c["frozen_by"] == "guard"
                   and now - c["frozen_at"] >= FREEZE_MAX_S]
    if long_frozen and available >= soft:
        thaw(p, long_frozen[0])
        memo["shed"] = now
    elif long_frozen and _stop_first(p, long_frozen, "shed", f"frozen {FREEZE_MAX_S / 60:.0f} min "
                                     "and memory is still short"):
        memo["shed"] = now
    elif room(p)["on"] and (big := next_room_stop(p, st, available)):
        memo["shed"] = now
        stop(p, big, "room", "to make room for the user", background=True)
        _say_room(p, f"stopped {big['name']}: {gib(available)} GiB available, wanted "
                     f"{st['room_target_gib']:g}")
    elif available < hard:
        if _stop_first(p, order, "shed", f"only {gib(available)} GiB of memory available"):
            memo["shed"] = now
        else:  # none left, or none that would stop
            _warn_outside(p, memo, available, leases, used)
    elif available < soft:
        ready = [c for c in order if not c["frozen_by"] and not c["card"]
                 and not c.get("standby_mib")]
        if ready:
            freeze(p, ready[0], "guard")
            memo["shed"] = now
        elif not order:
            _warn_outside(p, memo, available, leases, used)
    elif available >= floor and now - memo.get("thawed", 0) >= THAW_EVERY_S:
        back = [c for c in reversed(order) if c["frozen_by"] == "guard"]
        if back:
            thaw(p, back[0])
            memo["thawed"] = now


def _gpu_step(p: G.Paths, memo: dict) -> None:
    """Undeclared GPU use (mark_undeclared): the GPU is read every GPU_LOOK_S while a job that
    declared none runs, and only then. A reading that fails is said once per new error: the GPU
    jobs waiting say it too, and stay waiting."""
    now = time.time()
    if now - memo.get("gpu", 0) < GPU_LOOK_S:
        return
    if not any(_undeclared_candidate(c) for c in read_leases(p)):
        return
    memo["gpu"] = now
    gpu = recent_gpu_reading(p)
    if "error" in gpu:
        if memo.get("gpu_error") != gpu["error"]:
            print(f"guard: undeclared GPU use is not looked for while the GPU cannot be read: "
                  f"{gpu['error']}", flush=True)
            memo["gpu_error"] = gpu["error"]
        return
    memo.pop("gpu_error", None)
    mark_undeclared(p, gpu)


def _timing_step(p: G.Paths, memo: dict) -> None:
    """One clock for all waiters. Never infer idleness from a missing cgroup."""
    counters = {}
    for c in read_leases(p):
        if c["state"] != "running" or not c["scope"]:
            continue
        try:
            counters[c["id"]] = read_kv(A.scope_dir(c["scope"]) / "cpu.stat")["usage_usec"]
        except (OSError, KeyError, ValueError):
            continue  # scope gone or unreadable: full charge until a new window fills
    if counters or "cpu_samples" in memo:
        timing.sample(p.broker, memo, counters)


def _load_step(p: G.Paths, memo: dict) -> None:
    """Keep the peak one-minute load sampled during each ordinary long run."""
    now = time.time()
    if now - memo.get("load_sample", 0) < 10:
        return
    memo["load_sample"] = now
    for c in read_leases(p):
        if (c["state"] != "running" or c["stop"] or c["frozen_by"] or c["card"] or c["gpu"]
                or c.get("was_standby") or now - c["started"] < WARM_S):
            continue
        if c["scope"]:
            load = os.getloadavg()[0]
        else:
            continue
        if load is not None and 0 <= load < 2**31 and load > c.get("peak_load", -1):
            with locked(p):
                update(p, c["id"], peak_load=load)


GUARD_STEPS = (_settle_step, _requeue_step, _room_step, _standby_step, _limit_step,
               _memory_step, _timing_step, _gpu_step, _load_step)


def guard_tick(p: G.Paths, memo: dict, out=print) -> None:
    """One second of the guard. memo: when it last shed, thawed and warned. Each step stands alone:
    a refusal or a slow systemd in one, reported, leaves the others to run, and the next tick
    tries it again."""
    for step in GUARD_STEPS:
        try:
            step(p, memo)
        except ENV_ERRORS as e:
            out(f"guard: {step.__name__}: {e}", flush=True)


def _warn(p: G.Paths, memo: dict, key: str, name: str, available: int, text: str,
          kind: str = "pressure", project: str | None = None, agent: str | None = None) -> None:
    """Put a warning on the page and in an alert, once per WARN_EVERY_S. kind: what the page calls
    it. project, agent: the job's it is about (None: no job's, as memory outside the broker)."""
    now = time.time()
    if now - memo.get(key, 0) < WARN_EVERY_S:
        return
    memo[key] = now
    with locked(p):
        _record(p, {"id": f"{key}-{now:.0f}", "name": name, "kind": kind, "project": project,
                    "agent": agent, "card": None, "how": "pressure", "code": None, "ram_mib": 0,
                    "max_mib": 0, "peak_mib": 0, "started": None, "ended": now,
                    "available_mib": available,
                    "text": text})


def _warn_outside(p: G.Paths, memo: dict, available: int, leases: list[dict],
                  used: dict[str, dict]) -> None:
    """Memory is short and nothing brokered is left to stop: name what holds it. The broker never
    touches what is not its own, nor a card that cannot resume."""
    kept = [f"{c['name']} {gib(used[c['id']]['private'])} GiB" for c in leases
            if _unstoppable(c) and c["id"] in used]
    left = f"cards that cannot resume, left running: {', '.join(kept)}; " if kept else ""
    top = ", ".join(f"{o['name']} {gib(o['mib'])} GiB" for o in others(3))
    _warn(p, memo, "outside", "outside the broker", available,
          f"only {gib(available)} GiB of memory available and nothing brokered is left to stop; "
          f"{left}outside the broker: {top}")


def guard_running(p: G.Paths) -> bool:
    """Whether a guard holds <state>/broker/.guard.lock. No lock file: none ever started here."""
    if not (p.broker / ".guard.lock").exists():
        return False
    with open(p.broker / ".guard.lock", "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def ensure_guard(p: G.Paths) -> str | None:
    """Start a guard unless one runs, or one was spawned in the last SPAWN_GAP_S. Returns the
    unit it started, or None (one runs or is starting; or it could not start, which is said)."""
    with locked(p):
        mark = p.broker / ".guard.spawned"
        if guard_running(p):
            return None
        if mark.exists() and time.time() - mark.stat().st_mtime < SPAWN_GAP_S:
            return None
        mark.touch()
    try:
        return G.spawn_unit(A.unit("guard"), [sys.executable, "-u", str(SCRIPT), "guard"],
                            p.broker / "guard.log", G.ROOT)
    except (OSError, subprocess.SubprocessError) as e:  # the next call tries again
        print(f"[broker] the guard did not start: {e}", file=sys.stderr, flush=True)
        return None


def anything_to_guard(p: G.Paths) -> bool:
    info = G.pause_info(p)
    return bool(read_leases(p) or room(p)["on"] or _to_requeue(p)
                or (info is not None and info["owner"] and not info["stale"]))


def guard(p: G.Paths, out=print) -> int:
    """The guard's loop: one at a time, gone once nothing has been left to guard for a while."""
    leases_dir(p).mkdir(mode=0o700, parents=True, exist_ok=True)
    lockf = open(p.broker / ".guard.lock", "a")
    for _ in range(20):  # a probe holds a shared lock for microseconds
        try:
            fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            time.sleep(0.05)
    else:
        return 0
    for sig in G.STOP_SIGNALS:
        signal.signal(sig, G._raise)
    out(f"guard: pid {os.getpid()} started {time.strftime('%F %T')}", flush=True)
    memo: dict = {}
    idle = None
    try:
        while True:
            guard_tick(p, memo, out)
            try:
                (p.broker / ".standby-v2").touch()  # understands shared standby
            except OSError as e:
                out(f"guard: standby disabled: {e}", flush=True)
            idle = None if anything_to_guard(p) else idle or time.time()
            if idle is not None and time.time() - idle >= guard_idle_s():
                out(f"guard: nothing to guard; exiting {time.strftime('%F %T')}", flush=True)
                return 0
            time.sleep(poll_s())
    except G.Stop as s:
        out(f"guard: stopped by {s}", flush=True)
        return 128 + s.signum


# --- what the page and `status` show -------------------------------------------------------------


_cpu_seen: dict[str, tuple[float, int]] = {}  # a key -> (time, CPU microseconds) at the last look


def _rate(key: str, usec: int, now: float) -> float | None:
    """Threads' worth of CPU since the last look at this key: None the first time, and after a
    look more than RATE_GAP_S ago (the page's server builds nothing while no page polls: that
    rate would be an average over the gap, not the CPU now)."""
    last = _cpu_seen.get(key)
    _cpu_seen[key] = (now, usec)
    if last is None or now <= last[0] or now - last[0] > RATE_GAP_S:
        return None
    return (usec - last[1]) / 1e6 / (now - last[0])


def _machine_cpu(now: float) -> float | None:
    fields = [int(v) for v in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
    busy = sum(fields) - fields[3] - fields[4]  # not idle, not iowait
    return _rate("machine", busy * 10_000, now)  # USER_HZ is 100


def job_state(c: dict, u: dict | None) -> str:
    """A job's standing, by the limit ladder (docs/REFERENCE.md)."""
    if c["stop"]:
        return "stopping"
    if c["frozen_by"]:
        return "frozen"
    if u is None:
        return "starting" if c["scope"] else "reserved"
    if u["private"] + u["swap"] > c["ram_mib"]:
        return "throttled" if u["stalled"] >= THROTTLED_FULL else "over need"
    return "running"


def job_row(c: dict, u: dict | None, now: float, vram: dict[str, int]) -> dict:
    """A running lease as the page and `status` show it. vram: measured (MiB by lease)."""
    return {
        "id": c["id"], "name": c["name"], "kind": c["kind"], "project": c["project"],
        "agent": c["agent"], "note": c["note"], "prio": c["prio"], "card": c["card"],
        "state": job_state(c, u), "started": c["started"], "ram_mib": c["ram_mib"],
        "standby_mib": c.get("standby_mib"), "no_standby": bool(c.get("no_standby")),
        "max_mib": c["max_mib"], "swap_mib": c["swap_mib"], "cpus": c["cpus"],
        "cpu_limit": c["cpu_limit"], "vram_mib": c["vram_mib"],
        "used_mib": u["private"] if u else None, "swap_used_mib": u["swap"] if u else None,
        "peak_mib": max(c["peak_mib"], u["peak"] if u else 0),
        "cpu_used": _rate(c["id"], u["cpu_usec"], now) if u else None,
        "vram_used_mib": vram.get(c["id"]), "gpu": c["gpu"],
        "gpu_undeclared": c["gpu_undeclared"], "cls": c["cls"], "slot": c["slot"],
        "nice": c["nice"], "affinity": c["affinity"], "frozen_by": c["frozen_by"],
        "ttl_left_s": None if c["ttl_s"] is None else c["renewed"] + c["ttl_s"] - now,
        "limited": bool(c["scope"]), "resumable": c["resumable"],
    }


def unlimited_cards(cards: list[dict], leases: list[dict], now: float) -> list[dict]:
    """Cards running with no lease: started before the broker landed. Measured, not limited."""
    leased = {c["card"] for c in leases}
    rows = []
    for card in cards:
        if card["state"] != "running" or card["host"] is not None or card["id"] in leased:
            continue
        try:
            cg = Path("/proc", str(card["pid"]), "cgroup").read_text().strip().split("::")[1]
        except OSError:  # it ended just now
            continue
        u = usage(Path("/sys/fs/cgroup" + cg))
        rows.append({
            "id": card["id"], "name": card["id"], "kind": "card", "project": card["project"],
            "agent": card["agent"], "note": None, "prio": card["prio"], "card": card["id"],
            "state": "no limits", "started": card["started"], "ram_mib": None, "max_mib": None,
            "swap_mib": None, "cpus": None, "cpu_limit": None, "vram_mib": None,
            "used_mib": u["private"] if u else None, "swap_used_mib": u["swap"] if u else None,
            "peak_mib": u["peak"] if u else None,
            "cpu_used": _rate(card["id"], u["cpu_usec"], now) if u else None,
            "vram_used_mib": None, "gpu": True, "gpu_undeclared": False,
            "cls": None, "slot": None, "nice": None, "affinity": None, "frozen_by": None,
            "ttl_left_s": None, "limited": False, "resumable": card["resumable"]})
    return rows


def _since(pid: int) -> float | None:
    """When a process started (epoch seconds), or None once it is gone."""
    start = G.proc_start(pid)
    return None if start is None else G.boot_time() + start / os.sysconf("SC_CLK_TCK")


def class_rows(p: G.Paths, leases: list[dict]) -> list[dict]:
    """The class slots as the page shows them (docs/DESIGN.md, section 6): per class, who holds
    which slot (a running job, a waiter whose own process holds the flock, or a process outside
    the tool) and who waits for one, in line order."""
    waiting = line(p, [c for c in leases if c["state"] == "waiting"])
    rows = []
    for name, row in config.classes().items():
        holders = []
        for n in range(row["slots"]):
            c = next((c for c in leases if c["state"] == "running" and c["cls"] == name
                      and c["slot"] == n), None)
            if c is not None:
                holders.append({"slot": n, "lease": c["id"], "name": c["name"],
                                "project": c["project"], "agent": c["agent"],
                                "pid": c["owner_pid"], "outside": False, "since": c["started"]})
                continue
            for u in _lock_users(p.slot_lock(name, n), leases):
                w = next((c for c in leases if c["id"] in u["leases"]), None)
                holders.append({
                    "slot": n, "lease": w and w["id"],
                    "name": w["name"] if w else G.cmdline(u["pid"])[:120] or f"pid {u['pid']}",
                    "project": w and w["project"], "agent": w and w["agent"], "pid": u["pid"],
                    "outside": w is None, "since": _since(u["pid"])})
        rows.append({"name": name, "slots": row["slots"], "holders": holders,
                     "waiters": [{"lease": c["id"], "name": c["name"], "project": c["project"],
                                  "pid": c["owner_pid"]} for c in waiting if c["cls"] == name]})
    return rows


def upkeep(p: G.Paths) -> None:
    """What every look at the broker does: end the dead leases, lift a pause whose owner is gone,
    and start the guard again if it died while a lease or the user's room needs it. The page's
    server runs it every few seconds, page or no page."""
    settle(p)
    G.lift_ownerless_pause(p)
    if (read_leases(p) or room(p)["on"]) and not guard_running(p):
        ensure_guard(p)


def ended(p: G.Paths) -> list[dict]:
    """The latest SHOWN_ENDED rows of the history, newest first: the page's, and its alerts."""
    return list(reversed(history(p, SHOWN_ENDED)))


def panel(p: G.Paths, cards: list[dict], gpu: dict) -> dict:
    """The broker's part of the page's state, and `broker status --json`. gpu: a reading
    (adapters.gpu_reading; one with no processes measures nothing). A guard that died is started
    again (upkeep), and a job found using the GPU undeclared is marked (mark_undeclared). A state
    with no broker yet shows an empty one, and nothing is made for it."""
    now = time.time()
    upkeep(p)
    whys = {}
    if leases_dir(p).exists():
        if "error" not in gpu:
            mark_undeclared(p, gpu)
        with locked(p):
            whys = review(p, gpu=gpu)
    leases = read_leases(p)
    state = room(p)
    mem = meminfo(p)
    use = None if "error" in gpu else gpu_use(gpu, leases)
    uses = {c["id"]: scope_usage(c) for c in leases if c["state"] == "running"}
    jobs = [job_row(c, uses[c["id"]], now, use["meas"] if use else {}) for c in leases
            if c["state"] == "running"]
    active = {c["id"]: c for c in leases if c["state"] == "running"}
    for j in jobs:
        c = active[j["id"]]
        if _ordinary(c):
            peak, busy_load = _forecast(p, c, now)
            if peak or busy_load:
                j["forecast"] = {"ram_mib": peak, "load": busy_load}
    jobs += unlimited_cards(cards, leases, now)
    busy = _machine_cpu(now)
    for key in set(_cpu_seen) - {j["id"] for j in jobs} - {"machine"}:
        del _cpu_seen[key]
    waiting = line(p, [c for c in leases if c["state"] == "waiting"])
    return {
        "time": now,
        "memory": mem | {
            "promised": sum(promise_mib(c, uses[c["id"]]) for c in leases
                            if c["state"] == "running"),
            "jobs": sum(u["private"] for u in uses.values() if u),
            "reaper_gib": REAPER_GIB},
        "cpu": {"threads": os.cpu_count(), "busy": busy,
                "load": float(Path("/proc/loadavg").read_text().split()[0]),
                "promised": sum(c["cpus"] for c in leases if c["state"] == "running")},
        "gpu": ({"total": use["total"], "used": use["used"], "other": use["other"],
                 "held": sum(use["held"].values()), "error": None} if use else
                {"total": None, "used": None, "other": None, "held": None,
                 "error": gpu["error"]}),
        "settings": settings(p),
        "jobs": jobs,
        "waiting": [{"id": c["id"], "name": c["name"], "kind": c["kind"], "project": c["project"],
                     "agent": c["agent"], "note": c["note"], "prio": c["prio"],
                     "ram_mib": c["ram_mib"], "cpus": c["cpus"], "vram_mib": c["vram_mib"],
                     "gpu": c["gpu"], "cls": c["cls"],
                     "no_standby": bool(c.get("no_standby")),
                     "requested": c["requested"],
                     "why": whys.get(c["id"]) or c["why"] or "next up"} for c in waiting],
        "classes": class_rows(p, leases),
        "others": others(),
        "room": state,
        "guard": guard_running(p),
        "ended": ended(p),
    }


def format_job(j: dict) -> str:
    forecast = j.get("forecast", {})
    recent = []
    if forecast.get("ram_mib"):
        recent.append(f"{gib(forecast['ram_mib'])} GiB reserve")
    if forecast.get("load"):
        recent.append(f"machine load {forecast['load']:.1f}")
    hint = "; from history: " + ", ".join(recent) if recent else ""
    limit = f"limit {gib(j['max_mib'])}" if j["limited"] else "no limits"
    used = "?" if j["used_mib"] is None else gib(j["used_mib"])
    need = "?" if j["ram_mib"] is None else gib(j["ram_mib"])
    more = [f"{j['project']}" + (f"/{j['agent']}" if j["agent"] else "")]
    if j["gpu"]:
        vram = f"VRAM {j['vram_used_mib'] or 0} of {j['vram_mib'] or 0} MiB"
        more.append(vram + (" (undeclared)" if j["gpu_undeclared"] else ""))
    if j.get("no_standby"):
        more.append("no standby")
    if j.get("standby_mib"):
        more.append(f"RAM standby (throttle at {gib(j['standby_mib'])} GiB)")
    if j["cls"] is not None:
        more.append(f"{j['cls']} slot {j['slot']}")
    if j["nice"] is not None:
        more.append(f"nice {j['nice']}")
    if j["affinity"] is not None:
        more.append(f"CPUs {j['affinity']}")
    return f"{j['id']:<36} {j['state']:<10} uses {used} of {need} GiB, {limit}; {', '.join(more)}{hint}"


def format_status(s: dict) -> str:
    m, c, st, g = s["memory"], s["cpu"], s["settings"], s["gpu"]
    busy = "" if c["busy"] is None else f"{c['busy']:.1f} of {c['threads']} threads busy, "
    vram = (f"GPU   cannot be read: {g['error']}" if g["error"] else
            f"GPU   {g['used']} of {g['total']} MiB in use, {g['other']} by other programs; "
            f"{g['held']} held by GPU jobs (each the larger of its declared and its measured); at "
            f"most {st['gpu_max_jobs']} GPU jobs, {st['vram_headroom_mib']} MiB headroom")
    lines = [
        f"RAM   {gib(m['available'])} of {gib(m['total'])} GiB available, {gib(m['promised'])} "
        f"promised; floor {st['floor_gib']:g}, soft {st['soft_gib']:g}, hard {st['hard_gib']:g}, "
        f"reaper {m['reaper_gib']:g}",
        f"swap  {gib(m['swap_total'] - m['swap_free'])} of {gib(m['swap_total'])} GiB used",
        f"CPU   {busy}load {c['load']:.1f}, {c['promised']} of {st['cpu_budget']} promised"
        + (" (overbooked)" if c["promised"] > st["cpu_budget"] else ""),
        vram]
    for cls in s["classes"]:
        who = ", ".join(f"{h['name']}" + (f" (pid {h['pid']}, outside)" if h["outside"] else "")
                        for h in cls["holders"])
        lines.append(f"class {cls['name']}: {len(cls['holders'])} of {cls['slots']} slots taken"
                     + (f" by {who}" if who else "")
                     + (f"; {len(cls['waiters'])} waiting" if cls["waiters"] else ""))
    guard = "running" if s["guard"] else "not running (it starts with the next lease)"
    lines.append(f"guard {guard}")
    if s["room"]["on"]:
        lines.append(f"ROOM  made for the user since {G._clock(s['room']['since'])}: "
                     f"gives back by {G._clock(s['room']['until'])}")
    lines += [f"  {format_job(j)}" for j in s["jobs"]]
    lines += [f"  {w['id']:<36} waiting    {w['why']}" for w in s["waiting"]]
    if s["others"]:
        lines.append("outside the broker: " + ", ".join(f"{o['name']} {gib(o['mib'])} GiB"
                                                        for o in s["others"][:3]))
    return "\n".join(lines)


CONTROLS = ("room", "settings", "limit", "freeze", "thaw", "stop")


def control(p: G.Paths, action: str, body: dict) -> str:
    """The page's controls (its /api/act, CONTROLS): room, the machine's settings, a job's
    limits, freeze, thaw, stop. Settings change all together or not at all: one unknown or out of
    bounds refuses the whole change, naming it. Raises Refused or ValueError with what to show."""
    if action not in CONTROLS:
        raise ValueError(f"no such broker control: {action!r} (the controls are "
                         f"{', '.join(CONTROLS)})")
    if action == "room":
        return room_on(p, "the page") if body.get("on") else room_off(p)
    if action == "settings":
        if not body:
            raise ValueError("no setting named")
        set_settings(p, **body)
        return "settings: " + ", ".join(f"{k} {v}" for k, v in body.items())
    lease = str(body.get("lease") or "")
    if not re.fullmatch(r"\d{6}-[A-Za-z0-9_.-]+", lease):
        raise ValueError(f"not a lease: {lease!r}")
    if action == "limit":
        def mib(key: str) -> int | None:
            return None if body.get(key) is None else int(float(body[key]) * GIB)

        cpu = None if body.get("cpu_limit") is None else float(body["cpu_limit"])
        return set_limits(p, lease, mib("ram_gib"), mib("max_gib"), mib("swap_gib"), cpu,
                          confirm=body.get("confirm") == lease)
    c = read_lease(p, lease)
    if c is None:
        raise Refused(f"no lease {lease}: it has ended")
    if action == "stop":
        if body.get("confirm") != lease:
            raise ValueError("stopping a job needs the confirm step")
        if not c["scope"]:
            return end(p, lease)
        stop(p, c, "user", "stopped by hand")
        return f"stopping {c['name']}"
    if not c["scope"]:
        raise Refused(f"{c['name']} has no processes to {action}")
    if c["frozen_by"] == "standby":
        raise Refused(f"{c['name']} is on RAM standby: the guard will thaw it when safe")
    if action == "freeze":
        freeze(p, c, "user")
        return f"froze {c['name']}"
    thaw(p, c)
    return f"thawed {c['name']}"


# --- the command line ----------------------------------------------------------------------------


USAGE = """broker: the machine's RAM, CPU, VRAM and GPU (docs/REFERENCE.md)
  broker run [options] -- COMMAND...   wait for room, run it in its own limited scope, exit with
                                       its code; 75: waited --wait-s, it never started
  broker lease [options] (--owner-pid PID | --ttl-min M)   reserve with no process; prints its id
  broker renew ID [--ttl-min M]        a lease with a TTL, good for longer
  broker end ID                        end a lease now
  broker window open|close|status      gone: accepted, says so, does nothing (exit 0)
  broker room on|off                   make room for the user / give it back
  broker status [ID] [--json]          the machine, jobs, waiters and why
  broker limit ID [--ram-gib N] [--max-gib N] [--swap-gib N] [--cpu-limit N] [--yes]   live limits
                                       (--yes: also if they would hurt the job at once)
  broker stop ID                       SIGTERM, SIGKILL after 5 s (a card: gpujob interrupt)
  broker settings [--floor-gib N ...]  the machine's numbers
  broker guard                         the guard's loop (started on demand)
run and lease options: --kind KIND --name N --project P --agent A --note TEXT --ram-gib N
  --cpus N --vram-mib N (above 0: a GPU job) --gpu (a GPU job: needs --vram-mib)
  --prio low|normal|high --wait-s S; run only: --max-gib N --swap-gib N
  --cpu-limit N (a reservation has no limits) --nice N (0-19, never below the kind's)
  --no-standby (no standby pause; protect CPU headroom and SMT siblings)
kinds (config.kinds(): the config file may change them or add more):
{kinds}"""


def usage_text() -> str:
    """USAGE, with the kinds as the table has them now."""
    rows = config.kinds()
    return USAGE.format(kinds="\n".join(f"  {k:<11} {rows[k]['about']}" for k in declared()))


def _mib(gibs: float | None) -> int | None:
    return None if gibs is None else int(gibs * GIB)


RUN_LIMITS = ("max_gib", "swap_gib", "cpu_limit")  # _job_parser's options for a scope's limits
WINDOW_GONE = ("no window is needed: a GPU job starts when its VRAM, RAM and threads fit, like "
               "any job (broker status says what runs and who waits)")


def _job_parser(cmd: str) -> argparse.ArgumentParser:
    """run's and lease's options. --kind is checked against the kinds by kind_row (exit 64). The
    RUN_LIMITS are run's alone: lease refuses them (exit 64), as a reservation has no scope."""
    ap = argparse.ArgumentParser(prog=f"broker {cmd}")
    ap.add_argument("--kind", default="script", metavar="|".join(declared()))
    ap.add_argument("--name")
    ap.add_argument("--project")
    ap.add_argument("--agent")
    ap.add_argument("--note")
    ap.add_argument("--ram-gib", type=float)
    ap.add_argument("--max-gib", type=float)
    ap.add_argument("--swap-gib", type=float)
    ap.add_argument("--cpus", type=int)
    ap.add_argument("--cpu-limit", type=float)
    ap.add_argument("--vram-mib", type=int)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--prio", default="normal", choices=list(PRIOS))
    ap.add_argument("--wait-s", type=float, default=1200.0)
    return ap


def _declared_kind(kind: str) -> str:
    """A kind a command line may name: one of the table's, not card."""
    kind_row(kind)
    if kind in INNER_KINDS:
        raise Refused(f"the kind {kind} is the broker's own: the kinds are "
                      f"{', '.join(declared())}")
    return kind


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _status(p: G.Paths, lease: str | None, as_json: bool) -> None:
    s = panel(p, G.cards(p), recent_gpu_reading(p))
    if lease is None:
        print(json.dumps(s, indent=1) if as_json else format_status(s))
        return
    found = next((j for j in s["jobs"] + s["waiting"] if j["id"] == lease), None)
    if found is None:
        raise Refused(f"no lease {lease}")
    print(json.dumps(found, indent=1) if as_json
          else f"{found['id']}: {found.get('why') or format_job(found)}")


def _main(p: G.Paths, cmd: str, rest: list[str]) -> int:
    if cmd == "run":
        if "--" not in rest:
            raise Refused("put the command after --")
        cut = rest.index("--")
        ap = _job_parser(cmd)
        ap.add_argument("--nice", type=int)
        ap.add_argument("--no-standby", action="store_true",
                        help="no standby pause; protect CPU headroom and SMT siblings")
        a = ap.parse_args(rest[:cut])
        return run(p, rest[cut + 1:], kind=_declared_kind(a.kind), name=a.name,
                   project=a.project, agent=a.agent, note=a.note, prio=a.prio,
                   ram_mib=_mib(a.ram_gib), max_mib=_mib(a.max_gib), swap_mib=_mib(a.swap_gib),
                   cpus=a.cpus, cpu_limit=a.cpu_limit, vram_mib=a.vram_mib, gpu=a.gpu,
                   nice=a.nice, no_standby=a.no_standby, wait_s=a.wait_s, out=_say)
    if cmd == "lease":
        ap = _job_parser(cmd)
        ap.add_argument("--owner-pid", type=int)
        ap.add_argument("--ttl-min", type=float)
        a = ap.parse_args(rest)
        limits = [f"--{k.replace('_', '-')}" for k in RUN_LIMITS if getattr(a, k) is not None]
        if limits:
            raise Refused("a reservation runs nothing, so it has no limits: leave out "
                          f"{', '.join(limits)}")
        lease = reserve(p, kind=_declared_kind(a.kind), name=a.name or "reservation",
                        project=a.project, agent=a.agent, note=a.note, prio=a.prio,
                        ram_mib=_mib(a.ram_gib), cpus=a.cpus, vram_mib=a.vram_mib, gpu=a.gpu,
                        owner_pid=a.owner_pid, ttl_min=a.ttl_min,
                        wait_s=a.wait_s, out=_say)
        if lease is None:
            return EXIT_WAITED
        print(lease)
        return 0
    ap = argparse.ArgumentParser(prog=f"broker {cmd}")
    if cmd == "renew":
        ap.add_argument("id")
        ap.add_argument("--ttl-min", type=float)
        a = ap.parse_args(rest)
        print(renew(p, a.id, a.ttl_min))
    elif cmd == "end":
        ap.add_argument("id")
        print(end(p, ap.parse_args(rest).id))
    elif cmd == "window":  # what scripts written for render windows still ask: any options
        print(WINDOW_GONE)
    elif cmd == "room":
        ap.add_argument("what", choices=("on", "off"))
        print(room_on(p, "the command line") if ap.parse_args(rest).what == "on" else room_off(p))
    elif cmd == "status":
        ap.add_argument("id", nargs="?")
        ap.add_argument("--json", action="store_true")
        a = ap.parse_args(rest)
        _status(p, a.id, a.json)
    elif cmd == "limit":
        ap.add_argument("id")
        ap.add_argument("--ram-gib", type=float)
        ap.add_argument("--max-gib", type=float)
        ap.add_argument("--swap-gib", type=float)
        ap.add_argument("--cpu-limit", type=float)
        ap.add_argument("--yes", action="store_true")
        a = ap.parse_args(rest)
        print(set_limits(p, a.id, _mib(a.ram_gib), _mib(a.max_gib), _mib(a.swap_gib), a.cpu_limit,
                         confirm=a.yes))
    elif cmd == "stop":
        ap.add_argument("id")
        lease = ap.parse_args(rest).id
        print(control(p, "stop", {"lease": lease, "confirm": lease}))
    elif cmd == "settings":
        for key in SETTINGS:
            ap.add_argument("--" + key.replace("_", "-"), type=type(SETTINGS[key]))
        changes = {k: v for k, v in vars(ap.parse_args(rest)).items() if v is not None}
        st = set_settings(p, **changes) if changes else settings(p)
        print("\n".join(f"{k} = {v}" for k, v in st.items()))
    elif cmd == "guard":
        return guard(p)
    else:
        print(usage_text(), file=sys.stderr)
        return EXIT_USAGE
    return 0


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(usage_text())
        return 0
    try:
        return _main(G.default_paths(), argv[0], argv[1:])
    except (Refused, projects.Refused) as e:
        print(f"[broker] {e}", file=sys.stderr)
        return EXIT_USAGE
    except (ValueError, OSError, subprocess.SubprocessError) as e:
        print(f"[broker] {e}", file=sys.stderr)  # Failed, the queue's refusals, a failed start
        return EXIT_FAILED
