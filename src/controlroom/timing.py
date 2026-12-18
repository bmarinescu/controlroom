"""Shared, short-lived CPU measurements for local deadline-sensitive admission.

The guard takes one sample per second for all callers. Every waiter reads the same
window; a missing window means ordinary promise accounting, never an idle CPU.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import NamedTuple

from controlroom import adapters as A

WINDOW = 5  # consecutive guard intervals
STALE_S = 3.0
IDLE_SHARE = 0.10  # sustained maximum fraction of the declared threads (at least 0.25)
FILE = ".cpu-window"


def _smt() -> bool:
    return Path("/sys/devices/system/cpu/smt/active").read_text().strip() != "0"


def _busy_usec() -> int:
    """Machine-wide user, nice, kernel, IRQ, soft IRQ and steal, excluding iowait."""
    with open("/proc/stat") as f:
        fields = f.readline().split()
    if not fields or fields[0] != "cpu" or len(fields) < 9:
        raise ValueError("incomplete /proc/stat CPU counters")
    return sum(int(fields[i]) for i in (1, 2, 3, 6, 7, 8)) * 1_000_000 // os.sysconf("SC_CLK_TCK")


def sample(directory: Path, memo: dict, counters: dict[str, int]) -> None:
    """Publish peak one-interval rates, not a lifetime average. Unknown scopes do not
    qualify. A counter reset or a gap breaks the window. No fsync: this is a cache."""
    now = time.monotonic()
    history = memo.setdefault("cpu_samples", [])
    if history and 0 <= now - history[-1][0] < 0.9:
        return
    if history and not 0 < now - history[-1][0] < STALE_S:
        history.clear()
    history.append((now, counters | {"host": _busy_usec()}))
    del history[:-WINDOW - 1]
    result = {}
    if len(history) > WINDOW:
        for key, current in history[-1][1].items():
            peak = 0.0
            for (start, before), (end, after) in zip(history, history[1:]):
                if key not in before or key not in after or before[key] > after[key]:
                    break
                peak = max(peak, (after[key] - before[key]) / (end - start) / 1e6)
            else:
                result[key] = [peak, current]
    temp = directory / (FILE + ".tmp")
    with open(os.open(temp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w") as f:
        json.dump({"at": now, "rates": result}, f)
    temp.replace(directory / FILE)


def _rate(rates: dict, key: str, current: int, elapsed: float) -> float | None:
    """Check for a burst since publication too. Use at least 100ms to absorb counter
    granularity and small differences between sample times."""
    entry = rates.get(key)
    if not isinstance(entry, list) or len(entry) != 2:
        return None
    peak, counter = entry
    if (type(peak) not in (int, float) or not 0 <= peak < 2**31
            or type(counter) is not int or not 0 <= counter <= current):
        return None
    return max(peak, (current - counter) / max(0.1, elapsed) / 1e6)


class Room(NamedTuple):
    ceiling: int  # in original promises, before same-pass starts
    busy: int
    threads: int
    idle: int
    smt: bool


def room(directory: Path, budget: int, pct: int, running: list[dict],
         uses: dict, warm_before: float, user: int) -> Room | None:
    """Count protected jobs, cold starts and unobserved commitments at full price.
    A warm scoped CPU job, even a long-lived service, can release idle CPU (not RAM).
    The machine reading already includes idle scopes' actual usage. Keep an additional
    thread free and allow for sibling threads blocked by protected work on SMT."""
    if not pct or not running or any(c["stop"] or c["frozen_by"] for c in running):
        return None
    try:
        data = json.loads((directory / FILE).read_text())
        if not isinstance(data, dict) or type(data.get("at")) not in (float, int):
            return None
        elapsed = time.monotonic() - data["at"]
        rates = data.get("rates")
        if not isinstance(rates, dict) or not 0 <= elapsed < STALE_S:
            return None
        measured = _rate(rates, "host", _busy_usec(), elapsed)
        threads = min(os.cpu_count() or 0, len(os.sched_getaffinity(0)))
        load = os.getloadavg()[0]
        if measured is None or not 0 <= load < 2**31 or threads < 1:
            return None
        busy = math.ceil(max(load, measured))
        smt = _smt()
        if smt:
            A.get_core_cookie()  # do not relax protection without kernel core scheduling
    except (OSError, ValueError, OverflowError):
        return None

    idle = siblings = 0
    for c in running:
        u = uses[c["id"]]
        rate = _rate(rates, c["id"], u["cpu_usec"], elapsed) if u else None
        if c.get("no_standby"):
            # Always keep the whole declaration, plus a sibling for every recently
            # active protected thread and one more. Unmeasured: reserve every sibling.
            siblings += c["cpus"] if rate is None else min(c["cpus"], math.ceil(rate) + 1)
        elif (u and not u["frozen"] and c["scoped"] and not c["gpu"] and not c["card"]
              and not c.get("standby_mib")
              and c["prio"] != user and c["started"] <= warm_before
              and rate is not None and rate <= max(0.25, c["cpus"] * IDLE_SHARE)):
            idle += c["cpus"]

    # A quiet job is counted by observed machine demand plus a margin, never as
    # free hardware. The percentage is also an absolute cap on reclaimed promises.
    credit = min(max(0, idle - busy - 1), budget * pct // 100)
    if busy >= threads * 0.6:
        credit = 0
    hardware = threads - busy - 1 - (siblings if smt else 0) + idle
    return Room(min(budget + credit, hardware), busy, threads, idle, smt)
