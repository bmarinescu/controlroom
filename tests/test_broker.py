"""The resource broker (bin/broker, src/controlroom/broker.py) on a scratch state (tests/conftest.py
makes every test's state one), with a stand-in /proc/meminfo (CONTROLROOM_MEMINFO) and conftest's
stand-in nvidia-smi: admission and the line, how a lease ends, the pause (and a render window's
lease the older code may have left), Make room, the guard, cards as leases, the GPU
rule, and the page's controls.

Most tests use stand-ins for systemd-run --scope and systemctl, so that they can say what systemd
did. Those named test_real_ start real scopes in controlroomtest.slice (CONTROLROOM_SLICE), which
conftest's no_slice_left removes at the end of the session: a job's pid and group, its exit code,
a spill to swap, live limits, freeze and thaw, and a stop by the guard.

**No test causes a kernel OOM kill**: on this desktop one pops KDE's "low on memory" alert. The
kill path runs on the stand-in's Result=oom-kill, and the real stop by the guard runs with the
limit's share lowered, far under the job's MemoryMax.

**No test touches the GPU.** conftest's stand-in nvidia-smi answers the one reading
(adapters.gpu_reading: `-q -x`'s XML) from <tmp>/gpu.txt ("used, total": the device's; the
reading's total leaves out <tmp>/gpu_reserved.txt's MiB, which the driver keeps, none without it)
and <tmp>/gpu_procs.txt ("pid mib name type" lines: its processes). A fake process is put in a
lease's scope by the `on_gpu` fixture (adapters.pid_cgroup), a real one by its pid."""

import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
import time
import types
from functools import partial
from pathlib import Path

import pytest

from controlroom import adapters as A
from controlroom import broker as B
from controlroom import config, projects
from controlroom import queue as G

ROOT = Path(__file__).resolve().parents[1]
BROKER = ROOT / "bin" / "broker"
GPUJOB = ROOT / "bin" / "gpujob"
TIMEOUT = 30.0
TEST_SLICE = "controlroomtest.slice"
GIB = 1024

# Stands in for systemd-run: --scope records its options and execs the command; a unit (the guard,
# a dispatcher) goes to the real one.
FAKE_RUN = """#!/bin/sh
d="$(dirname "$0")/.."
case " $* " in
  *" --scope "*)
    echo "$*" >> "$d/scopes.txt"
    while [ "$1" != "--" ]; do shift; done
    shift
    exec "$@" ;;
esac
exec /usr/bin/systemd-run "$@"
"""
# Stands in for systemctl: records each call; `show` prints <tmp>/result (success without it).
FAKE_CTL = """#!/bin/sh
d="$(dirname "$0")/.."
echo "$*" >> "$d/systemctl.txt"
case " $* " in
  *" show "*) if [ -e "$d/result" ]; then cat "$d/result"; else echo success; fi ;;
esac
"""
# A job: say it runs, wait for go_<name>; goes on until killed if told to hold.
JOB = """
import os, pathlib, sys, time
d, n = pathlib.Path(sys.argv[1]), sys.argv[2]
with open(d / "order.txt", "a") as f:
    f.write(n + "\\n")
(d / f"cgroup_{n}").write_text(pathlib.Path("/proc/self/cgroup").read_text())
(d / f"ids_{n}").write_text(f"{os.getpid()} {os.getpgid(0)} {os.environ.get('BROKER_LEASE')}")
t0 = time.time()
while not (d / f"go_{n}").exists():
    if time.time() - t0 > 120:
        sys.exit(99)
    time.sleep(0.02)
"""
# A job of <mb> MiB in RAM, that says so and holds it until go_<name>.
HOLD = """
import pathlib, sys, time
d, n, mb = pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
held = [bytearray(b"x" * 2**20) for _ in range(mb)]
(d / f"held_{n}").write_text("1")
t0 = time.time()
while not (d / f"go_{n}").exists() and time.time() - t0 < 120:
    time.sleep(0.02)
"""


def meminfo(tmp: Path, free_gib: float, total_gib: float = 62.7) -> None:
    """What the stand-in /proc/meminfo says from now on."""
    (tmp / "meminfo").write_text(
        f"MemTotal: {int(total_gib * 2**20)} kB\nMemAvailable: {int(free_gib * 2**20)} kB\n"
        f"SwapTotal: {68 * 2**20} kB\nSwapFree: {60 * 2**20} kB\n")


def power_cut(tmp: Path) -> None:
    """Whatever a test left running: every process that carries this test's CONTROLROOM_STATE."""
    mark = f"CONTROLROOM_STATE={tmp / 'state'}".encode()
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            if mark in (d / "environ").read_bytes().split(b"\0"):
                os.kill(int(d.name), signal.SIGKILL)
        except (OSError, ValueError):
            continue


@pytest.fixture(autouse=True)
def q(scratch_state, monkeypatch):
    """conftest's scratch state (made here: a test writes the user's pause into it by hand), in
    this process and for the processes it starts, with short polls, the test slice and 50 GiB
    free; conftest's <tmp>/bin (notify, nvidia-smi) first on PATH."""
    tmp_path = scratch_state
    (tmp_path / "state").mkdir()
    meminfo(tmp_path, 50)
    for key, value in {
            "CONTROLROOM_POLL": "0.05", "CONTROLROOM_IDLE_S": "0.5",
            "CONTROLROOM_BROKER_POLL": "0.05", "CONTROLROOM_GUARD_IDLE_S": "0.5",
            "CONTROLROOM_SLICE": TEST_SLICE}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(B, "_cpu_seen", {})
    yield tmp_path
    power_cut(tmp_path)


@pytest.fixture
def p(q) -> G.Paths:
    return G.Paths(q / "state")


@pytest.fixture
def fake(q, monkeypatch):
    """systemd-run --scope and systemctl stand-ins; no guard unit from this process."""
    for name, text in (("systemd-run", FAKE_RUN), ("systemctl", FAKE_CTL)):
        (q / "bin" / name).write_text(text)
        (q / "bin" / name).chmod(0o755)
    monkeypatch.setattr(B, "ensure_guard", lambda p: None)
    return q


@pytest.fixture
def used(monkeypatch) -> dict:
    """What each lease's scope holds, by scope name: fill it in."""
    seen: dict = {}
    monkeypatch.setattr(B, "usage", lambda cg: seen.get(cg.name))
    return seen


def holds(private_gib: float, swap_gib: float = 0, stalled: float = 0) -> dict:
    return {"current": int(private_gib * GIB), "peak": int(private_gib * GIB),
            "swap": int(swap_gib * GIB), "private": int(private_gib * GIB), "cpu_usec": 0,
            "stalled": stalled, "frozen": False}


def calls(q: Path) -> list[str]:
    f = q / "systemctl.txt"
    return f.read_text().splitlines() if f.exists() else []


def wait_for(pred, timeout: float = TIMEOUT) -> None:
    end = time.time() + timeout
    while not pred():
        if time.time() > end:
            raise AssertionError("timed out waiting")
        time.sleep(0.02)


def broker(*args: str, timeout: float = TIMEOUT) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(BROKER), *args], capture_output=True, text=True,
                          timeout=timeout, env=dict(os.environ))


def start(*args: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, str(BROKER), *args], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=dict(os.environ))


def job_cmd(q: Path, name: str) -> list[str]:
    return [sys.executable, "-c", JOB, str(q), name]


def lease(p: G.Paths, name: str, *, state: str = "running", kind: str = "script",
          prio: str = "normal", ram_gib: float = 4, cpus: int = 4, vram: int | None = 0,
          owner: int | None = None, ttl_s: float | None = None, scoped: bool = True,
          card: str | None = None, project: str = "t", agent: str | None = None,
          gpu: bool = False, classed: bool = False, slot: int | None = None, **more) -> dict:
    """A lease on file, as run, reserve or claim_card would make it; vram None: its kind's. more:
    raw fields written over it as they are (an old lease's, say)."""
    c = B.new_lease(p, kind=kind, name=name, project=project, agent=agent, prio=B.PRIOS[prio],
                    ram_mib=int(ram_gib * GIB), cpus=cpus, vram_mib=vram, gpu=gpu,
                    classed=classed, owner_pid=None if ttl_s else owner or os.getpid(),
                    ttl_s=ttl_s, scoped=scoped, card=card)
    with B.locked(p):
        B.enter(p, c)
        if state == "running":
            B.start(p, c["id"], slot)
        return B.update(p, c["id"], **more)


def old_window(p: G.Paths, ttl_s: float = 1800, owner: int | None = None) -> dict:
    """A render window's lease as the older code wrote it (window_open), which may be
    on file at the upgrade: kind `window`, unscoped, running, with a TTL, holding nothing."""
    c = lease(p, "render window", prio="high", ram_gib=1, cpus=0, ttl_s=ttl_s, scoped=False)
    with B.locked(p):
        return B.update(p, c["id"], kind="window", ram_mib=0, max_mib=0, swap_mib=0,
                        owner_pid=owner, owner_start=None if owner is None else G.proc_start(owner))


def gpu_txt(q: Path, used: int, total: int) -> None:
    """What the stand-in nvidia-smi says the device holds from now on, MiB."""
    (q / "gpu.txt").write_text(f"{used}, {total}\n")


@pytest.fixture
def on_gpu(q, monkeypatch):
    """put(lease, mib): a stand-in process of that lease's job holds mib of VRAM (the next reading
    lists it, its cgroup is the lease's scope). put(None, mib): another program's. Returns put;
    put.pids maps each to its lease."""
    cgroups: dict[int, str] = {}
    real = A.pid_cgroup
    monkeypatch.setattr(A, "pid_cgroup", lambda pid: cgroups[pid] if pid in cgroups else real(pid))

    def put(c: dict | None, mib: int, kind: str = "G") -> int:
        pid = 2**22 + len(cgroups)  # past the largest pid_max: never a real process
        where = f"/user.slice/{c['scope']}" if c else "/user.slice/app.slice/app-desktop.scope"
        cgroups[pid] = where
        with open(q / "gpu_procs.txt", "a") as f:
            f.write(f"{pid} {mib} /usr/bin/stand-in {kind}\n")
        return pid

    return put


def reasons(p: G.Paths, gpu: dict | None = None, extra: dict | None = None) -> dict:
    with B.locked(p):
        return B.review(p, extra, gpu)


def history(p: G.Paths) -> list[dict]:
    return B.history(p)


def test_history_survives_a_power_cut(p):
    """NULs before a row keep the row; half a row, non-object JSON and blank lines are skipped."""
    p.broker.mkdir(parents=True, exist_ok=True)
    (p.broker / "history.jsonl").write_bytes(
        b'{"name": "a"}\n' + b"\0" * 398 + b'{"name": "b"}\n{"name": "c\n\n\xff\n'
        b'123\n[]\nnull\n"str"\n' + b"\0" * 317 + b'\n{"name": "d"}\n' + b"\0" * 317)
    assert [row["name"] for row in B.history(p)] == ["a", "b", "d"]


def test_history_record_survives_damaged_lines(p, monkeypatch):
    """_record starts on a fresh line past a torn tail and drops damaged lines cleanly when
    trimming."""
    p.broker.mkdir(parents=True, exist_ok=True)
    path = p.broker / "history.jsonl"
    first = {"id": "000001-a", "name": "a", "how": "done", "code": 0, "text": "done"}
    path.write_bytes(
        b"42\n[]\n"
        + b"\0" * 200 + json.dumps(first).encode() + b"\n"
        + b'{"id": "000002-torn'
    )
    assert B.history(p) == [first]

    # Appending past the torn tail starts a new line, and trimming drops damaged lines.
    monkeypatch.setattr(B, "HISTORY_MAX_BYTES", 1)
    second = {"id": "000003-b", "name": "b", "how": "done", "code": 0, "text": "done"}
    B._record(p, second)
    assert [r["id"] for r in B.history(p)] == ["000001-a", "000003-b"]
    raw_lines = path.read_text().splitlines()
    assert [json.loads(ln)["id"] for ln in raw_lines] == ["000001-a", "000003-b"]


def test_history_is_parsed_again_only_once_it_changed(p, monkeypatch):
    """The page asks for the history every few seconds: an unchanged file is not parsed
    again; a row appended, and the file cut back (rewritten), show at once."""
    p.broker.mkdir(parents=True, exist_ok=True)
    path = p.broker / "history.jsonl"
    path.write_text('{"name": "a"}\n')
    parsed = []
    real = json.loads
    monkeypatch.setattr(B.json, "loads", lambda s: parsed.append(s) or real(s))
    assert [r["name"] for r in B.history(p)] == ["a"]
    assert [r["name"] for r in B.history(p)] == ["a"] and len(parsed) == 1
    with open(path, "a") as f:
        f.write('{"name": "b"}\n')
    assert [r["name"] for r in B.ended(p)] == ["b", "a"] and len(parsed) == 3
    G.write_atomic(path, b'{"name": "c"}\n')
    assert [r["name"] for r in B.history(p)] == ["c"]
    path.unlink()
    assert B.history(p) == []


def test_a_cpu_rate_over_a_long_gap_is_not_shown(monkeypatch):
    """No page polled for a while: the next look gives no rate (an average over the gap would
    pass for the CPU now), and the one after it does."""
    monkeypatch.setattr(B, "_cpu_seen", {})
    assert B._rate("k", 0, 100.0) is None
    assert B._rate("k", 2_000_000, 101.0) == 2.0
    assert B._rate("k", 3_000_000, 101.0 + B.RATE_GAP_S + 1) is None
    assert B._rate("k", 4_000_000, 102.0 + B.RATE_GAP_S + 1) == 1.0


def submit(q: Path, name: str, *opts: str, cmd: list[str] | None = None) -> str:
    out = subprocess.run([sys.executable, str(GPUJOB), "submit", "--agent", "t", "--name", name,
                          "--est-min", "1", "--detach", *opts, "--",
                          *(cmd or job_cmd(q, name))], capture_output=True, text=True,
                         timeout=TIMEOUT, env=dict(os.environ))
    assert out.returncode == 0, out.stdout + out.stderr
    return f"{len(list(G.Paths(q / 'state').queue.glob('[0-9]*.json'))):05d}-t-{name}"


def card_state(p: G.Paths, job: str) -> str:
    return G.read_card(p, job)["state"]


# --- numbers -------------------------------------------------------------------------------------


def test_a_job_that_declares_nothing_gets_the_kinds_numbers():
    assert B.limits_of("script", None, None, None, None) == {
        "ram_mib": 4 * GIB, "max_mib": 8 * GIB, "swap_mib": 2 * GIB, "cpus": 4}
    assert B.limits_of("bake", None, None, None, None)["max_mib"] == 9 * GIB


def test_a_declared_need_sets_its_limit_and_swap():
    assert B.limits_of("script", 6 * GIB, None, None, 2) == {
        "ram_mib": 6 * GIB, "max_mib": 9 * GIB, "swap_mib": 3 * GIB, "cpus": 2}
    assert B.limits_of("bake", 20 * GIB, 21 * GIB, GIB, None) == {
        "ram_mib": 20 * GIB, "max_mib": 21 * GIB, "swap_mib": GIB, "cpus": 8}


@pytest.mark.parametrize("args,says", [
    (("--swap-gib", "0"), "swap allowance must be positive"),
    (("--ram-gib", "4", "--max-gib", "2"), "must be at least the need"),
    (("--ram-gib", "0"), "must be at least the need"),
])
def test_limits_that_would_hang_a_job_are_refused(fake, q, args, says):
    out = broker("run", *args, "--", "true")
    assert out.returncode == B.EXIT_USAGE and says in out.stderr
    assert not (q / "scopes.txt").exists()


def test_the_lines_must_stay_above_the_reaper(fake, p):
    with pytest.raises(B.Refused, match="reaper"):
        B.set_settings(p, hard_gib=3.5)
    with pytest.raises(B.Refused, match="reaper"):
        B.set_settings(p, soft_gib=12.0)
    with pytest.raises(B.Refused, match="no such setting"):
        B.set_settings(p, nonsense=1)
    assert B.set_settings(p, floor_gib=12.0, soft_gib=9.0)["floor_gib"] == 12.0
    assert B.settings(p)["soft_gib"] == 9.0 and B.settings(p)["hard_gib"] == 6.0


def test_a_scratch_state_never_names_the_real_slice(q, monkeypatch):
    assert A.slice_name() == TEST_SLICE
    monkeypatch.delenv("CONTROLROOM_SLICE")
    assert A.slice_name() == A.SCRATCH_SLICE == "controlroomscratch.slice"
    (q / "config.json").write_text(json.dumps({"slice": "configured.slice"}))
    assert A.slice_name() == "controlroomscratch.slice"  # a scratch state never takes the config's
    monkeypatch.setenv("CONTROLROOM_SLICE", "named.slice")
    monkeypatch.delenv("CONTROLROOM_STATE")  # the user's own state
    assert A.slice_name() == "configured.slice"  # the variable is honoured only on a scratch state


def test_scope_argv_states_every_limit():
    c = {"id": "000001-x", "name": "x", "scope": "controlroom-000001-x.scope", "ram_mib": 2048,
         "max_mib": 3072, "swap_mib": 1024, "prio": 0, "cpu_limit": 2.5}
    argv = B.scope_argv(c, ["true"])
    for want in ("MemoryHigh=2048M", "MemoryMax=3072M", "MemorySwapMax=1024M", "CPUWeight=25",
                 "OOMPolicy=kill", "TimeoutStopSec=5", "CPUQuota=250%",
                 "--unit=controlroom-000001-x.scope", "--description=x (limit 3 GiB)"):
        assert want in argv
    assert argv[-2:] == ["--", "true"]


# --- the line ------------------------------------------------------------------------------------


def test_a_job_runs_in_a_scope_and_exits_with_its_code(fake, q, p):
    out = broker("run", "--name", "seven", "--ram-gib", "2", "--", "sh", "-c", "echo hi; exit 7")
    assert out.returncode == 7 and out.stdout == "hi\n"
    assert "[broker] seven: started as 000001-seven: need 2 GiB, limit 3 GiB" in out.stderr
    scope = (q / "scopes.txt").read_text()
    assert f"--unit={A.scope_unit('000001-seven')}" in scope and "MemoryHigh=2048M" in scope
    assert not B.read_leases(p)
    row = history(p)[-1]
    assert (row["how"], row["code"], row["name"]) == ("failed", 7, "seven")


def test_a_job_that_cannot_wait_says_why_and_exits_75(fake, q, p):
    meminfo(q, 12)
    out = broker("run", "--name", "big", "--wait-s", "0", "--", "touch", str(q / "ran"))
    assert out.returncode == B.EXIT_WAITED
    assert ("big: waiting 0 s: RAM: needs 4 GiB, 2 GiB free above the 10 GiB floor (12 available, "
            "0 promised)") in out.stderr
    assert "gave up after" in out.stderr and not (q / "ran").exists()
    assert not B.read_leases(p)


def test_a_waiter_says_why_while_it_waits_and_starts_when_room_comes(fake, q, p):
    meminfo(q, 12)
    job = start("run", "--name", "big", "--", "touch", str(q / "ran"))
    wait_for(lambda: B.read_leases(p) and B.read_leases(p)[0]["why"])
    with B.locked(p):
        assert "RAM: needs 4 GiB" in B.review(p)[B.read_leases(p)[0]["id"]]
    meminfo(q, 20)
    assert job.wait(TIMEOUT) == 0 and (q / "ran").exists()
    assert "waiting" in job.stderr.read()


def test_a_big_job_is_not_starved_by_small_ones(p, q):
    meminfo(q, 24)
    big = lease(p, "big", state="waiting", ram_gib=20)
    small = lease(p, "small", state="waiting", ram_gib=2)
    with B.locked(p):
        why = B.review(p)
    assert why[big["id"]].startswith("RAM: needs 20 GiB")
    assert why[small["id"]] == "behind big, which waits for RAM"


def test_high_goes_before_normal_before_low(p, q):
    meminfo(q, 21)
    low = lease(p, "low", state="waiting", prio="low", ram_gib=5)
    high = lease(p, "high", state="waiting", prio="high", ram_gib=5)
    normal = lease(p, "normal", state="waiting", ram_gib=5)
    with B.locked(p):
        why = B.review(p)
    assert why[high["id"]] is None and why[normal["id"]] is None
    assert why[low["id"]].startswith("RAM: needs 5 GiB, 1 GiB free")


def test_a_gpu_wait_does_not_hold_a_cpu_job(p, q):
    """Short of VRAM that other programs hold (a game), a waiter holds no job back: none of the
    tool's stands in its way, so a smaller GPU job starts beside the game."""
    gpu_txt(q, 9000, 10240)
    gpu = lease(p, "gpu", state="waiting", ram_gib=1, vram=3900)
    plain = lease(p, "plain", state="waiting", ram_gib=1)
    other = lease(p, "other", state="waiting", ram_gib=1, vram=100)
    why = reasons(p, A.gpu_reading())
    assert why[gpu["id"]] == ("VRAM: needs 3900 MiB + 500 headroom, 1240 of 10240 MiB free (9000 "
                              "MiB in other programs, 0 held by GPU jobs)")
    assert why[plain["id"]] is None
    assert why[other["id"]] is None


def test_a_waiter_short_of_vram_the_tools_jobs_hold_keeps_its_gpu_place(p, q):
    """The other side: a running render holds the VRAM the waiter lacks, which it would have with
    no GPU job running. A later GPU job that would fit is told it waits behind it; one that uses
    no GPU starts. It keeps the place to the MiB: total less other programs."""
    gpu_txt(q, 300, 10240)
    lease(p, "r", kind="render", ram_gib=1, vram=4000)
    big = lease(p, "big", state="waiting", ram_gib=1, vram=7000)
    small = lease(p, "small", state="waiting", ram_gib=1, vram=500)
    plain = lease(p, "plain", state="waiting", ram_gib=1)
    why = reasons(p, A.gpu_reading())
    assert why[big["id"]] == ("VRAM: needs 7000 MiB + 500 headroom, 5940 of 10240 MiB free (300 "
                              "MiB in other programs, 4000 held by GPU jobs)")
    assert why[small["id"]] == "behind big, which waits for VRAM"
    assert why[plain["id"]] is None
    with B.locked(p):
        B.update(p, big["id"], vram_mib=9440)  # 9440 + 500 = 9940: all but other programs'
    assert reasons(p, A.gpu_reading())[small["id"]] == "behind big, which waits for VRAM"
    with B.locked(p):
        B.update(p, big["id"], vram_mib=9441)  # past it: other programs keep it out, not r
    assert reasons(p, A.gpu_reading())[small["id"]] is None


def test_a_cpu_wait_holds_only_jobs_that_declare_cpu(p):
    lease(p, "busy", cpus=28)
    wide = lease(p, "wide", state="waiting", ram_gib=1, cpus=4)
    narrow = lease(p, "narrow", state="waiting", ram_gib=1, cpus=2)
    none = lease(p, "none", state="waiting", ram_gib=1, cpus=0)
    with B.locked(p):
        why = B.review(p)
    assert why[wide["id"]] == "CPU: 28 of 30 threads promised, needs 4"
    assert why[narrow["id"]] == "behind wide, which waits for CPU"
    assert why[none["id"]] is None


def test_two_renders_fit_a_third_waits(p, q):
    lease(p, "r1", kind="render", ram_gib=1, vram=3900)
    lease(p, "r2", kind="render", ram_gib=1, vram=3900)
    third = lease(p, "r3", state="waiting", kind="render", ram_gib=1, vram=3900)
    assert reasons(p, A.gpu_reading())[third["id"]] == (
        "2 of 2 GPU jobs run (r1, r2); VRAM: needs 3900 MiB + 500 headroom, 2140 of 10240 "
        "MiB free (300 MiB in other programs, 7800 held by GPU jobs)")


def test_a_waiter_keeps_a_place_only_for_what_could_start_it(fake, p, q):
    """While the GPU holds a waiter back (a shortage of its own, or its turn behind another GPU
    waiter), it sets no RAM and no threads aside: a job that needs neither GPU nor what it lacks
    is not kept behind it. Once the GPU frees up, it holds the RAM and CPU lines (a big job is
    never starved by small ones)."""
    meminfo(q, 24)  # 14 GiB above the floor
    gpu_txt(q, 300, 24000)  # VRAM enough for all: the cap on GPU jobs holds ed back
    lease(p, "busy", ram_gib=1, cpus=24)
    lease(p, "r1", kind="render", ram_gib=1, cpus=0, vram=3900)
    lease(p, "r2", kind="render", ram_gib=1, cpus=0, vram=3900)
    ed = lease(p, "ed", state="waiting", kind="editor", ram_gib=20, cpus=8, vram=None)
    small_gpu = lease(p, "x", state="waiting", ram_gib=1, cpus=0, vram=500)
    ram_job = lease(p, "ram-job", state="waiting", ram_gib=2, cpus=0)
    cpu_job = lease(p, "cpu-job", state="waiting", ram_gib=1, cpus=4)
    why = reasons(p, A.gpu_reading())
    assert why[ed["id"]] == (  # the GPU, RAM and CPU all lack: only its GPU place is kept
        "RAM: needs 20 GiB, 11 GiB free above the 10 GiB floor (24 available, 3 promised); CPU: "
        "24 of 30 threads promised, needs 8; 2 of 2 GPU jobs run (r1, r2)")
    assert why[small_gpu["id"]] == "2 of 2 GPU jobs run (r1, r2)"  # a shortage of its own
    assert why[ram_job["id"]] is None and why[cpu_job["id"]] is None
    with B.locked(p):  # the GPU frees up: ed lacks RAM and threads only, and holds both lines
        for r in B.read_leases(p):
            if r["name"] in ("r1", "r2"):
                B.finish(p, r, "done", 0)
    why = reasons(p, A.gpu_reading())
    assert why[ed["id"]].startswith("RAM: needs 20 GiB") and "GPU" not in why[ed["id"]]
    assert why[small_gpu["id"]] == "behind ed, which waits for RAM"
    assert why[ram_job["id"]] == "behind ed, which waits for RAM"
    assert why[cpu_job["id"]] == "behind ed, which waits for RAM; behind ed, which waits for CPU"


def test_a_waiter_behind_a_gpu_waiter_sets_no_ram_aside(fake, p, q):
    """The turn behind a GPU waiter holds a job back like a shortage of its own: one that waits
    there and lacks RAM or threads too keeps no place in those lines."""
    meminfo(q, 24)  # 14 GiB above the floor
    gpu_txt(q, 300, 10240)
    lease(p, "busy", ram_gib=1, cpus=24)
    lease(p, "r", kind="render", ram_gib=1, cpus=0, vram=4000)
    big = lease(p, "big", state="waiting", ram_gib=1, cpus=0, vram=7000)
    ed = lease(p, "ed", state="waiting", kind="editor", ram_gib=20, cpus=8, vram=None)
    ram_job = lease(p, "ram-job", state="waiting", ram_gib=2, cpus=0)
    cpu_job = lease(p, "cpu-job", state="waiting", ram_gib=1, cpus=4)
    why = reasons(p, A.gpu_reading())
    assert why[big["id"]].startswith("VRAM: needs 7000 MiB + 500 headroom, 5940 of 10240")
    assert why[ed["id"]].endswith("CPU: 24 of 30 threads promised, needs 8; behind big, which "
                                  "waits for VRAM")
    assert why[ram_job["id"]] is None and why[cpu_job["id"]] is None


def test_a_waiter_its_class_slot_holds_back_sets_no_ram_aside(fake, p, q):
    meminfo(q, 24)  # 14 GiB above the floor
    lease(p, "s1", kind="suite", ram_gib=1, cpus=1, classed=True, slot=0)
    s2 = lease(p, "s2", state="waiting", kind="suite", ram_gib=20, cpus=1, classed=True)
    small = lease(p, "small", state="waiting", ram_gib=2, cpus=1)
    why = reasons(p)
    assert why[s2["id"]].startswith("RAM: needs 20 GiB") and why[s2["id"]].endswith(
        "suite: 1 of 1 slots taken (by s1)")
    assert why[small["id"]] is None


def test_a_job_owes_only_what_it_has_not_taken(fake, p, q, used):
    meminfo(q, 25)
    job = lease(p, "job", ram_gib=10)
    wait = lease(p, "w", ram_gib=6, state="waiting")

    def held_back():
        with B.locked(p):
            return B.review(p)[wait["id"]]

    assert held_back()
    used[job["scope"]] = holds(9)
    assert held_back() is None
    used[job["scope"]] = holds(1, 5)  # what it spilled is still taken
    assert held_back() is None


def test_a_stopped_waiter_does_not_hold_the_line(p, q):
    meminfo(q, 24)
    stuck = lease(p, "stuck", state="waiting", ram_gib=20, touched=time.time() - 60)
    small = lease(p, "small", state="waiting", ram_gib=2)
    with B.locked(p):
        why = B.review(p)
    assert "passed over" in why[stuck["id"]] and why[small["id"]] is None


def test_a_game_never_waits_and_is_not_limited(fake, q, p):
    meminfo(q, 5)
    out = broker("run", "--kind", "game", "--ram-gib", "8", "--", "sh", "-c", "exit 3")
    assert out.returncode == 3 and not (q / "scopes.txt").exists()
    assert not B.read_leases(p)


def test_a_render_needs_no_pause_and_the_users_pause_holds_only_the_cards(fake, q, p):
    out = broker("run", "--kind", "render", "--wait-s", "0", "--", "true")
    assert out.returncode == 0, out.stderr
    assert G.pause_info(p) is None and not p.paused.exists()
    card_file(p, "00001-t-x", "waiting", started=None, pid=None, pid_start=None)
    G.pause(p, False, "the user", "mine")
    out = broker("run", "--kind", "render", "--wait-s", "0", "--", "true")
    assert out.returncode == 0, out.stderr
    assert G.pause_info(p)["owner"] is None  # the user's own: it stays
    assert B.card_why(p, G.read_card(p, "00001-t-x"), A.gpu_reading()) is None  # not the broker's
    card, why = G.pick(p, G.cards(p), A.gpu_reading())
    assert card is None and why.startswith("paused: user: paused ") and why.endswith(": mine")


def test_status_says_who_waits_and_why(fake, q, p):
    meminfo(q, 12)
    waiter = start("run", "--name", "big", "--", "true")
    wait_for(lambda: B.read_leases(p) and B.read_leases(p)[0]["why"])
    out = broker("status")
    assert out.returncode == 0 and "RAM: needs 4 GiB" in out.stdout and "reaper 4" in out.stdout
    s = json.loads(broker("status", "--json").stdout)
    assert s["waiting"][0]["name"] == "big" and "RAM" in s["waiting"][0]["why"]
    assert s["memory"]["promised"] == 0  # MiB; a project's bridge may read it
    one = broker("status", s["waiting"][0]["id"])
    assert "RAM: needs" in one.stdout
    waiter.kill()
    waiter.wait()


def test_a_stop_signal_while_the_job_starts_reaches_it(p, monkeypatch):
    """The gap before the supervisor holds a child: nothing runs unsupervised."""
    popen = subprocess.Popen

    def signalled_meanwhile(*args, **kwargs):
        child = popen(*args, **kwargs)
        os.kill(os.getpid(), signal.SIGTERM)
        return child

    monkeypatch.setattr(subprocess, "Popen", signalled_meanwhile)
    handlers = {s: signal.getsignal(s) for s in G.STOP_SIGNALS}
    try:
        assert B._supervise(p, lease(p, "a"), ["sleep", "60"], print) == 128 + signal.SIGTERM
    finally:
        for s, handler in handlers.items():
            signal.signal(s, handler)


# --- how a lease ends ----------------------------------------------------------------------------


def test_a_lease_needs_an_end(fake, q):
    out = broker("lease", "--name", "x")
    assert out.returncode == B.EXIT_USAGE and "nothing would ever end it" in out.stderr
    assert broker("lease", "--owner-pid", "999999999").returncode == B.EXIT_USAGE


def test_a_lease_refuses_the_limits_only_a_run_has(fake, q, p):
    """A reservation runs nothing, so it has no scope and no limits: --max-gib, --swap-gib and
    --cpu-limit are refused (64), named, and nothing is put on file. --nice is run's own option,
    which lease's parser does not know at all."""
    for given, named in ((["--max-gib", "6"], "--max-gib"),
                         (["--swap-gib", "2", "--cpu-limit", "1.5"], "--swap-gib, --cpu-limit"),
                         (["--max-gib", "6", "--swap-gib", "2", "--cpu-limit", "1"],
                          "--max-gib, --swap-gib, --cpu-limit")):
        out = broker("lease", "--name", "x", "--ram-gib", "3", "--ttl-min", "5", *given)
        assert out.returncode == B.EXIT_USAGE, given
        assert out.stderr == ("[broker] a reservation runs nothing, so it has no limits: leave out "
                              f"{named}\n"), given
    assert B.read_leases(p) == [] and history(p) == []
    out = broker("lease", "--name", "x", "--ttl-min", "5", "--nice", "5")
    assert out.returncode == 2 and "unrecognized arguments: --nice 5" in out.stderr
    held = broker("lease", "--name", "x", "--ram-gib", "3", "--ttl-min", "5", "--wait-s", "0")
    assert held.returncode == 0 and B.read_lease(p, held.stdout.strip())["ram_mib"] == 3 * GIB


def test_a_lease_ends_with_its_owner(fake, p):
    owner = subprocess.Popen(["sleep", "60"])
    held = broker("lease", "--name", "x", "--ram-gib", "3", "--owner-pid", str(owner.pid))
    assert held.returncode == 0
    lid = held.stdout.strip()
    B.settle(p)
    assert B.read_lease(p, lid)["state"] == "running" and B.read_lease(p, lid)["ram_mib"] == 3 * GIB
    owner.kill()
    owner.wait()
    B.settle(p)
    assert B.read_lease(p, lid) is None
    assert history(p)[-1]["how"] == "owner gone"


def test_a_reused_pid_is_not_the_owner(p):
    c = lease(p, "x", owner_start=1)  # the same pid, started at another time
    B.settle(p)
    assert B.read_lease(p, c["id"]) is None


def test_a_lease_ends_at_its_ttl_unless_renewed(p):
    c = lease(p, "x", ttl_s=60.0, renewed=time.time() - 50)
    B.settle(p)
    assert B.read_lease(p, c["id"]) is not None
    assert "good for 2 min" in B.renew(p, c["id"], 2)
    B.settle(p)
    with B.locked(p):
        B.update(p, c["id"], renewed=time.time() - 121)
    B.settle(p)
    assert B.read_lease(p, c["id"]) is None


def test_a_lease_ends_with_the_boot(p, monkeypatch):
    c = lease(p, "x")
    monkeypatch.setenv("CONTROLROOM_BOOT_ID", "another-boot")
    B.settle(p)
    assert B.read_lease(p, c["id"]) is None


def test_a_killed_supervisor_leaves_a_lease_while_its_scope_lives(p, monkeypatch):
    owner = subprocess.Popen(["sleep", "60"])
    c = lease(p, "x", owner=owner.pid)
    owner.kill()
    owner.wait()
    monkeypatch.setattr(B, "populated", lambda scope: True)
    B.settle(p)
    assert B.read_lease(p, c["id"]) is not None  # its memory is still in use
    monkeypatch.setattr(B, "populated", lambda scope: False)
    B.settle(p)
    assert B.read_lease(p, c["id"]) is None


def test_a_running_job_cannot_be_ended_as_a_reservation(p, monkeypatch):
    c = lease(p, "x")
    monkeypatch.setattr(B, "populated", lambda scope: True)
    with pytest.raises(B.Refused, match="still runs"):
        B.end(p, c["id"])


# --- the pause, and a render window's lease left by the older code -------------------


@pytest.mark.parametrize("args", [
    ("status",), ("open",), ("close",), (),
    ("open", "--own-agent", "mapforge", "--ttl-min", "30", "--wait-s", "5", "--note", "x",
     "--owner-pid", "1", "--project", "p"),
    ("close", "--wait-s", "5"), ("status", "--agent", "a", "anything")])
def test_broker_window_is_gone_and_says_so(fake, p, capsys, args):
    """What scripts written for render windows still ask: exit 0 (a render may start: it needs
    no window), whatever the options, and nothing is made: no lease, no pause."""
    assert B.main(["window", *args]) == 0
    out = capsys.readouterr()
    assert out.out == B.WINDOW_GONE + "\n" and out.err == ""
    assert B.read_leases(p) == [] and not p.paused.exists() and G.pause_info(p) is None


def test_broker_window_status_from_the_command_line_exits_0(fake, q, p):
    out = broker("window", "status")
    assert out.returncode == 0 and out.stdout == B.WINDOW_GONE + "\n", out.stderr
    assert B.read_leases(p) == [] and G.pause_info(p) is None


def test_a_leftover_window_lease_ends_at_its_ttl_and_its_pause_lifts(fake, p, no_units):
    win = old_window(p)
    G.pause(p, False, "a render window", "", owner=win["id"])
    G.clean(p)  # every gpujob call does it; so does the guard
    assert G.pause_info(p)["owner"] == win["id"]  # it stands: the pause stays
    with B.locked(p):
        B.update(p, win["id"], renewed=time.time() - 1801)
    G.clean(p)
    assert G.pause_info(p) is None
    B.settle(p)
    assert B.read_lease(p, win["id"]) is None
    assert history(p)[-1]["name"] == "render window" and history(p)[-1]["how"] == "owner gone"


def test_a_leftover_window_lease_ends_with_broker_end_and_its_pause_lifts(fake, p, no_units):
    win = old_window(p)
    G.pause(p, False, "a render window", "", owner=win["id"])
    assert B.end(p, win["id"]) == f"{win['id']} ended"
    assert B.read_lease(p, win["id"]) is None and G.pause_info(p) is None


def test_a_leftover_window_whose_owner_died_does_not_leave_the_queue_paused(fake, p, no_units):
    owner = subprocess.Popen(["sleep", "60"])
    win = old_window(p, owner=owner.pid)
    G.pause(p, False, "a render window", "", owner=win["id"])
    G.clean(p)
    assert G.pause_info(p) is not None
    owner.kill()
    owner.wait()
    G.clean(p)
    assert G.pause_info(p) is None


def test_a_running_render_keeps_no_pause_and_renews_no_window(fake, p, no_units):
    """A render once kept its window's clock going and the pause on: now it is a GPU job like any,
    and a window lease past its TTL ends with the render still running."""
    win = old_window(p)
    G.pause(p, False, "a render window", "", owner=win["id"])
    render = lease(p, "r", kind="render", ram_gib=1)
    with B.locked(p):
        B.update(p, win["id"], renewed=time.time() - 1801)
    B.settle(p)
    assert B.read_lease(p, win["id"]) is None
    assert B.read_lease(p, render["id"])["state"] == "running"
    G.lift_ownerless_pause(p)
    assert G.pause_info(p) is None
    assert not B.pause_needed(p, "000001-gone")


def test_a_leftover_window_lease_shows_and_holds_back_only_the_cards(fake, q, p, no_units):
    """On file at the upgrade: the page, status and the guard read it; a render and a card are
    judged as if it were not there, and only the pause it owns holds the queue's card."""
    win = old_window(p)
    G.pause(p, False, "a render window", "", owner=win["id"])
    card_file(p, "00001-t-x", "waiting", started=None, pid=None, pid_start=None)
    assert B.card_why(p, G.read_card(p, "00001-t-x"), A.gpu_reading()) is None
    render = lease(p, "r", state="waiting", kind="render", ram_gib=1, vram=None)
    assert reasons(p, A.gpu_reading())[render["id"]] is None
    card, why = G.pick(p, G.cards(p), A.gpu_reading())
    assert card is None and why.startswith("paused: user: paused ")
    s = B.panel(p, G.cards(p), A.gpu_reading())
    row = next(j for j in s["jobs"] if j["id"] == win["id"])
    assert (row["kind"], row["gpu"], row["ttl_left_s"] > 1700) == ("window", False, True)
    assert "exclusive" not in row
    assert win["id"] in B.format_status(s)
    out = broker("status")
    assert out.returncode == 0 and win["id"] in out.stdout, out.stderr
    B.guard_tick(p, {})
    assert B.read_lease(p, win["id"])["state"] == "running" and G.pause_info(p) is not None


def test_a_pause_from_an_earlier_boot_stays_for_controlroom_resume(fake, p):
    win = old_window(p, owner=1)  # pid 1 lives on
    G.pause(p, False, "a render window", "", owner=win["id"])
    t = time.time() - 10 * 86400
    os.utime(p.paused, (t, t))
    with B.locked(p):
        B.update(p, win["id"], owner_pid=999999999)
    G.clean(p)
    assert G.pause_info(p) is not None  # a pause from before this boot: nothing starts by itself


def test_a_stale_pause_with_a_dead_owner_stays_and_holds_only_the_cards(fake, q, p, no_units):
    p.paused.parent.mkdir(parents=True, exist_ok=True)
    G._write_pause(p, {"text": "user: paused from a render window", "mode": "after_job",
                       "since": 1.0, "interrupted": None, "owner": "000001-render-window"})
    os.utime(p.paused, (1000, 1000))  # from before this boot
    G.clean(p)
    assert G.pause_info(p)["stale"]  # only the user lifts it
    assert broker("run", "--kind", "render", "--wait-s", "0", "--", "true").returncode == 0
    card_file(p, "00001-t-x", "waiting", started=None, pid=None, pid_start=None)
    assert G.pick(p, G.cards(p), A.gpu_reading()) == (
        None, "paused: user: paused from a render window")


def test_gpujob_commands_keep_a_pause_with_no_owner(p):
    G.pause(p, False, "a test", "mine")
    G.clean(p)
    G.lift_ownerless_pause(p)
    assert G.pause_info(p)["owner"] is None
    assert G.unpause(p).startswith("resumed")


def test_a_pause_written_by_an_older_gpujob_has_no_owner(p):
    p.paused.write_text("user: paused\nmode: now\nsince: 1.0\n")
    assert G.pause_info(p)["owner"] is None


def _card(job: str, state: str, **more) -> dict:
    return {
        "id": job, "ticket": 1, "order": 1, "agent": "t", "project": "t", "name": job,
        "command": ["true"],
        "cwd": "/", "env": {}, "env_dropped": [], "est_min": 1, "prio": 1, "state": state,
        "boot_id": G.boot_id(), "submitted": time.time(), "started": time.time(), "ended": None,
        "pid": os.getpid(), "pid_start": G.proc_start(os.getpid()), "pgid": None,
        "exit_code": None, "log": "/dev/null", "progress_file": None, "total_steps": None,
        "run_dir": None, "resumable": False, "min_free_mib": None, "lane": None, "host": None,
        "setup_s": None, "fair_pool": None, "bumped": False, "on_hold": False, "note": "",
        "cancel_requested": False, "interrupt_requested": False,
        "wrapper_api": G.WRAPPER_API, "last_line": None, "checkpoint": None, "attempts": [],
        "fair_start": 0.0, "fair_finish": 1.0, "ram_mib": None, "max_mib": None, "swap_mib": None,
        "cpus": None,
    } | more


# --- make room -----------------------------------------------------------------------------------


def test_make_room_freezes_jobs_and_pauses_the_gpu_and_says_so(fake, q, p, used):
    a = lease(p, "a")
    b = lease(p, "b", prio="high")
    used[a["scope"]] = holds(3)
    done = B.room_on(p, "a test")
    assert "froze a, b" in done and "they hold 3 GiB" in done
    said = " ".join(calls(q))
    assert f"freeze {a['scope']}" in said and f"freeze {b['scope']}" in said
    assert B.read_lease(p, a["id"])["frozen_by"] == "room"
    assert G.pause_info(p)["owner"] == "room"
    state = B.room(p)
    assert state["on"] and state["did"][-1]["text"].startswith("50 GiB of RAM available")
    assert "300 MiB" not in done and "9940 MiB of VRAM free" in done
    with pytest.raises(B.Refused, match="already"):
        B.room_on(p, "a test")


def test_room_holds_new_jobs_back(fake, q, p):
    B.room_on(p, "a test")
    out = broker("run", "--wait-s", "0", "--", "true")
    assert out.returncode == B.EXIT_WAITED and "the user asked for room" in out.stderr


def test_give_it_back_thaws_and_lifts_the_pause(fake, q, p):
    a = lease(p, "a")
    B.room_on(p, "a test")
    assert B.room_off(p) == "the user gave it back"
    assert f"thaw {a['scope']}" in " ".join(calls(q))
    assert B.read_lease(p, a["id"])["frozen_by"] is None
    assert G.pause_info(p) is None and not B.room(p)["on"]
    with pytest.raises(B.Refused, match="no room"):
        B.room_off(p)


def test_room_keeps_the_users_own_pause(fake, p):
    G.pause(p, False, "the user", "mine")
    B.room_on(p, "a test")
    B.room_off(p)
    assert G.pause_info(p) is not None and G.pause_info(p)["owner"] is None


def test_room_stops_the_largest_frozen_job_while_memory_is_short(fake, q, p, used):
    small, big = lease(p, "small"), lease(p, "big", ram_gib=10)
    used[small["scope"]], used[big["scope"]] = holds(2), holds(9)
    B.room_on(p, "a test")
    meminfo(q, 12)
    B.guard_tick(p, {})
    said = calls(q)
    assert said.index(f"--user thaw {big['scope']}") < said.index(
        f"--user stop --no-block {big['scope']}")
    assert f"stop --no-block {small['scope']}" not in " ".join(said)
    assert B.read_lease(p, big["id"])["stop"] == "room"
    assert any("stopped big: 12 GiB available, wanted 16" in d["text"] for d in B.room(p)["did"])


def test_room_stops_nothing_with_memory_enough(fake, q, p, used):
    a = lease(p, "a", ram_gib=10)
    used[a["scope"]] = holds(9)
    B.room_on(p, "a test")
    meminfo(q, 20)
    B.guard_tick(p, {})
    assert not [c for c in calls(q) if c.startswith("--user stop")]


def test_room_ends_by_itself(fake, p):
    a = lease(p, "a")
    B.room_on(p, "a test")
    state = B.room(p)
    G.write_json(p.broker / "room.json", state | {"until": time.time() - 1})
    B.guard_tick(p, {})
    assert not B.room(p)["on"] and G.pause_info(p) is None
    assert B.read_lease(p, a["id"])["frozen_by"] is None
    assert "room ended by itself after 6 h" in B.room(p)["did"][-1]["text"]


def test_room_ends_with_the_boot(fake, p, monkeypatch):
    B.room_on(p, "a test")
    monkeypatch.setenv("CONTROLROOM_BOOT_ID", "another-boot")
    assert not B.room(p)["on"]


def test_a_card_that_cannot_resume_is_frozen_and_listed(fake, p):
    p.queue.mkdir()
    job = "00001-t-x"
    G.write_json(G.card_path(p, job), _card(job, "running"))
    c = lease(p, job, card=job)
    done = B.room_on(p, "a test")
    assert B.read_lease(p, c["id"])["frozen_by"] == "room"
    assert f"{job} was not stopped (it cannot resume): it keeps its VRAM" in done
    assert G.pause_info(p)["mode"] == "after_job"
    B.guard_tick(p, {})
    assert B.read_lease(p, c["id"])["stop"] is None  # a card is never stopped for room


# --- overbooking ---------------------------------------------------------------------------------


@pytest.fixture
def quiet(q, p, used, monkeypatch):
    """45 GiB available, load 8. A 30 GiB job holds 2; 7 GiB unpromised above the floor."""
    meminfo(q, 45)
    monkeypatch.setattr(B, "_guard_ready", lambda *args: True)
    monkeypatch.setattr(B, "_slice_room", lambda st: 46 * GIB)
    monkeypatch.setattr(os, "getloadavg", lambda: (8, 8, 8))
    old = lease(p, "first", ram_gib=30, cpus=30, started=time.time() - 90)
    used[old["scope"]] = holds(2)
    return old


@pytest.fixture
def crowded(q, p, used, monkeypatch):
    """46 GiB available, 36.5 GiB promised. Four 10-ish GiB jobs use a GiB each."""
    meminfo(q, 46)
    monkeypatch.setattr(B, "_guard_ready", lambda *args: True)
    monkeypatch.setattr(B, "_slice_room", lambda st: 44 * GIB)
    monkeypatch.setattr(os, "getloadavg", lambda: (8, 8, 8))
    donors = [lease(p, f"warm{i}", ram_gib=10.125, cpus=1, started=time.time() - 90)
              for i in range(4)]
    for c in donors:
        used[c["scope"]] = holds(1)
    return donors


def test_standby_cohort_charges_unseen_scopes_and_every_start_once(fake, p, crowded):
    queued = [lease(p, f"next{i}", state="waiting", ram_gib=8, cpus=1) for i in range(8)]
    why, _, highs = B._review(p, None, None)
    # 36 - 36.5 + 18.25 = 17.75 GiB for seven 2 GiB highs + seven 512 MiB margins.
    assert highs == {c["id"]: 2 * GIB for c in queued[:7]}
    assert "RAM:" in why[queued[-1]["id"]]
    for c in queued[:7]:
        held, _ = B.wait_for_room(p, c, 0, print)
        assert held["standby_mib"] == 2 * GIB
    assert "RAM:" in reasons(p)[queued[-1]["id"]]
    assert B.panel(p, [], {"error": "none"})["memory"]["promised"] == int(92.5 * GIB)


def test_standby_surge_parks_newest_in_one_tick_then_resumes_oldest(
        fake, p, q, crowded, used, monkeypatch):
    jobs = []
    for i in range(6):
        c = lease(p, f"new{i}", state="waiting", ram_gib=8, cpus=1)
        held, _ = B.wait_for_room(p, c, 0, print)
        jobs.append(held)
        used[held["scope"]] = holds(1)
        meminfo(q, 45 - i)
    memo = {}
    meminfo(q, 34)  # 1.75 GiB short at the running margin; park two, not the whole cohort
    B.guard_tick(p, memo)
    assert calls(q) == ["--user freeze " + " ".join(j["scope"] for j in jobs[:3:-1])]
    assert [B.read_lease(p, c["id"])["frozen_by"] for c in jobs] == [None] * 4 + ["standby"] * 2
    B.guard_tick(p, memo)
    assert len(calls(q)) == 1
    # Another sharp fall. Frozen jobs still hold their GiB each. No timer or cooldown
    # between waves, and no freeze for any of the four lenders.
    meminfo(q, 24)
    B.guard_tick(p, memo)
    assert calls(q)[1:] == ["--user freeze " + " ".join(j["scope"] for j in jobs[3::-1])]
    assert all(B.read_lease(p, c["id"])["frozen_by"] == "standby" for c in jobs)
    assert all(not B.read_lease(p, c["id"])["frozen_by"] for c in crowded)
    meminfo(q, 40)
    memo = {}  # restart after the surge
    for i in range(len(jobs)):
        recover(p, memo, monkeypatch)
        assert [x for x in calls(q) if " thaw " in x] == [
            f"--user thaw {j['scope']}" for j in jobs[:i + 1]]
    assert all(B.read_lease(p, c["id"])["standby_mib"] == 2 * GIB for c in jobs)


def test_standby_shared_budget_respects_history_and_protected_jobs(fake, p, crowded):
    first = lease(p, "small", state="waiting", ram_gib=8, cpus=1)
    B.wait_for_room(p, first, 0, print)
    now = time.time()
    for _ in range(3):
        B._record(p, {"project": "t", "name": "growing", "kind": "script",
                      "started": now - 100, "ended": now - 5, "how": "done",
                      "peak_mib": 6 * GIB, "scoped": True})
    for fields in ({"no_standby": True}, {"gpu": True}, {"card": "00001-t-a"},
                   {"scoped": False}, {"name": "growing"}):
        c = lease(p, "small", state="waiting", ram_gib=8, cpus=1)
        with B.locked(p):
            B.update(p, c["id"], **fields)
        assert "RAM:" in reasons(p)[c["id"]]
        with B.locked(p):
            B.finish(p, B.read_lease(p, c["id"]), "cancelled", None)
    game = lease(p, "game", state="waiting", kind="game", ram_gib=8, cpus=1)
    with B.locked(p):
        B.update(p, game["id"], prio=B.USER)
    why, _, highs = B._review(p, None, None)
    assert why[game["id"]] is None and game["id"] not in highs


def test_standby_partial_freeze_is_recorded_and_retried(p, crowded, used, monkeypatch):
    jobs = [lease(p, f"loan{i}", standby_mib=2 * GIB) for i in range(3)]
    for c in jobs:
        used[c["scope"]] = holds(1)
    monkeypatch.setattr(B, "_slice_room", lambda st: None)
    attempts = []

    def interrupted(*args):
        attempts.append(args)
        if len(attempts) == 1:
            used[jobs[2]["scope"]]["frozen"] = True
            raise B.Failed("one freeze failed")

    monkeypatch.setattr(B, "systemctl", interrupted)
    memo = {}
    with pytest.raises(B.Failed, match="one freeze failed"):
        B._standby_step(p, memo)
    assert B.read_lease(p, jobs[2]["id"])["frozen_by"] == "standby"
    B._standby_step(p, memo)
    assert attempts == [("freeze", *(c["scope"] for c in reversed(jobs))),
                        ("freeze", jobs[1]["scope"], jobs[0]["scope"])]
    assert all(B.read_lease(p, c["id"])["frozen_by"] == "standby" for c in jobs)


def test_real_standby_cohort_freezes_and_promotes_in_place(q, p, monkeypatch):
    B.ensure_slice(p)
    jobs = [lease(p, f"cohort{i}", ram_gib=4, standby_mib=GIB) for i in range(3)]
    children = [subprocess.Popen(B.scope_argv(c, job_cmd(q, c["name"]))) for c in jobs]
    try:
        for c in jobs:
            wait_for((q / f"ids_{c['name']}").exists)
        monkeypatch.setattr(B, "_slice_room", lambda st: None)
        B._standby_step(p, {})
        wait_for(lambda: all(B.scope_usage(c)["frozen"] for c in jobs))
        monkeypatch.setattr(B, "_slice_room", lambda st: 46 * GIB)
        memo = {}
        for i, c in enumerate(jobs):
            recover(p, memo, monkeypatch)
            assert not B.scope_usage(c)["frozen"]
            assert all(B.scope_usage(j)["frozen"] for j in jobs[i + 1:])
            assert int((A.scope_dir(c["scope"]) / "memory.high").read_text()) == 4 * 2**30
    finally:
        for c in jobs:
            if (B.scope_usage(c) or {}).get("frozen"):
                B.systemctl("thaw", c["scope"])
            (q / f"go_{c['name']}").touch()
        assert [child.wait(TIMEOUT) for child in children] == [0, 0, 0]


def test_overbook_charges_every_start_and_counts_standby_in_full(fake, p, q, used, quiet):
    first = lease(p, "extra", state="waiting", ram_gib=16, cpus=12)
    last = lease(p, "last", state="waiting", ram_gib=1, cpus=4)
    why = reasons(p)
    assert why[first["id"]] is None
    assert "RAM:" in why[last["id"]] and "CPU:" in why[last["id"]]
    held, _ = B.wait_for_room(p, first, 0, print)
    assert held["standby_mib"] == int(6.5 * GIB)
    argv = B.scope_argv(held, ["true"])
    assert "MemoryHigh=6656M" in argv and "MemoryMax=24576M" in argv
    assert "RAM:" in reasons(p)[last["id"]]
    with pytest.raises(B.Refused, match="standby"):
        B.set_limits(p, held["id"], ram_mib=18 * GIB)
    panel = B.panel(p, [], {"error": "none"})
    assert panel["memory"]["promised"] == 44 * GIB and panel["cpu"]["promised"] == 42
    assert "RAM standby" in B.format_status(panel)
    assert "overbooked" in B.format_status(panel)
    from controlroom import room
    displayed = room._running({"running": []}, panel)
    assert "RAM standby" in next(j["note"] for j in displayed if j["id"] == held["id"])


def test_no_standby_waits_for_full_ram_before_start(fake, q, p, quiet):
    """Same quiet machine as the standby test; the protected gate must wait instead."""
    with B.locked(p):
        B.update(p, quiet["id"], cpus=1)  # isolate the RAM wait from CPU protection
    args = ["run", "--kind", "build", "--no-standby", "--ram-gib", "16",
            "--name", "gate", "--", *job_cmd(q, "gate")]
    proc = start(*args)
    wait_for(lambda: any(c["name"] == "gate" and c["why"] for c in B.read_leases(p)))
    gate = next(c for c in B.read_leases(p) if c["name"] == "gate")
    assert gate["no_standby"] and gate["state"] == "waiting"
    assert "RAM:" in reasons(p)[gate["id"]]  # would otherwise fit on standby
    assert not (q / "ids_gate").exists()
    meminfo(q, 58)
    wait_for((q / "ids_gate").exists)
    running = B.read_lease(p, gate["id"])
    assert running["no_standby"] and not running.get("standby_mib")
    assert "MemoryHigh=16384M" in (q / "scopes.txt").read_text()
    (q / "go_gate").touch()
    assert proc.wait(TIMEOUT) == 0


def test_no_standby_reserves_base_cpu_budget_both_ways(p, quiet, monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 32)
    gate = lease(p, "gate", state="waiting", kind="build", no_standby=True,
                 ram_gib=1, cpus=4)
    other = lease(p, "other", state="waiting", kind="build", ram_gib=1, cpus=2)
    why = reasons(p)
    assert "CPU: 30 of 30" in why[gate["id"]] and "behind gate" in why[other["id"]]
    with B.locked(p):
        B.update(p, quiet["id"], cpus=26)
    why = reasons(p)
    assert why[gate["id"]] is None and "CPU: 30 of 30" in why[other["id"]]
    with B.locked(p):
        B.start(p, gate["id"])
    assert "CPU: 30 of 30" in reasons(p)[other["id"]]
    with B.locked(p):
        B.update(p, quiet["id"], cpus=24)
    assert reasons(p)[other["id"]] is None


def test_no_standby_uses_the_configured_budget_not_the_machine_thread_count(p, quiet, monkeypatch):
    """A configured budget may be larger than the hardware thread count."""
    monkeypatch.setattr(os, "cpu_count", lambda: 24)
    B.set_settings(p, cpu_budget=32)
    with B.locked(p):
        B.update(p, quiet["id"], cpus=20)
    gate = lease(p, "gate", state="waiting", kind="suite", no_standby=True, ram_gib=1, cpus=6)
    other = lease(p, "other", state="waiting", kind="suite", ram_gib=1, cpus=4)
    why = reasons(p)
    assert why[gate["id"]] is None and why[other["id"]] is None
    late = lease(p, "late", state="waiting", kind="suite", ram_gib=1, cpus=4)
    assert "CPU: 30 of 32" in reasons(p)[late["id"]]  # beside a no-standby run: no overbooking


@pytest.fixture
def idle_cpu(fake, p, used, monkeypatch):
    """20 warm idle threads (three services and two jobs), six protected, on a
    24-thread host configured for 32. Feed actual guard decisions synthetic counters."""
    B.set_settings(p, cpu_budget=32)
    clock = [100.0]
    monkeypatch.setattr(B.timing, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(B.timing, "_smt", lambda: True)
    monkeypatch.setattr(B, "_guard_ready", lambda *args: True)
    monkeypatch.setattr(A, "get_core_cookie", lambda: 0)
    monkeypatch.setattr(os, "cpu_count", lambda: 24)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(24)))
    monkeypatch.setattr(os, "getloadavg", lambda: (1.6, 2, 3))
    monkeypatch.setattr(B.timing, "_busy_usec", lambda: int(clock[0] * 1_600_000))
    read_kv = B.read_kv
    monkeypatch.setattr(B, "read_kv", lambda path: (
        {"usage_usec": used[path.parent.name]["cpu_usec"]} if path.name == "cpu.stat"
        else read_kv(path)))
    jobs = []
    for i, size in enumerate((2, 8, 2, 4, 4, 6)):
        c = lease(p, f"service{i}", ram_gib=1, cpus=size,
                  no_standby=i == 5, started=time.time() - 180)
        used[c["scope"]] = holds(0.1)
        jobs.append(c)
    memo = {}

    def sample(count=6):
        for _ in range(count):
            clock[0] += 1
            B._timing_step(p, memo)

    return jobs, clock, sample


@pytest.mark.parametrize("kind", ["script", "build"])
def test_timing_idle_services_release_cpu_for_various_kinds(p, idle_cpu, kind):
    jobs, clock, sample = idle_cpu
    line = [lease(p, f"build{i}", state="waiting", kind=kind, ram_gib=1, cpus=n)
            for i, n in enumerate((12, 8, 10, 12, 8, 8, 8))]
    sample(5)  # four intervals: no evidence yet, even if a process appears idle
    assert "CPU: 26 of 32" in reasons(p)[line[0]["id"]]
    sample(1)
    why = reasons(p)
    assert why[line[0]["id"]] is None
    assert all(why[c["id"]] for c in line[1:])  # one pass can't spend the same idle CPU twice
    assert "20 idle promises" in why[line[1]["id"]]
    held, _ = B.wait_for_room(p, line[0], 0, print)
    assert not held["standby_mib"] and held["smt_guard"]  # protect a pre-upgrade neighbour
    assert all(reasons(p)[c["id"]] for c in line[1:])  # also before the new scope appears
    assert B.read_lease(p, jobs[-1]["id"])["no_standby"]


def test_timing_admission_keeps_its_full_claim_and_sibling_room(p, idle_cpu):
    jobs, _, sample = idle_cpu
    with B.locked(p):
        B.finish(p, jobs[-1], "done", 0)
    gate = lease(p, "latency", state="waiting", no_standby=True, ram_gib=1, cpus=12)
    peer = lease(p, "peer", state="waiting", ram_gib=1, cpus=8)
    sample()
    why = reasons(p)
    assert why[gate["id"]] is None and "CPU:" in why[peer["id"]]
    held, _ = B.wait_for_room(p, gate, 0, print)
    assert held["smt_guard"] and not held.get("standby_mib")
    assert "CPU:" in reasons(p)[peer["id"]]  # reserve siblings until it is measured


def test_timing_backfills_one_safe_hole_but_not_a_ram_hold(p, idle_cpu, q):
    jobs, _, sample = idle_cpu
    head = lease(p, "wide", state="waiting", no_standby=True, cpus=18, ram_gib=1)
    first = lease(p, "narrow", state="waiting", cpus=8, ram_gib=1)
    last = lease(p, "tiny", state="waiting", cpus=1, ram_gib=1)
    sample()
    meminfo(q, 16)  # the line cannot backfill a RAM shortage
    assert reasons(p)[first["id"]]
    meminfo(q, 50)
    why = reasons(p)
    assert "CPU:" in why[head["id"]] and why[first["id"]] is None
    assert "behind wide" in why[last["id"]]
    B.wait_for_room(p, first, 0, print)
    assert "behind wide" in reasons(p)[last["id"]]


@pytest.mark.parametrize("bad", ["stale", "reset", "missing", "hot", "burst", "load", "cold",
                                 "no-guard", "unsupported", "opt-out", "damaged"])
def test_timing_discount_requires_live_quiet_scopes(p, used, monkeypatch, idle_cpu, bad):
    jobs, clock, sample = idle_cpu
    wide = jobs[1]
    waiter = lease(p, "new", state="waiting", cpus=12, ram_gib=1)
    usage = used[wide["scope"]]
    usage["cpu_usec"] = 1_000_000
    sample()
    assert reasons(p)[waiter["id"]] is None
    if bad == "stale":
        clock[0] += 4
    elif bad == "reset":
        usage["cpu_usec"] = 0
    elif bad == "missing":
        del used[wide["scope"]]
    elif bad == "hot":
        usage["cpu_usec"] += 1_000_000
        sample(2)  # last interval is idle; peak still counts
    elif bad == "burst":
        usage["cpu_usec"] += 1_000_000  # even between samples
    elif bad == "load":
        monkeypatch.setattr(os, "getloadavg", lambda: (22, 1, 1))
    elif bad == "cold":
        with B.locked(p):
            B.update(p, wide["id"], started=time.time())
    elif bad == "no-guard":
        monkeypatch.setattr(B, "_guard_ready", lambda *args: False)
    elif bad == "unsupported":
        def unsupported():
            raise OSError("no core scheduling")

        monkeypatch.setattr(A, "get_core_cookie", unsupported)
    elif bad == "opt-out":
        B.set_settings(p, overbook_pct=0)
    else:
        (p.broker / B.timing.FILE).write_text("bad")
    assert "CPU:" in reasons(p)[waiter["id"]]


def test_timing_busy_host_and_warm_service_recovery(p, idle_cpu, used, monkeypatch):
    jobs, clock, sample = idle_cpu
    waiter = lease(p, "new", state="waiting", cpus=12, ram_gib=1)
    sample()
    assert reasons(p)[waiter["id"]] is None
    with monkeypatch.context() as patch:
        patch.setattr(B.timing, "_busy_usec", lambda: int(clock[0] * 1_600_000 + 2_000_000))
        assert "CPU:" in reasons(p)[waiter["id"]]  # machine burst, before loadavg notices
    clock[0] += 5
    sample(1)
    assert "CPU:" in reasons(p)[waiter["id"]]  # the previous window cannot survive a gap
    for _ in range(5):
        used[jobs[1]["scope"]]["cpu_usec"] += 500_000  # half a thread of eight
        sample(1)
    assert reasons(p)[waiter["id"]] is None


def test_real_timing_cookie_is_inherited_across_exec(q):
    probe = ("import ctypes; c=ctypes.c_uint64(); "
             "assert ctypes.CDLL(None).prctl(62,0,0,0,ctypes.byref(c)) == 0; print(c.value)")
    result = broker("run", "--kind", "script", "--no-standby", "--ram-gib", "1",
                    "--", sys.executable, "-c", probe)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.strip()) != 0


def test_no_standby_cannot_retrofit_nested_run(p, monkeypatch):
    outer = lease(p, "outer", standby_mib=GIB)
    monkeypatch.setenv("BROKER_LEASE", outer["id"])
    monkeypatch.setattr(B, "_inside", lambda lease_id: True)
    monkeypatch.setattr(os, "execvp", lambda *args: pytest.fail("ran inside a standby scope"))
    with pytest.raises(B.Refused, match="outer run"):
        B._main(p, "run", ["--no-standby", "--", "true"])


def test_overbook_learns_from_completed_runs_then_forgets_old_peaks(fake, p, quiet, monkeypatch):
    """Same live machine throughout: only the history changes."""
    gate = lease(p, "next", state="waiting", ram_gib=16, cpus=12)

    def complete(peak_gib, load):
        c = lease(p, "first", started=time.time() - 180, peak_mib=peak_gib * GIB)
        with monkeypatch.context() as patch:
            patch.setattr(os, "getloadavg", lambda: (load, 0, 0))
            B._load_step(p, {})
        with B.locked(p):
            row = B.finish(p, B.read_lease(p, c["id"]), "done", 0)
        assert row["peak_load"] == load

    for _ in range(2):
        complete(25, 28)
    assert reasons(p)[gate["id"]] is None  # not enough evidence yet
    complete(25, 28)
    why = reasons(p)[gate["id"]]
    assert "RAM:" in why and "CPU:" in why
    for _ in range(8):
        complete(2, 4)
    assert reasons(p)[gate["id"]] is None
    assert B._forecast(p, quiet, time.time()) == (2560, 4)
    panel = B.panel(p, [], {"error": "none"})
    assert panel["jobs"][0]["forecast"] == {"ram_mib": 2560, "load": 4}
    assert "from history: 2.5 GiB reserve, machine load 4.0" in B.format_status(panel)


def test_overbook_history_is_scoped_recent_and_never_treats_standby_as_a_small_run(
        p, quiet):
    gate = lease(p, "next", state="waiting", ram_gib=16, cpus=0)
    now = time.time()
    row = {"project": "t", "name": "next", "kind": "script", "started": now - 200,
           "ended": now - 5, "how": "done", "peak_mib": 8 * GIB, "scoped": True}
    for change in ({"project": "other"}, {"kind": "build"},
                   {"ended": now - 31 * 86400}, {"was_standby": True}, {"peak_mib": "bad"}):
        for _ in range(3):
            B._record(p, row | change)
    assert reasons(p)[gate["id"]] is None
    for _ in range(3):
        B._record(p, row)
    assert "standby: recent runs need about 10 GiB" in reasons(p)[gate["id"]]
    # One failure is enough to protect the next run even with a small sample.
    B._record(p, row | {"how": "oom", "name": "first"})
    assert B._forecast(p, quiet, now)[0] >= quiet["ram_mib"]


def test_overbook_only_warm_ordinary_work_and_only_when_quiet(p, quiet, used, monkeypatch):
    job = lease(p, "new", state="waiting", ram_gib=16, cpus=10)
    def blocked():
        why = reasons(p)[job["id"]]
        assert "RAM:" in why and "CPU:" in why

    assert reasons(p)[job["id"]] is None
    for changes in ({"started": time.time()}, {"frozen_by": "user"},
                    {"card": "00001-t-a", "gpu": True}):
        with B.locked(p):
            B.update(p, quiet["id"], **changes)
        blocked()
        with B.locked(p):
            B.update(p, quiet["id"], **{k: quiet[k] for k in changes})
    used[quiet["scope"]] = holds(2, stalled=10)
    blocked()
    used.clear()
    blocked()
    used[quiet["scope"]] = holds(2)
    for changes in ({"gpu": True}, {"scoped": False}):
        with B.locked(p):
            B.update(p, job["id"], **changes)
        blocked()
        with B.locked(p):
            B.update(p, job["id"], **{k: job[k] for k in changes})
    monkeypatch.setattr(os, "getloadavg", lambda: (28, 8, 8))
    assert reasons(p)[job["id"]].startswith("CPU:")
    monkeypatch.setattr(B, "_slice_room", lambda st: None)
    blocked()
    monkeypatch.setattr(B, "_slice_room", lambda st: 29 * GIB)
    blocked()  # insufficient slice runway, despite MemAvailable
    monkeypatch.setattr(B, "_slice_room", lambda st: 46 * GIB)
    monkeypatch.setattr(B, "_guard_ready", lambda *args: False)
    blocked()


def test_overbook_respects_floor_swap_capacity_and_off_switch(fake, p, q, quiet, used):
    job = lease(p, "new", state="waiting", ram_gib=16, cpus=0)
    assert reasons(p)[job["id"]] is None
    meminfo(q, 39)
    assert "RAM:" in reasons(p)[job["id"]]  # insufficient even to start on standby
    used[quiet["scope"]] = holds(2, swap_gib=8)
    assert "RAM:" in reasons(p)[job["id"]]  # swap is not runway
    meminfo(q, 45)
    B.set_settings(p, overbook_pct=0)
    assert "RAM:" in reasons(p)[job["id"]]
    with pytest.raises(B.Refused, match="overbook_pct"):
        B.set_settings(p, overbook_pct=51)


def test_overbook_verifies_kernel_limits_and_both_pressure_readings(q, monkeypatch):
    cg = q / TEST_SLICE
    cg.mkdir()
    monkeypatch.setattr(A, "manager_cgroup", lambda: q)
    host = q / "host-pressure"
    read = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda path: read(
        host if path == Path("/proc/pressure/memory") else path))
    for f in (host, cg / "memory.pressure"):
        f.write_text("some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
    (cg / "memory.high").write_text(str(48 * 2**30))
    (cg / "memory.stat").write_text(f"anon {2**30}\nshmem {2**30}\nkernel {2**30}\nfile {2**34}\n")
    for value in ("max", str(53 * 2**30), "bad"):
        (cg / "memory.max").write_text(value)
        assert B._slice_room(B.SETTINGS) is None
    (cg / "memory.max").write_text(str(52 * 2**30))
    assert B._slice_room(B.SETTINGS) == 45 * GIB
    for f in (host, cg / "memory.pressure"):
        f.write_text("some avg10=1.00\n")
        assert B._slice_room(B.SETTINGS) is None
        f.write_text("some avg10=0.00\n")


def test_overbook_guard_heartbeat_expires(p, monkeypatch):
    monkeypatch.setattr(B, "guard_running", lambda p: True)
    p.broker.mkdir()
    assert not B._guard_ready(p, time.time())  # old guard
    (p.broker / ".standby").touch()
    assert not B._guard_ready(p, time.time())  # single-borrower guard cannot protect a cohort
    (p.broker / ".standby-v2").touch()
    assert B._guard_ready(p, time.time())
    assert not B._guard_ready(p, time.time() + 10)


def recover(p, memo, monkeypatch):
    """Five consecutive seconds of real guard decisions, without a wall-clock delay."""
    now = time.time()
    with monkeypatch.context() as patch:
        for tick in range(7):
            patch.setattr(time, "time", lambda: now + tick)
            B._standby_step(p, memo)


def test_overbook_surge_parks_only_borrower_and_never_ages_it_into_a_kill(
        fake, q, p, used, quiet, monkeypatch):
    new = lease(p, "new", state="waiting", ram_gib=16, cpus=0)
    c, _ = B.wait_for_room(p, new, 0, print)
    used[quiet["scope"]] = holds(30)
    used[c["scope"]] = holds(6)
    meminfo(q, 11)  # all 28 GiB of promised growth and 6 GiB of standby at once
    B.guard_tick(p, {})
    assert B.read_lease(p, c["id"])["frozen_by"] == "standby"
    with pytest.raises(B.Refused, match="standby"):
        B.control(p, "thaw", {"lease": c["id"]})
    with B.locked(p):
        B.update(p, c["id"], frozen_at=time.time() - 4000)
    memo = {}
    B.guard_tick(p, memo)  # also after a guard restart
    assert not B.read_lease(p, c["id"])["stop"]
    assert calls(q) == [f"--user freeze {c['scope']}"]
    meminfo(q, 24)
    B.guard_tick(p, memo)
    assert B.read_lease(p, c["id"])["frozen_by"] == "standby"  # not one good sample
    meminfo(q, 11)
    B.guard_tick(p, memo)
    assert "recovery" not in memo
    meminfo(q, 24)
    B.guard_tick(p, memo)
    recover(p, memo, monkeypatch)
    restored = B.read_lease(p, c["id"])
    assert not restored["standby_mib"] and not restored["frozen_by"]
    assert calls(q)[1:] == [f"--user set-property --runtime {c['scope']} MemoryHigh=16384M",
                           f"--user thaw {c['scope']}"]


def test_overbook_pressure_and_failed_promotion_preserve_the_pause(fake, p, q, used, quiet,
                                                                  monkeypatch):
    c = lease(p, "standby", ram_gib=16, standby_mib=6 * GIB)
    used[c["scope"]] = holds(1)
    monkeypatch.setattr(B, "_slice_room", lambda st: None)
    B._standby_step(p, {})
    assert B.read_lease(p, c["id"])["frozen_by"] == "standby"
    monkeypatch.setattr(B, "_slice_room", lambda st: 45 * GIB)
    meminfo(q, 55)
    def refused(*args):
        raise B.Failed("no bus")

    monkeypatch.setattr(B, "systemctl", refused)
    with pytest.raises(B.Failed, match="no bus"):
        recover(p, {}, monkeypatch)
    assert B.read_lease(p, c["id"])["standby_mib"] == 6 * GIB
    assert B.read_lease(p, c["id"])["frozen_by"] == "standby"


def test_overbook_small_job_resumes_capped_after_outside_spike(fake, p, q, used, quiet, monkeypatch):
    c = lease(p, "standby", ram_gib=16, standby_mib=5 * GIB)
    used[c["scope"]] = holds(1)
    meminfo(q, 40)
    B._standby_step(p, {})
    assert B.read_lease(p, c["id"])["frozen_by"] == "standby"
    meminfo(q, 44)
    recover(p, {}, monkeypatch)
    restored = B.read_lease(p, c["id"])
    assert not restored["frozen_by"] and restored["standby_mib"] == 5 * GIB
    assert calls(q) == [f"--user freeze {c['scope']}",
                        f"--user set-property --runtime {c['scope']} MemoryHigh=5120M",
                        f"--user thaw {c['scope']}"]


def test_real_standby_same_process_runs_after_pressure(q, p, monkeypatch):
    """A real scratch scope, real limits and freezer. Simulate pressure, not a memory hog."""
    B.ensure_slice(p)
    c = lease(p, "survivor", ram_gib=4, standby_mib=GIB)
    child = subprocess.Popen(B.scope_argv(c, job_cmd(q, "survivor")))
    wait_for((q / "ids_survivor").exists)
    path = A.scope_dir(c["scope"]) / "memory.high"
    assert int(path.read_text()) == 2**30
    monkeypatch.setattr(B, "_slice_room", lambda st: None)
    B._standby_step(p, {})
    assert B.scope_usage(c)["frozen"]
    monkeypatch.setattr(B, "_slice_room", lambda st: 46 * GIB)
    recover(p, {}, monkeypatch)
    assert int(path.read_text()) == 4 * 2**30 and not B.scope_usage(c)["frozen"]
    (q / "go_survivor").touch()
    assert child.wait(TIMEOUT) == 0
    assert (q / "order.txt").read_text().splitlines() == ["survivor"]


# --- the guard -----------------------------------------------------------------------------------


def test_victims_go_low_prio_then_jobs_before_cards_then_furthest_past_need():
    def c(name, prio, card=None, started=1.0):
        return {"id": name, "state": "running", "prio": prio, "stop": None, "stop_at": None,
                "scope": name, "card": card, "started": started, "ram_mib": 1000,
                "resumable": True}

    leases = [c("card", 1, "x"), c("high", 2), c("near", 1), c("far", 1), c("low", 0),
              c("new", 1, started=9.0), {**c("game", B.USER)}]
    used = {c["id"]: holds(1) for c in leases} | {"far": holds(9)}
    assert [v["id"] for v in B.victims(leases, used)] == [
        "low", "far", "new", "near", "card", "high"]


def test_below_the_hard_line_the_guard_stops_one_job(fake, q, p, used):
    a, b = lease(p, "a"), lease(p, "b", prio="low")
    used[a["scope"]], used[b["scope"]] = holds(2), holds(2)
    meminfo(q, 5)
    memo: dict = {}
    B.guard_tick(p, memo)
    assert B.read_lease(p, b["id"])["stop"] == "shed" and B.read_lease(p, a["id"])["stop"] is None
    B.guard_tick(p, memo)  # it waits for the effect
    assert B.read_lease(p, a["id"])["stop"] is None


def test_below_the_soft_line_the_guard_freezes_and_thaws_at_the_floor(fake, q, p, used):
    a = lease(p, "a")
    used[a["scope"]] = holds(2)
    meminfo(q, 7)
    B.guard_tick(p, {})
    assert B.read_lease(p, a["id"])["frozen_by"] == "guard"
    meminfo(q, 9)  # back above soft, below the floor: it stays frozen
    B.guard_tick(p, {})
    assert B.read_lease(p, a["id"])["frozen_by"] == "guard"
    meminfo(q, 11)
    B.guard_tick(p, {})
    assert B.read_lease(p, a["id"])["frozen_by"] is None


def test_the_soft_line_never_freezes_a_card(fake, q, p, used):
    c = lease(p, "c", card="00001-t-x")
    used[c["scope"]] = holds(2)
    meminfo(q, 7)
    B.guard_tick(p, {})
    assert B.read_lease(p, c["id"])["frozen_by"] is None


def test_the_users_game_is_never_shed(fake, q, p):
    g = lease(p, "g", kind="game", ram_gib=8, prio="normal")
    with B.locked(p):
        B.update(p, g["id"], prio=B.USER)
    meminfo(q, 3)
    B.guard_tick(p, {})
    assert B.read_lease(p, g["id"])["stop"] is None


def test_with_nothing_to_shed_the_guard_names_what_holds_memory(fake, q, p, monkeypatch):
    monkeypatch.setattr(B, "others", lambda n: [{"name": "terminal tab 18756", "mib": 90 * GIB}])
    meminfo(q, 5)
    memo: dict = {}
    B.guard_tick(p, memo)
    memo["shed"] = 0
    B.guard_tick(p, memo)
    rows = history(p)
    assert len(rows) == 1 and rows[0]["how"] == "pressure"  # once per spell
    assert "outside the broker: terminal tab 18756 90 GiB" in rows[0]["text"]
    assert (rows[0]["name"], rows[0]["kind"], rows[0]["project"], rows[0]["agent"]) == (
        "outside the broker", "pressure", None, None)  # no job's
    assert not [c for c in calls(q) if "stop" in c]  # never touched


def test_a_job_at_its_limit_is_stopped_before_the_kernel_would(fake, q, p, used):
    a = lease(p, "bake", ram_gib=6)
    used[a["scope"]] = holds(a["max_mib"] / GIB * 0.965)
    B.guard_tick(p, {})
    assert B.read_lease(p, a["id"])["stop"] is None
    used[a["scope"]] = holds(a["max_mib"] / GIB * 0.975)
    B.guard_tick(p, {})
    assert B.read_lease(p, a["id"])["stop"] == "limit"
    assert f"stop --no-block {a['scope']}" in " ".join(calls(q))
    with B.locked(p):
        row = B.finish(p, B.read_lease(p, a["id"]), "failed", 143)
    assert row["how"] == "limit"
    assert row["text"].startswith("bake stopped at its 9 GiB limit")
    assert "50 GiB available: the machine is fine" in row["text"]


def test_a_kernel_kill_is_read_from_the_scope_and_named(fake, q, p):
    a = lease(p, "bake", ram_gib=6)
    (q / "result").write_text("oom-kill\n")
    with B.locked(p):
        row = B.finish(p, B.read_lease(p, a["id"]), "failed", 137)
    assert row["how"] == "oom" and f"reset-failed {a['scope']}" in " ".join(calls(q))
    assert row["text"] == ("bake killed by the kernel at its 9 GiB limit; 50 GiB available: the "
                           "job hit its own limit and the machine is fine, whatever KDE's alert "
                           "says")


def test_a_job_killed_by_the_kernel_tells_its_supervisor(fake, q, p):
    (q / "result").write_text("oom-kill\n")
    out = broker("run", "--name", "bake", "--", "sh", "-c", "kill -9 $$")
    assert out.returncode == 137
    assert "[broker] bake killed by the kernel at its 8 GiB limit" in out.stderr


def test_a_guard_runs_one_at_a_time_and_leaves_when_idle(fake, p, monkeypatch):
    monkeypatch.setenv("CONTROLROOM_GUARD_IDLE_S", "0.2")
    said: list[str] = []
    second: list[int] = []
    gone = threading.Event()

    def other():
        wait_for(lambda: B.guard_running(p) or gone.is_set())
        second.append(subprocess.run([sys.executable, str(BROKER), "guard"], timeout=TIMEOUT,
                                     env=dict(os.environ), capture_output=True).returncode)

    t = threading.Thread(target=other)
    t.start()
    assert B.guard(p, lambda text, flush: said.append(text)) == 0
    gone.set()
    t.join()
    assert second == [0] and "nothing to guard" in said[-1] and not B.guard_running(p)


# --- limits, freeze, thaw from the panel ---------------------------------------------------------


def test_limits_change_live(fake, q, p):
    a = lease(p, "a", ram_gib=2)
    B.control(p, "limit", {"lease": a["id"], "ram_gib": 3, "max_gib": 6, "swap_gib": 2,
                                 "cpu_limit": 4})
    told = " ".join(calls(q))
    for want in (f"set-property --runtime {a['scope']}", "MemoryHigh=3072M", "MemoryMax=6144M",
                 "MemorySwapMax=2048M", "CPUQuota=400%"):
        assert want in told
    now = B.read_lease(p, a["id"])
    assert (now["ram_mib"], now["max_mib"], now["cpu_limit"]) == (3072, 6144, 4.0)
    B.control(p, "limit", {"lease": a["id"], "cpu_limit": 0})
    assert B.read_lease(p, a["id"])["cpu_limit"] is None
    assert "CPUQuota=" in calls(q)[-1].split()
    with pytest.raises(B.Refused, match="swap allowance"):
        B.control(p, "limit", {"lease": a["id"], "swap_gib": 0})


def test_a_cards_new_limits_stay_for_its_next_attempt(fake, p):
    p.queue.mkdir()
    job = "00001-t-x"
    G.write_json(G.card_path(p, job), _card(job, "running"))
    c = lease(p, job, card=job, ram_gib=12)
    B.set_limits(p, c["id"], max_mib=30 * GIB)
    assert G.read_card(p, job)["max_mib"] == 30 * GIB


def test_freeze_thaw_and_stop_from_the_page(fake, q, p):
    a = lease(p, "a")
    assert B.control(p, "freeze", {"lease": a["id"]}) == "froze a"
    assert B.read_lease(p, a["id"])["frozen_by"] == "user"
    assert B.control(p, "thaw", {"lease": a["id"]}) == "thawed a"
    with pytest.raises(ValueError, match="confirm"):
        B.control(p, "stop", {"lease": a["id"]})
    assert B.control(p, "stop", {"lease": a["id"], "confirm": a["id"]}) == "stopping a"
    assert B.read_lease(p, a["id"])["stop"] == "user"


def test_stop_from_the_page_ends_a_reservation(fake, p):
    r = lease(p, "r", scoped=False)
    B.control(p, "stop", {"lease": r["id"], "confirm": r["id"]})
    assert B.read_lease(p, r["id"]) is None


def test_a_bad_lease_id_is_refused(p):
    with pytest.raises(ValueError, match="not a lease"):
        B.control(p, "freeze", {"lease": "../x"})
    with pytest.raises(B.Refused, match="has ended"):
        B.control(p, "freeze", {"lease": "000009-gone"})


# --- the panel -----------------------------------------------------------------------------------


def test_the_panel_shows_need_limit_and_use(fake, q, p, used):
    a = lease(p, "a", ram_gib=2)
    b = lease(p, "b", ram_gib=2)
    c = lease(p, "c", ram_gib=2)
    d = lease(p, "d", ram_gib=2, frozen_by="user")
    meminfo(q, 13)
    wait = lease(p, "w", state="waiting", ram_gib=9)
    used[a["scope"]] = holds(1)
    used[b["scope"]] = holds(2, 1)
    used[c["scope"]] = holds(2, 1, stalled=40)
    used[d["scope"]] = holds(1)
    s = B.panel(p, [], {"used": 300, "total": 10240, "processes": []})
    assert [j["state"] for j in s["jobs"]] == ["running", "over need", "throttled", "frozen"]
    assert s["jobs"][0]["ram_mib"] == 2 * GIB and s["jobs"][0]["max_mib"] == 3 * GIB
    assert s["jobs"][0]["used_mib"] == GIB and s["jobs"][1]["swap_used_mib"] == GIB
    assert s["memory"]["jobs"] == 6 * GIB and s["memory"]["promised"] == 2 * GIB
    assert s["waiting"][0]["id"] == wait["id"] and "RAM: needs 9 GiB" in s["waiting"][0]["why"]
    assert s["memory"]["reaper_gib"] == 4.0 and s["settings"]["floor_gib"] == 10.0
    json.dumps(s, allow_nan=False)


def test_a_card_from_before_the_broker_shows_as_no_limits(p):
    p.queue.mkdir()
    job = "00001-t-x"
    G.write_json(G.card_path(p, job), _card(job, "running"))
    s = B.panel(p, G.cards(p), {"used": 300, "total": 10240, "processes": []})
    assert [(j["id"], j["state"], j["limited"]) for j in s["jobs"]] == [(job, "no limits", False)]
    assert s["jobs"][0]["used_mib"] is not None  # measured: this test's own cgroup


def test_a_dead_guard_is_started_again_by_the_panel(q, p, monkeypatch):
    lease(p, "a")
    started: list = []
    monkeypatch.setattr(B, "ensure_guard", lambda paths: started.append(paths))
    B.panel(p, [], {"error": "no GPU"})
    assert started == [p]


def test_pretty_names():
    assert B.pretty_cgroup("tab(18756).scope") == "terminal tab 18756"
    assert B.pretty_cgroup("app-org.kde.konsole-4996.scope") == "org.kde.konsole"
    assert B.pretty_cgroup("app-firefox@3f2a.service") == "firefox"


# --- cards ---------------------------------------------------------------------------------------


def test_a_card_declares_its_limits_and_gets_defaults_otherwise(fake, q, p):
    plain = submit(q, "plain", "--lane", "remote")
    sized = submit(q, "sized", "--lane", "remote", "--ram-gib", "4", "--cpus", "2")
    assert B.card_limits(G.read_card(p, plain)) == {
        "ram_mib": 17 * GIB, "max_mib": 26 * GIB, "swap_mib": 8 * GIB, "cpus": 6}
    assert B.card_limits(G.read_card(p, sized)) == {
        "ram_mib": 4 * GIB, "max_mib": 6 * GIB, "swap_mib": 2 * GIB, "cpus": 2}


def test_a_card_with_bad_limits_is_refused(p):
    with pytest.raises(B.Refused, match="swap allowance"):
        G.submit(p, "t", "x", ["true"], est_min=1, detach=True, limits={"swap_mib": 0})
    assert not list(p.queue.glob("[0-9]*.json")) if p.queue.exists() else True


def test_gpujob_limits_changes_a_waiting_card(fake, q, p):
    job = submit(q, "x", "--lane", "remote")
    assert "need 2 GiB, limit 3 GiB, swap 1 GiB, 3 CPU" in G.limits(
        p, job, {"ram_mib": 2 * GIB, "max_mib": None, "swap_mib": None, "cpus": 3})
    assert G.read_card(p, job)["ram_mib"] == 2 * GIB
    with pytest.raises(B.Refused, match="must be at least"):
        G.limits(p, job, {"ram_mib": None, "max_mib": GIB, "swap_mib": None, "cpus": None})
    assert "need 2 GiB" in G.limits(p, job, dict.fromkeys(G.LIMIT_FIELDS))  # shows them


def test_a_running_card_is_not_changed_by_gpujob_limits(p):
    p.queue.mkdir()
    job = "00001-t-x"
    G.write_json(G.card_path(p, job), _card(job, "running"))
    with pytest.raises(ValueError, match="broker limit"):
        G.limits(p, job, {"ram_mib": GIB, "max_mib": None, "swap_mib": None, "cpus": None})


def test_a_card_that_lacks_ram_holds_the_queue_with_the_reason(fake, q, p):
    meminfo(q, 15)
    job = submit(q, "big", "--ram-gib", "12")
    wait_for(lambda: "holding: RAM" in (G.dispatcher_info(p) or {}).get("status", ""))
    assert "RAM: needs 12 GiB" in G.snapshot(p)["holding"]
    assert card_state(p, job) == "waiting"
    places = [c for c in B.read_leases(p) if c["card"] == job]
    assert len(places) == 1 and places[0]["state"] == "waiting"
    meminfo(q, 30)
    wait_for(lambda: card_state(p, job) == "running")
    (q / "go_big").write_text("1")
    wait_for(lambda: card_state(p, job) == "done")
    wait_for(lambda: not B.read_leases(p))
    assert history(p)[-1]["how"] == "done" and history(p)[-1]["card"] == job


def test_a_card_in_the_line_holds_later_jobs_back(fake, q, p):
    meminfo(q, 15)
    job = submit(q, "big", "--ram-gib", "12")
    wait_for(lambda: [c for c in B.read_leases(p) if c["card"] == job])
    out = broker("run", "--name", "small", "--ram-gib", "1", "--wait-s", "0", "--", "true")
    assert out.returncode == B.EXIT_WAITED
    assert f"behind {job}, which waits for RAM" in out.stderr
    G.cancel(p, job, kill=False)
    wait_for(lambda: not B.read_leases(p))


def test_a_card_starts_beside_a_render_when_its_vram_fits(fake, p):
    """A card is a GPU job like any: beside a running render it starts when its VRAM and the
    headroom fit and a GPU job slot is free, by the VRAM it declares (--vram-mib), else the card
    kind's 7000. The queue hands it the broker's own reading (adapters.gpu_reading, which the
    dispatcher publishes): here one that lists no process."""
    p.queue.mkdir()
    r = lease(p, "render", kind="render", ram_gib=1, vram=3900)
    gpu = {"used": 1000, "total": 10240, "processes": [], "at": time.time()}  # 5340 left free
    assert B.card_why(p, _card("00001-t-x", "waiting", min_free_mib=4840), gpu) is None
    assert B.card_why(p, _card("00001-t-x", "waiting", min_free_mib=4841), gpu) == (
        "VRAM: needs 4841 MiB + 500 headroom, 5340 of 10240 MiB free (1000 MiB in other "
        "programs, 3900 held by GPU jobs)")
    card = _card("00001-t-x", "waiting")  # declares none: the card kind's
    assert B.card_why(p, card, gpu) == (
        "VRAM: needs 7000 MiB + 500 headroom, 5340 of 10240 MiB free (1000 MiB in other "
        "programs, 3900 held by GPU jobs)")
    assert B.card_why(p, card, None) is None  # VRAM unjudged: the render alone holds it not
    B.set_settings(p, gpu_max_jobs=1)
    assert B.card_why(p, card, None) == "1 of 1 GPU jobs run (render)"
    B.set_settings(p, gpu_max_jobs=2)
    with B.locked(p):
        B.finish(p, B.read_lease(p, r["id"]), "done", 0)
    assert B.card_why(p, card, gpu) is None
    assert B.card_why(p, card, gpu | {"used": 2740}) is None  # 7500 free: to the MiB
    assert B.card_why(p, card, gpu | {"used": 2741}) == (
        "VRAM: needs 7000 MiB + 500 headroom, 7499 of 10240 MiB free (2741 MiB in other "
        "programs, 0 held by GPU jobs)")


def test_a_render_starts_beside_a_running_card_when_its_vram_fits(fake, q, p):
    job = "00001-t-x"
    card = lease(p, job, kind="card", card=job, ram_gib=1, vram=5000)
    assert (card["gpu"], card["vram_mib"], card["exclusive"], card["window"]) == (
        True, 5000, False, False)  # the old fields, constant
    render = lease(p, "r", state="waiting", kind="render", ram_gib=1, vram=None)
    assert reasons(p, A.gpu_reading())[render["id"]] is None  # 10240 - 300 - 5000 = 4940 free
    with B.locked(p):
        B.update(p, card["id"], vram_mib=5541)
    assert reasons(p, A.gpu_reading())[render["id"]] == (
        "VRAM: needs 3900 MiB + 500 headroom, 4399 of 10240 MiB free (300 MiB in other programs, "
        "5541 held by GPU jobs)")
    B.set_settings(p, gpu_max_jobs=1)
    with B.locked(p):
        B.update(p, card["id"], vram_mib=1000)
    assert reasons(p, A.gpu_reading())[render["id"]] == f"1 of 1 GPU jobs run ({job})"


def test_a_queued_card_and_a_render_run_at_once_with_no_pause(fake, q, p):
    """End to end: a render runs; a queued card (the card kind's 7000 MiB) starts beside it, as
    the VRAM fits; a second render waits for the cap on GPU jobs. No pause, no window."""
    gpu_txt(q, 300, 24000)
    render = start("run", "--kind", "render", "--name", "r", "--", *job_cmd(q, "r"))
    wait_for((q / "ids_r").exists)
    job = submit(q, "a")
    wait_for((q / "ids_a").exists)
    leases = B.read_leases(p)
    assert sorted((c["kind"], c["state"], c["vram_mib"]) for c in leases) == [
        ("card", "running", 7000), ("render", "running", 3900)]
    assert card_state(p, job) == "running" and G.pause_info(p) is None
    out = broker("run", "--kind", "render", "--name", "r2", "--wait-s", "0", "--", "true")
    assert out.returncode == B.EXIT_WAITED and f"2 of 2 GPU jobs run (r, {job})" in out.stderr
    (q / "go_a").write_text("1")
    (q / "go_r").write_text("1")
    assert render.wait(TIMEOUT) == 0
    wait_for(lambda: card_state(p, job) == "done")
    wait_for(lambda: not B.read_leases(p))


def test_a_card_waiting_for_vram_keeps_its_place_in_the_line(fake, q, p):
    """A render holds the VRAM a queued card needs: the dispatcher says the broker's reason, the
    card keeps its place in the broker's line, and a later GPU job that would fit waits behind it
    (a big job is never starved by small ones); a job with no GPU starts. Once the render ends,
    the card starts."""
    render = start("run", "--kind", "render", "--name", "r", "--vram-mib", "4000", "--",
                   *job_cmd(q, "r"))
    wait_for((q / "ids_r").exists)
    job = submit(q, "a")
    why = ("VRAM: needs 7000 MiB + 500 headroom, 5940 of 10240 MiB free (300 MiB in other "
           "programs, 4000 held by GPU jobs)")
    wait_for(lambda: (G.dispatcher_info(p) or {}).get("status") == f"holding: {why}")
    assert card_state(p, job) == "waiting" and G.snapshot(p)["holding"] == why
    [place] = [c for c in B.read_leases(p) if c["card"] == job]
    assert place["state"] == "waiting" and place["vram_mib"] == 7000
    out = broker("run", "--vram-mib", "500", "--name", "small", "--wait-s", "0", "--", "true")
    assert out.returncode == B.EXIT_WAITED
    assert f"small: waiting 0 s: behind {job}, which waits for VRAM" in out.stderr
    assert broker("run", "--name", "cpu", "--wait-s", "0", "--", "true").returncode == 0
    (q / "go_r").write_text("1")
    assert render.wait(TIMEOUT) == 0
    wait_for((q / "ids_a").exists)
    (q / "go_a").write_text("1")
    wait_for(lambda: card_state(p, job) == "done")


def test_a_card_short_of_vram_other_programs_hold_holds_no_gpu_job_back(fake, q, p):
    """A game holds the GPU: the card waits for VRAM, but no job of the tool stands in its way,
    so a smaller GPU job starts beside the game."""
    gpu_txt(q, 8291, 10240)
    job = submit(q, "a")
    why = ("VRAM: needs 7000 MiB + 500 headroom, 1949 of 10240 MiB free (8291 MiB in other "
           "programs, 0 held by GPU jobs)")
    wait_for(lambda: (G.dispatcher_info(p) or {}).get("status") == f"holding: {why}")
    assert [c["card"] for c in B.read_leases(p)] == [job]  # its place, for RAM and the GPU's turn
    out = broker("run", "--vram-mib", "500", "--name", "small", "--wait-s", "0", "--", "true")
    assert out.returncode == 0, out.stderr
    gpu_txt(q, 300, 10240)  # the game is over
    wait_for((q / "ids_a").exists)
    (q / "go_a").write_text("1")
    wait_for(lambda: card_state(p, job) == "done")


def test_pick_without_the_machine_asks_only_whose_turn_it_is(fake, q, p):
    p.queue.mkdir()
    meminfo(q, 5)
    card = _card("00001-t-x", "waiting")
    G.write_json(G.card_path(p, card["id"]), card)
    assert G.pick(p, G.cards(p), None, machine=False)[0]["id"] == card["id"]
    assert G.pick(p, G.cards(p), None)[0] is None
    assert G.pick(p, G.cards(p), None)[1].startswith("RAM: needs 17 GiB")


def test_a_card_killed_by_the_kernel_says_so(fake, q, p):
    (q / "result").write_text("oom-kill\n")
    job = submit(q, "x", cmd=["sh", "-c", "kill -9 $$"])
    wait_for(lambda: card_state(p, job) == "failed")
    wait_for(lambda: "killed by the kernel" in G.read_card(p, job)["note"])
    card = G.read_card(p, job)
    assert card["exit_code"] == 137 and "26 GiB limit" in card["note"]
    assert history(p)[-1]["how"] == "oom"


def test_a_card_whose_program_is_missing_fails_as_it_did(fake, q, p):
    job = submit(q, "x", cmd=["/no/such/program"])
    wait_for(lambda: card_state(p, job) == "failed")
    card = G.read_card(p, job)
    assert card["exit_code"] == 127
    assert "the command could not start" in Path(card["log"]).read_text()
    wait_for(lambda: not B.read_leases(p))


# --- real scopes ---------------------------------------------------------------------------------


def _cg(q: Path, name: str) -> str:
    return (q / f"cgroup_{name}").read_text().strip()


def test_real_a_slice_not_loaded_yet_gets_its_limits(q, p):
    subprocess.run(["systemctl", "--user", "stop", TEST_SLICE], capture_output=True, check=False)
    B.ensure_slice(p)
    show = subprocess.run(["systemctl", "--user", "show", TEST_SLICE, "-pMemoryHigh",
                           "-pMemoryMax", "-pMemorySwapMax", "-pCPUWeight"], capture_output=True,
                          text=True, check=True).stdout
    for want in (f"MemoryHigh={48 * 2**30}", f"MemoryMax={52 * 2**30}",
                 f"MemorySwapMax={24 * 2**30}", "CPUWeight=50"):
        assert want in show


def test_real_a_job_keeps_its_pid_and_runs_in_its_scope(q, p):
    job = start("run", "--name", "a", "--", *job_cmd(q, "a"))
    wait_for((q / "ids_a").exists)
    pid, pgid, held = (q / "ids_a").read_text().split()
    assert f"/{TEST_SLICE}/{A.scope_unit(held)}" in _cg(q, "a")
    assert held == B.read_leases(p)[0]["id"]
    assert int(pgid) == os.getpgid(0)  # the caller's group, as with no broker
    assert B.populated(A.scope_unit(held))
    u = B.scope_usage(B.read_lease(p, held))
    assert u is not None and u["private"] > 0
    (q / "go_a").write_text("1")
    assert job.wait(TIMEOUT) == 0
    assert not B.read_leases(p) and not B.populated(A.scope_unit(held))


def test_real_a_run_inside_a_card_stays_in_the_card(q, p):
    """A trainer's env processes share its budget: no line, no scope of their own."""
    show = f"{sys.executable} -c 'print(open(\"/proc/self/cgroup\").read())'"
    job = submit(q, "a", cmd=["sh", "-c", f"{BROKER} run --name env -- {show} > {q}/inner.txt"])
    wait_for(lambda: card_state(p, job) == "done")
    wait_for(lambda: not B.read_leases(p))
    rows = history(p)
    assert [row["card"] for row in rows] == [job]  # one lease: the card's
    assert f"/{TEST_SLICE}/{A.scope_unit(rows[0]['id'])}" in (q / "inner.txt").read_text()


def test_real_a_stop_signal_reaches_the_job(q, p):
    job = start("run", "--name", "a", "--", *job_cmd(q, "a"))
    wait_for((q / "ids_a").exists)
    job.send_signal(signal.SIGTERM)
    assert job.wait(TIMEOUT) == 128 + signal.SIGTERM
    assert not B.read_leases(p)


def test_real_nesting_stays_in_the_lease(q):
    script = (f"{BROKER} run --name inner -- {sys.executable} -c "
              "'import pathlib; print(pathlib.Path(\"/proc/self/cgroup\").read_text())'; "
              "cat /proc/self/cgroup")
    out = broker("run", "--name", "outer", "--", "sh", "-c", script)
    assert out.returncode == 0, out.stderr
    assert out.stdout.count(A.scope_unit("000001-outer")) == 2 and "inner" not in out.stdout


def test_real_a_leaked_lease_variable_does_not_skip_the_line(q, p, monkeypatch):
    monkeypatch.setenv("BROKER_LEASE", "000099-elsewhere")
    assert broker("run", "--name", "a", "--", "true").returncode == 0
    assert history(p)[-1]["name"] == "a"


def test_real_a_job_past_its_need_spills_and_finishes(q, p):
    """16 MiB of need, 48 MiB used, far under the 128 MiB limit: no OOM of any kind."""
    job = start("run", "--name", "a", "--ram-gib", str(16 / GIB), "--max-gib", str(128 / GIB),
                "--swap-gib", str(128 / GIB), "--", sys.executable, "-c", HOLD, str(q), "a", "48")
    wait_for((q / "held_a").exists)
    c = B.read_leases(p)[0]
    u = B.scope_usage(c)
    assert u["swap"] > 0 and u["private"] + u["swap"] >= 16
    assert B.job_state(c, u) in ("over need", "throttled")
    (q / "go_a").write_text("1")
    assert job.wait(TIMEOUT) == 0
    assert history(p)[-1]["how"] == "done"


def test_real_limits_change_live_and_freeze_stops_a_job(q, p):
    job = start("run", "--name", "a", "--", *job_cmd(q, "a"))
    wait_for((q / "ids_a").exists)
    c = B.read_leases(p)[0]
    B.set_limits(p, c["id"], ram_mib=GIB, max_mib=2 * GIB, swap_mib=GIB)
    show = subprocess.run(["systemctl", "--user", "show", c["scope"], "-pMemoryHigh",
                           "-pMemoryMax", "-pMemorySwapMax"], capture_output=True, text=True,
                          check=True).stdout
    assert f"MemoryHigh={2**30}" in show and f"MemoryMax={2 * 2**30}" in show
    B.freeze(p, c, "user")
    assert B.scope_usage(c)["frozen"]
    B.thaw(p, c)
    assert not B.scope_usage(c)["frozen"]
    (q / "go_a").write_text("1")
    assert job.wait(TIMEOUT) == 0


def test_real_a_frozen_job_can_be_stopped(q, p):
    job = start("run", "--name", "a", "--", *job_cmd(q, "a"))
    wait_for((q / "ids_a").exists)
    c = B.read_leases(p)[0]
    B.freeze(p, c, "room")
    B.stop(p, c, "room", "to make room")
    assert job.wait(TIMEOUT) == 128 + signal.SIGTERM
    assert history(p)[-1]["how"] == "room"
    assert "a stopped to make room for the user" in job.stderr.read()


def test_real_a_frozen_card_can_be_interrupted(q, p):
    job = submit(q, "a")
    wait_for((q / "ids_a").exists)
    c = next(c for c in B.read_leases(p) if c["card"] == job)
    B.freeze(p, c, "user")
    B.stop(p, c, "user", "stopped by hand")
    wait_for(lambda: card_state(p, job) == "interrupted", timeout=10.0)  # not its 30 s grace


def test_real_the_guard_stops_a_job_at_its_limit_with_no_oom(q, p, monkeypatch):
    """The stop runs for real, with the share lowered: the job holds 16 MiB under a 4 GiB limit,
    so the kernel never kills it and KDE stays quiet."""
    monkeypatch.setattr(B, "LIMIT_STOP", 0.002)
    job = start("run", "--name", "bake", "--ram-gib", "2", "--max-gib", "4", "--", sys.executable,
                "-c", HOLD, str(q), "bake", "16")
    wait_for((q / "held_bake").exists)
    B.guard_tick(p, {})
    assert job.wait(TIMEOUT) == 128 + signal.SIGTERM
    row = history(p)[-1]
    assert row["how"] == "limit" and row["text"].startswith("bake stopped at its 4 GiB limit")
    assert "[broker] bake stopped at its 4 GiB limit" in job.stderr.read()


def test_real_a_card_runs_in_a_scope_with_its_pid_and_group(q, p):
    job = submit(q, "a")
    wait_for((q / "ids_a").exists)
    pid, pgid, held = (q / "ids_a").read_text().split()
    card = G.read_card(p, job)
    assert int(pgid) == card["pgid"] and f"/{A.scope_unit(held)}" in _cg(q, "a")
    now = B.read_lease(p, held)
    assert now["card"] == job and now["owner_pid"] == card["pid"]
    (q / "go_a").write_text("1")
    wait_for(lambda: card_state(p, job) == "done")
    wait_for(lambda: not B.read_leases(p))
    assert history(p)[-1]["how"] == "done" and "broker lease" in Path(card["log"]).read_text()


def test_real_pause_now_and_unpause_requeue_a_resumable_card(q, p):
    (q / "rd").mkdir()
    job = submit(q, "a", "--resumable", "--run-dir", str(q / "rd"))
    wait_for((q / "ids_a").exists)
    G.pause(p, True, "a test", "")
    wait_for(lambda: card_state(p, job) == "interrupted")
    wait_for(lambda: not B.read_leases(p))
    assert history(p)[-1]["how"] == "interrupted"
    (q / "ids_a").unlink()
    G.unpause(p)
    wait_for((q / "ids_a").exists)  # it runs again, in a new scope
    (q / "go_a").write_text("1")
    wait_for(lambda: card_state(p, job) == "done")


def test_real_a_leftover_window_whose_owner_dies_gives_the_gpu_back_and_the_card_resumes(q, p):
    """The crash of 2026-10-30, as the older code may have left it at the upgrade: a
    render window's lease stopped a resumable card (its pause, now); the window's owner dies, its
    `close` never runs. The guard lifts the pause and the card runs again."""
    (q / "rd").mkdir()
    job = submit(q, "a", "--resumable", "--run-dir", str(q / "rd"))
    wait_for((q / "ids_a").exists)
    owner = subprocess.Popen(["sleep", "60"])
    win = old_window(p, owner=owner.pid)
    G.pause(p, False, "a render window", "", owner=win["id"])
    G.pause(p, True, "a render window", "", owner=win["id"], expect=job)
    wait_for(lambda: card_state(p, job) == "interrupted")
    assert G.pause_info(p)["mode"] == "now" and G.pause_info(p)["owner"] == win["id"]
    B.ensure_guard(p)
    (q / "ids_a").unlink()
    owner.kill()
    owner.wait()
    wait_for(lambda: G.pause_info(p) is None)  # the guard lifts it, with nothing else running
    wait_for((q / "ids_a").exists)  # the trainer runs again
    (q / "go_a").write_text("1")
    wait_for(lambda: card_state(p, job) == "done")


def test_real_make_room_stops_a_resumable_card_and_give_back_resumes_it(q, p):
    (q / "rd").mkdir()
    job = submit(q, "a", "--resumable", "--run-dir", str(q / "rd"))
    wait_for((q / "ids_a").exists)
    done = B.room_on(p, "a test")
    assert "paused; " + job in done
    assert card_state(p, job) == "interrupted" and "no job to freeze" in done
    (q / "ids_a").unlink()
    B.room_off(p)
    wait_for((q / "ids_a").exists)
    (q / "go_a").write_text("1")
    wait_for(lambda: card_state(p, job) == "done")


def test_real_a_card_at_its_limit_stays_interrupted(q, p, monkeypatch):
    monkeypatch.setattr(B, "LIMIT_STOP", 1e-6)
    (q / "rd").mkdir()
    job = submit(q, "a", "--ram-gib", "2", "--max-gib", "4", "--resumable", "--run-dir",
                 str(q / "rd"))
    wait_for((q / "ids_a").exists)
    B.guard_tick(p, {})
    wait_for(lambda: card_state(p, job) == "interrupted")
    wait_for(lambda: not B.read_leases(p))
    card = G.read_card(p, job)
    assert "reached its 4 GiB memory limit" in card["note"]
    assert history(p)[-1]["how"] == "limit"
    assert not (p.broker / "requeue.json").exists()


def test_real_a_card_shed_for_memory_goes_back_to_wait_for_its_ram(q, p):
    (q / "rd").mkdir()
    job = submit(q, "a", "--resumable", "--run-dir", str(q / "rd"))
    wait_for((q / "ids_a").exists)
    meminfo(q, 5)
    memo: dict = {}
    (q / "ids_a").unlink()
    B.guard_tick(p, memo)

    def shed() -> bool:
        """Interrupted, or back in the queue with that run among its attempts: the guard the
        dispatcher started (a unit) may requeue it at its next tick, before this test looks."""
        c = G.read_card(p, job)
        return c["state"] == "interrupted" or (c["state"] == "waiting" and bool(c["attempts"]))

    wait_for(shed)
    B.requeue_stopped(p)
    wait_for(lambda: card_state(p, job) == "waiting")
    run = G.read_card(p, job)["attempts"][-1]
    assert run["state"] == "interrupted" and "memory" in run["note"], run
    assert job not in B._to_requeue(p)  # settled: a later interrupt is not undone
    assert "RAM: needs" in G.snapshot(p)["holding"]  # it waits in the broker's line
    meminfo(q, 40)
    wait_for((q / "ids_a").exists)
    (q / "go_a").write_text("1")
    wait_for(lambda: card_state(p, job) == "done")


# --- what a review found: each test asserts the fix -----------------------------------------------


FAILING_CTL = """#!/bin/sh
echo "$*" >> "$(dirname "$0")/../systemctl.txt"
echo "Failed to connect to bus: a test says so" >&2
exit 1
"""
SLOW_CTL = """#!/bin/sh
echo "$*" >> "$(dirname "$0")/../systemctl.txt"
exec sleep 30
"""
REFUSES_FREEZE = """#!/bin/sh
d="$(dirname "$0")/.."
echo "$*" >> "$d/systemctl.txt"
case " $* " in
  *" freeze "*) echo "Failed to freeze unit: Unit $4 not loaded." >&2; exit 1 ;;
  *" show "*) echo success ;;
esac
"""
# A job that saves when told to stop, as a resumable trainer does.
SAVES = """
import pathlib, signal, sys, time
d = pathlib.Path(sys.argv[1])
def save(*a):
    (d / "saved").write_text("1")
    sys.exit(0)
signal.signal(signal.SIGTERM, save)
(d / "up").write_text("1")
time.sleep(120)
"""


def card_file(p: G.Paths, job: str, state: str, **more) -> None:
    p.queue.mkdir(parents=True, exist_ok=True)
    G.write_json(G.card_path(p, job), _card(job, state, **more))


def texts(p: G.Paths) -> str:
    return "\n".join(d["text"] for d in B.room(p)["did"])


def dead_owner(p: G.Paths, name: str) -> dict:
    c = lease(p, name)
    with B.locked(p):
        return B.update(p, c["id"], owner_pid=2**22 - 1, owner_start=1)


@pytest.fixture
def killed(monkeypatch) -> list[int]:
    """The process groups signalled; none really is. The guard's stops run in this thread."""
    got: list[int] = []
    monkeypatch.setattr(G, "kill_group", got.append)
    spot = type("Now", (), {"__init__": lambda self, target, args, daemon: setattr(
        self, "go", lambda: target(*args)), "start": lambda self: self.go()})
    monkeypatch.setattr(B, "threading", types.SimpleNamespace(Thread=spot))
    return got


@pytest.fixture
def no_units(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a test tried to start a unit")
    monkeypatch.setattr(G, "spawn_unit", refuse)
    monkeypatch.setattr(G, "ensure_dispatcher", lambda p: None)


@pytest.fixture
def no_handlers(monkeypatch):
    """Code under test sets signal handlers: not in this process."""
    monkeypatch.setattr(B.signal, "signal", lambda *a: None)


@pytest.fixture(params=["failing", "slow"])
def bad_systemd(request, fake, q, monkeypatch):
    """systemctl that refuses everything, or never answers within its timeout."""
    (q / "bin" / "systemctl").write_text(FAILING_CTL if request.param == "failing" else SLOW_CTL)
    monkeypatch.setattr(A, "SHOW_TIMEOUT_S", 0.1)
    monkeypatch.setattr(A, "SYSTEMCTL_TIMEOUT_S", 0.1)
    return request.param


def test_the_guard_never_stops_a_card_that_cannot_resume(fake, q, p, used, killed, no_units):
    job = "00001-t-research"
    card_file(p, job, "running", pgid=4242)
    c = lease(p, job, card=job, ram_gib=12)
    used[c["scope"]] = holds(6)  # under its need: outside memory fell
    meminfo(q, 5)
    B.guard_tick(p, {})
    assert killed == [] and B._to_requeue(p) == []
    assert B.read_lease(p, c["id"])["stop"] is None
    warned = history(p)[-1]
    assert warned["how"] == "pressure" and f"{job} 6 GiB" in warned["text"]
    assert "cannot resume" in warned["text"] and "outside the broker:" in warned["text"]


def test_the_guard_stops_others_and_leaves_that_card(fake, q, p, used, killed, no_units):
    job = "00001-t-research"
    card_file(p, job, "running", pgid=4242)
    c = lease(p, job, card=job, ram_gib=12)
    other = lease(p, "script")
    used[c["scope"]], used[other["scope"]] = holds(20), holds(1)
    meminfo(q, 5)
    B.guard_tick(p, {})
    assert B.read_lease(p, other["id"])["stop"] == "shed"
    assert B.read_lease(p, c["id"])["stop"] is None and killed == []


def test_make_room_freezes_a_card_that_cannot_resume_and_never_stops_it(
        fake, q, p, used, killed, no_units):
    job = "00001-t-research"
    card_file(p, job, "running", pgid=4242)
    c = lease(p, job, card=job, ram_gib=12)
    used[c["scope"]] = holds(6)
    B.room_on(p, "a test")
    assert B.read_lease(p, c["id"])["frozen_by"] == "room"
    assert f"{job} was not stopped (it cannot resume): it keeps its VRAM" in texts(p)
    meminfo(q, 5)  # the guard works towards room's target, and is under its hard line
    B.guard_tick(p, {})
    now = B.read_lease(p, c["id"])
    assert killed == [] and now["stop"] is None and now["frozen_by"] == "room"
    B.room_off(p)
    assert B.read_lease(p, c["id"])["frozen_by"] is None and G.pause_info(p) is None


def test_victims_are_resumable_cards_and_jobs_only(fake, p):
    job = "00001-t-research"
    kept = lease(p, job, card=job, prio="low")
    script = lease(p, "script")
    fine = lease(p, "00002-t-trainer", card="00002-t-trainer", prio="low", resumable=True)
    order = B.victims(B.read_leases(p), {c["id"]: holds(6) for c in (kept, script, fine)})
    assert [c["name"] for c in order] == ["00002-t-trainer", "script"]


def test_a_card_at_its_limit_that_cannot_resume_is_warned_of_not_stopped(
        fake, q, p, used, killed, no_units):
    job = "00001-t-research"
    card_file(p, job, "running", pgid=4242)
    c = lease(p, job, card=job, ram_gib=12, project="films", agent="t")
    used[c["scope"]] = holds(c["max_mib"] / GIB)
    memo: dict = {}
    B.guard_tick(p, memo)
    B.guard_tick(p, memo)
    assert killed == [] and B.read_lease(p, c["id"])["stop"] is None
    warned = [r for r in history(p) if r["how"] == "pressure"]
    assert len(warned) == 1 and "raise its limit" in warned[0]["text"]
    assert {k: warned[0][k] for k in ("name", "kind", "project", "agent")} == {
        "name": job, "kind": B.NEAR_LIMIT, "project": "films", "agent": "t"}  # the job's


def test_make_room_stops_only_the_card_it_judged(fake, q, p, killed, monkeypatch):
    card_file(p, "00002-other-research", "running", agent="other", pgid=777)
    own = _card("00001-birdsong-trainer", "running", resumable=True, pgid=555)
    monkeypatch.setattr(B, "local_card", lambda pp: own)
    B.room_on(p, "a test")
    assert killed == [] and G.pause_info(p)["mode"] == "after_job"
    assert "00001-birdsong-trainer was not stopped" in texts(p)


def test_pause_stops_only_the_job_it_is_told_to(fake, q, p, killed):
    card_file(p, "00002-t-other", "running", pgid=777)
    with pytest.raises(ValueError, match="no longer runs"):
        G.pause(p, True, "a test", "", expect="00001-t-gone")
    assert killed == [] and G.pause_info(p) is None
    G.pause(p, True, "a test", "", expect="00002-t-other")
    assert killed == [777]


@pytest.mark.parametrize("holder", ["window", "room"])
def test_the_users_upgrade_outlives_what_the_pause_was_for(fake, q, p, monkeypatch, holder):
    """holder window: a render window's lease the older code left, owning a pause."""
    monkeypatch.setattr(G, "clean", lambda pp: [])
    if holder == "window":
        win = old_window(p)
        G.pause(p, False, "a render window", "", owner=win["id"])
        ends = partial(B.end, p, win["id"])
    else:
        B.room_on(p, "a test")
        ends = partial(B.room_off, p)
    assert G.pause_info(p)["owner"] is not None
    G.pause(p, True, "the user", "I want the GPU kept")
    assert G.pause_info(p)["owner"] is None
    ends()
    assert G.pause_info(p)["mode"] == "now"


def test_a_plain_pause_on_an_owned_one_makes_it_the_users(fake, q, p, monkeypatch):
    monkeypatch.setattr(G, "clean", lambda pp: [])
    B.room_on(p, "a test")
    assert G.pause_info(p)["owner"] == "room"
    assert "it stays yours" in G.pause(p, False, "the user", "mine")
    B.room_off(p)
    assert G.pause_info(p)["owner"] is None


def test_the_brokers_own_upgrade_keeps_the_owner(fake, q, p, killed):
    card_file(p, "00001-t-a", "running", pgid=555, resumable=True)
    G.pause(p, False, "a window", "", owner="000001-window")
    G.pause(p, True, "room", "", owner="room", expect="00001-t-a")
    assert G.pause_info(p)["owner"] == "000001-window"


def test_make_room_goes_on_past_a_job_still_starting(fake, q, p, used):
    (q / "bin" / "systemctl").write_text(REFUSES_FREEZE)
    starting = lease(p, "starting")
    stuck = lease(p, "stuck")
    used[stuck["scope"]] = holds(2)
    B.room_on(p, "a test")
    assert B.room(p)["on"] and G.pause_info(p)["owner"] == "room"
    assert "starting still starting" in texts(p) and "could not freeze stuck" in texts(p)
    (q / "bin" / "systemctl").write_text(FAKE_CTL)
    B.guard_tick(p, {})  # its scope is there now, the other's not yet
    assert B.read_lease(p, stuck["id"])["frozen_by"] == "room"
    assert B.read_lease(p, starting["id"])["frozen_by"] is None
    used[starting["scope"]] = holds(1)
    B.guard_tick(p, {})
    assert B.read_lease(p, starting["id"])["frozen_by"] == "room"
    assert "froze starting, which was starting" in texts(p)


def test_a_job_the_user_thawed_stays_thawed_in_room(fake, q, p, used):
    c = lease(p, "a")
    used[c["scope"]] = holds(2)
    B.room_on(p, "a test")
    B.control(p, "thaw", {"lease": c["id"]})
    B.guard_tick(p, {})
    assert B.read_lease(p, c["id"])["frozen_by"] is None


def test_give_back_goes_on_past_a_scope_that_has_gone(fake, q, p, used):
    gone, kept = lease(p, "gone"), lease(p, "kept")
    used[gone["scope"]], used[kept["scope"]] = holds(1), holds(1)
    B.room_on(p, "a test")
    del used[gone["scope"]]
    (q / "bin" / "systemctl").write_text(FAILING_CTL)
    assert "could not thaw kept" in B.room_off(p)
    assert not B.room(p)["on"] and G.pause_info(p) is None
    assert B.read_lease(p, gone["id"])["frozen_by"] is None
    (q / "bin" / "systemctl").write_text(FAKE_CTL)
    B.guard_tick(p, {})  # the guard finishes it
    assert B.read_lease(p, kept["id"])["frozen_by"] is None


def test_a_lease_ends_though_systemd_does_not_answer(bad_systemd, p):
    dead_owner(p, "dead")
    G.clean(p)  # the dispatcher's loop
    assert B.read_leases(p) == [] and history(p)[-1]["how"] == "owner gone"


def test_the_guard_outlives_a_bad_systemd(bad_systemd, q, p, no_handlers):
    dead_owner(p, "dead")
    lines: list[str] = []
    assert B.guard(p, out=lambda line, **k: lines.append(line)) == 0
    assert B.read_leases(p) == []


def test_room_ends_and_lifts_though_systemd_does_not_answer(bad_systemd, q, p, used):
    c = lease(p, "job")
    B.room_on(p, "a test")  # nothing could be frozen: the GPU is paused all the same
    assert G.pause_info(p)["owner"] == "room" and B.room(p)["on"]
    state = B.room(p)
    G.write_json(p.broker / "room.json", state | {"until": time.time() - 1})
    B.guard_tick(p, {})
    assert not B.room(p)["on"] and G.pause_info(p) is None
    assert B.read_lease(p, c["id"])["frozen_by"] is None


def test_a_guard_step_that_fails_leaves_the_others_to_run(fake, q, p, monkeypatch):
    def bad(pp, memo):
        raise subprocess.CalledProcessError(1, "systemd-run")

    dead_owner(p, "dead")
    monkeypatch.setattr(B, "GUARD_STEPS", (bad, *B.GUARD_STEPS))
    lines = []
    B.guard_tick(p, {}, lambda line, **k: lines.append(line))
    assert B.read_leases(p) == [] and "guard: bad" in lines[0]


def test_a_dispatcher_runs_though_the_slice_cannot_be_set(bad_systemd, q, p, no_handlers):
    lines: list[str] = []
    assert G.dispatch(p, lambda line, **k: lines.append(line)) == 0
    assert any("the limits on all jobs together are not set" in line for line in lines)


@pytest.mark.parametrize("failure", [subprocess.TimeoutExpired("systemd-run", 30),
                                     subprocess.CalledProcessError(1, "systemd-run"),
                                     FileNotFoundError("systemd-run")])
def test_a_guard_that_cannot_start_is_said(q, p, monkeypatch, capsys, failure):
    def refuse(*a, **k):
        raise failure

    monkeypatch.setattr(G, "spawn_unit", refuse)
    assert B.ensure_guard(p) is None  # no unit started
    assert "the guard did not start" in capsys.readouterr().err


def test_a_systemd_run_that_hangs_has_failed(q, monkeypatch):
    (q / "bin" / "systemd-run").write_text("#!/bin/sh\nexec sleep 30\n")
    (q / "bin" / "systemd-run").chmod(0o755)
    monkeypatch.setattr(A, "UNIT_TIMEOUT_S", 0.1)
    with pytest.raises(subprocess.TimeoutExpired):
        A.spawn_unit(A.unit("test"), ["true"], q / "log", q)


@pytest.mark.parametrize("command,code", [("exit 0", 0), ("exit 3", 3)])
def test_a_job_keeps_its_exit_code_though_systemd_does_not_answer(
        bad_systemd, p, no_handlers, command, code):
    assert B.main(["run", "--", "sh", "-c", command]) == code
    assert B.read_leases(p) == []


def test_a_job_keeps_its_exit_code_when_its_lease_cannot_be_closed(
        fake, p, no_handlers, monkeypatch, capsys):
    def refuse(*a, **k):
        raise B.Failed("a test says so")

    monkeypatch.setattr(B, "finish", refuse)
    assert B.main(["run", "--", "sh", "-c", "exit 3"]) == 3
    assert "its lease is not closed yet" in capsys.readouterr().err


def test_gpujob_limits_reaches_a_card_the_broker_holds(fake, q, p):
    job = "00001-t-big"
    card_file(p, job, "waiting", started=None, pid=None, pid_start=None, ended=None)
    meminfo(q, 20)  # 10 GiB over the floor, under the default need
    B.keep_place(p, G.read_card(p, job))
    assert B.card_why(p, G.read_card(p, job), None).startswith("RAM: needs 17 GiB")
    G.limits(p, job, {"ram_mib": 8 * GIB, "max_mib": None, "swap_mib": None, "cpus": None})
    card = G.read_card(p, job)
    B.keep_place(p, card)
    assert B._card_waiter(p, job)["ram_mib"] == 8 * GIB
    assert B.card_why(p, card, None) is None


def test_a_card_starts_with_the_numbers_it_holds_now(fake, q, p):
    job = "00001-t-big"
    card_file(p, job, "waiting", started=None, pid=None, pid_start=None, ended=None)
    B.keep_place(p, G.read_card(p, job))
    G.limits(p, job, {"ram_mib": 8 * GIB, "max_mib": None, "swap_mib": None, "cpus": None})
    assert B.claim_card(p, G.read_card(p, job))["ram_mib"] == 8 * GIB


def test_settings_systemd_refuses_are_not_kept(fake, q, p):
    (q / "bin" / "systemctl").write_text(FAILING_CTL)
    with pytest.raises(B.Failed):
        B.set_settings(p, slice_cpu_weight=200)
    assert B.settings(p)["slice_cpu_weight"] == B.SETTINGS["slice_cpu_weight"]
    assert calls(q)  # it reached systemd: applied first


@pytest.mark.parametrize("change", [
    {"slice_cpu_weight": 0}, {"slice_high_gib": 1, "slice_max_gib": 1}, {"slice_swap_gib": 0},
    {"cpu_budget": 0}, {"gpu_max_jobs": 0}, {"gpu_max_jobs": 9}, {"room_hours": 0},
    {"room_target_gib": 2}, {"room_target_gib": 9}, {"vram_headroom_mib": -1},
    {"slice_high_gib": 60}, {"floor_gib": float("nan")}, {"room_hours": float("inf")},
    {"gpu_max_jobs": float("inf")}, {"render_max": 2}, {"slice_cpu_weight": "many"},
    {"soft_gib": None},
])
def test_bad_settings_are_refused_before_anything_changes(fake, q, p, change):
    with pytest.raises(B.Refused):
        B.set_settings(p, **change)
    assert calls(q) == [] and not (p.broker / "settings.json").exists()


def test_the_defaults_are_good_settings():
    B.check_settings(B.SETTINGS)


def test_a_limit_below_use_needs_the_confirm(fake, q, p, used):
    job = "00001-t-research"
    card_file(p, job, "running")
    c = lease(p, job, card=job, ram_gib=12)
    used[c["scope"]] = holds(10)
    low = {"lease": c["id"], "ram_gib": 1, "max_gib": 1, "swap_gib": 1}
    with pytest.raises(B.Refused, match="stops or kills it at once"):
        B.control(p, "limit", low)
    assert not [x for x in calls(q) if "set-property" in x]
    assert B.read_lease(p, c["id"])["max_mib"] == c["max_mib"]
    with pytest.raises(B.Refused):  # a confirm for another job is none
        B.control(p, "limit", low | {"confirm": "000099-other"})
    B.control(p, "limit", low | {"confirm": c["id"]})
    assert B.read_lease(p, c["id"])["max_mib"] == GIB
    assert G.read_card(p, job)["max_mib"] == GIB


def test_a_need_below_use_and_a_swap_below_use_need_the_confirm(fake, q, p, used):
    c = lease(p, "a", ram_gib=12)
    used[c["scope"]] = holds(5, swap_gib=3)
    with pytest.raises(B.Refused, match="slows it at once"):
        B.set_limits(p, c["id"], ram_mib=6 * GIB)
    with pytest.raises(B.Refused, match="in swap"):
        B.set_limits(p, c["id"], swap_mib=2 * GIB)
    B.set_limits(p, c["id"], ram_mib=9 * GIB)  # above what it holds: no risk
    assert B.read_lease(p, c["id"])["ram_mib"] == 9 * GIB


def test_raising_limits_needs_no_confirm(fake, q, p, used):
    c = lease(p, "a", ram_gib=4)
    used[c["scope"]] = holds(7.9, swap_gib=9)
    B.set_limits(p, c["id"], max_mib=20 * GIB)
    assert B.read_lease(p, c["id"])["max_mib"] == 20 * GIB


def test_broker_limit_takes_yes(fake, q, p, monkeypatch):
    c = lease(p, "a", ram_gib=4)
    monkeypatch.setattr(B, "scope_usage", lambda lease: holds(3))
    assert B.main(["limit", c["id"], "--ram-gib", "1", "--max-gib", "2"]) == B.EXIT_USAGE
    assert B.main(["limit", c["id"], "--ram-gib", "1", "--max-gib", "2", "--yes"]) == 0


def test_a_shed_card_waits_for_the_user_after_a_reboot(fake, q, p, monkeypatch):
    job = "00001-t-x"
    card_file(p, job, "interrupted", boot_id="an-earlier-boot", pid=None, pgid=None)
    p.broker.mkdir(exist_ok=True)
    G.write_json(p.broker / "requeue.json", {"boot_id": "an-earlier-boot", "cards": [job]})
    assert B._to_requeue(p) == []
    B.requeue_stopped(p)
    assert G.read_card(p, job)["state"] == "interrupted"


def test_shed_marker_settles_if_another_requeue_wins(fake, p, no_units, monkeypatch):
    job = "00001-t-x"
    card_file(p, job, "interrupted", pid=None, pgid=None)
    with B.locked(p):
        B._write_requeue(p, [job])
    requeue = G.requeue

    def other_first(paths, card_id):
        requeue(paths, card_id)  # took the queue lock just before this guard
        return requeue(paths, card_id)  # raises: now waiting

    monkeypatch.setattr(G, "requeue", other_first)
    B.requeue_stopped(p)
    card = G.read_card(p, job)
    assert card["state"] == "waiting" and len(card["attempts"]) == 1
    assert B._to_requeue(p) == []


def test_a_shed_card_goes_back_in_the_same_boot(fake, q, p, no_units):
    job = "00001-t-x"
    card_file(p, job, "interrupted", pid=None, pgid=None)
    with B.locked(p):
        B._write_requeue(p, [job])
    B.requeue_stopped(p)
    assert G.read_card(p, job)["state"] == "waiting" and B._to_requeue(p) == []


def test_a_game_renews_no_window_but_keeps_the_pause_it_owned(fake, p, no_units):
    """A leftover window's lease ends at its TTL with the user's game running (nothing renews its
    clock now); the pause it owned stays while the game runs, and lifts once it ends."""
    win = old_window(p)
    G.pause(p, False, "a render window", "", owner=win["id"])
    with B.locked(p):
        B.update(p, win["id"], renewed=time.time() - 1790)
    game = lease(p, "game", kind="game", scoped=False)
    B.settle(p)
    assert B.read_lease(p, win["id"])["renewed"] < time.time() - 1780
    with B.locked(p):
        B.update(p, win["id"], renewed=time.time() - 1801)
    B.settle(p)
    assert B.read_lease(p, win["id"]) is None
    G.lift_ownerless_pause(p)
    assert G.pause_info(p) is not None and B.pause_needed(p, win["id"])
    with B.locked(p):
        B.finish(p, B.read_lease(p, game["id"]), "done")
    G.lift_ownerless_pause(p)
    assert G.pause_info(p) is None


def test_a_need_that_can_never_fit_blocks_nobody(fake, q, p):
    job = "00001-t-huge"
    card_file(p, job, "waiting", ram_mib=60 * GIB, max_mib=90 * GIB, swap_mib=GIB, started=None,
              pid=None, pid_start=None, ended=None)
    meminfo(q, 50)
    B.keep_place(p, G.read_card(p, job))
    w = lease(p, "small", state="waiting", ram_gib=1)
    with B.locked(p):
        B.update(p, w["id"], requested=time.time() + 1, touched=time.time())
        why = B.review(p)
    assert why[w["id"]] is None
    assert "can never start" in why[B._card_waiter(p, job)["id"]]


def test_a_job_that_can_never_fit_is_refused_at_the_door(fake, q, p, capsys):
    assert B.main(["run", "--ram-gib", "60", "--", "true"]) == B.EXIT_USAGE
    assert "can never start" in capsys.readouterr().err
    assert B.main(["lease", "--ram-gib", "60", "--ttl-min", "5"]) == B.EXIT_USAGE
    assert B.read_leases(p) == []


def test_a_card_that_can_never_fit_is_refused_at_submit_and_at_limits(fake, q, p):
    out = subprocess.run([sys.executable, str(GPUJOB), "submit", "--agent", "t", "--name", "huge",
                          "--est-min", "1", "--detach", "--ram-gib", "60", "--", "true"],
                         capture_output=True, text=True, timeout=TIMEOUT, env=dict(os.environ))
    assert out.returncode != 0 and "can never start" in out.stdout + out.stderr
    job = "00001-t-x"
    card_file(p, job, "waiting", started=None, pid=None, pid_start=None, ended=None)
    with pytest.raises(ValueError, match="can never start"):
        G.limits(p, job, {"ram_mib": 60 * GIB, "max_mib": 90 * GIB, "swap_mib": None, "cpus": None})


def test_the_dispatcher_passes_over_a_card_that_can_never_fit(fake, q, p):
    huge, small = "00001-t-huge", "00002-t-small"
    card_file(p, huge, "waiting", ram_mib=60 * GIB, max_mib=90 * GIB, swap_mib=GIB, started=None,
              pid=None, pid_start=None, ended=None, order=1)
    card_file(p, small, "waiting", started=None, pid=None, pid_start=None, ended=None, order=2)
    assert G.pick(p, G.cards(p), None)[0]["id"] == small
    with G.locked(p):
        G._note_unfit(p, G.cards(p))
    assert "can never start" in G.read_card(p, huge)["note"]
    G.update(p, small, state="done", ended=time.time())
    card, why = G.pick(p, G.cards(p), None)
    assert card is None and why.startswith(f"{huge} waits: RAM: needs 60 GiB")
    G.limits(p, huge, {"ram_mib": 8 * GIB, "max_mib": 12 * GIB, "swap_mib": None, "cpus": None})
    assert G.read_card(p, huge)["note"] == "its need was lowered, so it can start"
    assert G.pick(p, G.cards(p), None)[0]["id"] == huge


def test_a_frozen_job_says_so_and_says_when_it_runs_again(fake, q, p, used, no_handlers):
    c = lease(p, "a")
    lines: list[str] = []

    def freeze_then_thaw():
        with B.locked(p):
            B.update(p, c["id"], frozen_by="guard", frozen_at=time.time())
        wait_for(lambda: any("frozen by the guard" in line for line in lines))
        with B.locked(p):
            B.update(p, c["id"], frozen_by=None, frozen_at=None)
        wait_for(lambda: any("thawed: it runs again" in line for line in lines))
        (q / "go").write_text("1")

    side = threading.Thread(target=freeze_then_thaw)
    side.start()
    code = B._supervise(p, c, ["sh", "-c", f"until [ -e {q}/go ]; do sleep 0.02; done"],
                        lines.append)
    side.join()
    assert code == 0


def test_a_guards_freeze_is_bounded(fake, q, p, used):
    c = lease(p, "a", frozen_by="guard", frozen_at=time.time() - B.FREEZE_MAX_S - 1)
    used[c["scope"]] = holds(2)
    meminfo(q, 9)  # back over the soft line, not over the floor: it would stay frozen for good
    B.guard_tick(p, {})
    assert B.read_lease(p, c["id"])["frozen_by"] is None
    assert any(f"thaw {c['scope']}" in line for line in calls(q))


def test_a_guards_freeze_ends_in_a_stop_if_memory_stays_short(fake, q, p, used):
    c = lease(p, "a", frozen_by="guard", frozen_at=time.time() - B.FREEZE_MAX_S - 1)
    used[c["scope"]] = holds(2)
    meminfo(q, 7)
    B.guard_tick(p, {})
    assert B.read_lease(p, c["id"])["stop"] == "shed"


def test_a_users_freeze_has_no_bound(fake, q, p, used):
    c = lease(p, "a", frozen_by="user", frozen_at=time.time() - B.FREEZE_MAX_S - 1)
    used[c["scope"]] = holds(2)
    meminfo(q, 9)
    B.guard_tick(p, {})
    assert B.read_lease(p, c["id"])["frozen_by"] == "user"


def test_lifting_a_pause_leaves_one_that_changed(fake, p, no_units):
    G.pause(p, False, "a window", "", owner="000001-gone")
    old = G.pause_info(p)
    G.pause(p, False, "the user", "mine")  # the user's now, with the same `since`
    with pytest.raises(ValueError, match="changed meanwhile"):
        G.unpause(p, only=old)
    assert G.pause_info(p) is not None


def test_a_failed_stop_leaves_no_mark_and_the_next_job_goes(fake, q, p, used):
    first = lease(p, "first", ram_gib=2)
    second = lease(p, "second", ram_gib=4)
    used[first["scope"]], used[second["scope"]] = holds(9), holds(5)
    (q / "bin" / "systemctl").write_text(
        f'#!/bin/sh\ncase " $* " in *" stop "*"{first["scope"]}"*) exit 5;; '
        '*" show "*) echo success;; esac\n')
    meminfo(q, 5)
    B.guard_tick(p, {})
    assert B.read_lease(p, first["id"])["stop"] is None
    assert B.read_lease(p, second["id"])["stop"] == "shed"
    assert first["id"] in [c["id"] for c in B.victims(B.read_leases(p), {
        first["id"]: holds(9), second["id"]: holds(5)})]


def test_a_stop_that_took_too_long_may_be_tried_again(fake, q, p, used):
    c = lease(p, "a", stop="shed", stop_at=time.time() - B.STOP_RETRY_S - 1)
    assert B.victims(B.read_leases(p), {c["id"]: holds(2)})
    with B.locked(p):
        B.update(p, c["id"], stop_at=time.time())
    assert not B.victims(B.read_leases(p), {c["id"]: holds(2)})


def test_a_card_that_cannot_be_interrupted_does_not_hold_up_the_next(
        fake, q, p, used, killed, no_units):
    job = "00001-t-old"
    card_file(p, job, "running", pgid=4242, resumable=True, wrapper_api=None)
    c = lease(p, job, card=job, resumable=True, ram_gib=2)
    other = lease(p, "other", ram_gib=2)
    used[c["scope"]], used[other["scope"]] = holds(1), holds(1)
    meminfo(q, 5)
    B.guard_tick(p, {})
    assert B.read_lease(p, c["id"])["stop"] is None and killed == []
    assert B.read_lease(p, other["id"])["stop"] == "shed"
    assert B._to_requeue(p) == []


def test_a_job_with_no_usage_is_no_victim(fake, p):
    a = lease(p, "just-started")
    b = lease(p, "the-big-one")
    order = B.victims(B.read_leases(p), {b["id"]: holds(9)})
    assert [c["id"] for c in order] == [b["id"]] and a["id"] != b["id"]


def test_the_number_of_gpu_jobs_has_a_hard_cap(fake, p, q):
    """gpu_max_jobs counts every running GPU job, whatever its kind (a queued card is one),
    however much VRAM the reading says is free (a job's VRAM shows only once it has loaded its
    work)."""
    gpu_txt(q, 300, 24000)
    lease(p, "r1", kind="render", ram_gib=1, vram=3900)
    lease(p, "ed", kind="editor", ram_gib=1, vram=None, started=time.time() - 3600)
    third = lease(p, "r3", state="waiting", kind="render", ram_gib=1, vram=3900)
    assert reasons(p, A.gpu_reading())[third["id"]] == "2 of 2 GPU jobs run (r1, ed)"
    B.set_settings(p, gpu_max_jobs=3)
    assert reasons(p, A.gpu_reading())[third["id"]] is None
    lease(p, "00001-t-x", kind="card", card="00001-t-x", ram_gib=1, vram=None)
    assert reasons(p, A.gpu_reading())[third["id"]] == "3 of 3 GPU jobs run (r1, ed, 00001-t-x)"


def test_a_thaw_that_fails_does_not_hold_the_stop_back(fake, q, p, killed, capsys):
    job = "00001-t-a"
    card_file(p, job, "running", pgid=555, resumable=True)
    lease(p, job, card=job, frozen_by="room", frozen_at=time.time())
    (q / "bin" / "systemctl").write_text(FAILING_CTL)
    G.interrupt(p, job, "a test")
    assert killed == [555] and "stays frozen, so it cannot save" in capsys.readouterr().err


def test_a_note_on_a_card_stays_when_its_limits_change(fake, q, p):
    job = "00001-t-a"
    card_file(p, job, "waiting", started=None, pid=None, pid_start=None, ended=None, note=None)
    G.limits(p, job, {"ram_mib": 2 * GIB, "max_mib": None, "swap_mib": None, "cpus": None})
    assert G.read_card(p, job)["note"] is None


def test_a_card_frozen_by_make_room_does_not_hold_up_the_users_game(fake, q, p, used, capsys,
                                                                    no_handlers, no_units):
    job = "00001-t-research"
    card_file(p, job, "running", pgid=4242)
    c = lease(p, job, card=job, ram_gib=12)
    used[c["scope"]] = holds(6)
    (q / "gpu.txt").write_text("6000, 10240\n")
    B.room_on(p, "a test")
    assert B.vram_left(p) == f"{job} is frozen for you and keeps its VRAM: 4240 MiB of VRAM free"
    assert B.main(["run", "--kind", "game", "--", "true"]) == 0
    assert "4240 MiB of VRAM free" in capsys.readouterr().err
    render = lease(p, "r", state="waiting", kind="render", ram_gib=1, vram=None)
    with B.locked(p):  # room holds renders back: only the game goes
        assert "the user asked for room" in B.review(p)[render["id"]]
    B.room_off(p)
    assert reasons(p, A.gpu_reading())[render["id"]] == (  # thawed: VRAM alone holds it now
        "VRAM: needs 3900 MiB + 500 headroom, 4240 of 10240 MiB free (6000 MiB in other "
        "programs, 0 held by GPU jobs)")


def test_a_card_a_user_froze_still_holds_its_vram(fake, q, p, used):
    """Frozen, a card keeps its VRAM: a render beside it is judged with it held."""
    job = "00001-t-a"
    card_file(p, job, "running", pgid=4242)
    c = lease(p, job, kind="card", card=job, vram=None, frozen_by="user", frozen_at=time.time())
    used[c["scope"]] = holds(1)
    render = lease(p, "r", state="waiting", kind="render", ram_gib=1, vram=None)
    assert reasons(p, A.gpu_reading())[render["id"]] == (
        "VRAM: needs 3900 MiB + 500 headroom, 2940 of 10240 MiB free (300 MiB in other "
        "programs, 7000 held by GPU jobs)")


def test_a_refused_upgrade_leaves_the_pause_the_users_as_it_says(fake, q, p, killed):
    job = "00001-t-a"
    card_file(p, job, "running", pgid=4242, resumable=True, cancel_requested=True)
    win = old_window(p, ttl_s=600)
    G.pause(p, False, "a render window", "", owner=win["id"])
    with pytest.raises(ValueError, match="the pause stays after it, and it stays yours"):
        G.pause(p, True, "the user", "mine")
    assert G.pause_info(p)["owner"] is None and killed == []


def test_a_brokers_refused_upgrade_leaves_the_owner(fake, q, p, killed):
    job = "00001-t-a"
    card_file(p, job, "running", pgid=4242, resumable=True, cancel_requested=True)
    G.pause(p, False, "a window", "", owner="000001-window")
    with pytest.raises(ValueError):
        G.pause(p, True, "room", "", owner="room")
    assert G.pause_info(p)["owner"] == "000001-window"


def test_a_game_keeps_a_pause_whose_owner_ended(fake, q, p, no_units):
    win = old_window(p)
    G.pause(p, False, "a render window", "", owner=win["id"])
    game = lease(p, "game", kind="game", scoped=False)
    B.end(p, win["id"])
    assert G.pause_info(p) is not None
    with B.locked(p):
        B.finish(p, B.read_lease(p, game["id"]), "done")
    G.lift_ownerless_pause(p)
    assert G.pause_info(p) is None


def test_giving_room_back_says_a_game_keeps_the_pause(fake, q, p, no_units):
    B.room_on(p, "a test")
    lease(p, "game", kind="game", scoped=False)
    assert "the GPU stays paused until game ends" in B.room_off(p)
    assert G.pause_info(p) is not None


def test_a_stop_that_cannot_happen_leaves_a_frozen_card_frozen(fake, q, p, used, killed, no_units):
    job = "00001-t-old"
    card_file(p, job, "running", pgid=4242, resumable=True, wrapper_api=None)
    c = lease(p, job, card=job, resumable=True)
    used[c["scope"]] = holds(1)
    B.room_on(p, "a test")
    assert B.read_lease(p, c["id"])["frozen_by"] == "room"
    meminfo(q, 5)
    B.guard_tick(p, {})
    assert B.read_lease(p, c["id"])["frozen_by"] == "room" and killed == []
    assert not [line for line in calls(q) if " thaw " in f" {line} "]
    warned = history(p)[-1]  # nothing would stop: said, as with nothing to stop
    assert warned["how"] == "pressure" and "nothing brokered is left to stop" in warned["text"]


def _stop_refused(q: Path) -> None:
    (q / "bin" / "systemctl").write_text(
        '#!/bin/sh\ncase " $* " in *" stop "*) echo "no" >&2; exit 5;; '
        '*" show "*) echo success;; esac\n')


def test_a_failed_stop_freezes_the_job_again(fake, q, p, used):
    c = lease(p, "a")
    used[c["scope"]] = holds(5)
    B.room_on(p, "a test")
    _stop_refused(q)
    with pytest.raises(B.Failed):
        B.stop(p, B.read_lease(p, c["id"]), "room", "a test")
    now = B.read_lease(p, c["id"])
    assert now["frozen_by"] == "room" and now["stop"] is None


def test_a_refreeze_that_fails_is_left_to_the_guard(fake, q, p, used, monkeypatch):
    c = lease(p, "a")
    used[c["scope"]] = holds(5)
    B.room_on(p, "a test")
    (q / "bin" / "systemctl").write_text(
        '#!/bin/sh\ncase " $* " in *" stop "*|*" freeze "*) exit 5;; esac\n')
    with pytest.raises(B.Failed):
        B.stop(p, B.read_lease(p, c["id"]), "room", "a test")
    assert B.read_lease(p, c["id"])["frozen_by"] is None
    assert B.room(p)["pending"] == [c["id"]]
    (q / "bin" / "systemctl").write_text(FAKE_CTL)
    B.guard_tick(p, {})
    assert B.read_lease(p, c["id"])["frozen_by"] == "room"


def test_make_room_says_so_when_a_pause_by_hand_leaves_it_a_card(fake, q, p, used, killed):
    job = "00001-t-a"
    card_file(p, job, "running", pgid=4242, resumable=True)
    c = lease(p, job, card=job, resumable=True)
    used[c["scope"]] = holds(2)
    p.paused.write_text("by hand\n")
    done = B.room_on(p, "a test")
    assert f"{job} was not stopped (the pause already on was written by hand" in done
    assert B.read_lease(p, c["id"])["frozen_by"] == "room" and killed == []


def test_make_room_leaves_a_card_the_pause_is_stopping_unfrozen(fake, q, p, used, killed):
    """Frozen, it could not act on the SIGTERM it has had."""
    job = "00001-t-a"
    card_file(p, job, "running", pgid=4242, resumable=True)
    c = lease(p, job, card=job, resumable=True)
    used[c["scope"]] = holds(2)
    G.pause(p, True, "the user", "")
    assert f"{job} is being stopped by the pause already on" in B.room_on(p, "a test")
    assert B.read_lease(p, c["id"])["frozen_by"] is None


def test_a_deleted_card_does_not_stop_the_guard(fake, q, p, used, killed):
    with B.locked(p):
        B._write_requeue(p, ["00009-t-gone"])
    p.queue.mkdir(parents=True, exist_ok=True)
    B.guard_tick(p, {})
    assert B._to_requeue(p) == []  # it does not keep the guard either
    job, other = "00008-t-gone", lease(p, "other")
    c = lease(p, job, card=job, resumable=True)
    used[c["scope"]], used[other["scope"]] = holds(9), holds(1)
    meminfo(q, 5)
    B.guard_tick(p, {})
    assert B.read_lease(p, c["id"])["stop"] is None
    assert B.read_lease(p, other["id"])["stop"] == "shed"


def test_the_limit_warning_is_not_called_memory_short(fake, q, p, used, killed, no_units):
    job = "00001-t-a"
    card_file(p, job, "running", pgid=4242)
    c = lease(p, job, card=job, ram_gib=12)
    used[c["scope"]] = holds(c["max_mib"] / GIB)
    B.guard_tick(p, {})
    row = history(p)[-1]
    assert row["how"] == "pressure" and row["kind"] == "near limit"


def test_a_kernel_kill_read_a_moment_late_is_still_seen(fake, q, p, monkeypatch):
    results = iter(["success", "success", "oom-kill"])
    monkeypatch.setattr(A, "unit_result", lambda scope: next(results))
    c = lease(p, "a")
    with B.locked(p):
        row = B.finish(p, c, "failed", 128 + signal.SIGKILL)
    assert row["how"] == "oom"


def test_an_ordinary_failure_is_not_waited_on(fake, q, p, monkeypatch):
    results = iter(["success"])
    monkeypatch.setattr(A, "unit_result", lambda scope: next(results))
    c = lease(p, "a")
    with B.locked(p):
        assert B.finish(p, c, "failed", 1)["how"] == "failed"


def test_a_shell_outside_the_user_manager_gets_a_clear_refusal(fake, p, monkeypatch, capsys):
    monkeypatch.setattr(A, "own_cgroup", lambda: "0::/user.slice/user-1000.slice/session-2.scope")
    assert B.main(["run", "--", "true"]) == B.EXIT_FAILED
    assert "outside the user manager" in capsys.readouterr().err
    assert B.read_leases(p) == []


@pytest.mark.parametrize("how", ["interrupt", "cancel", "pause"])
def test_real_a_frozen_card_is_thawed_and_saves_before_it_stops(q, p, how):
    job = submit(q, "a", cmd=[sys.executable, "-c", SAVES, str(q)])
    wait_for((q / "up").exists)
    B.freeze(p, next(c for c in B.read_leases(p) if c["card"] == job), "room")
    if how == "interrupt":
        G.interrupt(p, job, "a test")
    elif how == "cancel":
        G.cancel(p, job, kill=True)
    else:
        G.pause(p, True, "a test", "")
    wait_for((q / "saved").exists, timeout=10.0)  # not after its 30 s grace


# --- the GPU rule (docs/DESIGN.md, section 5) ----------------------------------------------------


def _admit(p: G.Paths, *leases: dict, gpu: dict | None = None) -> None:
    """Start waiters as wait_for_room does: review lets each start, with its class slot."""
    with B.locked(p):
        whys, slots, _ = B._review(p, None, gpu)
        for c in leases:
            assert whys[c["id"]] is None, whys[c["id"]]
            B.start(p, c["id"], slots.get(c["id"]))


DEFECT_WHY = ("VRAM: needs 3900 MiB + 500 headroom, 800 of 10000 MiB free (1400 MiB in other "
              "programs, 7800 held by GPU jobs)")


def test_gpu_editor_waits_beside_two_renders(fake, q, p, on_gpu):
    """A 10,000 MiB GPU, the desktop holding 1,400 of it, two renders of 3,900 admitted and
    running. A GPU editor (its kind's 3,900 MiB) waits for VRAM: at once, ten minutes on (a
    running job's VRAM is never forgotten), before the renders' VRAM shows in the reading and
    after it has, and as one grows past what it declared."""
    gpu_txt(q, 1400, 10000)
    r1 = lease(p, "r1", state="waiting", kind="render", ram_gib=1, vram=None)
    r2 = lease(p, "r2", state="waiting", kind="render", ram_gib=1, vram=None)
    _admit(p, r1, r2, gpu=A.gpu_reading())
    B.set_settings(p, gpu_max_jobs=4)  # the VRAM alone holds it back
    ed = lease(p, "ed", state="waiting", kind="editor", ram_gib=1, vram=None)
    assert ed["gpu"] and ed["vram_mib"] == 3900
    assert reasons(p, A.gpu_reading())[ed["id"]] == DEFECT_WHY
    with B.locked(p):
        for r in (r1, r2):
            B.update(p, r["id"], started=time.time() - 600)
    assert reasons(p, A.gpu_reading())[ed["id"]] == DEFECT_WHY
    on_gpu(None, 1400)
    on_gpu(r1, 3500)  # their VRAM shows, less than they declared yet
    on_gpu(r2, 3500)
    gpu_txt(q, 8400, 10000)
    assert reasons(p, A.gpu_reading())[ed["id"]] == DEFECT_WHY
    on_gpu(r1, 700)  # r1 grows to 4200, past its 3900
    gpu_txt(q, 9100, 10000)
    assert reasons(p, A.gpu_reading())[ed["id"]] == (
        "VRAM: needs 3900 MiB + 500 headroom, 500 of 10000 MiB free (1400 MiB in other programs, "
        "8100 held by GPU jobs)")
    B.set_settings(p, gpu_max_jobs=2)
    assert reasons(p, A.gpu_reading())[ed["id"]].startswith(
        "2 of 2 GPU jobs run (r1, r2); VRAM: needs 3900 MiB")


def test_two_default_renders_fit_beside_a_desktop_and_a_third_gpu_job_waits(fake, q, p):
    """The operating point the default headroom is set for: a 10,240 MiB card whose driver keeps
    335 (the reading's total is 9,905), a desktop of 1,500. Two renders of their kind's
    3,900 MiB are admitted, the second with 105 MiB to spare (9,905 - 1,500 - 3,900 = 4,505
    free, 3,900 + 500 needed); a third GPU job waits, for the cap on GPU jobs and, with the cap
    raised, for VRAM alone."""
    gpu_txt(q, 1500, 10240)
    (q / "gpu_reserved.txt").write_text("335\n")
    assert (A.gpu_reading()["total"], A.gpu_reading()["reserved"]) == (9905, 335)
    r1 = lease(p, "r1", state="waiting", kind="render", ram_gib=1, vram=None)
    r2 = lease(p, "r2", state="waiting", kind="render", ram_gib=1, vram=None)
    assert r1["vram_mib"] == r2["vram_mib"] == 3900
    _admit(p, r1, r2, gpu=A.gpu_reading())
    ed = lease(p, "ed", state="waiting", kind="editor", ram_gib=1, vram=None)
    assert reasons(p, A.gpu_reading())[ed["id"]] == (
        "2 of 2 GPU jobs run (r1, r2); VRAM: needs 3900 MiB + 500 headroom, 605 of 9905 "
        "MiB free (1500 MiB in other programs, 7800 held by GPU jobs)")
    B.set_settings(p, gpu_max_jobs=4)
    assert reasons(p, A.gpu_reading())[ed["id"]] == (
        "VRAM: needs 3900 MiB + 500 headroom, 605 of 9905 MiB free (1500 MiB in other programs, "
        "7800 held by GPU jobs)")


def test_a_job_behind_a_gpu_waiter_short_of_vram_is_not_held_by_that_jobs_ram(fake, q, p):
    """A GPU editor waits for VRAM alone, perhaps for hours. A CPU job behind it in the line reads
    the GPU too, so its pass sees the editor waiting and does not set the editor's RAM aside: it
    starts, although both would not fit."""
    gpu_txt(q, 2000, 10000)
    lease(p, "r1", kind="render", ram_gib=1, vram=None)
    meminfo(q, 40)  # 30 GiB above the floor: the editor's 20 or the script's 12 and not both
    ed = lease(p, "ed", state="waiting", kind="editor", ram_gib=20, vram=None)
    c1 = lease(p, "c1", state="waiting", kind="script", ram_gib=12)
    assert reasons(p, A.gpu_reading())[ed["id"]] == (  # 4100 free: short of 3900 + 500
        "VRAM: needs 3900 MiB + 500 headroom, 4100 of 10000 MiB free (2000 MiB in other programs, "
        "3900 held by GPU jobs)")
    assert reasons(p, None)[c1["id"]].startswith("RAM: needs 12 GiB")  # what a blind pass says
    said = []
    started = B.wait_for_room(p, c1, 0, said.append)
    assert started is not None and started[0]["state"] == "running", said
    assert B.read_lease(p, ed["id"])["state"] == "waiting"


def test_editor_waits_for_gpu_and_unknown_kind_full_is_refused(fake, q, p):
    """`broker run --kind editor` waits when 2 GPU jobs already run (75); an unknown kind such as
    `full` is refused (64), and neither `full` nor `card` is a declared kind."""
    gpu_txt(q, 1400, 10000)
    lease(p, "r1", kind="render", ram_gib=1, vram=None)
    lease(p, "r2", kind="render", ram_gib=1, vram=None)
    why = f"ed: waiting 0 s: 2 of 2 GPU jobs run (r1, r2); {DEFECT_WHY}"
    out = broker("run", "--kind", "editor", "--name", "ed", "--wait-s", "0", "--",
                 "touch", str(q / "ran"))
    assert out.returncode == B.EXIT_WAITED and why in out.stderr
    assert not (q / "ran").exists()
    out = broker("run", "--kind", "full", "--", "true")
    assert out.returncode == B.EXIT_USAGE
    assert f"[broker] no kind 'full': the kinds are {', '.join(B.declared())}" in out.stderr
    assert "full" not in B.declared() and "card" not in B.declared()


def test_one_editor_is_admitted_and_a_second_waits(fake, p, q):
    """The machine's rule, never a second GPU editor, is the editor class's one slot: with the
    desktop at 1,500 MiB of 10,000 the VRAM alone would admit both (8,500 free: 3,900 + 500
    twice), and the second still waits, for the slot. It starts once the first ends."""
    gpu_txt(q, 1500, 10000)
    e1 = lease(p, "e1", state="waiting", kind="editor", ram_gib=1, vram=None, classed=True)
    e2 = lease(p, "e2", state="waiting", kind="editor", ram_gib=1, vram=None, classed=True)
    assert e1["cls"] == e2["cls"] == "editor" and config.classes()["editor"] == {"slots": 1}
    with B.locked(p):
        whys, slots, _ = B._review(p, None, A.gpu_reading())
    assert whys == {e1["id"]: None, e2["id"]: "editor: 1 of 1 slots taken (by e1)"}
    assert slots == {e1["id"]: 0}
    _admit(p, e1, gpu=A.gpu_reading())
    assert reasons(p, A.gpu_reading())[e2["id"]] == "editor: 1 of 1 slots taken (by e1)"
    with B.locked(p):
        B.finish(p, B.read_lease(p, e1["id"]), "done", 0)
        whys, slots, _ = B._review(p, None, A.gpu_reading())
    assert whys == {e2["id"]: None} and slots == {e2["id"]: 0}


def test_an_editor_beside_a_render_waits_for_vram_to_the_mib(fake, p, q):
    """The VRAM rule's boundary for a GPU job: a render runs (its 3,900 MiB held) and the
    desktop holds 1,800 of 10,000, so an editor (3,900 + 500 headroom) finds 4,300 free, 100 MiB
    too few, and waits; with 100 MiB more it starts. With VRAM enough, a third GPU job waits for
    the cap on GPU jobs."""
    gpu_txt(q, 1800, 10000)
    lease(p, "r1", kind="render", ram_gib=1, vram=None)
    ed = lease(p, "ed", state="waiting", kind="editor", ram_gib=1, vram=None, classed=True)
    assert reasons(p, A.gpu_reading())[ed["id"]] == (
        "VRAM: needs 3900 MiB + 500 headroom, 4300 of 10000 MiB free (1800 MiB in other "
        "programs, 3900 held by GPU jobs)")
    gpu_txt(q, 1700, 10000)  # 4,400 free: just enough
    assert reasons(p, A.gpu_reading())[ed["id"]] is None
    gpu_txt(q, 300, 24000)
    _admit(p, ed, gpu=A.gpu_reading())
    x = lease(p, "x", state="waiting", ram_gib=1, vram=2000)
    assert reasons(p, A.gpu_reading())[x["id"]] == "2 of 2 GPU jobs run (r1, ed)"


def test_an_unreadable_gpu_holds_back_gpu_jobs_only(fake, q, p):
    """Fail closed: with no reading no GPU job starts, a card neither; the rest go on."""
    p.queue.mkdir()
    (q / "gpu_fail").write_text("1")
    gpu = A.gpu_reading()
    assert gpu["error"] == "nvidia-smi failed: exit 9: NVIDIA-SMI has failed: a test says so"
    ed = lease(p, "ed", state="waiting", kind="editor", ram_gib=1, vram=None)
    plain = lease(p, "plain", state="waiting", ram_gib=1)
    why = reasons(p, gpu)
    assert why[ed["id"]] == f"GPU: {gpu['error']}" and why[plain["id"]] is None
    card = _card("00001-t-x", "waiting", min_free_mib=1000)
    assert B.card_why(p, card, gpu) == f"GPU: {gpu['error']}"
    out = broker("run", "--kind", "editor", "--wait-s", "0", "--", "true")
    assert out.returncode == B.EXIT_WAITED and f"GPU: {gpu['error']}" in out.stderr
    assert broker("run", "--wait-s", "0", "--", "true").returncode == 0


def test_with_no_gpu_adapter_a_gpu_job_is_refused_and_the_rest_run(fake, q, p):
    (q / "config.json").write_text(json.dumps({"gpu": {"adapter": "none"}}))
    assert A.gpu_reading()["error"] == A.NO_ADAPTER == "no GPU adapter is configured"
    out = broker("run", "--kind", "editor", "--name", "ed", "--", "true")
    assert out.returncode == B.EXIT_USAGE
    assert ("[broker] ed is a GPU job, and the config names no GPU adapter (gpu.adapter none): it "
            "could never start here") in out.stderr
    assert broker("run", "--wait-s", "0", "--", "true").returncode == 0
    ed = lease(p, "ed", state="waiting", kind="editor", ram_gib=1, vram=None)  # one from before
    assert reasons(p, A.gpu_reading())[ed["id"]] == "GPU: no GPU adapter is configured"


def test_an_old_lease_that_ran_alone_is_judged_like_any_gpu_job(fake, q, p):
    """A lease the older code wrote with "exclusive" or "window" true (a card then ran
    alone on the GPU): read without error and judged by VRAM and the cap on GPU jobs like any. A
    GPU job joins it, and a card behind a job that may start sees that job as started. Jobs that
    use no GPU are not held back."""
    p.queue.mkdir()
    solo = lease(p, "solo", ram_gib=1, vram=2000, exclusive=True, window=True)
    ed = lease(p, "ed", state="waiting", kind="editor", ram_gib=1, vram=None)
    plain = lease(p, "plain", state="waiting", ram_gib=1)
    why = reasons(p, A.gpu_reading())
    assert why[ed["id"]] is None and why[plain["id"]] is None
    card = _card("00001-t-x", "waiting", min_free_mib=2000)
    assert B.card_why(p, card, A.gpu_reading()) == "2 of 2 GPU jobs run (solo, ed)"
    waiting = lease(p, "old", state="waiting", ram_gib=1, vram=3600, exclusive=True)
    vram = ("VRAM: needs 3600 MiB + 500 headroom, 4040 of 10240 MiB free (300 MiB in other "
            "programs, 5900 held by GPU jobs)")  # 10240 - 300 - 2000 - 3900
    assert reasons(p, A.gpu_reading())[waiting["id"]] == f"2 of 2 GPU jobs run (solo, ed); {vram}"
    B.set_settings(p, gpu_max_jobs=3)
    assert reasons(p, A.gpu_reading())[waiting["id"]] == vram
    s = B.panel(p, [], A.gpu_reading())
    assert [j["name"] for j in s["jobs"]] == ["solo"] and "exclusive" not in s["jobs"][0]
    assert all("exclusive" not in w for w in s["waiting"])
    assert "alone" not in B.format_status(s)


def test_every_gpu_job_keeps_the_headroom_beside_it(fake, q, p):
    gpu_txt(q, 340, 10240)  # 9900 free
    c = lease(p, "c", state="waiting", ram_gib=1, vram=9400)
    assert reasons(p, A.gpu_reading())[c["id"]] is None  # 9400 + 500
    with B.locked(p):
        B.update(p, c["id"], vram_mib=9401)
    assert reasons(p, A.gpu_reading())[c["id"]] == (
        "VRAM: needs 9401 MiB + 500 headroom, 9900 of 10240 MiB free (340 MiB in other programs, "
        "0 held by GPU jobs)")
    with B.locked(p):  # an old lease that once ran alone with no headroom: it has it now
        B.update(p, c["id"], vram_mib=9900, exclusive=True)
    assert reasons(p, A.gpu_reading())[c["id"]] == (
        "VRAM: needs 9900 MiB + 500 headroom, 9900 of 10240 MiB free (340 MiB in other programs, "
        "0 held by GPU jobs)")
    B.set_settings(p, vram_headroom_mib=0)
    assert reasons(p, A.gpu_reading())[c["id"]] is None
    p.queue.mkdir()
    B.set_settings(p, vram_headroom_mib=500)  # c lacks VRAM other programs hold: no place kept
    assert B.card_why(p, _card("00001-t-x", "waiting", min_free_mib=9400), A.gpu_reading()) is None


def test_vram_outside_the_jobs_is_other_programs_and_a_job_is_held_at_its_most(fake, q, p,
                                                                              on_gpu):
    """meas: the reading's processes in each job's scope; other: the rest of `used` (a CPU job's
    stray few MiB too); held: the larger of declared and measured, so a job counts before its
    VRAM shows and as much as it grows to. The page shows the same numbers."""
    ed = lease(p, "ed", kind="editor", ram_gib=1, vram=None)
    plain = lease(p, "plain", ram_gib=1)
    on_gpu(ed, 1000)  # loading: less than it declared
    on_gpu(plain, 40, kind="C")  # below the mark: not a GPU job
    on_gpu(None, 2000)  # the desktop
    gpu_txt(q, 3040, 10240)
    gpu = A.gpu_reading()
    use = B.gpu_use(gpu, B.read_leases(p))
    assert use["meas"] == {ed["id"]: 1000, plain["id"]: 40}
    assert use["held"] == {ed["id"]: 3900} and use["other"] == 2040
    assert use["free"] == 10240 - 2040 - 3900
    s = B.panel(p, [], gpu)
    assert s["gpu"] == {"total": 10240, "used": 3040, "other": 2040, "held": 3900, "error": None}
    rows = {j["name"]: j for j in s["jobs"]}
    assert (rows["ed"]["vram_used_mib"], rows["ed"]["vram_mib"], rows["ed"]["gpu"]) == (
        1000, 3900, True)
    assert (rows["plain"]["vram_used_mib"], rows["plain"]["gpu"],
            rows["plain"]["gpu_undeclared"]) == (40, False, False)
    on_gpu(ed, 3500)  # it grows to 4500, past its 3900
    gpu_txt(q, 6540, 10240)
    use = B.gpu_use(A.gpu_reading(), B.read_leases(p))
    assert use["held"] == {ed["id"]: 4500} and use["other"] == 2040
    assert B.panel(p, [], {"error": "a test", "at": time.time()})["gpu"] == {
        "total": None, "used": None, "other": None, "held": None, "error": "a test"}


def test_a_job_without_a_scope_is_measured_by_its_owners_processes(fake, q, p):
    """The user's game and a reservation run no scope: their VRAM is that of the processes that
    descend from the lease's owner."""
    child = subprocess.Popen(["sleep", "60"])
    game = lease(p, "game", kind="game", ram_gib=1, vram=None, scoped=False)
    (q / "gpu_procs.txt").write_text(f"{child.pid} 2500 /usr/bin/game G\n")
    gpu_txt(q, 2800, 10240)
    use = B.gpu_use(A.gpu_reading(), B.read_leases(p))
    assert use["meas"] == {game["id"]: 2500} and use["held"] == {game["id"]: 2500}
    assert use["other"] == 300
    child.kill()
    child.wait()


def test_a_job_that_uses_the_gpu_undeclared_counts_as_one_from_then_on(fake, q, p, on_gpu,
                                                                         capsys):
    """Found by the guard (every GPU_LOOK_S, while such a job runs): marked, said once in a
    [broker] line and a history row, not stopped; from then on it counts in the GPU rule. Below
    UNDECLARED_MIB a job is let be."""
    p.queue.mkdir()
    sneaky = lease(p, "sneaky", ram_gib=1)
    tiny = lease(p, "tiny", ram_gib=1)
    on_gpu(sneaky, 2000)
    on_gpu(tiny, B.UNDECLARED_MIB - 1)
    on_gpu(None, 300)
    gpu_txt(q, 2363, 10240)
    memo: dict = {}
    B.guard_tick(p, memo)
    text = ("sneaky holds 2000 MiB of VRAM but declared no GPU: it counts as a GPU job from now on "
            "(it is not stopped); declare it next time (--vram-mib N, or a GPU kind)")
    assert capsys.readouterr().err.count(f"[broker] {text}") == 1
    now = B.read_lease(p, sneaky["id"])
    assert now["state"] == "running" and now["gpu"] and now["gpu_undeclared"]
    assert not B.read_lease(p, tiny["id"])["gpu"]
    marked = [(r["name"], r["text"]) for r in history(p) if r["how"] == "gpu undeclared"]
    assert marked == [("sneaky", text)]
    looked = (q / "smi_calls.txt").read_text().count("x")
    B.guard_tick(p, memo)  # within GPU_LOOK_S: not read again
    assert (q / "smi_calls.txt").read_text().count("x") == looked
    memo["gpu"] = 0.0
    B.guard_tick(p, memo)  # read again: nothing new
    assert len([r for r in history(p) if r["how"] == "gpu undeclared"]) == 1
    assert "[broker]" not in capsys.readouterr().err
    B.set_settings(p, gpu_max_jobs=1)
    r = lease(p, "r", state="waiting", ram_gib=1, vram=500)
    assert reasons(p, A.gpu_reading())[r["id"]] == "1 of 1 GPU jobs run (sneaky)"
    card = _card("00001-t-x", "waiting", min_free_mib=1000)
    assert B.card_why(p, card, A.gpu_reading()) == "1 of 1 GPU jobs run (sneaky)"
    s = B.panel(p, [], A.gpu_reading())
    row = next(j for j in s["jobs"] if j["name"] == "sneaky")
    assert (row["gpu"], row["gpu_undeclared"], row["vram_used_mib"], row["vram_mib"]) == (
        True, True, 2000, 0)
    assert s["gpu"]["held"] == 2000 and s["gpu"]["other"] == 363
    assert s["ended"][0]["how"] == "gpu undeclared"


def test_a_job_found_using_the_gpu_undeclared_is_told_so_once(fake, q, p):
    job = start("run", "--name", "a", "--", *job_cmd(q, "a"))
    wait_for((q / "ids_a").exists)
    held = (q / "ids_a").read_text().split()[2]
    with B.locked(p):
        B.update(p, held, gpu=True, gpu_undeclared=True)  # as mark_undeclared does
    time.sleep(0.5)  # its supervisor looks every 0.05 s
    (q / "go_a").write_text("1")
    assert job.wait(TIMEOUT) == 0
    assert job.stderr.read().count("[broker] a: it uses the GPU but declared none, so it counts "
                                   "as a GPU job from now on") == 1


@pytest.mark.parametrize("args", [
    ("--gpu",), ("--gpu", "--vram-mib", "0"),
    ("--kind", "render", "--vram-mib", "0"), ("--kind", "editor", "--vram-mib", "0")])
def test_a_gpu_job_that_declares_no_vram_is_refused(fake, q, p, args):
    out = broker("run", *args, "--wait-s", "0", "--", "true")
    assert out.returncode == B.EXIT_USAGE
    assert "[broker] a GPU job declares its VRAM: --vram-mib N" in out.stderr
    assert not (q / "scopes.txt").exists() and not B.read_leases(p)


def test_a_gpu_job_runs_once_it_declares_its_vram(fake, q, p):
    out = broker("run", "--gpu", "--vram-mib", "500", "--name", "g", "--wait-s", "0", "--", "true")
    assert out.returncode == 0, out.stderr
    out = broker("lease", "--gpu", "--ttl-min", "1", "--wait-s", "0")
    assert out.returncode == B.EXIT_USAGE and "a GPU job declares its VRAM" in out.stderr
    out = broker("run", "--vram-mib", "-5", "--", "true")
    assert out.returncode == B.EXIT_USAGE and "a VRAM need must be 0 or more: got -5" in out.stderr


@pytest.mark.parametrize("cmd", ["run", "lease"])
def test_exclusive_is_no_option_any_more(fake, q, p, cmd):
    """A GPU job runs beside others when its VRAM fits: none runs alone."""
    out = broker(cmd, "--exclusive", "--vram-mib", "500", "--ttl-min", "1", "--", "true")
    assert out.returncode == 2 and "unrecognized arguments: --exclusive" in out.stderr
    assert not (q / "scopes.txt").exists() and not B.read_leases(p)
    with pytest.raises(TypeError, match="exclusive"):
        B.new_lease(p, kind="script", name="x", project="t", prio=1, exclusive=True)


def test_window_is_no_kind_and_card_is_the_brokers_only_own(fake, q, p):
    assert B.INNER_KINDS == ("card",) and "window" not in B.declared()
    out = broker("run", "--kind", "window", "--", "true")
    assert out.returncode == B.EXIT_USAGE and "[broker] no kind 'window'" in out.stderr
    assert B.read_leases(p) == []


def test_a_kind_from_the_config_that_uses_the_gpu_obeys_the_rule(fake, q, p):
    (q / "config.json").write_text(json.dumps({"kinds": {"sim": {
        "ram": GIB, "max": 2 * GIB, "swap": GIB, "cpus": 2, "vram": 6000, "gpu": True,
        "about": "a GPU simulator"}}}))
    usage = broker("--help").stdout
    assert f"  {'sim':<11} a GPU simulator" in usage and "sim" in B.declared()
    assert "  card " not in usage and "  window " not in usage
    lease(p, "r1", kind="render", ram_gib=1, vram=None)
    out = broker("run", "--kind", "sim", "--wait-s", "0", "--", "true")
    assert out.returncode == B.EXIT_WAITED
    assert ("true: waiting 0 s: VRAM: needs 6000 MiB + 500 headroom, 6040 of 10240 MiB free (300 "
            "MiB in other programs, 3900 held by GPU jobs)") in out.stderr
    out = broker("run", "--kind", "sim", "--vram-mib", "5000", "--wait-s", "0", "--", "true")
    assert out.returncode == 0, out.stderr
    out = broker("run", "--kind", "card", "--", "true")
    assert out.returncode == B.EXIT_USAGE and "the kind card is the broker's own" in out.stderr


def test_the_gpu_lock_held_from_outside_holds_gpu_jobs_back(fake, q, p):
    """An external `flock <locks/gpu.lock> ...`: a GPU job waits and names the holder; a job with
    no GPU does not; a card neither, as the dispatcher takes the lock itself before a card starts.
    This process's own flock is the tool's."""
    p.queue.mkdir()
    p.locks.mkdir(parents=True)
    holder = subprocess.Popen(["flock", str(p.gpu_lock), "sleep", "60"], start_new_session=True)
    wait_for(lambda: A.flocks(p.gpu_lock))
    card = _card("00001-t-x", "waiting", min_free_mib=1000)
    assert B.card_why(p, card, A.gpu_reading()) is None
    ed = lease(p, "ed", state="waiting", kind="editor", ram_gib=1, vram=None)
    plain = lease(p, "plain", state="waiting", ram_gib=1)
    why = reasons(p, A.gpu_reading())
    assert G.cmdline(holder.pid).startswith(f"flock {p.gpu_lock}")
    assert why[ed["id"]] == (f"the GPU lock is held from outside by pid {holder.pid} "
                             f"({G.cmdline(holder.pid)[:40]})")
    assert why[plain["id"]] is None
    assert B.card_why(p, card, A.gpu_reading()) == "behind ed, which waits for the GPU"
    os.killpg(holder.pid, signal.SIGKILL)
    holder.wait()
    wait_for(lambda: not A.flocks(p.gpu_lock))
    with open(p.gpu_lock) as f:
        fcntl.flock(f, fcntl.LOCK_EX)  # this process's: the tool's own
        assert reasons(p, A.gpu_reading())[ed["id"]] is None


# --- class slots (docs/DESIGN.md, section 6) -----------------------------------------------------


def test_small_has_two_slots_and_a_third_small_job_waits(fake, p):
    a, b, c = (lease(p, n, state="waiting", kind="small", ram_gib=1, cpus=1, classed=True)
               for n in "abc")
    with B.locked(p):
        whys, slots, _ = B._review(p, None, None)
    assert whys[a["id"]] is None and whys[b["id"]] is None
    assert slots == {a["id"]: 0, b["id"]: 1}
    assert whys[c["id"]] == "small: 2 of 2 slots taken (by a, b)"
    _admit(p, a, b)
    assert [B.read_lease(p, x["id"])["slot"] for x in (a, b)] == [0, 1]
    assert reasons(p)[c["id"]] == "small: 2 of 2 slots taken (by a, b)"
    with B.locked(p):
        B.finish(p, B.read_lease(p, a["id"]), "done", 0)
        whys, slots, _ = B._review(p, None, None)
    assert whys[c["id"]] is None and slots == {c["id"]: 0}


def test_a_slot_flocked_from_outside_is_taken_and_named(fake, q, p):
    p.locks.mkdir(parents=True)
    s1 = lease(p, "s1", kind="suite", ram_gib=1, cpus=1, classed=True, slot=0)
    s2 = lease(p, "s2", state="waiting", kind="suite", ram_gib=1, cpus=1, classed=True)
    assert reasons(p)[s2["id"]] == "suite: 1 of 1 slots taken (by s1)"
    with B.locked(p):
        B.finish(p, B.read_lease(p, s1["id"]), "done", 0)
    assert reasons(p)[s2["id"]] is None
    path = p.slot_lock("suite", 0)
    outside = subprocess.Popen(["flock", str(path), "sleep", "60"], start_new_session=True)
    wait_for(lambda: A.flocks(path))
    assert reasons(p)[s2["id"]] == f"suite: 1 of 1 slots taken (from outside by pid {outside.pid})"
    out = broker("run", "--kind", "suite", "--name", "s3", "--wait-s", "0", "--", "true")
    assert out.returncode == B.EXIT_WAITED and f"from outside by pid {outside.pid}" in out.stderr
    cls = next(c for c in B.panel(p, [], A.gpu_reading())["classes"] if c["name"] == "suite")
    assert cls["slots"] == 1
    assert cls["waiters"] == [{"lease": s2["id"], "name": "s2", "project": "t",
                               "pid": os.getpid()}]
    [h] = cls["holders"]
    assert (h["slot"], h["lease"], h["project"], h["pid"], h["outside"]) == (
        0, None, None, outside.pid, True)
    assert h["name"].startswith("flock ") and time.time() - 60 < h["since"] <= time.time()
    a = lease(p, "a", kind="small", ram_gib=1, cpus=1, classed=True, slot=0)
    other = subprocess.Popen(["flock", str(p.slot_lock("small", 1)), "sleep", "60"],
                             start_new_session=True)
    wait_for(lambda: A.flocks(p.slot_lock("small", 1)))
    c = lease(p, "c", state="waiting", kind="small", ram_gib=1, cpus=1, classed=True)
    assert reasons(p)[c["id"]] == (
        f"small: 2 of 2 slots taken (by a; from outside by pid {other.pid})")
    for proc in (outside, other):
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    wait_for(lambda: not A.flocks(path) and not A.flocks(p.slot_lock("small", 1)))
    why = reasons(p)
    assert why[s2["id"]] is None and why[c["id"]] is None
    assert B.read_lease(p, a["id"])["slot"] == 0


def test_a_slot_taken_from_outside_after_review_sends_the_job_back_to_wait(fake, q, p,
                                                                          monkeypatch):
    """Between review and the job's own flock (a legacy `flock -n` may win that race) the job
    never starts without the lock: it waits again, saying who took it."""
    p.locks.mkdir(parents=True)
    path = p.slot_lock("suite", 0)
    outside = subprocess.Popen(["flock", str(path), "sleep", "60"], start_new_session=True)
    wait_for(lambda: A.flocks(path))
    monkeypatch.setattr(B, "_lock_users", lambda path, leases, ours=frozenset(): [])  # too early
    c = B.new_lease(p, kind="suite", name="s", project="t", prio=1, ram_mib=GIB, cpus=1,
                    classed=True, owner_pid=os.getpid())
    with B.locked(p):
        B.enter(p, c)
    said: list[str] = []
    assert B.wait_for_room(p, c, 0, said.append) is None
    assert said[-1] == ("[broker] s: gave up after 0 s: suite: slot 0 was taken from outside just "
                        f"now (by pid {outside.pid})")
    assert B.read_leases(p) == []
    os.killpg(outside.pid, signal.SIGKILL)
    outside.wait()


def test_a_jobs_slot_is_flocked_while_it_runs_and_free_after(fake, q, p):
    path = p.slot_lock("suite", 0)
    out = broker("run", "--kind", "suite", "--name", "s", "--ram-gib", "1", "--", "sh", "-c",
                 f"flock -n {path} true; echo $?")
    assert out.returncode == 0 and out.stdout == "1\n"  # held, by the job's own descriptor
    assert "s: started as 000001-s: need 1 GiB, limit 1.5 GiB, swap 0.5 GiB, suite slot 0" in (
        out.stderr)
    assert path.stat().st_mode & 0o777 == 0o644
    assert subprocess.run(["flock", "-n", str(path), "true"]).returncode == 0  # free again
    assert history(p)[-1]["name"] == "s"


def test_a_legacy_flock_around_a_run_is_the_jobs_own_slot(fake, q, p):
    """An external `flock <slot path or symlink> broker run --kind suite ...` hands the run its
    slot's lock, which is then the job's."""
    p.locks.mkdir(parents=True)
    for kind, n in (("suite", 0), ("small", 1)):  # the slot it holds, not a second one
        path = p.slot_lock(kind, n)
        path.touch()
        old = q / f"old_{kind}.lock"
        old.symlink_to(path)
        out = subprocess.run(["flock", str(old), sys.executable, str(BROKER), "run", "--kind",
                              kind, "--name", "legacy", "--ram-gib", "1", "--wait-s", "0", "--",
                              "sh", "-c", f"flock -n {p.slot_lock(kind, 0)} true; echo $?"],
                             capture_output=True, text=True, timeout=TIMEOUT,
                             env=dict(os.environ))
        assert out.returncode == 0, out.stderr
        assert "legacy: started as" in out.stderr and f"{kind} slot {n}" in out.stderr
        assert out.stdout == ("1\n" if n == 0 else "0\n")  # small.0 stays free


PRINTS = """
import os, pathlib, sys, time
d = pathlib.Path(sys.argv[1])
(d / "setup.txt").write_text(f"{os.nice(0)}|{sorted(os.sched_getaffinity(0))}|{os.getpid()}|"
                             + pathlib.Path("/proc/self/cgroup").read_text())
t0 = time.time()
while not (d / "go").exists() and time.time() - t0 < 120:
    time.sleep(0.02)
"""


def test_real_a_kinds_nice_and_cpus_reach_the_job_and_its_slot_is_held(q, p):
    """In a real scope of the test slice: the kind's nice (never above the caller's, a job only
    lowers its priority) and CPU affinity, and the class slot's flock held by the job."""
    (q / "config.json").write_text(json.dumps({"kinds": {"pinned": {
        "ram": GIB, "max": 2 * GIB, "swap": GIB, "cpus": 2, "nice": 12, "affinity": "0-1",
        "cls": "suite", "about": "a test's"}}}))
    ours = os.getpriority(os.PRIO_PROCESS, 0)
    job = start("run", "--kind", "pinned", "--name", "pin", "--", sys.executable, "-c", PRINTS,
                str(q))
    wait_for(lambda: (q / "setup.txt").exists() and "\n" in (q / "setup.txt").read_text())
    nice, cpus, pid, cgroup = (q / "setup.txt").read_text().split("|")
    assert (int(nice), cpus) == (max(12, ours), "[0, 1]")
    [c] = B.read_leases(p)
    assert c["scope"] == A.scope_unit(c["id"]) and c["scope"].startswith("controlroom-s")
    assert f"/{TEST_SLICE}/{c['scope']}" in cgroup
    assert c["slot"] == 0 and int(pid) in A.flocks(p.slot_lock("suite", 0))[0]["holders"]
    status = broker("status").stdout
    assert "suite slot 0, nice 12, CPUs 0-1" in status
    (q / "go").write_text("1")
    assert job.wait(TIMEOUT) == 0
    assert A.flocks(p.slot_lock("suite", 0)) == []
    show = [sys.executable, "-c", "import os; print(os.nice(0))"]
    out = broker("run", "--kind", "pinned", "--nice", "15", "--", *show)
    assert out.returncode == 0 and out.stdout == f"{max(15, ours)}\n"
    out = broker("run", "--kind", "pinned", "--nice", "5", "--", *show)
    assert out.returncode == B.EXIT_USAGE and (
        "--nice must be from 12 to 19: a job may lower its priority, never raise it (kind pinned "
        "runs at nice 12)") in out.stderr
    out = broker("run", "--kind", "small", "--", *show)
    assert out.returncode == 0 and out.stdout == "19\n"


def test_an_affinity_is_a_cpu_list_of_this_machines_cpus(fake, q):
    assert B.cpu_list("0-1,4") == {0, 1, 4} and B.cpu_list(" 3 ") == {3}
    for bad in ("1-0", "x", "0-", ""):
        with pytest.raises(B.Refused, match="not a CPU list"):
            B.cpu_list(bad)
    with pytest.raises(B.Refused, match=f"this machine has CPUs 0 to {os.cpu_count() - 1}"):
        B.cpu_list(f"0-{os.cpu_count()}")
    (q / "config.json").write_text(json.dumps({"kinds": {"wide": {
        "ram": GIB, "max": 2 * GIB, "swap": GIB, "cpus": 1, "affinity": "0-9999"}}}))
    out = broker("run", "--kind", "wide", "--", "true")
    assert out.returncode == B.EXIT_USAGE and "affinity 0-9999: this machine has CPUs" in out.stderr


# --- the line across projects (docs/DESIGN.md, section 7) ----------------------------------------


def names_in_line(p: G.Paths) -> list[str]:
    return [c["name"] for c in B.line(p, B.read_leases(p))]


def test_a_project_that_queues_many_cannot_push_anothers_one_back(p):
    for i in range(5):
        lease(p, f"a{i}", state="waiting", project="a", ram_gib=1)
    lease(p, "b0", state="waiting", project="b", ram_gib=1)
    assert names_in_line(p) == ["a0", "b0", "a1", "a2", "a3", "a4"]


def test_a_projects_weight_gives_it_more_turns(p):
    projects.change(p, "b", "user", weight=2.0)
    for name in ("a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3"):
        lease(p, name, state="waiting", project=name[0], ram_gib=1)
    assert names_in_line(p) == ["a0", "b0", "b1", "a1", "b2", "b3", "a2", "a3"]


def test_a_projects_tier_moves_its_jobs_a_priority_class_and_the_user_goes_first(p):
    projects.change(p, "front", "user", tier=1)
    projects.change(p, "back", "user", tier=-1)
    lease(p, "a-high", state="waiting", project="a", prio="high", ram_gib=1)
    lease(p, "a-low", state="waiting", project="a", prio="low", ram_gib=1)
    lease(p, "back-normal", state="waiting", project="back", ram_gib=1)
    lease(p, "a-normal", state="waiting", project="a", ram_gib=1)
    lease(p, "front-normal", state="waiting", project="front", ram_gib=1)
    game = lease(p, "game", state="waiting", kind="game", project="user", ram_gib=1, vram=None,
                 scoped=False)
    with B.locked(p):
        B.update(p, game["id"], prio=B.USER)
    assert names_in_line(p) == ["game", "a-high", "front-normal", "a-normal", "back-normal",
                                "a-low"]


def test_a_project_on_hold_waits_and_holds_nobody_back(p, q):
    meminfo(q, 24)  # 14 GiB above the floor
    big = lease(p, "big", state="waiting", project="a", ram_gib=20)
    small = lease(p, "small", state="waiting", project="b", ram_gib=2)
    projects.change(p, "a", "user", hold="busy")
    why = reasons(p)
    assert why[big["id"]] == "project a is on hold (by user: busy)"
    assert why[small["id"]] is None
    projects.change(p, "a", "user", hold=None)
    why = reasons(p)
    assert why[big["id"]].startswith("RAM: needs 20 GiB")
    assert why[small["id"]] == "behind big, which waits for RAM"


# --- whose a job is: project, agent, note --------------------------------------------------------


def test_a_job_knows_its_project_and_agent(fake, q, p):
    show = 'echo "$CONTROLROOM_PROJECT ${CONTROLROOM_AGENT-none} $BROKER_LEASE"'
    out = broker("run", "--project", "proj", "--agent", "ann", "--note", "a note", "--",
                 "sh", "-c", show)
    assert out.returncode == 0 and out.stdout == "proj ann 000001-sh\n"
    row = history(p)[-1]
    assert (row["project"], row["agent"]) == ("proj", "ann")
    assert projects.read(p)["proj"]["color"] is not None  # the page's colour, from its first job
    out = broker("run", "--project", "proj", "--", "sh", "-c", show)
    assert out.returncode == 0 and out.stdout == "proj none 000002-sh\n"


def test_a_lease_carries_its_agent_and_note(fake, q, p):
    out = broker("lease", "--project", "proj", "--agent", "ann", "--note", "holding for a demo",
                 "--ttl-min", "1", "--ram-gib", "1", "--wait-s", "0")
    assert out.returncode == 0, out.stderr
    c = B.read_lease(p, out.stdout.strip())
    assert (c["project"], c["agent"], c["note"]) == ("proj", "ann", "holding for a demo")
    waiting = lease(p, "w", state="waiting", ram_gib=1, agent="ann", note="after the build")
    row = next(w for w in B.panel(p, [], A.gpu_reading())["waiting"] if w["id"] == waiting["id"])
    assert (row["project"], row["agent"], row["note"]) == ("t", "ann", "after the build")


def test_a_cards_lease_is_its_projects_and_agents(fake, p):
    """It declares the VRAM the card does (--vram-mib), else the card kind's 7000; it runs alone
    no more, but carries the old fields for the waiters still running the older code."""
    p.queue.mkdir()
    card = _card("00001-ann-x", "running", agent="ann", project="proj", min_free_mib=1500)
    held = B.claim_card(p, card)
    assert (held["kind"], held["project"], held["agent"], held["vram_mib"], held["gpu"],
            held["exclusive"], held["window"], held["cls"]) == (
        "card", "proj", "ann", 1500, True, False, False, None)
    s = B.panel(p, [card], A.gpu_reading())
    row = s["jobs"][0]
    assert (row["project"], row["agent"], row["card"], row["vram_mib"]) == (
        "proj", "ann", card["id"], 1500)
    assert "exclusive" not in row and "alone" not in B.format_job(row)
    other = _card("00002-ann-y", "running", agent="ann", project="proj")  # declares none
    assert B.claim_card(p, other)["vram_mib"] == config.kinds()["card"]["vram"] == 7000


# --- the page's controls and status --------------------------------------------------------------


def test_the_settings_change_all_together_or_not_at_all(fake, p):
    with pytest.raises(B.Refused, match="no such setting: render_max"):
        B.control(p, "settings", {"gpu_max_jobs": 3, "render_max": 2})
    with pytest.raises(B.Refused, match="gpu_max_jobs must be from 1 to 4: got 5"):
        B.control(p, "settings", {"vram_headroom_mib": 400, "gpu_max_jobs": 5})
    assert (B.settings(p)["gpu_max_jobs"], B.settings(p)["vram_headroom_mib"]) == (2, 500)
    assert B.control(p, "settings", {"gpu_max_jobs": 3, "vram_headroom_mib": 400}) == (
        "settings: gpu_max_jobs 3, vram_headroom_mib 400")
    assert (B.settings(p)["gpu_max_jobs"], B.settings(p)["vram_headroom_mib"]) == (3, 400)
    with pytest.raises(ValueError, match="no such broker control: 'brokerthaw'"):
        B.control(p, "brokerthaw", {"lease": "000001-x"})
    assert B.CONTROLS == ("room", "settings", "limit", "freeze", "thaw", "stop")


def test_status_shows_the_gpu_and_the_classes(fake, q, p):
    lease(p, "r1", kind="render", ram_gib=1, vram=None)
    lease(p, "s1", kind="suite", ram_gib=1, cpus=1, classed=True, slot=0, agent="ann")
    out = broker("status").stdout
    assert ("GPU   300 of 10240 MiB in use, 300 by other programs; 3900 held by GPU jobs (each the "
            "larger of its declared and its measured); at most 2 GPU jobs, 500 MiB "
            "headroom") in out
    assert "class suite: 1 of 1 slots taken by s1\n" in out
    assert "class small: 0 of 2 slots taken\n" in out
    assert "class editor: 0 of 1 slots taken\n" in out
    assert "t, VRAM 0 of 3900 MiB" in out and "t/ann, suite slot 0" in out
    s = json.loads(broker("status", "--json").stdout)
    assert s["gpu"] == {"total": 10240, "used": 300, "other": 300, "held": 3900, "error": None}
    assert [c["name"] for c in s["classes"]] == ["suite", "small", "editor"]
    assert s["settings"]["gpu_max_jobs"] == 2 and "render_max" not in s["settings"]
    (q / "gpu_fail").write_text("1")
    outdate_gpu_reading(p)  # status shares the state's reading while it is recent
    assert ("GPU   cannot be read: nvidia-smi failed: exit 9: NVIDIA-SMI has failed: a test says "
            "so") in broker("status").stdout


# --- one reading of the GPU for the whole state ------------------------------------------------


def outdate_gpu_reading(p: G.Paths) -> None:
    """Make the state's shared reading of the GPU (broker.shared_gpu_reading) too old for any look,
    as GPU_SHARE_S would: the next look runs the stand-in nvidia-smi."""
    path = p.broker / "gpu_reading.json"
    G.write_json(path, json.loads(path.read_text()) | {"at": 0})


def smi_calls(q: Path) -> int:
    """How often the stand-in nvidia-smi has run."""
    f = q / "smi_calls.txt"
    return len(f.read_text().splitlines()) if f.exists() else 0


def test_many_waiters_read_the_gpu_a_bounded_number_of_times(fake, q, p):
    """Every waiter looks each poll while a GPU job waits in the line, but they share the state's
    reading (broker.shared_gpu_reading): a dozen waiters polling every 0.05 s for 4 s run
    nvidia-smi about once per GPU_SHARE_S, not once per waiter and poll."""
    p.broker.mkdir()
    lease(p, "hog", ram_gib=1, cpus=30)  # every thread is promised: no CPU job starts
    gpu_txt(q, 9000, 10240)  # and no render fits
    began = time.time()
    procs = [start("run", "--kind", "render", "--name", f"r{i}", "--wait-s", "4", "--", "true")
             for i in range(2)]
    procs += [start("run", "--cpus", "4", "--ram-gib", "1", "--name", f"c{i}", "--wait-s", "4",
                    "--", "true") for i in range(10)]
    errs = [proc.communicate(timeout=TIMEOUT)[1] for proc in procs]
    took = time.time() - began
    assert [proc.returncode for proc in procs] == [B.EXIT_WAITED] * 12
    assert all("VRAM: needs 3900 MiB + 500 headroom" in err for err in errs[:2])
    assert all("CPU: 30 of 30 threads promised" in err for err in errs[2:])
    assert 1 <= smi_calls(q) <= took / B.GPU_SHARE_S + 2


def test_a_waiter_reuses_a_recent_reading_and_reads_an_old_one_again(fake, q, p, monkeypatch):
    """A look that admits no GPU job takes the state's reading while it is at most GPU_SHARE_S
    old; an older one, or one dated after now (the clock stepped back), is read again. A state
    with no broker yet keeps no reading."""
    B.recent_gpu_reading(p)
    assert smi_calls(q) == 1 and not p.broker.exists()
    p.broker.mkdir()
    first = B.recent_gpu_reading(p)
    assert smi_calls(q) == 2 and first["used"] == 300
    gpu_txt(q, 700, 10240)
    assert B.recent_gpu_reading(p) == first and smi_calls(q) == 2
    lease(p, "r", state="waiting", kind="render", ram_gib=1, vram=None)
    assert B.wait_for_room(p, lease(p, "c", state="waiting", ram_gib=1, cpus=0), 0, print)
    assert smi_calls(q) == 2  # a CPU job behind a GPU waiter started on the shared reading
    monkeypatch.setattr(B.time, "time", lambda: first["at"] + B.GPU_SHARE_S + 0.01)
    assert B.recent_gpu_reading(p)["used"] == 700 and smi_calls(q) == 3
    monkeypatch.setattr(B.time, "time", lambda: first["at"] - 3600)
    assert B.recent_gpu_reading(p)["at"] == first["at"] - 3600 and smi_calls(q) == 4


def test_a_gpu_job_starts_only_on_a_reading_of_its_own_pass(fake, q, p, monkeypatch):
    """The shared reading may be up to GPU_SHARE_S old, and the GPU may have filled since: a GPU
    job that it would let in is judged again on a reading taken during that pass, at once, and
    starts only if that one lets it in too."""
    p.broker.mkdir()
    B.recent_gpu_reading(p)  # 300 of 10240 used: a render fits
    gpu_txt(q, 9000, 10240)  # it no longer does
    r1 = lease(p, "r1", state="waiting", kind="render", ram_gib=1, vram=None)
    said: list[str] = []
    assert B.wait_for_room(p, r1, 0.3, said.append) is None
    assert smi_calls(q) == 2  # the shared reading, then the pass's own; later passes share it
    assert "VRAM: needs 3900 MiB + 500 headroom, 1240 of 10240 MiB free" in said[0]
    seen: list[dict] = []
    real = B._review
    monkeypatch.setattr(B, "_review", lambda p, extra, gpu: seen.append(gpu) or real(p, extra,
                                                                                      gpu))
    gpu_txt(q, 1000, 10240)  # room again, in a reading older than the next pass
    B.shared_gpu_reading(p, time.time())
    gpu_txt(q, 1200, 10240)
    r2 = lease(p, "r2", state="waiting", kind="render", ram_gib=1, vram=None)
    asked = time.time()
    held, fd = B.wait_for_room(p, r2, 5, print)
    assert held["state"] == "running" and fd is None
    assert [gpu["used"] for gpu in seen] == [1000, 1200] and seen[1]["at"] >= asked


def test_an_unreadable_gpu_is_shared_and_said_as_before(fake, q, p, monkeypatch):
    """A failing nvidia-smi, or none on PATH, gives the reading the old code gave every waiter:
    the GPU jobs wait with its error, the rest go on, and the waiters read it again only once it
    is GPU_SHARE_S old."""
    p.broker.mkdir()
    (q / "gpu_fail").write_text("1")
    ed = lease(p, "ed", state="waiting", kind="editor", ram_gib=1, vram=None)
    said: list[str] = []
    assert B.wait_for_room(p, ed, 0.3, said.append) is None
    error = "nvidia-smi failed: exit 9: NVIDIA-SMI has failed: a test says so"
    assert said[0].endswith(f"GPU: {error}") and smi_calls(q) == 1
    ed = lease(p, "ed2", state="waiting", kind="editor", ram_gib=1, vram=None)
    assert B.wait_for_room(p, lease(p, "c", state="waiting", ram_gib=1, cpus=1), 0, print)
    assert smi_calls(q) == 1  # behind a GPU waiter, on the shared reading of the failure
    empty = q / "nobin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    old = A.gpu_reading()
    assert old["error"].startswith("nvidia-smi failed: [Errno 2]")
    got = B.shared_gpu_reading(p, time.time())
    assert got["error"] == old["error"]
    assert reasons(p, got)[ed["id"]] == f"GPU: {old['error']}"
    assert B.recent_gpu_reading(p) == got


def test_the_dispatcher_shares_the_reading_and_a_card_starts_on_its_own(fake, q, p):
    """queue.measure: the dispatcher's look while a card is due shares the state's recent
    reading; the wrapper's, right before the card starts, is taken then."""
    p.queue.mkdir()
    p.broker.mkdir()
    B.recent_gpu_reading(p)
    assert G.measure(p, time.time() - B.GPU_SHARE_S)["used"] == 300 and smi_calls(q) == 1
    gpu_txt(q, 800, 10240)
    assert G.measure(p)["used"] == 800 and smi_calls(q) == 2
    assert G.published_gpu(p)["used"] == 800
