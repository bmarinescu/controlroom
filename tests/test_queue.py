"""The shared GPU job queue (bin/gpujob, src/controlroom/queue.py) and `controlroom resume`
(src/controlroom/resume.py) on a scratch state: run order, priority classes and bump, the user's
pause holding the queue, `pause` now or after the job, `interrupt` and `unpause` requeueing only
the job the pause stopped, mutual exclusion with a raw flock holder (and its detection as
legacy), cancel, the submitter's stop, dead and interrupted cards, the dispatcher running jobs
with no submitter alive and a job outliving its dispatcher, its restart into new code, a faked
reboot (CONTROLROOM_BOOT_ID) followed by `controlroom resume` requeueing a resumable and a
non-resumable job, a writer killed mid card-write, a card waiting for the VRAM it declares
(tests/conftest.py's stand-in nvidia-smi on PATH: no test reads the real GPU), an OOM crowded
out by other programs or early (its one automatic rerun), the config's job_env and checkpoint
globs, the hold hook (a broken one holds every card, never the dispatcher), lanes (cards for
rented hosts left to their workers, a remote job leaving this machine's GPU free, `gpujob lane`,
fair queuing kept apart for this machine's GPU and the rented hosts) and job ids given as bare
numbers.

Jobs are tiny Python processes that wait for a release file; nothing touches the GPU. The
dispatcher runs as a transient user unit (systemd-run --user), as it does for real; it exits when
idle, and the fixtures kill any dispatcher or job a failed test leaves. Each job runs in a real
scope of the scratch slice controlroomscratch.slice, under a stand-in /proc/meminfo with plenty
free (CONTROLROOM_MEMINFO; tests/test_broker.py covers the broker itself). tests/conftest.py makes
every test's state a scratch state under its tmp_path."""

import contextlib
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from controlroom import adapters as A
from controlroom import broker as B
from controlroom import config, projects
from controlroom import queue as G

ROOT = Path(__file__).resolve().parents[1]
GPUJOB = ROOT / "bin" / "gpujob"
# `controlroom resume`, as a python -c command line (cli's script)
RESUME = ["-c", "import sys; sys.path.insert(0, sys.argv[1]); from controlroom.resume import main; "
          "sys.exit(main(sys.argv[2:]))", str(ROOT / "src")]
TIMEOUT = 30.0

# The helper processes give up after 120 s each, so a test run killed mid-way (pytest gets
# SIGKILL and no teardown runs) leaves nothing behind for long: once they exit, the submitters
# return and the dispatchers idle out (worst case, a held lock then a job: about 4 minutes).

# A job: append its name to order.txt, record its environment, wait for go_<name>.
JOB = """
import json, os, sys, time, pathlib
d, n = pathlib.Path(sys.argv[1]), sys.argv[2]
with open(d / "order.txt", "a") as f:
    f.write(n + "\\n")
(d / f"env_{n}.json").write_text(json.dumps({
    "id": os.environ.get("GPUJOB_ID"), "agent": os.environ.get("CONTROLROOM_AGENT"),
    "project": os.environ.get("CONTROLROOM_PROJECT"),
    "pgid": os.getpgid(0), "pid": os.getpid(), "kept": os.environ.get("CR_TEST_KEPT"),
    "secret": os.environ.get("CR_TEST_TOKEN"), "nice": os.nice(0),
    "cpus": sorted(os.sched_getaffinity(0)),
    "job_env": os.environ.get("CR_TEST_JOB_ENV"), "lease": os.environ.get("BROKER_LEASE")}))
t0 = time.time()
while not (d / f"go_{n}").exists():
    if time.time() - t0 > 120:  # its test was killed mid-way: do not linger
        sys.exit(99)
    time.sleep(0.02)
"""

# A training-like job: record its extra arguments in <run_dir>/argv.jsonl, leave a resume
# checkpoint (resume/step_00000005/), print a step line, wait for go_<name>.
RUN = """
import json, sys, time, pathlib
d, n, run = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
(run / "resume" / "step_00000005").mkdir(parents=True, exist_ok=True)
with open(run / "argv.jsonl", "a") as f:
    f.write(json.dumps(sys.argv[4:]) + "\\n")
for name in ("state.eqx", "host.npz", "host.json"):
    (run / "resume" / "step_00000005" / name).write_text("s")
print(f"step 5 of {n}", flush=True)
t0 = time.time()
while not (d / f"go_{n}").exists():
    if time.time() - t0 > 120:  # its test was killed mid-way: do not linger
        sys.exit(99)
    time.sleep(0.02)
"""

# A legacy runner: take the GPU lock (<state>/locks/gpu.lock) directly, say so, hold it until
# go_legacy.
LEGACY = """
import fcntl, sys, time, pathlib
d = pathlib.Path(sys.argv[1])
(d / "state" / "locks").mkdir(parents=True, exist_ok=True)
f = open(d / "state" / "locks" / "gpu.lock", "a")
fcntl.flock(f, fcntl.LOCK_EX)
(d / "legacy_holds").write_text("1")
t0 = time.time()
while not (d / "go_legacy").exists() and time.time() - t0 < 120:
    time.sleep(0.02)
"""

# Rewrite a card (a new note and 2 MB of padding), stalling inside os.<where> until killed.
WRITER = """
import json, os, sys, time, pathlib
sys.path.insert(0, sys.argv[1])
from controlroom import queue as G
path, ready, where = pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), sys.argv[4]
card = json.loads(path.read_text())
def stall(*args):
    ready.write_text("1")
    time.sleep(60)
setattr(os, where, stall)
G.write_json(path, card | {"note": "v2", "pad": "x" * 2_000_000})
"""


@pytest.fixture(autouse=True)
def fake_memory(monkeypatch):
    """The machine's memory as this process's broker sees it: plenty free, whatever really is
    (the units read conftest's stand-in meminfo, which says the same)."""
    monkeypatch.setattr(B, "meminfo", lambda p: {"total": 63476, "available": 58593,
                                                 "swap_total": 68359, "swap_free": 68359})


def gpu(tmp: Path, used: int, total: int = 10240) -> None:
    """What the stand-in nvidia-smi reports from now on."""
    (tmp / "gpu.txt").write_text(f"{used}, {total}\n")


def smi_calls(tmp: Path) -> int:
    f = tmp / "smi_calls.txt"
    return len(f.read_text().splitlines()) if f.exists() else 0


@pytest.fixture
def q(tmp_path):
    """<tmp>: the state is <tmp>/state (made here, as a test writes a pause into it by hand;
    the queue makes the rest), and the jobs' run dirs go in <tmp>/runs."""
    (tmp_path / "state").mkdir()
    (tmp_path / "runs").mkdir()
    yield tmp_path
    power_cut(tmp_path)  # whatever a failed test left running


def env(tmp: Path, boot: str | None = None) -> dict:
    """The environment of a command a test runs: conftest's scratch state, short polls."""
    e = os.environ | {"CONTROLROOM_POLL": "0.05", "CONTROLROOM_IDLE_S": "0.5",
                      "CONTROLROOM_BROKER_POLL": "0.05", "CONTROLROOM_GUARD_IDLE_S": "0.5"}
    return e | {"CONTROLROOM_BOOT_ID": boot} if boot else e


def cli(tmp: Path, *args: str, boot: str | None = None, script: Path | list[str] = GPUJOB,
        stdin: str | None = None) -> subprocess.CompletedProcess:
    head = script if isinstance(script, list) else [str(script)]
    return subprocess.run([sys.executable, *head, *args], env=env(tmp, boot), cwd=tmp,
                          capture_output=True, text=True, timeout=TIMEOUT, input=stdin)


def submit(tmp: Path, name: str, *opts: str, boot: str | None = None,
           extra_env: dict | None = None) -> subprocess.Popen:
    cmd = [sys.executable, str(GPUJOB), "submit", "--agent", "test", "--name", name,
           "--est-min", "1", *opts, "--", sys.executable, "-c", JOB, str(tmp), name]
    proc = subprocess.Popen(cmd, env=env(tmp, boot) | (extra_env or {}), cwd=tmp,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    wait_for(lambda: card(tmp, name) is not None)  # the ticket is drawn: the order is fixed
    return proc


def submit_run(tmp: Path, name: str, *opts: str, boot: str) -> str:
    """Queue a RUN job detached; returns its id."""
    out = cli(tmp, "submit", "--agent", "test", "--name", name, "--est-min", "1",
              "--run-dir", f"runs/{name}", "--detach", *opts, "--",
              sys.executable, "-c", RUN, str(tmp), name, str(tmp / "runs" / name), boot=boot)
    assert out.returncode == 0, out.stdout + out.stderr
    return card(tmp, name)["id"]


def card(tmp: Path, name: str) -> dict | None:
    for c in G.cards(G.Paths(tmp / "state")):
        if c["name"] == name:
            return c
    return None


def status(tmp: Path, boot: str | None = None) -> dict:
    out = cli(tmp, "status", "--json", boot=boot)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def dispatcher(tmp: Path) -> dict:
    """The dispatcher's record ({} before the first dispatcher writes one)."""
    path = G.Paths(tmp / "state").dispatcher
    return json.loads(path.read_text()) if path.exists() else {"status": ""}


def wait_for(pred, timeout: float = TIMEOUT) -> None:
    end = time.time() + timeout
    while not pred():
        if time.time() > end:
            raise AssertionError("timed out waiting")
        time.sleep(0.02)


def ran(tmp: Path) -> list[str]:
    f = tmp / "order.txt"
    return f.read_text().split() if f.exists() else []


def state(tmp: Path, name: str) -> str:
    return card(tmp, name)["state"]


def release(tmp: Path, name: str, proc: subprocess.Popen, code: int = 0) -> None:
    (tmp / f"go_{name}").write_text("1")
    assert proc.wait(TIMEOUT) == code, proc.stdout.read()


def power_cut(tmp: Path) -> None:
    """What a reboot does to the queue's processes: every one of them (dispatchers, wrappers,
    jobs, submitters, the legacy holder: all carry this test's CONTROLROOM_STATE) gets SIGKILL,
    with no chance to write anything."""
    mark = f"CONTROLROOM_STATE={tmp / 'state'}".encode()
    while True:
        hit = []
        for d in Path("/proc").iterdir():
            if d.name.isdigit() and int(d.name) != os.getpid():
                try:
                    if mark in (d / "environ").read_bytes().split(b"\0"):
                        hit.append(int(d.name))
                except (PermissionError, FileNotFoundError, ProcessLookupError):
                    continue
        if not hit:
            break
        for pid in hit:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        time.sleep(0.05)
    assert not G.dispatcher_running(G.Paths(tmp / "state"))


def test_jobs_run_in_submission_order_with_the_job_environment(q):
    a = submit(q, "a", extra_env={"CR_TEST_KEPT": "yes", "CR_TEST_TOKEN": "hush"})
    wait_for(lambda: ran(q) == ["a"])
    wrapper = card(q, "a")["pid"]  # a fork of the dispatcher, named apart from it
    assert Path(f"/proc/{wrapper}/comm").read_text() == "gpujob-wrapper\n"
    b = submit(q, "b")
    c = submit(q, "c")
    s = status(q)
    assert [r["name"] for r in s["running"]] == ["a"]
    assert [w["name"] for w in s["waiting"]] == ["b", "c"]
    assert s["queued_min"] == 2 and s["holding"] == f"running job {card(q, 'a')['id']}"
    assert "env" not in s["running"][0] and "env" not in s["waiting"][0]
    release(q, "a", a)
    wait_for(lambda: ran(q) == ["a", "b"])
    time.sleep(0.3)
    assert ran(q) == ["a", "b"] and state(q, "c") == "waiting"  # one job at a time
    release(q, "b", b)
    wait_for(lambda: ran(q) == ["a", "b", "c"])
    release(q, "c", c)
    ca = card(q, "a")
    assert ca["state"] == "done" and ca["exit_code"] == 0 and ca["ended"] >= ca["started"]
    assert ca["boot_id"] == G.boot_id()
    e = json.loads((q / "env_a.json").read_text())
    # the job runs in the wrapper's process group: the card's pid and pgid are the wrapper's
    assert e["id"] == ca["id"] and e["pgid"] == ca["pgid"] == ca["pid"]
    assert e["agent"] == "test" and re.fullmatch(r"\d{6}-" + re.escape(ca["id"]), e["lease"])
    assert e["kept"] == "yes" and e["secret"] is None
    assert "CR_TEST_TOKEN" in ca["env_dropped"]
    assert "attempt 1 start" in Path(ca["log"]).read_text()
    # the dispatcher unit runs at Nice=0, whatever the submitter's niceness (tests run at 15)
    assert e["nice"] == 0 and " nice 0: " in Path(ca["log"]).read_text()
    queue = q / "state" / "queue"
    assert not [f for f in queue.iterdir() if f.name.endswith(".tmp")]  # nothing left behind
    assert (queue / f"{ca['id']}.json").stat().st_mode & 0o777 == 0o600  # it holds the env


def test_a_job_runs_at_the_nice_and_on_the_cpus_the_config_gives_the_card_kind(q):
    """broker.job_setup, as `broker run` applies a kind's: the job's command gets them; the
    wrapper keeps its own niceness."""
    (q / "config.json").write_text(json.dumps({"kinds": {"card": {"nice": 7, "affinity": "0"}}}))
    a = submit(q, "a")
    wait_for(lambda: ran(q) == ["a"])
    release(q, "a", a)
    e = json.loads((q / "env_a.json").read_text())
    assert e["nice"] == 7 and e["cpus"] == [0], e
    ca = card(q, "a")
    assert ca["state"] == "done" and " nice 0: " in Path(ca["log"]).read_text()


def test_a_jobs_environment_has_the_configs_job_env_unless_its_card_sets_it(q):
    (q / "config.json").write_text(json.dumps({"job_env": {"CR_TEST_JOB_ENV": "the config's"}}))
    a = submit(q, "a")
    wait_for(lambda: ran(q) == ["a"])
    release(q, "a", a)
    b = submit(q, "b", extra_env={"CR_TEST_JOB_ENV": "the submitter's"})
    wait_for(lambda: ran(q) == ["a", "b"])
    release(q, "b", b)
    e_a, e_b = (json.loads((q / f"env_{n}.json").read_text()) for n in ("a", "b"))
    assert e_a["job_env"] == "the config's" and e_b["job_env"] == "the submitter's"
    assert "CR_TEST_JOB_ENV" not in card(q, "a")["env"]  # added at the start, not on the card


def test_a_job_knows_its_project_and_agent_and_gets_its_projects_env(q):
    (q / "config.json").write_text(json.dumps(
        {"project_env": {"films": {"CR_TEST_JOB_ENV": "the project's"}}}))
    a = submit(q, "a")  # submitted outside every known project's directory: "other"
    wait_for(lambda: ran(q) == ["a"])
    release(q, "a", a)
    b = submit(q, "b", "--project", "films")
    wait_for(lambda: ran(q) == ["a", "b"])
    release(q, "b", b)
    e_a, e_b = (json.loads((q / f"env_{n}.json").read_text()) for n in ("a", "b"))
    assert (e_a["project"], e_a["agent"], e_a["job_env"]) == ("other", "test", None)
    assert (e_b["project"], e_b["agent"], e_b["job_env"]) == ("films", "test", "the project's")
    assert card(q, "b")["project"] == "films"
    assert {"other", "films"} <= set(projects.read(G.Paths(q / "state")))  # each has its colour


def test_submit_and_note_take_the_agent_and_project_from_the_environment(q):
    (q / "state" / "paused_user.txt").write_text("user: hold while the cards are checked\n")
    e = env(q) | {"CONTROLROOM_AGENT": "envagent", "CONTROLROOM_PROJECT": "envproj"}
    out = subprocess.run([sys.executable, str(GPUJOB), "submit", "--name", "x", "--est-min", "1",
                          "--detach", "--", "true"], env=e, cwd=q, capture_output=True,
                         text=True, timeout=TIMEOUT)
    assert out.returncode == 0, out.stdout + out.stderr
    assert (card(q, "x")["project"], card(q, "x")["agent"]) == ("envproj", "envagent")
    out = subprocess.run([sys.executable, str(GPUJOB), "note", "--project", "mine", "on it"],
                         env=e, cwd=q, capture_output=True, text=True, timeout=TIMEOUT)
    assert out.returncode == 0, out.stdout + out.stderr
    rows = status(q)["notes"]
    assert [(n["project"], n["agent"], n["text"]) for n in rows] == [("mine", "envagent", "on it")]
    nobody = cli(q, "submit", "--name", "y", "--est-min", "1", "--detach", "--", "true")
    assert nobody.returncode == 2 and "$CONTROLROOM_AGENT" in nobody.stderr, nobody.stderr
    assert cli(q, "note", "anonymous").returncode == 2
    assert card(q, "y") is None
    assert cli(q, "cancel", card(q, "x")["id"]).returncode == 0


def test_notes_are_kept_by_project_and_agent(tmp_path, monkeypatch):
    p = G.Paths(tmp_path / "state")
    G.note(p, "a", "training run 3", project="one")
    G.note(p, "a", "reviewing", project="two")
    G.note(p, "a", "run 3 done", project="one")
    monkeypatch.setenv("CONTROLROOM_PROJECT", "three")
    G.note(p, "b", "from the environment")
    s = G.snapshot(p)
    assert [(n["project"], n["agent"], n["text"]) for n in s["notes"]] == [
        ("three", "b", "from the environment"), ("one", "a", "run 3 done"),
        ("two", "a", "reviewing")]  # the latest per project and agent, newest first
    assert sorted(f.name for f in p.notes.iterdir()) == ["a@one.json", "a@two.json",
                                                         "b@three.json"]
    history = [json.loads(line) for line in (p.queue / "notes.jsonl").read_text().splitlines()]
    assert [(h["project"], h["text"]) for h in history] == [
        ("one", "training run 3"), ("two", "reviewing"), ("one", "run 3 done"),
        ("three", "from the environment")]
    assert {"one", "two", "three"} <= set(projects.read(p))
    assert "note one/a (" in G.format_status(s) and "note three/b (" in G.format_status(s)
    with pytest.raises(ValueError):
        G.note(p, "a", "no such project name", project="../up")


def test_prune_trims_the_oldest_files_to_80_percent_and_skips_a_missing_directory(tmp_path):
    cache = tmp_path / "cache"
    (cache / "sub").mkdir(parents=True)
    now = time.time()
    for i in range(10):  # 1 MiB each, f0 the oldest; half of them one level down
        f = cache / ("sub" if i % 2 else "") / f"f{i}"
        f.write_bytes(b"x" * 2**20)
        os.utime(f, (now - 100 + i, now - 100 + i))
    outside = tmp_path / "big"
    outside.write_bytes(b"x" * 4 * 2**20)
    os.utime(outside, (now - 1000, now - 1000))
    (cache / "link").symlink_to(outside)  # a link is not the directory's to count or delete
    entries = [{"path": str(cache), "max_gib": 8 / 1024},
               {"path": str(tmp_path / "missing"), "max_gib": 1}]
    assert G.prune(entries) == [(cache, 4, 6 * 2**20)]  # 10 MiB past 8: down to 6.4 at most
    left = sorted(f.name for f in cache.rglob("f*"))
    assert left == ["f4", "f5", "f6", "f7", "f8", "f9"]
    assert (cache / "link").is_symlink() and outside.stat().st_size == 4 * 2**20
    assert G.prune(entries) == []  # under its limit: nothing to do


def test_the_dispatcher_prunes_the_configs_directories_after_each_card(q):
    cache = q / "cache"
    cache.mkdir()
    for i in range(4):
        f = cache / f"entry{i}"
        f.write_bytes(b"x" * 2**20)
        os.utime(f, (time.time() - 100 + i, time.time() - 100 + i))
    (q / "config.json").write_text(json.dumps({"prune": [
        {"path": str(cache), "max_gib": 3 / 1024}, {"path": str(q / "nowhere"), "max_gib": 1}]}))
    a = submit(q, "a")
    wait_for(lambda: ran(q) == ["a"])
    assert len(list(cache.iterdir())) == 4  # not while a card runs
    release(q, "a", a)
    wait_for(lambda: "pruned" in dispatch_log(q))
    assert sorted(f.name for f in cache.iterdir()) == ["entry2", "entry3"]
    assert f"pruned 2 files from {cache}: 0.00 GiB left" in dispatch_log(q)


def test_a_broken_config_holds_new_starts_and_the_dispatcher_waits_it_out(q):
    """Each version of the config is written whole (G.write_atomic): a dispatcher reading it while
    write_text has truncated it would see an empty file, a third trouble of its own."""
    cfg = q / "config.json"
    a = submit(q, "a")
    wait_for(lambda: ran(q) == ["a"])
    b = submit(q, "b")
    G.write_atomic(cfg, b'{"job_env": ')  # the save of a half-written config, while a runs
    release(q, "a", a)  # a runs on to its end
    trouble = f"the config {cfg} cannot be used: JSONDecodeError: "
    wait_for(lambda: (dispatcher(q).get("trouble") or "").startswith(trouble))
    time.sleep(0.5)  # ten rounds of the dispatcher: none starts b, none says it again
    assert ran(q) == ["a"] and state(q, "b") == "waiting"
    assert dispatch_log(q).count("nothing new starts until it is fixed") == 1
    s = status(q)
    assert s["next"] is None and s["holding"].startswith(trouble)
    assert s["dispatcher"]["trouble"].startswith(trouble)
    G.write_atomic(cfg, json.dumps({"kinds": {"card": {"no_such_field": 1}}}).encode())  # still bad
    wait_for(lambda: "no_such_field" in (dispatcher(q).get("trouble") or ""))
    assert dispatch_log(q).count("nothing new starts until it is fixed") == 2
    G.write_atomic(cfg, json.dumps({}).encode())
    wait_for(lambda: ran(q) == ["a", "b"])
    assert "the config is usable again" in dispatch_log(q) and dispatcher(q)["trouble"] is None
    release(q, "b", b)


def test_priority_classes_and_bump_set_the_order(q):
    a = submit(q, "a")
    wait_for(lambda: ran(q) == ["a"])
    b = submit(q, "b")
    c = submit(q, "c")
    d = submit(q, "d", "--prio", "2")
    assert [w["name"] for w in status(q)["waiting"]] == ["d", "b", "c"]
    out = cli(q, "bump", card(q, "c")["id"])
    assert out.returncode == 0, out.stderr
    assert [w["name"] for w in status(q)["waiting"]] == ["c", "d", "b"]
    release(q, "a", a)
    for name, proc in (("c", c), ("d", d), ("b", b)):
        wait_for(lambda name=name: ran(q)[-1] == name)
        release(q, name, proc)
    assert ran(q) == ["a", "c", "d", "b"]


def _queue(p: G.Paths, agent: str, est: float, n: int = 1, prio: int = 1,
           lane: str | None = None, project: str = "p") -> list[str]:
    """Queue n cards of `agent` in `project` as submit does (the pools' usages brought up to
    date), with no dispatcher."""
    ids = []
    for _ in range(n):
        with G.locked(p):
            t = G.next_ticket(p)
            c = _card(f"{t:05d}-{agent}-{t}", "waiting", project=project, agent=agent,
                      name=f"{agent}{t}", ticket=t, order=t, est_min=est, prio=prio, lane=lane)
            G.write_json(G.card_path(p, c["id"]), c)
            G._fair_sync(p)
        ids.append(c["id"])
    return ids


def _start(p: G.Paths, job: str | None = None, host: str | None = None,
           at: float = 0.0) -> dict:
    """Start card `job` (by default the one that is due) as the wrapper does, or with `host` as
    a rented host's runner does; on a clock in minutes, at minute `at`."""
    with G.locked(p):
        job = job or G.waiting_order(p, G.cards(p))[0]["id"]
        card = G.update(p, job, state="running", started=at * 60, host=host)
        G._fair_started(p, card)
    return card


def _stop(p: G.Paths, card: dict, minutes: float | None = None, state: str = "done") -> dict:
    """End a running card after `minutes` (its estimate by default), as the wrapper does."""
    with G.locked(p):
        ended = card["started"] + 60.0 * (card["est_min"] if minutes is None else minutes)
        card = G.update(p, card["id"], state=state, ended=ended,
                        exit_code=0 if state == "done" else None)
        G._fair_stopped(p, card, ended)
    return card


def _next_ids(p: G.Paths, n: int) -> list[str]:
    return [c["id"] for c in G.waiting_order(p, G.cards(p))][:n]


def _usage(p: G.Paths, which: str = "local") -> tuple[dict, dict]:
    """fair.json's usages of pool `which`: (by project, by project and agent)."""
    entry = G.read_fair(p)[which]
    return entry["projects"], entry["agents"]


EMPTY_POOL = {"projects": {}, "agents": {}, "active": {}}


def test_fair_queuing_one_card_after_a_burst_runs_second(tmp_path):
    p = G.Paths(tmp_path / "state")
    a = _queue(p, "a", 30, n=5)
    b = _queue(p, "b", 30)
    assert _next_ids(p, 3) == [a[0], b[0], a[1]]
    # the same when a's first card is already running as b's card comes in: b is raised to a's
    # usage less the estimate a's running card was charged at its start, not to all of it
    p2 = G.Paths(tmp_path / "state2")
    a = _queue(p2, "a", 30, n=5)
    first = _start(p2)
    assert first["id"] == a[0]
    b = _queue(p2, "b", 90)  # long or short, it is next
    assert _usage(p2)[1] == {"p": {"a": 30.0, "b": 0.0}}
    assert _next_ids(p2, 2) == [b[0], a[1]]
    # and a's next card after its first one does not jump ahead again
    _stop(p2, first)
    assert _next_ids(p2, 2) == [b[0], a[1]]


def test_fair_queuing_shares_gpu_time_across_short_and_long_cards(tmp_path):
    p = G.Paths(tmp_path / "state")
    _queue(p, "long", 30, n=10)
    _queue(p, "short", 4, n=80)
    used = {"long": 0.0, "short": 0.0}
    while sum(used.values()) < 300:
        card = _start(p)
        _stop(p, card)
        used[card["agent"]] += card["est_min"]
        assert abs(used["long"] - used["short"]) <= 30  # never more than one long card apart


def test_fair_queuing_an_agent_back_from_idle_banks_no_credit(tmp_path):
    p = G.Paths(tmp_path / "state")
    _queue(p, "a", 10, n=10)
    _queue(p, "b", 10, n=10)
    for _ in range(8):
        _stop(p, _start(p))
    c = _queue(p, "c", 10, n=5)
    assert _usage(p)[1] == {"p": {"a": 40.0, "b": 40.0, "c": 40.0}}  # level with the least
    upcoming = _next_ids(p, 6)
    assert c[0] in upcoming[:3]  # it starts level with the others: no wait for its turn
    assert sum(i in c for i in upcoming) == 2  # but takes one turn in three, not five in a row


def test_fair_queuing_corrects_estimates_and_cancels(tmp_path):
    p = G.Paths(tmp_path / "state")
    b = _queue(p, "b", 30, n=2)
    a = _queue(p, "a", 30, n=3)
    assert _next_ids(p, 4) == [b[0], a[0], b[1], a[1]]
    _stop(p, _start(p))  # b's first, as estimated
    _stop(p, _start(p), minutes=5)  # a's first ran 5 minutes, not 30
    assert _usage(p)[1] == {"p": {"a": 5.0, "b": 30.0}}
    assert _next_ids(p, 2) == [a[1], b[1]]  # so a's next moves up 25 minutes
    G.cancel(p, a[1], kill=False)  # a waiting card was never charged: nothing to give back
    assert _usage(p)[1] == {"p": {"a": 5.0, "b": 30.0}}
    assert _next_ids(p, 2) == [a[2], b[1]]


def test_fair_queuing_an_idle_pool_starts_over_and_a_bumped_card_is_charged(tmp_path):
    p = G.Paths(tmp_path / "state")
    _queue(p, "a", 50, n=3)
    for _ in range(3):
        _stop(p, _start(p))
    assert G.read_fair(p)["local"] == EMPTY_POOL  # nothing waits or runs: the usages go
    b = _queue(p, "b", 10)  # the pool was idle: no debt for a, no credit for b
    a = _queue(p, "a", 10)
    assert _usage(p) == ({"p": 0.0}, {"p": {"a": 0.0, "b": 0.0}})
    later = _queue(p, "a", 10, n=2)
    G.bump(p, later[1])
    assert _next_ids(p, 3) == [later[1], b[0], a[0]]  # out of turn, but on a's account
    card = _start(p)
    assert card["id"] == later[1] and _usage(p)[1] == {"p": {"a": 10.0, "b": 0.0}}
    assert _next_ids(p, 2) == [b[0], a[0]]


def test_fair_queuing_puts_a_requeued_card_first_among_its_agents(tmp_path):
    p = G.Paths(tmp_path / "state")
    a = _queue(p, "a", 20, n=3)
    b = _queue(p, "b", 20, n=3)
    card = _start(p, a[1])  # a[0] did not fit the GPU (pick passed it over): a[1] started
    _stop(p, card, minutes=5, state="interrupted")  # it died after 5 minutes of its 20
    assert _usage(p)[1] == {"p": {"a": 5.0, "b": 0.0}}
    G.requeue(p, a[1])
    # b is the least served; then a's rerun goes before a's older card
    assert _next_ids(p, 6) == [b[0], a[1], b[1], a[0], b[2], a[2]]


def test_fair_queuing_gives_projects_gpu_minutes_by_their_weights(tmp_path):
    p = G.Paths(tmp_path / "state")
    projects.change(p, "heavy", by="test", weight=2)
    _queue(p, "x", 30, n=25, project="light")  # long cards for the light one, short for the
    _queue(p, "y", 10, n=140, project="heavy")  # heavy one: the shares are minutes, not turns
    used = {"light": 0.0, "heavy": 0.0}
    while sum(used.values()) < 1800:
        card = _start(p)
        _stop(p, card)
        used[card["project"]] += card["est_min"]
        assert abs(used["heavy"] / 2 - used["light"]) <= 30  # within a card of 1:2
    assert used == {"light": 600.0, "heavy": 1200.0}
    assert _usage(p)[0] == {"light": 600.0, "heavy": 600.0}  # a usage is minutes / weight


def test_an_agent_flooding_its_project_does_not_starve_the_projects_other_agent(tmp_path):
    p = G.Paths(tmp_path / "state")
    flood = _queue(p, "flood", 10, n=30, project="one")
    other = _queue(p, "other", 10, n=3, project="one")
    rival = _queue(p, "rival", 10, n=30, project="two")
    # the projects take turns, and within "one" its agents do: the flood takes a quarter
    assert _next_ids(p, 8) == [flood[0], rival[0], other[0], rival[1],
                               flood[1], rival[2], other[1], rival[3]]


def test_fair_queuing_a_newcomer_project_banks_no_credit(tmp_path):
    p = G.Paths(tmp_path / "state")
    _queue(p, "a", 10, n=10, project="one")
    _queue(p, "b", 10, n=10, project="two")
    for _ in range(8):
        _stop(p, _start(p))
    assert _usage(p)[0] == {"one": 40.0, "two": 40.0}
    new = _queue(p, "c", 10, n=5, project="three")
    assert _usage(p)[0] == {"one": 40.0, "two": 40.0, "three": 40.0}  # no 40 minutes ahead
    upcoming = _next_ids(p, 6)
    assert new[0] in upcoming[:3] and sum(i in new for i in upcoming) == 2


def test_fair_queuing_starts_over_when_its_pool_empties_and_each_pool_on_its_own(tmp_path):
    p = G.Paths(tmp_path / "state")
    _queue(p, "a", 60, project="one")
    _queue(p, "b", 30, project="two", lane="remote")
    _stop(p, _start(p))  # one's hour: then nothing waits or runs in this machine's pool
    assert G.read_fair(p)["local"] == EMPTY_POOL
    assert G.read_fair(p)["remote"]["active"] == {"two": ["b"]}  # the rented hosts' is not idle
    late = _queue(p, "b", 30, project="two")
    first = _queue(p, "a", 30, project="one")
    assert _usage(p) == ({"one": 0.0, "two": 0.0}, {"one": {"a": 0.0}, "two": {"b": 0.0}})
    assert _next_ids(p, 2) == [late[0], first[0]]  # level: the earlier ticket goes first


def test_a_projects_tier_moves_its_cards_a_class_and_bumps_go_first_in_theirs(tmp_path):
    p = G.Paths(tmp_path / "state")
    norm = _queue(p, "a", 10, n=2, project="normal")
    back = _queue(p, "b", 10, n=2, project="back")
    front = _queue(p, "c", 10, n=2, project="front")
    urgent = _queue(p, "d", 10, prio=2, project="back")
    projects.change(p, "front", by="test", tier=1)  # read at the next pick
    projects.change(p, "back", by="test", tier=-1)
    assert _next_ids(p, 7) == [*front, norm[0], urgent[0], norm[1], *back]
    s = G.snapshot(p)
    assert [w["eff_prio"] for w in s["waiting"]] == [2, 2, 1, 1, 1, 0, 0]
    assert "(class 2)" in G.format_status(s) and "(class 0)" in G.format_status(s)
    # a bump raises the card to the head's class (within prio 0-2: a background card one below
    # it) and puts it first in that class, the oldest bump first
    assert G.bump(p, norm[1])["prio"] == 2
    assert G.bump(p, back[1])["prio"] == 2
    assert G.bump(p, norm[0])["prio"] == 2
    assert _next_ids(p, 7) == [norm[1], norm[0], *front, back[1], urgent[0], back[0]]


def test_a_held_projects_cards_are_passed_over_and_come_last_until_its_release(tmp_path):
    p = G.Paths(tmp_path / "state")
    mine = _queue(p, "a", 10, n=3, project="held")
    other = _queue(p, "b", 10, n=4, project="free")
    projects.change(p, "held", by="user", hold="a film tonight")
    why = "project held is on hold (by user: a film tonight)"
    assert _next_ids(p, 7) == [*other, *mine]
    s = G.snapshot(p)
    assert [w["project_hold"] for w in s["waiting"]] == [None] * 4 + [why] * 3
    assert why in G.format_status(s)
    ok = {"used": 300, "total": 10240, "processes": [], "at": time.time()}
    assert G.pick(p, G.cards(p), ok)[0]["id"] == other[0]
    _stop(p, _start(p))
    _stop(p, _start(p))  # free's first two run meanwhile; held's are not charged a minute
    with G.locked(p):
        G.update(p, other[2], on_hold=True)
        G.update(p, other[3], on_hold=True)  # with only the held project's cards left ...
    assert G.pick(p, G.cards(p), ok) == (None, f"{mine[0]} waits: {why}")  # ... none starts
    with G.locked(p):
        G.update(p, other[2], on_hold=False)
        G.update(p, other[3], on_hold=False)
        G._fair_sync(p)
    projects.change(p, "held", by="user", hold=None)
    # back level with free's 20 minutes: no credit for the spell on hold
    assert _next_ids(p, 4) == [mine[0], other[2], mine[1], other[3]]
    with G.locked(p):
        G._fair_sync(p)
    assert _usage(p)[0] == {"held": 20.0, "free": 20.0}
    assert G.pick(p, G.cards(p), ok)[0]["id"] == mine[0]


def test_a_start_charges_the_estimate_and_the_stop_books_the_minutes_run(tmp_path):
    p = G.Paths(tmp_path / "state")
    projects.change(p, "half", by="test", weight=0.5)
    _queue(p, "a", 30, project="half")
    whole = _queue(p, "b", 30, n=2, project="whole")
    _queue(p, "b", 30, project="whole", lane="remote")
    card = _start(p)  # half's card: its estimate, the project's divided by its weight
    assert _usage(p) == ({"half": 60.0, "whole": 0.0}, {"half": {"a": 30.0}, "whole": {"b": 0.0}})
    _stop(p, card, minutes=45)  # it ran 45 minutes, not 30
    assert _usage(p) == ({"half": 90.0, "whole": 0.0}, {"half": {"a": 45.0}, "whole": {"b": 0.0}})
    card = _start(p, whole[0], host="cloud1")  # a rented host (a worker with --any) takes it:
    assert _usage(p, "remote") == ({"whole": 30.0}, {"whole": {"b": 30.0}})  # charged there
    assert _usage(p)[1]["whole"] == {"b": 0.0}  # and not here
    _stop(p, card, minutes=10)
    assert _usage(p, "remote") == ({"whole": 10.0}, {"whole": {"b": 10.0}})


def test_one_agents_burst_does_not_hold_the_queue_and_bumps_go_first_oldest_first(q):
    (q / "state" / "paused_user.txt").write_text("user: hold while the order is checked\n")
    for agent, name in [("a", "a1"), ("a", "a2"), ("a", "a3"), ("b", "b1"), ("c", "c1")]:
        out = cli(q, "submit", "--agent", agent, "--name", name, "--est-min", "1", "--detach",
                  "--", sys.executable, "-c", "pass")
        assert out.returncode == 0, out.stdout + out.stderr

    def order():
        return [c["name"] for c in status(q)["waiting"]]

    assert order() == ["a1", "b1", "c1", "a2", "a3"]
    assert cli(q, "bump", card(q, "a3")["id"]).returncode == 0
    assert order() == ["a3", "b1", "c1", "a1", "a2"]  # a3 runs on a's account
    assert cli(q, "bump", card(q, "c1")["id"]).returncode == 0
    assert order() == ["a3", "c1", "b1", "a1", "a2"]


def test_hold_and_release(q):
    a = submit(q, "a")
    wait_for(lambda: ran(q) == ["a"])
    b = submit(q, "b")
    c = submit(q, "c")
    idb = card(q, "b")["id"]
    out = cli(q, "hold", idb)
    assert out.returncode == 0 and "on hold since" in out.stdout, out.stdout + out.stderr
    s = status(q)
    assert [w["name"] for w in s["waiting"]] == ["c"] and [h["name"] for h in s["held"]] == ["b"]
    assert any(" held:hold " in ln for ln in cli(q, "list").stdout.splitlines())
    refused = cli(q, "bump", idb)
    assert refused.returncode != 0 and "release it first" in refused.stderr
    release(q, "a", a)
    wait_for(lambda: ran(q) == ["a", "c"])  # b keeps waiting on hold; c goes past it
    release(q, "c", c)
    time.sleep(0.3)
    assert ran(q) == ["a", "c"] and state(q, "b") == "waiting"
    out = cli(q, "release", idb)
    assert out.returncode == 0 and "released" in out.stdout, out.stdout + out.stderr
    wait_for(lambda: ran(q) == ["a", "c", "b"])
    release(q, "b", b)


def test_the_users_pause_holds_the_queue_until_it_is_lifted(q):
    a = submit(q, "a")
    wait_for(lambda: ran(q) == ["a"])
    b = submit(q, "b")
    pause = q / "state" / "paused_user.txt"
    pause.write_text("user: stop for the night\n")
    release(q, "a", a)  # the running job finishes: nothing after it starts
    wait_for(lambda: (status(q)["holding"] or "").startswith("paused: user: stop"))
    c = submit(q, "c", "--detach")
    assert c.wait(TIMEOUT) == 0  # detached: back at once, the job stays queued
    time.sleep(0.3)
    assert ran(q) == ["a"] and state(q, "b") == state(q, "c") == "waiting"
    assert "holding: paused" in dispatcher(q)["status"]
    pause.unlink()
    wait_for(lambda: ran(q) == ["a", "b"])
    release(q, "b", b)
    wait_for(lambda: ran(q) == ["a", "b", "c"])
    (q / "go_c").write_text("1")
    wait_for(lambda: state(q, "c") == "done")


def test_mutual_exclusion_with_a_raw_flock_holder(q):
    holder = subprocess.Popen([sys.executable, "-c", LEGACY, str(q)], env=env(q))
    wait_for(lambda: (q / "legacy_holds").exists())
    a = submit(q, "a")
    wait_for(lambda: dispatcher(q)["status"].startswith("waiting for the GPU lock"))
    time.sleep(0.3)
    assert ran(q) == []  # the queue's turn is not enough: the lock is taken
    legacy = status(q)["legacy"]
    assert [(u["pid"], u["role"]) for u in legacy] == [(holder.pid, "holder")]
    (q / "go_legacy").write_text("1")
    assert holder.wait(TIMEOUT) == 0
    wait_for(lambda: ran(q) == ["a"])
    with open(q / "state" / "locks" / "gpu.lock", "a") as f, pytest.raises(BlockingIOError):
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)  # the running job holds it
    assert status(q)["legacy"] == []  # the dispatcher, wrapper and job are the queue's
    release(q, "a", a)
    wait_for(lambda: not G.dispatcher_running(G.Paths(q / "state")))
    with open(q / "state" / "locks" / "gpu.lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)  # free once the job ends


def test_cancel_waiting_and_running_jobs(q):
    a = submit(q, "a")
    wait_for(lambda: ran(q) == ["a"])
    b = submit(q, "b")
    out = cli(q, "cancel", card(q, "b")["id"])
    assert out.returncode == 0, out.stderr
    assert b.wait(TIMEOUT) == G.EXIT_CANCELLED and state(q, "b") == "cancelled"
    ida = card(q, "a")["id"]
    refused = cli(q, "cancel", ida)
    assert refused.returncode != 0 and "--kill" in refused.stderr
    assert cli(q, "cancel", ida, "--kill").returncode == 0
    assert a.wait(TIMEOUT) == 128 + signal.SIGTERM
    ca = card(q, "a")
    assert ca["state"] == "cancelled" and ca["exit_code"] == 128 + signal.SIGTERM
    assert G.proc_start(ca["pid"]) is None
    assert ran(q) == ["a"]


def test_ctrl_c_to_a_submitter_takes_its_job_down(q):
    a = submit(q, "a")
    wait_for(lambda: ran(q) == ["a"])
    job = json.loads((q / "env_a.json").read_text())["pid"]
    a.send_signal(signal.SIGINT)
    assert a.wait(TIMEOUT) == 128 + signal.SIGINT
    ca = card(q, "a")
    assert ca["state"] == "cancelled" and "its submitter got SIGINT" in ca["note"]
    wait_for(lambda: G.proc_start(job) is None and G.proc_start(ca["pid"]) is None)


def test_sigterm_or_sighup_to_a_submitter_leaves_its_job_to_the_queue(q):
    a = submit(q, "a")  # a shutdown or a logout SIGTERMs the submitter: the job runs on
    wait_for(lambda: ran(q) == ["a"])
    a.send_signal(signal.SIGTERM)
    assert a.wait(TIMEOUT) == 128 + signal.SIGTERM and "leaving" in a.stdout.read()
    assert state(q, "a") == "running"
    nohup = subprocess.Popen(  # `nohup gpujob submit ... &`: SIGHUP stays ignored
        [sys.executable, str(GPUJOB), "submit", "--agent", "test", "--name", "b", "--est-min",
         "1", "--", sys.executable, "-c", JOB, str(q), "b"], env=env(q), cwd=q,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN))
    wait_for(lambda: card(q, "b") is not None)
    c = submit(q, "c")
    nohup.send_signal(signal.SIGHUP)
    c.send_signal(signal.SIGHUP)  # a closed terminal
    assert c.wait(TIMEOUT) == 128 + signal.SIGHUP
    assert state(q, "c") == "waiting" and nohup.poll() is None
    (q / "go_a").write_text("1")
    wait_for(lambda: ran(q) == ["a", "b"])
    release(q, "b", nohup)  # the nohup'd submitter still waits for its job
    wait_for(lambda: ran(q) == ["a", "b", "c"])  # c belongs to the queue now
    (q / "go_c").write_text("1")
    wait_for(lambda: state(q, "c") == "done")
    assert [state(q, n) for n in "ab"] == ["done", "done"]


# A submit whose dispatcher start (systemd-run) is slow: signals can land in that window.
SLOW_SUBMIT = """
import sys, time, pathlib
sys.path.insert(0, sys.argv[1])
from controlroom import queue as G
d = pathlib.Path(sys.argv[2])
def slow(*a):
    (d / "spawning").write_text("1")
    time.sleep(2)
    return "no-unit"
G.spawn_unit = slow
sys.exit(G.main(["submit", "--agent", "test", "--name", sys.argv[3], "--est-min", "1", "--",
                 "true"]))
"""


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_while_the_dispatcher_starts_never_orphans_the_card(q, sig):
    sub = subprocess.Popen([sys.executable, "-c", SLOW_SUBMIT, str(ROOT / "src"), str(q), "w"],
                           env=env(q), cwd=q, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True)
    wait_for(lambda: (q / "spawning").exists())
    assert card(q, "w")["state"] == "waiting"  # the card is written; wait() is not reached yet
    sub.send_signal(sig)
    assert sub.wait(TIMEOUT) == 128 + sig, sub.stdout.read()  # handled as wait() handles it
    want = "waiting" if sig == signal.SIGTERM else "cancelled"  # left to the queue / cancelled
    assert state(q, "w") == want


def test_a_failed_dispatcher_start_cancels_the_new_card(q, monkeypatch):
    p = G.Paths(q / "state")

    def no_user_bus(*a):
        raise subprocess.CalledProcessError(1, ["systemd-run", "--user"])

    monkeypatch.setattr(G, "spawn_unit", no_user_bus)
    for _ in range(2):  # the agent's natural retry queues nothing twice
        with pytest.raises(subprocess.CalledProcessError):
            G.submit(p, "test", "train", ["true"], est_min=1, cwd=str(q), detach=True,
                     out=lambda *a, **k: None)
    got = G.cards(p)
    assert [c["state"] for c in got] == ["cancelled", "cancelled"]
    assert all("no dispatcher could be started" in c["note"] for c in got)
    assert G.waiting_order(p, got) == []


def test_the_dispatcher_runs_a_queued_job_with_no_submitter_alive(q):
    pause = q / "state" / "paused_user.txt"
    pause.write_text("user: hold on\n")
    out = cli(q, "submit", "--agent", "test", "--name", "lone", "--est-min", "1", "--detach",
              "--", sys.executable, "-c", "import sys; print('lone ran'); sys.exit(7)")
    assert out.returncode == 0 and "detached" in out.stdout  # the submitter is gone
    job = card(q, "lone")["id"]
    wait_for(lambda: G.dispatcher_running(G.Paths(q / "state")))
    second = cli(q, "dispatch")
    assert second.returncode == 0 and "another dispatcher runs" in second.stdout  # one at most
    os.kill(dispatcher(q)["pid"], signal.SIGTERM)
    wait_for(lambda: not G.dispatcher_running(G.Paths(q / "state")))
    assert state(q, "lone") == "waiting"
    pause.unlink()
    fg = cli(q, "dispatch")  # nobody waits on the job: the dispatcher alone runs it, then idles out
    assert fg.returncode == 0, fg.stdout + fg.stderr
    assert f"{job}: failed" in fg.stdout and "nothing to run; exiting" in fg.stdout
    c = card(q, "lone")
    assert c["state"] == "failed" and c["exit_code"] == 7  # readable from the state alone
    assert "lone ran" in Path(c["log"]).read_text()
    waited = cli(q, "wait", job)
    assert waited.returncode == 7 and "failed (exit 7)" in waited.stdout


def _code_copy(q: Path) -> Path:
    """A copy of controlroom's code under q/code, so a test can change it; returns its gpujob.
    Every module the dispatcher watches but queue.py is settled (2 x SETTLE_S old): a test
    changes queue.py alone."""
    code = q / "code"
    (code / "src" / "controlroom").mkdir(parents=True)
    (code / "bin").mkdir()
    for name in ("__init__.py", *G.WATCHED):
        shutil.copy(ROOT / "src" / "controlroom" / name, code / "src" / "controlroom" / name)
        if name != "queue.py":
            _set_mtime(code / "src" / "controlroom" / name, time.time() - 2 * G.SETTLE_S)
    for name in ("gpujob", "broker"):
        shutil.copy(ROOT / "bin" / name, code / "bin" / name)
    return code / "bin" / "gpujob"


def _install(path: Path, text: str) -> None:
    """`text` into `path` by an atomic rename, as docs/REFERENCE.md says to land a file a running
    dispatcher imports: its import never reads a half-written one (an empty file imports, and
    the module it makes stays loaded)."""
    staged = path.with_name(f".{path.name}.new")
    staged.write_text(text)
    os.replace(staged, path)


def _submit_copy(q: Path, script: Path, name: str) -> None:
    out = cli(q, "submit", "--agent", "test", "--name", name, "--est-min", "1", "--detach", "--",
              sys.executable, "-c", JOB, str(q), name, script=script)
    assert out.returncode == 0, out.stdout + out.stderr


def _set_mtime(path: Path, t: float) -> None:
    os.utime(path, (t, t))


def test_the_dispatcher_restarts_between_jobs_when_its_code_changes(q):
    script = _code_copy(q)
    src = q / "code" / "src" / "controlroom" / "queue.py"
    _submit_copy(q, script, "a")
    _submit_copy(q, script, "b")
    wait_for(lambda: ran(q) == ["a"])
    pid = dispatcher(q)["pid"]
    log = G.Paths(q / "state").logs / "dispatcher.log"
    _set_mtime(src, time.time() - 2 * G.SETTLE_S)
    time.sleep(0.5)
    assert "restarting" not in log.read_text()  # not while a job runs
    assert state(q, "a") == "running" and dispatcher(q)["pid"] == pid
    (q / "go_a").write_text("1")
    wait_for(lambda: "changed; restarting" in log.read_text())
    wait_for(lambda: log.read_text().count(f"pid {pid} started") == 2)  # the same process
    assert state(q, "a") == "done" and card(q, "a")["exit_code"] == 0
    wait_for(lambda: ran(q) == ["a", "b"])  # the new version runs the next job
    _set_mtime(src, time.time() + 3600)  # a version still being written (not settled)
    (q / "go_b").write_text("1")
    wait_for(lambda: state(q, "b") == "done")
    _submit_copy(q, script, "c")
    wait_for(lambda: ran(q) == ["a", "b", "c"])
    assert log.read_text().count("restarting") == 1 and dispatcher(q)["pid"] == pid
    (q / "go_c").write_text("1")
    wait_for(lambda: state(q, "c") == "done")


def test_the_dispatcher_keeps_its_code_when_the_new_version_does_not_start(q):
    script = _code_copy(q)
    src = q / "code" / "src" / "controlroom" / "queue.py"
    good = src.read_text()
    for name in ("a", "b", "c", "d"):
        _submit_copy(q, script, name)
    wait_for(lambda: ran(q) == ["a"])
    pid = dispatcher(q)["pid"]
    log = G.Paths(q / "state").logs / "dispatcher.log"
    # a half-written save, or a merge that broke it: cut mid-file right after a `def`, so it
    # never compiles (a cut at an arbitrary byte can leave valid Python)
    src.write_text(good[: good.index("\ndef ", len(good) // 2) + 5])
    _set_mtime(src, time.time() - 2 * G.SETTLE_S)
    (q / "go_a").write_text("1")
    wait_for(lambda: ran(q) == ["a", "b"])  # the old code runs the next card
    assert dispatcher(q)["pid"] == pid and G.dispatcher_running(G.Paths(q / "state"))
    assert log.read_text().count("fails its start check") == 1
    assert "SyntaxError" in log.read_text() and "restarting" not in log.read_text()
    notified = (q / "notified.txt").read_text().splitlines()
    assert len(notified) == 1 and "kept its old code" in notified[0]
    (q / "go_b").write_text("1")  # checked again after the job; notified only once
    wait_for(lambda: ran(q) == ["a", "b", "c"])
    assert log.read_text().count("fails its start check") == 2
    assert len((q / "notified.txt").read_text().splitlines()) == 1
    staged = src.with_name(".queue.py.new")  # the fix lands by an atomic rename
    staged.write_text(good)
    _set_mtime(staged, time.time() - 2 * G.SETTLE_S)
    os.replace(staged, src)
    (q / "go_c").write_text("1")
    wait_for(lambda: "changed; restarting" in log.read_text())
    wait_for(lambda: ran(q) == ["a", "b", "c", "d"])
    assert log.read_text().count(f"pid {pid} started") == 2  # the same process, new code
    (q / "go_d").write_text("1")
    wait_for(lambda: state(q, "d") == "done")
    assert [state(q, n) for n in "abc"] == ["done"] * 3


def test_the_start_check_refuses_a_version_whose_modules_do_not_import(q, monkeypatch):
    """`gpujob --help` imports the queue alone (it imports the broker late, and the broker the
    rest), so it passes a version whose other modules are broken, and the restarted dispatcher
    would stop at its first card: the start check imports them all, and refuses such a version
    (the dispatcher keeps its old code)."""
    monkeypatch.setattr(G, "SCRIPT", _code_copy(q))
    assert G.start_check() is None
    projects = q / "code" / "src" / "controlroom" / "projects.py"
    projects.write_text('raise RuntimeError("a broken projects module")\n')
    assert G.start_check() == "RuntimeError: a broken projects module"


# A hold hook (the config's remote.hold_hook): it holds the cards held.json names, with the
# reason it gives there.
HOOK = """
import json, pathlib
HELD = pathlib.Path(__file__).with_name("held.json")
def hold(paths, card, all_cards):
    return json.loads(HELD.read_text()).get(card["id"]) if HELD.exists() else None
"""


def _hook(tmp: Path, text: str = HOOK, name: str | None = None, fn: str = "hold") -> Path:
    """Write the hook module `name` (by default one named after this test's tmp dir: a process
    keeps a module it imported) into <tmp>/hooks and name it in the test's config as the hold
    hook. Returns the module's file."""
    name = name or "hook_" + re.sub(r"\W", "_", tmp.name)
    hooks = tmp / "hooks"
    hooks.mkdir(exist_ok=True)
    (hooks / f"{name}.py").write_text(text)
    (tmp / "config.json").write_text(json.dumps(
        {"remote": {"pythonpath": [str(hooks)], "hold_hook": f"{name}:{fn}"}}))
    return hooks / f"{name}.py"


def test_a_hold_hook_that_does_not_import_holds_every_card_and_the_dispatcher_stays(q):
    """Fail safe: if the hold hook does not import, every card waits with the error, which
    `status` shows; the dispatcher stays up and runs nothing it cannot check. Its log says each
    new error once, and the desktop is told once; once the hook imports again, the log says so
    and the next pick runs the card."""
    module = _hook(q, 'raise RuntimeError("a broken hook")\n', name="holdhook")
    good = HOOK
    _submit_copy(q, GPUJOB, "a")
    _submit_copy(q, GPUJOB, "b")
    a = card(q, "a")["id"]
    trouble = "the hold hook holdhook:hold does not import: RuntimeError: a broken hook"
    wait_for(lambda: dispatcher(q)["status"] == f"holding: {a} waits: {trouble}")
    pid = dispatcher(q)["pid"]
    assert status(q)["holding"] == f"{a} waits: {trouble}"
    time.sleep(0.5)  # ten polls: still up, still running nothing, said and told once
    assert G.dispatcher_running(G.Paths(q / "state")) and dispatcher(q)["pid"] == pid
    assert ran(q) == [] and [state(q, n) for n in "ab"] == ["waiting", "waiting"]
    log = G.Paths(q / "state").logs / "dispatcher.log"
    assert log.read_text().count("every card waits") == 1
    assert f"gpujob dispatch: every card waits: {trouble}\n" in log.read_text()
    [told] = (q / "notified.txt").read_text().splitlines()
    assert told.startswith(f"--app-name=controlroom -u critical controlroom: gpujob holds every "
                           f"card {trouble}. No job starts on this machine's GPU until that is "
                           "fixed.")
    _install(module, 'raise OSError("another break")\n')  # another error: said, told again
    other = "the hold hook holdhook:hold does not import: OSError: another break"
    wait_for(lambda: dispatcher(q)["status"] == f"holding: {a} waits: {other}")
    time.sleep(0.5)
    assert log.read_text().count("every card waits") == 2
    assert f"gpujob dispatch: every card waits: {other}\n" in log.read_text()
    assert len((q / "notified.txt").read_text().splitlines()) == 2
    assert "checks the cards again" not in log.read_text() and ran(q) == []
    _install(module, good)
    wait_for(lambda: ran(q) == ["a"])
    assert dispatcher(q)["pid"] == pid
    again = "gpujob dispatch: the hold hook checks the cards again\n"
    assert log.read_text().count(again) == 1
    for name in "ab":
        (q / f"go_{name}").write_text("1")
    wait_for(lambda: [state(q, n) for n in "ab"] == ["done", "done"])


# pick() in a process of its own (this one may have imported a hook module of the same name
# already), on the state in sys.argv[1]
PICK = r"""
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from controlroom import queue as G
p = G.Paths(Path(sys.argv[1]))
card, why = G.pick(p, G.cards(p), None)
print(json.dumps([None if card is None else card["id"], why]))
"""


def _broken_hook(tmp: Path, how: str) -> None:
    """A hold hook broken `how`: a half-saved module (syntax), a module it imports that raises as
    it is imported (imports_raise), no module at all (missing), a module that imports but no
    longer has the function the config names (no_function), or one whose function no longer
    takes the queue's arguments (changed: one file of a change saved before the other)."""
    if how == "syntax":
        _hook(tmp, HOOK + "\ndef half_saved(:\n", name="holdhook")
    elif how == "imports_raise":
        _hook(tmp, "import holdhelper\n" + HOOK, name="holdhook")
        (tmp / "hooks" / "holdhelper.py").write_text(
            "raise RuntimeError('a half-written helper')\n")
    elif how == "missing":
        _hook(tmp, HOOK, name="holdhook")
        (tmp / "hooks" / "holdhook.py").unlink()
    elif how == "no_function":
        _hook(tmp, HOOK + "\ndel hold\n", name="holdhook")
    else:
        assert how == "changed"
        _hook(tmp, "def hold(p, card):\n    return None\n", name="holdhook")


def _one_waiting_card(tmp: Path) -> G.Paths:
    p = G.Paths(tmp / "state")
    p.queue.mkdir(parents=True)
    c = _card("00001-t-a", "waiting", cwd=str(tmp), log=str(tmp / "a.log"))
    G.write_json(G.card_path(p, c["id"]), c)
    return p


@pytest.mark.parametrize("how", ["syntax", "imports_raise", "missing", "no_function", "changed"])
def test_a_broken_hold_hook_cannot_raise_out_of_pick(tmp_path, how):
    """No failure of the hold hook goes out of pick (only G.Stop does), and a broken or missing
    hook does not either: the card waits."""
    _broken_hook(tmp_path, how)
    _one_waiting_card(tmp_path)
    r = subprocess.run([sys.executable, "-c", PICK, str(tmp_path / "state"), str(ROOT / "src")],
                       env=os.environ | {"PYTHONPATH": ""}, capture_output=True, text=True,
                       timeout=TIMEOUT)
    assert r.returncode == 0, r.stderr[-1500:]
    picked, why = json.loads(r.stdout)
    assert picked is None and why is not None and why.startswith("00001-t-a waits"), why


@pytest.mark.parametrize("how", ["syntax", "no_function"])
def test_a_broken_hold_hook_does_not_kill_the_dispatcher(q, how):
    """The same end to end: a dispatcher started fresh whose hold hook is half-saved, or no
    longer has its function, stays up and holds the card with the reason."""
    _broken_hook(q, how)
    p = _one_waiting_card(q)
    proc = subprocess.Popen([sys.executable, "-u", str(GPUJOB), "dispatch"],
                            env=env(q) | {"CONTROLROOM_IDLE_S": "30"}, cwd=q,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    status = None
    deadline = time.time() + TIMEOUT
    while time.time() < deadline and proc.poll() is None:
        status = dispatcher(q)["status"]
        if status.startswith("holding:"):
            break
        time.sleep(0.1)
    alive = proc.poll() is None
    if alive:
        proc.send_signal(signal.SIGTERM)  # this test's own child
    out = proc.communicate(timeout=TIMEOUT)[0]
    assert alive, out[-2000:]
    assert status is not None and status.startswith("holding: 00001-t-a waits"), (status, out)
    assert G.read_card(p, "00001-t-a")["state"] == "waiting"


@pytest.mark.parametrize("where", ["import", "hold"])
def test_a_stop_signal_in_the_hold_hook_goes_out_of_pick(tmp_path, monkeypatch, where):
    """A stop signal (G.Stop, from the dispatcher's handler) that lands while pick imports the
    hold hook or runs it stops the dispatcher as anywhere else: it goes out of pick, never into
    the fail-safe hold of every card."""
    monkeypatch.setattr(sys, "path", [*sys.path])  # the hook's pythonpath goes with the test
    stop = "from controlroom import queue as G\nimport signal\n"
    if where == "import":
        _hook(tmp_path, stop + "raise G.Stop(signal.SIGTERM)\n")
    else:
        _hook(tmp_path, stop + "def hold(*args):\n    raise G.Stop(signal.SIGTERM)\n")
    p = _one_waiting_card(tmp_path)
    with pytest.raises(G.Stop):
        G.pick(p, G.cards(p), None)


def test_the_start_check_says_a_check_that_does_not_start(q, monkeypatch):
    """A start check whose child process cannot start (the interpreter gone, no file descriptors
    left) refuses the new version with why; the dispatcher runs on."""
    monkeypatch.setattr(G, "SCRIPT", _code_copy(q))
    gone = str(q / "no_python")
    monkeypatch.setattr(sys, "executable", gone)
    assert G.start_check() == (f"`gpujob --help` did not start: [Errno 2] No such file or "
                               f"directory: '{gone}'")


def test_a_job_outlives_its_dispatcher(q):
    a = submit(q, "a", "--detach")
    assert a.wait(TIMEOUT) == 0
    wait_for(lambda: ran(q) == ["a"])
    os.kill(dispatcher(q)["pid"], signal.SIGKILL)
    wait_for(lambda: not G.dispatcher_running(G.Paths(q / "state")))
    assert state(q, "a") == "running"  # its wrapper lives on
    (q / "go_a").write_text("1")
    wait_for(lambda: state(q, "a") == "done")  # the wrapper wrote the result
    assert card(q, "a")["exit_code"] == 0
    b = submit(q, "b")  # a new dispatcher takes over
    wait_for(lambda: ran(q) == ["a", "b"])
    release(q, "b", b)


def test_a_killed_wrapper_takes_its_job_down_and_the_job_never_runs_twice(q):
    out = cli(q, "submit", "--agent", "test", "--name", "a", "--est-min", "1", "--run-dir",
              "runs/a", "--detach", "--", sys.executable, "-c", JOB, str(q), "a")
    assert out.returncode == 0, out.stderr
    (q / "runs" / "a").mkdir()
    wait_for(lambda: ran(q) == ["a"])
    job = json.loads((q / "env_a.json").read_text())["pid"]
    os.kill(card(q, "a")["pid"], signal.SIGKILL)  # the wrapper alone (`kill -9 <card pid>`)
    wait_for(lambda: state(q, "a") == "interrupted")  # the dispatcher settles it at once
    ca = card(q, "a")
    assert "were killed" in ca["note"] and str(job) in ca["note"]
    assert G.proc_start(job) is None
    with open(q / "state" / "locks" / "gpu.lock", "a") as f:  # the job's hold on it is gone
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert cli(q, "requeue", ca["id"]).returncode == 0
    wait_for(lambda: ran(q) == ["a", "a"])  # one rerun: the first run is dead
    (q / "go_a").write_text("1")
    wait_for(lambda: state(q, "a") == "done")
    assert len(card(q, "a")["attempts"]) == 1 and ran(q) == ["a", "a"]


# A process in a group of its own whose parent is gone, like a job whose wrapper died: prints
# its pid, then sleeps (60 s at most, should its test be killed mid-way).
ORPHAN = """
import os, time
pid = os.fork()
if pid:
    print(pid, flush=True)
    os._exit(0)
os.setsid()
null = os.open(os.devnull, os.O_RDWR)
for fd in (0, 1, 2):  # let go of the caller's pipes
    os.dup2(null, fd)
time.sleep(60)
"""


def _orphan(job: str | None) -> int:
    """An orphan process (GPUJOB_ID=job in its environment, if given); returns its pid."""
    extra = {"GPUJOB_ID": job} if job else {}
    out = subprocess.run([sys.executable, "-c", ORPHAN], env=os.environ | extra,
                         capture_output=True, text=True, check=True, timeout=TIMEOUT)
    return int(out.stdout)


def _gone(pid: int) -> bool:
    return G.proc_start(pid) is None


def test_orphaned_job_processes_are_found_by_group_and_job_id(q):
    p = G.Paths(q / "state")
    p.queue.mkdir()
    gone = subprocess.Popen(["true"])
    gone.wait()
    dead = (gone.pid, 12345)
    pids = [_orphan("00001-t-orphan"), _orphan(None), _orphan("00099-t-other"),
            _orphan("00004-t-late"), _orphan("00005-t-run")]
    orphan, stranger, other_job, late, running = pids
    try:
        for c in (_card("00001-t-orphan", "running", dead) | {"pgid": orphan},
                  _card("00002-t-reused", "running", dead) | {"pgid": stranger},
                  _card("00003-t-wrongid", "running", dead) | {"pgid": other_job}):
            G.write_json(G.card_path(p, c["id"]), c)
        assert G.job_processes(G.read_card(p, "00001-t-orphan")) == [orphan]
        assert sorted(G.clean(p)) == ["00001-t-orphan", "00002-t-reused", "00003-t-wrongid"]
        wait_for(lambda: _gone(orphan))
        assert "were killed" in G.read_card(p, "00001-t-orphan")["note"]
        # a reused pgid, or another job's group: left alone
        assert not _gone(stranger) and not _gone(other_job)
        assert "killed" not in G.read_card(p, "00002-t-reused")["note"]

        G.write_json(G.card_path(p, "00004-t-late"),  # interrupted, its process still alive
                     _card("00004-t-late", "interrupted", dead) | {"pgid": late})
        with pytest.raises(ValueError, match="still runs"):
            G.requeue(p, "00004-t-late")
        assert "killed" in G.cancel(p, "00004-t-late", kill=False)  # dropping it kills it
        wait_for(lambda: _gone(late))

        G.write_json(G.card_path(p, "00005-t-run"),  # cancel --kill, the wrapper already gone
                     _card("00005-t-run", "running", dead) | {"pgid": running})
        G.cancel(p, "00005-t-run", kill=True)
        assert _gone(running) and G.read_card(p, "00005-t-run")["state"] == "cancelled"
    finally:
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


def test_a_stray_boot_id_never_reaches_the_real_queue(tmp_path, monkeypatch):
    """The user's own state (here the default one, which conftest's XDG_STATE_HOME puts under
    tmp_path) ignores the test variables, and passes none of them to a unit it starts."""
    real = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    test_vars = ("--setenv=CONTROLROOM_BOOT_ID", "--setenv=PATH=")
    monkeypatch.setenv("CONTROLROOM_BOOT_ID", "exported-by-a-test-shell")
    monkeypatch.delenv("CONTROLROOM_STATE")  # the default state
    assert not config.scratch() and G.boot_id() == real
    assert not any(a.startswith(test_vars) for a in A.unit_env())
    monkeypatch.setenv("CONTROLROOM_STATE", str(config.default_state_dir()))  # it, named
    assert not config.scratch() and G.boot_id() == real
    assert not any(a.startswith(test_vars) for a in A.unit_env())
    monkeypatch.setenv("CONTROLROOM_STATE", str(tmp_path / "state"))  # a test's scratch state
    assert G.boot_id() == "exported-by-a-test-shell"
    assert "--setenv=CONTROLROOM_BOOT_ID=exported-by-a-test-shell" in A.unit_env()
    assert f"--setenv=PATH={os.environ['PATH']}" in A.unit_env()  # the stand-in nvidia-smi


def test_a_wrapper_never_overwrites_a_card_settled_meanwhile(q):
    out = cli(q, "submit", "--agent", "test", "--name", "a", "--est-min", "1", "--detach", "--",
              sys.executable, "-c", JOB, str(q), "a")
    assert out.returncode == 0, out.stderr
    wait_for(lambda: ran(q) == ["a"])
    p = G.Paths(q / "state")
    with G.locked(p):  # what a clean() under another boot id did: took the running job for dead
        G.update(p, card(q, "a")["id"], state="interrupted", note="interrupted: taken for dead")
    (q / "go_a").write_text("1")
    wait_for(lambda: len(card(q, "a")["attempts"]) == 1)
    ca = card(q, "a")
    assert ca["state"] == "interrupted" and ca["note"] == "interrupted: taken for dead"
    att = ca["attempts"][0]
    assert att["exit_code"] == 0 and "ended after the queue settled the card" in att["note"]


def _card(job: str, state: str, pid: tuple = (None, None), boot: str | None = None,
          **extra) -> dict:
    return {
        "id": job, "ticket": 1, "order": 1, "project": "p", "agent": "t", "name": job,
        "command": ["true"],
        "cwd": "/", "env": {}, "env_dropped": [], "est_min": 1, "prio": 1, "state": state,
        "boot_id": boot or G.boot_id(), "submitted": time.time(),
        "started": time.time() if state == "running" else None, "ended": None, "pid": pid[0],
        "pid_start": pid[1], "pgid": pid[0], "exit_code": None, "log": "/dev/null",
        "progress_file": None, "total_steps": None, "run_dir": None, "resumable": False,
        "min_free_mib": None, "lane": None, "host": None, "setup_s": None,
        "bumped": False, "on_hold": False, "note": "",
        "cancel_requested": False, "interrupt_requested": False, "wrapper_api": G.WRAPPER_API,
        "last_line": None, "checkpoint": None, "attempts": [],
        "ram_mib": None, "max_mib": None, "swap_mib": None, "cpus": None,
    } | extra


def _checkpoint(run: Path, step: int, name: str | None = None,
                files=("state.eqx", "host.npz", "host.json")) -> Path:
    """A resume checkpoint directory (resume/step_<step>/, one of the default checkpoint
    globs), as a training job leaves it."""
    d = run / "resume" / (name or f"step_{step:08d}")
    d.mkdir(parents=True)
    for f in files:
        (d / f).write_text(str(step))
    return d


def test_clean_skips_a_temp_file_its_writer_renames_meanwhile(tmp_path, monkeypatch):
    p = G.Paths(tmp_path / "state")
    p.queue.mkdir(parents=True)
    tmp = p.queue / ".gpu.json.123.tmp"
    tmp.write_text("{}")
    stat = Path.stat

    def renamed_first(self, *a, **k):  # the writer's rename lands between glob and stat
        if self == tmp:
            self.rename(p.queue / "gpu.json")
        return stat(self, *a, **k)

    monkeypatch.setattr(Path, "stat", renamed_first)
    assert G.clean(p) == []
    assert (p.queue / "gpu.json").exists()


def _aged(path: Path, age_s: float) -> Path:
    t = time.time() - age_s
    os.utime(path, (t, t))
    return path


def test_newest_checkpoint_is_the_newest_entry_the_configs_globs_match(tmp_path):
    run = tmp_path / "run"
    assert G.newest_checkpoint(_card("00001-t-a", "interrupted", run_dir=None)) is None
    assert G.newest_checkpoint(_card("00001-t-a", "interrupted", run_dir=str(run))) is None
    run.mkdir()
    c = _card("00001-t-a", "interrupted", run_dir=str(run))
    assert G.newest_checkpoint(c) is None
    (run / "metrics.jsonl").write_text("x")  # no glob matches it
    assert G.newest_checkpoint(c) is None
    (run / "model.pt").write_text("x")
    pt = _aged(run / "model.pt", 600)
    (run / ".tmp-model.pt").write_text("x")  # newer, but hidden: a write in progress
    assert G.newest_checkpoint(c) == str(pt)
    step = _aged(_checkpoint(run, 100), 300)  # resume/step_*: newer than model.pt
    _checkpoint(run, 200, name=".tmp-step_00000200")  # hidden, so no glob of its own matches
    assert G.newest_checkpoint(c) == str(step)
    (run / "checkpoints" / ".partial").mkdir(parents=True)  # checkpoints/*, but hidden
    assert G.newest_checkpoint(c) == str(step)
    (run / "checkpoints" / "epoch_3").write_text("x")  # the newest: by time, not by name
    assert G.newest_checkpoint(c) == str(run / "checkpoints" / "epoch_3")
    (tmp_path / "config.json").write_text(json.dumps({"checkpoint_globs": ["weights/*.bin"]}))
    assert G.newest_checkpoint(c) is None  # the config's globs, and only those
    (run / "weights").mkdir()
    (run / "weights" / "w.bin").write_text("x")
    assert G.newest_checkpoint(c) == str(run / "weights" / "w.bin")


def test_dead_and_rebooted_cards_become_interrupted(q):
    p = G.Paths(q / "state")
    p.queue.mkdir()
    gone = subprocess.Popen(["true"])
    gone.wait()
    dead = (gone.pid, 12345)
    live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    me = (os.getpid(), G.proc_start(os.getpid()))
    log = q / "j.log"
    log.write_text("[gpujob] 00001 attempt 1 start\nstep 100 loss 2.1\nstep 200 loss 1.9\n\n")
    run = q / "runs" / "r1"
    _checkpoint(run, 200)
    (run / "checkpoint.eqx").write_text("old")  # an *.eqx too, but older
    _aged(run / "checkpoint.eqx", 600)
    try:
        cards = [
            _card("00001-t-dead", "running", dead, log=str(log), run_dir=str(run)),
            _card("00002-t-live", "running", (live.pid, G.proc_start(live.pid))),
            # alive, but on the earlier boot's card: the pid is a new process's
            _card("00003-t-boot", "running", me, boot="an-earlier-boot"),
            _card("00004-t-reuse", "running", (me[0], me[1] + 1)),  # a reused pid
            _card("00005-t-kill", "running", dead, cancel_requested=True),
            _card("00006-t-held", "waiting", boot="an-earlier-boot"),
            _card("00007-t-wait", "waiting"),
        ]
        for c in cards:
            G.write_json(G.card_path(p, c["id"]), c)
        tmp_old, tmp_new = p.queue / ".x.json.1.tmp", p.queue / ".y.json.2.tmp"
        tmp_old.write_text("{")
        tmp_new.write_text("{")
        os.utime(tmp_old, (time.time() - 3600, time.time() - 3600))
        settled = G.clean(p)
        assert sorted(settled) == ["00001-t-dead", "00003-t-boot", "00004-t-reuse", "00005-t-kill"]
        got = {c["id"]: c for c in G.cards(p)}
        d = got["00001-t-dead"]
        assert d["state"] == "interrupted" and "died without writing an exit code" in d["note"]
        assert d["last_line"] == "step 200 loss 1.9" and d["checkpoint"] == str(
            run / "resume" / "step_00000200")
        assert d["ended"] == pytest.approx(log.stat().st_mtime)
        assert got["00003-t-boot"]["state"] == "interrupted"
        assert "rebooted" in got["00003-t-boot"]["note"]
        assert got["00004-t-reuse"]["state"] == "interrupted"
        assert got["00005-t-kill"]["state"] == "cancelled"
        assert got["00002-t-live"]["state"] == "running"
        assert G.is_held(got["00006-t-held"]) and not G.is_held(got["00007-t-wait"])
        assert [c["id"] for c in G.waiting_order(p, list(got.values()))] == ["00007-t-wait"]
        assert not tmp_old.exists() and tmp_new.exists()  # a crashed writer's old temp file goes
        assert G.result_code(d) == G.EXIT_INTERRUPTED
        with pytest.raises(ValueError, match="held"):
            G.bump(p, "00006-t-held")
    finally:
        live.kill()
        live.wait()
    assert G.clean(p) == ["00002-t-live"]  # gone now too
    assert G.read_card(p, "00002-t-live")["state"] == "interrupted"


@pytest.mark.parametrize("where", ["fsync", "replace"])
def test_a_writer_killed_mid_card_write_leaves_the_old_card(q, where):
    p = G.Paths(q / "state")
    p.queue.mkdir()
    path, ready = G.card_path(p, "00001-t-w"), q / "ready"
    old = _card("00001-t-w", "done", note="v1")
    G.write_json(path, old)
    w = subprocess.Popen([sys.executable, "-c", WRITER, str(ROOT / "src"), str(path), str(ready),
                          where])
    try:
        wait_for(ready.exists)
    finally:
        w.kill()
        w.wait()
    assert json.loads(path.read_text()) == old
    assert G.cards(p) == [old]  # the half-written temp file is never read as a card
    tmp = path.with_name(f".{path.name}.{w.pid}.tmp")
    assert tmp.exists()
    os.utime(tmp, (time.time() - 3600, time.time() - 3600))
    G.clean(p)
    assert not tmp.exists()


def test_a_faked_reboot_and_controlroom_resume(q):
    runs = q / "runs"
    # boot A: a resumable job runs, a non-resumable one waits behind it
    r = submit_run(q, "r", "--resumable", boot="boot-a")
    f = submit_run(q, "f", boot="boot-a")
    wait_for(lambda: (runs / "r" / "argv.jsonl").exists() and state(q, "r") == "running")
    wait_for(lambda: "step 5 of r" in Path(card(q, "r")["log"]).read_text())
    power_cut(q)

    # boot B: the running job is interrupted, the waiting one is held
    s = status(q, boot="boot-b")
    assert [c["id"] for c in s["interrupted"]] == [r] and [c["id"] for c in s["held"]] == [f]
    cr = card(q, "r")
    assert "rebooted" in cr["note"] and cr["last_line"] == "step 5 of r"
    assert cr["checkpoint"] == str(runs / "r" / "resume" / "step_00000005")
    assert s["waiting"] == [] and s["next"] is None
    listed = cli(q, "list", "--all", boot="boot-b").stdout
    assert any(ln.startswith(f) and " held:reboot " in ln for ln in listed.splitlines())

    no = cli(q, "--no-page", script=RESUME, boot="boot-b", stdin="n\n")
    assert no.returncode == 0 and "Nothing changed." in no.stdout
    assert state(q, "r") == "interrupted" and G.is_held(card(q, "f"))

    (q / "go_r").write_text("1")  # the requeued r finishes at once; f then waits for go_f
    yes = cli(q, "--no-page", script=RESUME, boot="boot-b", stdin="y\n")
    out = yes.stdout
    assert yes.returncode == 0, out + yes.stderr
    for want in (r, "step 5 of r", "step_00000005", "rerun with --resume appended", f,
                 "Queued before the reboot", "dispatcher: started"):
        assert want in out, want
    wait_for(lambda: state(q, "r") == "done")
    cr = card(q, "r")
    assert cr["command"][-1] == "--resume" and "requeued" in cr["note"]
    assert len(cr["attempts"]) == 1 and cr["attempts"][0]["last_line"] == "step 5 of r"
    lines = (runs / "r" / "argv.jsonl").read_text().splitlines()
    assert [json.loads(ln) for ln in lines] == [[], ["--resume"]]
    wait_for(lambda: state(q, "f") == "running" and (runs / "f" / "argv.jsonl").exists())
    power_cut(q)

    # boot C: the non-resumable job reruns from scratch in a fresh run dir
    assert status(q, boot="boot-c")["interrupted"][0]["id"] == f
    (q / "go_f").write_text("1")
    yes = cli(q, "--no-page", script=RESUME, boot="boot-c", stdin="y\n")
    assert "rerun from scratch after renaming" in yes.stdout, yes.stdout + yes.stderr
    wait_for(lambda: state(q, "f") == "done")
    cf = card(q, "f")
    assert "--resume" not in cf["command"] and "the old run dir is" in cf["note"]
    old = list(runs.glob("f.interrupted-*"))
    assert len(old) == 1 and (old[0] / "argv.jsonl").read_text() == "[]\n"
    assert (runs / "f" / "argv.jsonl").read_text() == "[]\n"
    assert G.result_code(cf) == 0 and G.result_code(cr) == 0


def test_progress_from_metrics_and_from_the_estimate(tmp_path):
    metrics = tmp_path / "metrics.jsonl"
    rows = [{"step": 1, "compile_s": 3.0}, {"step": 250, "train_bpb": 2.5, "wall_s": 100.0},
            {"step": 500, "train_bpb": 2.4, "wall_s": 200.0}, {"step": 500, "val_bpb": 2.3}]
    metrics.write_text("\n".join(json.dumps(r) for r in rows) + '\n{"step": 7')  # torn last line
    c = _card("j", "running", (1, 1)) | {"progress_file": str(metrics), "total_steps": 1000}
    got = G.progress(c)
    assert got["step"] == 500 and got["frac"] == 0.5 and got["source"] == "metrics"
    assert got["rate"] == pytest.approx(2.5) and got["eta_s"] == pytest.approx(200.0)
    with metrics.open("a") as f:
        f.write('\n{"step": 600, "steps_per_s": 4.0}\n')
    got = G.progress(c)
    assert got["rate"] == 4.0 and got["eta_s"] == pytest.approx(100.0)
    est = _card("k", "running", (1, 1)) | {"started": time.time() - 30, "est_min": 2}
    got = G.progress(est)
    assert got["source"] == "estimate" and got["frac"] == pytest.approx(0.25, abs=0.02)
    assert got["eta_s"] == pytest.approx(90, abs=2)


def test_progress_and_notes_survive_damaged_jsonl(tmp_path):
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_bytes(
        b'{"step": 100}\n'
        + b"\0" * 200 + b"\n"
        + b"\0" * 200 + b'{"step": 500, "steps_per_s": 5.0}\n'
        + b"123\n[]\nnull\n\xff\xfe\n"
        + b'{"step": 700'
    )
    c = _card("j", "running", (1, 1)) | {"progress_file": str(metrics), "total_steps": 1000}
    got = G.progress(c)
    assert got["step"] == 500 and got["frac"] == 0.5 and got["source"] == "metrics"
    assert got["rate"] == 5.0 and got["eta_s"] == pytest.approx(100.0)

    p = G.Paths(tmp_path / "state")
    p.queue.mkdir(parents=True)
    (p.queue / "notes.jsonl").write_bytes(b'{"project": "t", "agent": "a", "text": "torn')
    G.note(p, "a", "fresh note", project="t")
    rows = config.read_jsonl(p.queue / "notes.jsonl")
    assert len(rows) == 1 and rows[0]["text"] == "fresh note"


def test_notes_and_argument_checks(q):
    assert cli(q, "note", "--agent", "budget", "linger test: lg_r8 next").returncode == 0
    assert cli(q, "note", "--agent", "budget", "lg_r8 running").returncode == 0
    assert [(n["agent"], n["text"]) for n in status(q)["notes"]] == [("budget", "lg_r8 running")]
    hist = (q / "state" / "queue" / "notes.jsonl").read_text().splitlines()
    assert len(hist) == 2
    bad = cli(q, "submit", "--agent", "t", "--name", "x", "--est-min", "0", "--", "true")
    assert bad.returncode != 0 and "est-min" in bad.stderr
    bad = cli(q, "submit", "--agent", "t", "--name", "x", "--est-min", "1", "true")
    assert bad.returncode != 0 and "after --" in bad.stderr
    bad = cli(q, "submit", "--agent", "t", "--name", "x", "--est-min", "1",
              "--progress-file", "m.jsonl", "--", "true")
    assert bad.returncode != 0 and "go together" in bad.stderr
    assert cli(q, "list", "--all").returncode == 0
    missing = cli(q, "submit", "--agent", "t", "--name", "typo", "--est-min", "1", "--",
                  str(q / "no-such-program"))
    assert missing.returncode == 127, missing.stdout + missing.stderr  # failed, not interrupted
    c = card(q, "typo")
    assert c["state"] == "failed" and "could not start" in Path(c["log"]).read_text()


def test_a_log_that_cannot_be_opened_fails_its_card_not_the_queue(q):
    (q / "logs").mkdir()
    bad = cli(q, "submit", "--agent", "t", "--name", "x", "--est-min", "1", "--log", "logs",
              "--", "true")  # a directory: refused at submit
    assert bad.returncode != 0 and "cannot be opened" in bad.stderr and card(q, "x") is None
    p = G.Paths(q / "state")
    p.queue.mkdir()
    G.write_atomic(p.ticket, b"1")
    G.write_json(G.card_path(p, "00001-t-badlog"),  # written before the check existed
                 _card("00001-t-badlog", "waiting", log=str(q / "logs")))
    b = submit(q, "b")
    wait_for(lambda: ran(q) == ["b"])  # the dispatcher failed the bad card and went on
    c = G.read_card(p, "00001-t-badlog")
    assert c["state"] == "failed" and c["exit_code"] == G.EXIT_NOT_STARTED
    assert "cannot be opened" in c["note"]
    release(q, "b", b)


# A dispatcher (in this process, no unit) whose job wrappers all fail before taking their card.
FAILING_WRAPPERS = """
import sys, time
sys.path.insert(0, sys.argv[1])
from controlroom import queue as G
def broken(p, job, lock_fd):
    raise OSError("the queue's disk is full")
G.run_job = broken
p = G.default_paths()
t0 = time.time()
G.dispatch(p)
print(f"took {time.time() - t0:.2f}")
"""


def test_a_wrapper_that_keeps_failing_fails_its_card_after_a_few_tries(q):
    p = G.Paths(q / "state")
    p.queue.mkdir()
    G.write_json(G.card_path(p, "00001-t-a"),
                 _card("00001-t-a", "waiting", log=str(q / "a.log")))
    out = subprocess.run([sys.executable, "-c", FAILING_WRAPPERS, str(ROOT / "src")],
                         env=env(q) | {"CONTROLROOM_POLL": "0.2"}, cwd=q, capture_output=True,
                         text=True, timeout=TIMEOUT)
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.count("wrapper pid") == G.START_TRIES  # no hot loop
    assert float(out.stdout.split("took ")[-1]) >= (G.START_TRIES - 1) * 0.2
    c = G.read_card(p, "00001-t-a")
    assert c["state"] == "failed" and c["exit_code"] == G.EXIT_NOT_STARTED
    assert f"failed {G.START_TRIES} times" in c["note"]
    assert (q / "a.log").read_text().count("OSError: the queue's disk is full") == G.START_TRIES


def test_a_run_dir_holding_the_queue_the_cwd_or_the_checkout_is_refused(q):
    for opts in (["--run-dir", "."], ["--run-dir", "state"], ["--run-dir", str(ROOT.parent)],
                 ["--progress-file", "state/flat.jsonl", "--total-steps", "10"]):
        bad = cli(q, "submit", "--agent", "t", "--name", "x", "--est-min", "1", *opts, "--",
                  "true")
        assert bad.returncode != 0 and "would rename it" in bad.stderr, opts
    assert card(q, "x") is None
    p = G.Paths(q / "state")
    p.queue.mkdir()
    G.write_atomic(p.ticket, b"1")
    G.write_json(G.card_path(p, "00001-t-flat"),  # written before the check existed
                 _card("00001-t-flat", "interrupted", cwd=str(q), run_dir=str(q / "state")))
    with pytest.raises(ValueError, match="would rename it"):
        G.requeue(p, "00001-t-flat")
    assert G.read_card(p, "00001-t-flat")["state"] == "interrupted"  # state/ is where it was
    ok = cli(q, "submit", "--agent", "t", "--name", "y", "--est-min", "1", "--detach",
             "--run-dir", "runs/y", "--", "true")
    assert ok.returncode == 0, ok.stderr
    wait_for(lambda: state(q, "y") == "done")


def test_controlroom_resume_applies_what_still_holds_and_always_finishes(q, monkeypatch):
    from controlroom import resume as R

    monkeypatch.setenv("CONTROLROOM_BOOT_ID", "boot-a")  # a scratch state: the fake boot counts
    spawned = []
    monkeypatch.setattr(G, "spawn_unit", lambda *a: spawned.append(a) or "no-unit")
    p = G.Paths(q / "state")
    p.queue.mkdir()
    gone = subprocess.Popen(["true"])
    gone.wait()
    dead = (gone.pid, 12345)
    run = q / "runs" / "i2"
    ck = _checkpoint(run, 100)
    for i, c in enumerate([
            _card("00001-t-i1", "running", dead, cwd=str(q)),
            _card("00002-t-i2", "running", dead, cwd=str(q), run_dir=str(run), resumable=True),
            _card("00003-t-h1", "waiting"), _card("00004-t-h2", "waiting")]):
        G.write_json(G.card_path(p, c["id"]), c | {"ticket": i + 1, "order": i + 1})
    p.paused.write_text("user: a film\n")

    monkeypatch.setenv("CONTROLROOM_BOOT_ID", "boot-b")  # the reboot
    pl = R.plan(p)
    assert [c["id"] for c in pl["interrupted"]] == ["00001-t-i1", "00002-t-i2"]
    shutil.rmtree(ck)  # its newest checkpoint is gone by the time the plan is shown
    text = "\n".join(R.describe(pl, p))
    assert f"newest checkpoint: {ck} (gone)" in text
    assert "until you lift it with gpujob unpause (it requeues the job" in text
    assert "until you delete it" not in text  # deleting it skips the pause's requeue
    G.requeue(p, "00001-t-i1")  # meanwhile another agent requeues its own job
    done = R.apply(p, pl, page=False, port=0)
    assert done[0].startswith("00001-t-i1: changed since the plan")
    assert "rerun with --resume" in done[1]
    assert all("released after the reboot" in line for line in done[2:4])
    assert any(line.startswith("dispatcher: started") for line in done) and len(spawned) == 1
    assert [c["state"] for c in G.cards(p)] == ["waiting"] * 4
    assert not any(G.is_held(c) for c in G.cards(p))
    assert p.paused.exists()  # the user's: never touched here


def test_a_hold_bump_or_pause_landing_after_the_pick_still_stops_the_start(q):
    p = G.Paths(q / "state")
    p.queue.mkdir()
    for i, name in enumerate(("a", "b"), 1):
        G.write_json(G.card_path(p, f"0000{i}-t-{name}"),
                     _card(f"0000{i}-t-{name}", "waiting", ticket=i, order=i,
                           log=str(q / f"{name}.log")))
    with G.locked(p):  # the dispatcher picked a; then the user holds it
        assert G.pick(p, G.cards(p), None)[0]["id"] == "00001-t-a"
    G.hold(p, "00001-t-a", "user")
    handlers = {sig: signal.getsignal(sig) for sig in G.STOP_SIGNALS}  # run_job sets its own
    try:
        assert G.run_job(p, "00001-t-a", -1) == 0  # the wrapper: no longer due, left waiting
        c = G.read_card(p, "00001-t-a")
        assert c["state"] == "waiting" and c["on_hold"] and c["started"] is None
        G.release(p, "00001-t-a", "user")
        G.bump(p, "00002-t-b")  # a bump after the pick: b goes first now
        assert G.run_job(p, "00001-t-a", -1) == 0
        assert G.read_card(p, "00001-t-a")["state"] == "waiting"
        p.paused.write_text("user: a film\n")  # a pause after the pick
        assert G.run_job(p, "00002-t-b", -1) == 0
        assert G.read_card(p, "00002-t-b")["state"] == "waiting"
    finally:
        for sig, h in handlers.items():
            signal.signal(sig, h)


def test_the_queues_own_exit_codes_are_never_a_jobs(q):
    for code in (75, 125, 126):
        c = _card("00001-t-a", "failed", exit_code=code, started=1.0, ended=2.0)
        assert G.result_code(c) == 1
    assert G.result_code(_card("00001-t-a", "failed", exit_code=7, started=1.0, ended=2.0)) == 7
    assert G.result_code(_card("00001-t-a", "interrupted")) == G.EXIT_INTERRUPTED
    assert G.result_code(_card("00001-t-a", "cancelled")) == G.EXIT_CANCELLED
    never = _card("00001-t-a", "failed", exit_code=G.EXIT_NOT_STARTED, ended=2.0)
    assert G.result_code(never) == G.EXIT_NOT_STARTED
    out = cli(q, "submit", "--agent", "t", "--name", "own75", "--est-min", "1", "--",
              "sh", "-c", "exit 75")
    assert out.returncode == 1 and "reported as 1" in out.stdout, out.stdout + out.stderr
    assert card(q, "own75")["state"] == "failed" and card(q, "own75")["exit_code"] == 75
    bad = cli(q, "submit", "--agent", "t", "--name", "x", "--est-min", "1", "--progress-file",
              "m.jsonl", "--total-steps", "0", "--", "true")
    assert bad.returncode != 0 and "--total-steps must be positive" in bad.stderr


# A job that ends cleanly, then a cancel --kill or an interrupt that lands as it ends (its flag,
# argv[4], set late).
LATE_CANCEL = """
import sys, time, pathlib
sys.path.insert(0, sys.argv[1])
from controlroom import queue as G
p = G.Paths(pathlib.Path(sys.argv[2]))
job = sys.argv[3]
with G.locked(p):
    G.update(p, job, **{sys.argv[4]: True}, note="cancelled with --kill")
"""


@pytest.mark.parametrize("flag", ["cancel_requested", "interrupt_requested"])
def test_a_cancel_landing_as_the_job_ends_cleanly_leaves_it_done(q, flag):
    code = (f"import subprocess, sys; subprocess.run([sys.executable, '-c', {LATE_CANCEL!r}, "
            f"{str(ROOT / 'src')!r}, {str(q / 'state')!r}, __import__('os').environ['GPUJOB_ID'],"
            f" {flag!r}], check=True)")
    out = cli(q, "submit", "--agent", "t", "--name", "late", "--est-min", "1", "--",
              sys.executable, "-c", code)
    assert out.returncode == 0, out.stdout + out.stderr
    c = card(q, "late")
    assert c["state"] == "done" and c["exit_code"] == 0 and "it had ended by then" in c["note"]


GRACEFUL = """
import pathlib, signal, sys, time
signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(0))  # saves its state, exits 0
pathlib.Path(sys.argv[1]).write_text("up")
time.sleep(60)
"""


def test_a_cancel_that_stops_a_job_stays_a_cancel_whatever_the_job_exits_with(q):
    up = q / "up"
    sub = subprocess.Popen([sys.executable, str(GPUJOB), "submit", "--agent", "t", "--name",
                            "graceful", "--est-min", "1", "--", sys.executable, "-c", GRACEFUL,
                            str(up)], env=env(q), cwd=q, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
    wait_for(up.exists)
    assert cli(q, "cancel", card(q, "graceful")["id"], "--kill").returncode == 0
    assert sub.wait(TIMEOUT) == 0, sub.stdout.read()  # the job's own exit code
    c = card(q, "graceful")
    assert c["state"] == "cancelled" and c["exit_code"] == 0
    assert "it had ended by then" not in c["note"]


def pause_file(tmp: Path) -> dict | None:
    return G.pause_info(G.Paths(tmp / "state"))


def test_pause_now_interrupts_the_job_and_unpause_requeues_it_and_no_other(q):
    runs = q / "runs"
    x = submit(q, "x")  # interrupted by hand first: the pause must leave it alone
    wait_for(lambda: ran(q) == ["x"])
    assert card(q, "x")["wrapper_api"] == G.WRAPPER_API  # the wrapper stamps what it runs
    r = submit_run(q, "r", "--resumable", boot=None)
    w = submit(q, "w")
    out = cli(q, "interrupt", card(q, "x")["id"])
    assert out.returncode == 0 and "interrupted; requeue reruns it" in out.stdout, out.stderr
    assert x.wait(TIMEOUT) == G.EXIT_INTERRUPTED  # its submitter: requeue it
    cx = card(q, "x")
    assert cx["state"] == "interrupted" and "(gpujob interrupt)" in cx["note"]
    assert cx["exit_code"] == 128 + signal.SIGTERM
    wait_for(lambda: state(q, "r") == "running"
             and "step 5 of r" in Path(card(q, "r")["log"]).read_text())
    out = cli(q, "pause", "--now", "--note", "dinner\nmode: after_job")
    assert out.returncode == 0, out.stdout + out.stderr
    assert f"{r} interrupted" in out.stdout and "unpause requeues it" in out.stdout
    pz = pause_file(q)
    assert pz["mode"] == "now" and pz["interrupted"] == r  # the note's lines are one line
    assert pz["text"].startswith("user: paused ") and pz["text"].endswith(
        "from the command line, now: dinner mode: after_job")
    cr = card(q, "r")
    assert cr["state"] == "interrupted" and cr["checkpoint"] == str(
        runs / "r" / "resume" / "step_00000005")
    s = status(q)
    assert s["pause"] == pz and (s["holding"] or "").startswith("paused: user: paused")
    text = cli(q, "status").stdout
    assert "pause: YES since" in text and f"{r} interrupted, unpause requeues it" in text
    time.sleep(0.3)
    assert state(q, "w") == "waiting"  # paused: nothing starts
    refused = cli(q, "pause")
    assert refused.returncode != 0 and "paused already" in refused.stderr
    out = cli(q, "unpause")
    assert out.returncode == 0 and f"resumed: {r} requeued" in out.stdout, out.stderr
    assert not (runs / ".paused_user.txt").exists() and state(q, "x") == "interrupted"
    wait_for(lambda: len((runs / "r" / "argv.jsonl").read_text().splitlines()) == 2)
    assert card(q, "r")["command"][-1] == "--resume"  # from its newest checkpoint
    assert state(q, "w") == "waiting"  # r kept its place, ahead of w
    (q / "go_r").write_text("1")
    wait_for(lambda: ran(q)[-1] == "w")  # its old place: ahead of w
    release(q, "w", w)
    assert state(q, "r") == "done" and state(q, "x") == "interrupted"
    assert cli(q, "unpause").returncode != 0  # no pause on


def test_unpause_takes_a_job_already_requeued_and_a_fresh_rerun_renames_its_run_dir(q):
    runs = q / "runs"
    f = submit_run(q, "f", boot=None)
    wait_for(lambda: state(q, "f") == "running" and (runs / "f" / "argv.jsonl").exists())
    out = cli(q, "pause", "--now")
    assert out.returncode == 0 and "rerun from scratch after renaming" in out.stdout, out.stderr
    assert pause_file(q)["interrupted"] == f and state(q, "f") == "interrupted"
    # its agent's `gpujob wait` got 75 and requeued it: it waits, held by the pause
    out = cli(q, "requeue", f)
    assert out.returncode == 0 and "the old run dir is" in out.stdout, out.stderr
    time.sleep(0.3)
    assert state(q, "f") == "waiting"
    out = cli(q, "unpause")
    assert out.returncode == 0 and f"resumed: {f} already requeued" in out.stdout, out.stderr
    wait_for(lambda: state(q, "f") == "running" and (runs / "f" / "argv.jsonl").exists())
    assert len(list(runs.glob("f.interrupted-*"))) == 1 and "--resume" not in card(q, "f")[
        "command"]
    (q / "go_f").write_text("1")
    wait_for(lambda: state(q, "f") == "done")


def test_pause_after_the_job_lets_it_run_and_now_upgrades_it(q):
    a = submit(q, "a")
    wait_for(lambda: ran(q) == ["a"])
    b = submit(q, "b")
    out = cli(q, "pause")
    assert out.returncode == 0 and "runs on to its end" in out.stdout, out.stderr
    assert pause_file(q)["mode"] == "after_job" and pause_file(q)["interrupted"] is None
    assert "(after the current job)" in cli(q, "status").stdout
    time.sleep(0.2)
    assert state(q, "a") == "running"
    out = cli(q, "pause", "--now")  # the upgrade: the running job stops now
    assert out.returncode == 0, out.stdout + out.stderr
    assert a.wait(TIMEOUT) == G.EXIT_INTERRUPTED
    pz = pause_file(q)
    assert pz["mode"] == "now" and pz["interrupted"] == card(q, "a")["id"]
    assert "after the current job; now from the command line" in pz["text"]
    assert cli(q, "pause", "--now").returncode != 0  # paused now already
    assert cli(q, "unpause").returncode == 0
    wait_for(lambda: ran(q) == ["a", "a"])  # a first again: its old place, ahead of b
    (q / "go_a").write_text("1")
    wait_for(lambda: ran(q) == ["a", "a", "b"])
    release(q, "b", b)
    assert state(q, "a") == "done" and len(card(q, "a")["attempts"]) == 1


def test_interrupt_refuses_what_it_must_not_stop_and_the_pause_waits_for_an_old_wrapper(q):
    old = _card("00001-t-old", "running", wrapper_api=None)  # an older gpujob's wrapper runs it
    for c, why in ((_card("00001-t-w", "waiting"), "only a running job is interrupted"),
                   (_card("00001-t-h", "running", host="h1"), "runs on the rented host h1"),
                   (_card("00001-t-c", "running", cancel_requested=True), "cancelled already"),
                   (old, "started before interrupts existed")):
        assert why in G.interruptible(c)
    assert G.interruptible(_card("00001-t-ok", "running")) is None
    # asked before, and it still runs: interrupt sends the signals again
    assert G.interruptible(_card("00001-t-i", "running", interrupt_requested=True)) is None
    a = submit(q, "a")
    wait_for(lambda: ran(q) == ["a"])
    ida = card(q, "a")["id"]
    p = G.Paths(q / "state")
    with G.locked(p):
        G.update(p, ida, wrapper_api=None)  # as a wrapper from before the stamp left it
    refused = cli(q, "interrupt", ida)
    assert refused.returncode != 0 and "it can only finish" in refused.stderr
    refused = cli(q, "pause", "--now")
    assert refused.returncode != 0 and "pause after it instead" in refused.stderr
    assert pause_file(q) is None  # nothing written
    assert cli(q, "pause").returncode == 0
    refused = cli(q, "pause", "--now")  # nor as an upgrade, which says the pause stays as it is
    assert refused.returncode != 0 and "it can only finish" in refused.stderr
    assert refused.stderr.strip().splitlines()[-1].endswith(": the pause stays after it")
    assert pause_file(q)["mode"] == "after_job"
    time.sleep(0.2)
    assert state(q, "a") == "running"
    release(q, "a", a)
    assert state(q, "a") == "done"
    out = cli(q, "unpause")
    assert out.returncode == 0 and out.stdout.startswith("gpujob: resumed"), out.stdout
    assert "requeue" not in out.stdout  # this pause interrupted nothing


def test_a_pause_written_by_hand_and_an_interrupted_job_whose_wrapper_died(q):
    p = G.Paths(q / "state")
    p.paused.write_text("stop\nmode: soon\ninterrupted: not-an-id\n")
    pz = G.pause_info(p)
    assert pz["text"] == "stop" and pz["mode"] is None and pz["interrupted"] is None
    assert pz["since"] == p.paused.stat().st_mtime
    assert "pause: YES since" in cli(q, "status").stdout and "(by hand)" in cli(q, "status").stdout
    assert cli(q, "pause", "--now").returncode != 0  # only a pause after the job upgrades
    gone = subprocess.Popen(["true"])
    gone.wait()
    c = _card("00001-t-dead", "running", (gone.pid, 12345), interrupt_requested=True,
              note="interrupted 10-23 20:10 (gpujob interrupt)")
    G.write_json(G.card_path(p, c["id"]), c)
    assert G.clean(p) == ["00001-t-dead"]
    d = G.read_card(p, "00001-t-dead")
    assert d["state"] == "interrupted" and d["note"].startswith(
        "interrupted 10-23 20:10 (gpujob interrupt); its wrapper")
    out = cli(q, "unpause")
    assert out.returncode == 0 and "resumed" in out.stdout and not p.paused.exists()
    assert state(q, "00001-t-dead") == "interrupted"  # not this pause's job


def _sleeper(job: str, ignore_term: bool = False, undumpable: bool = False) -> subprocess.Popen:
    """A stand-in for a job and its wrapper: a sleeping process leading its own process group,
    GPUJOB_ID=<job> in its environment (as the queue's jobs have it), reaped as soon as it
    dies. ignore_term: it ignores SIGTERM, so only SIGKILL stops it. undumpable: it makes
    itself non-dumpable (prctl PR_SET_DUMPABLE 0), as kwin_wayland, systemd --user and
    firejailed programs are: its environment is then unreadable to its own user."""
    code = ("import signal, time\n"
            + ("signal.signal(signal.SIGTERM, signal.SIG_IGN)\n" if ignore_term else "")
            + ("import ctypes\nctypes.CDLL(None).prctl(4, 0, 0, 0, 0)\n" if undumpable else "")
            + "print('up', flush=True)\ntime.sleep(60)\n")
    proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True,
                            env={"GPUJOB_ID": job, "PATH": os.environ["PATH"]},
                            stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline() == "up\n"  # its SIGTERM handler is set
    threading.Thread(target=proc.wait, daemon=True).start()
    return proc


@pytest.fixture
def sleepers():
    """_sleeper, and every one still alive killed at the end."""
    started = []
    yield lambda job, **kw: started.append(_sleeper(job, **kw)) or started[-1]
    for proc in started:
        if proc.poll() is None:
            proc.kill()


@pytest.fixture
def lone(tmp_path, monkeypatch):
    """A scratch queue for calls made in this process: no dispatcher ever starts."""
    monkeypatch.setattr(G, "ensure_dispatcher", lambda p: None)
    p = G.Paths(tmp_path / "state")
    p.queue.mkdir(parents=True)
    return p


def _running(p: G.Paths, job: str, proc: subprocess.Popen, **extra) -> None:
    G.write_json(G.card_path(p, job),
                 _card(job, "running", (proc.pid, G.proc_start(proc.pid)), **extra))


def _reaped(proc: subprocess.Popen) -> None:
    wait_for(lambda: proc.poll() is not None)  # reaped: alive() no longer sees it


def test_pause_now_names_its_job_before_the_signal_so_a_resume_meanwhile_requeues_it(
        lone, sleepers, monkeypatch):
    x = sleepers("00001-t-x")
    _running(lone, "00001-t-x", x)
    G.write_json(G.card_path(lone, "00002-u-w"),
                 _card("00002-u-w", "waiting", ticket=2, order=2, agent="u"))
    real = G.interrupt
    resumed = []

    def resume_around_the_signal(p, job, why):
        assert G.pause_info(p)["interrupted"] == job  # named before the signal
        with pytest.raises(ValueError, match="00001-t-x is still being interrupted: unpause "
                                             "once it has stopped .*gpujob interrupt 00001-t-x"):
            G.unpause(p)  # it still runs: Resume waits for it
        done = real(p, job, why)
        _reaped(x)
        G.clean(p)
        resumed.append(G.unpause(p))  # from another tab, before pause has returned
        return done

    monkeypatch.setattr(G, "interrupt", resume_around_the_signal)
    out = G.pause(lone, True, "a test", "")
    assert resumed[0].startswith("resumed: 00001-t-x requeued ")
    assert out.endswith("; the pause was lifted meanwhile"), out
    assert G.read_card(lone, "00001-t-x")["state"] == "waiting"
    assert G.read_card(lone, "00002-u-w")["state"] == "waiting" and not lone.paused.exists()


def test_a_job_that_ends_before_pause_nows_signal_keeps_its_result_and_leaves_the_pause(
        lone, sleepers, monkeypatch):
    x = sleepers("00001-t-x")
    _running(lone, "00001-t-x", x)
    real = G.interrupt

    def it_ends_first(p, job, why):
        x.kill()
        _reaped(x)
        with G.locked(p):  # as its wrapper records the job's own end
            G.update(p, job, state="done", exit_code=0, ended=time.time())
        return real(p, job, why)

    monkeypatch.setattr(G, "interrupt", it_ends_first)
    out = G.pause(lone, True, "a test", "")
    assert out == ("paused; 00001-t-x was not interrupted: 00001-t-x is done: only a running "
                   "job is interrupted")
    pz = G.pause_info(lone)
    assert pz["mode"] == "now" and pz["interrupted"] is None  # nothing for Resume to requeue
    assert G.unpause(lone) == "resumed" and G.read_card(lone, "00001-t-x")["state"] == "done"
    y = sleepers("00002-t-y")
    _running(lone, "00002-t-y", y)

    def cancelled_first(p, job, why):
        with G.locked(p):  # `gpujob cancel --kill` got there first
            G.update(p, job, cancel_requested=True, note="cancelled with --kill")
        return real(p, job, why)

    monkeypatch.setattr(G, "interrupt", cancelled_first)
    out = G.pause(lone, True, "a test", "")
    assert out == "paused; 00002-t-y was not interrupted: 00002-t-y is being cancelled already"
    assert G.pause_info(lone)["interrupted"] is None  # Resume never reruns a cancelled job


def test_an_interrupt_whose_caller_was_stopped_is_sent_again_and_resume_then_requeues(
        lone, sleepers, monkeypatch):
    x = sleepers("00001-t-x", ignore_term=True)
    _running(lone, "00001-t-x", x)

    def ctrl_c(pgid):
        os.killpg(pgid, signal.SIGTERM)
        raise KeyboardInterrupt  # the user gives up during the job's grace

    with monkeypatch.context() as m:
        m.setattr(G, "kill_group", ctrl_c)
        with pytest.raises(KeyboardInterrupt):
            G.pause(lone, True, "a test", "")
    c = G.read_card(lone, "00001-t-x")
    assert x.poll() is None and c["state"] == "running" and c["interrupt_requested"]
    assert G.interruptible(c) is None
    with pytest.raises(ValueError, match="still being interrupted.*gpujob interrupt 00001-t-x"):
        G.unpause(lone)
    monkeypatch.setattr(G, "KILL_GRACE_S", 0.5)
    out = G.interrupt(lone, "00001-t-x", "again")
    assert out.startswith("interrupt re-sent (it was asked before, and the job still ran); ")
    _reaped(x)  # SIGTERM ignored: SIGKILL after the grace
    G.clean(lone)
    c = G.read_card(lone, "00001-t-x")
    assert c["state"] == "interrupted" and "(the user paused the GPU from a test)" in c["note"]
    assert "again" not in c["note"]  # the first ask's note stays
    assert G.unpause(lone).startswith("resumed: 00001-t-x requeued ")
    assert G.read_card(lone, "00001-t-x")["state"] == "waiting" and not lone.paused.exists()


IN_USERNS = """
import sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from controlroom import queue as G
G.ensure_dispatcher = lambda p: None
p = G.Paths(Path(sys.argv[2]))
print(G.job_processes(G.read_card(p, sys.argv[3])))
try:
    print("unpause:", G.unpause(p))
except ValueError as e:
    print("refused:", e)
"""


def test_a_job_seen_from_a_sandboxs_user_namespace_still_runs(lone, sleepers):
    """A sandboxed caller runs in a user namespace (uid_map "1000 1000 1"), where every
    other process's /proc/<pid>/environ is EACCES: a process of ours in the job's process group
    counts as the job's there, so Resume refuses to rerun a job that still runs."""
    left = sleepers("00001-t-x")  # the interrupted job's process, still alive
    G.write_json(G.card_path(lone, "00001-t-x"), _card(
        "00001-t-x", "interrupted", (left.pid, G.proc_start(left.pid)), ended=time.time(),
        interrupt_requested=True))
    G.write_atomic(lone.paused, b"user: a test\nmode: now\nsince: 1\ninterrupted: 00001-t-x\n")
    out = subprocess.run(["unshare", "--user", "--map-current-user", "--net", sys.executable,
                          "-I", "-c", IN_USERNS, str(ROOT / "src"), str(lone.state),
                          "00001-t-x"], capture_output=True, text=True, timeout=TIMEOUT)
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines() == [
        f"[{left.pid}]", f"refused: 00001-t-x: its job still runs (pids {left.pid}); requeue it "
                         "once they are gone"]
    assert left.poll() is None and lone.paused.exists()
    left.kill()
    _reaped(left)
    assert G.unpause(lone).startswith("resumed: 00001-t-x requeued ")


DROP_IN_USERNS = """
import sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from controlroom import queue as G
p = G.Paths(Path(sys.argv[2]))
card = G.read_card(p, sys.argv[3])
print(G.job_processes(card), G.job_processes(card, suspects=True))
print(G.cancel(p, sys.argv[3], kill=False, why="dropped from the page"))
"""


def test_a_process_group_whose_leader_is_not_the_cards_wrapper_is_never_killed(lone, sleepers):
    """Pids wrap, and an interrupted card keeps its pgid for days: the number may belong to any
    program of the user's by now. A process whose environment cannot be read (a non-dumpable
    one here; every process outside it, from a sandbox's user namespace) is the job's
    only while the group's leader is the card's own wrapper; else a drop never kills it, and
    one that may be the job's (started between the wrapper's start and the card's end) makes
    the drop and a rerun refuse."""
    now = time.time()
    other = sleepers("00077-z-other", undumpable=True)  # a group that reused an old card's pgid
    with pytest.raises(PermissionError):
        Path(f"/proc/{other.pid}/environ").read_bytes()
    G.write_json(G.card_path(lone, "00002-t-old"), _card(
        "00002-t-old", "interrupted", (other.pid, 1), started=now - 90000, ended=now - 86400))
    old = G.read_card(lone, "00002-t-old")
    assert G.job_processes(old) == [] and G.job_processes(old, suspects=True) == []
    assert G.cancel(lone, "00002-t-old", kill=False) == "dropped after its interruption"
    time.sleep(0.2)
    assert other.poll() is None  # never killed
    # one that started while the card's job ran (its wrapper gone): it may be the job's
    maybe = sleepers("00003-t-maybe", undumpable=True)
    gone = subprocess.Popen(["true"])
    gone.wait()
    G.write_json(G.card_path(lone, "00003-t-maybe"), _card(
        "00003-t-maybe", "interrupted", (gone.pid, G.proc_start(maybe.pid) - 1), pgid=maybe.pid,
        ended=time.time()))
    card = G.read_card(lone, "00003-t-maybe")
    assert G.job_processes(card) == [] and G.job_processes(card, suspects=True) == [maybe.pid]
    with pytest.raises(ValueError, match=(
            rf"00003-t-maybe: pids {maybe.pid} in its old process group {maybe.pid} may be its "
            r"job's, .*nothing dropped or killed\. Run `gpujob cancel 00003-t-maybe` "
            "from a shell")):
        G.cancel(lone, "00003-t-maybe", kill=False)
    with pytest.raises(ValueError, match="00003-t-maybe: its job still runs"):
        G.requeue(lone, "00003-t-maybe")  # a rerun beside it could run it twice
    assert maybe.poll() is None and G.read_card(lone, "00003-t-maybe")["state"] == "interrupted"
    # the leader is the card's own wrapper: its group is the job's, readable or not
    led = sleepers("00004-t-led", undumpable=True)
    G.write_json(G.card_path(lone, "00004-t-led"), _card(
        "00004-t-led", "running", (led.pid, G.proc_start(led.pid))))
    assert G.job_processes(G.read_card(lone, "00004-t-led")) == [led.pid]
    # seen from a sandbox's user namespace: a dumpable group is unreadable there too
    seen = sleepers("00078-z-seen")
    G.write_json(G.card_path(lone, "00005-t-ns"), _card(
        "00005-t-ns", "interrupted", (seen.pid, 1), started=now - 90000, ended=now - 86400))
    out = subprocess.run(["unshare", "--user", "--map-current-user", "--net", sys.executable,
                          "-I", "-c", DROP_IN_USERNS, str(ROOT / "src"), str(lone.state),
                          "00005-t-ns"], capture_output=True, text=True, timeout=TIMEOUT)
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines() == ["[] []", "dropped after its interruption"]
    time.sleep(0.2)
    assert seen.poll() is None


def test_a_running_card_of_an_earlier_boot_signals_no_process_of_this_one(lone, sleepers):
    """A card left running by an earlier boot names a pid and start time that a process of this
    boot may have too (another program of the user's here): cancel --kill and interrupt signal
    only a wrapper alive on the card's boot, or the job's own processes, and say when there was
    nothing to signal."""
    for job, verb in (("00001-t-kill", "kill"), ("00002-t-stop", "interrupt")):
        other = sleepers(f"0007{job[4]}-z-other", undumpable=True)
        G.write_json(G.card_path(lone, job), _card(
            job, "running", (other.pid, G.proc_start(other.pid)), boot="an-earlier-boot"))
        assert not G.wrapper_alive(G.read_card(lone, job))
        assert G.job_processes(G.read_card(lone, job), suspects=True) == []
        if verb == "kill":
            assert G.cancel(lone, job, kill=True) == (
                "nothing left to kill (it had ended): cancelled")
        else:
            assert G.interrupt(lone, job, "a test").startswith("interrupted; requeue reruns it")
        time.sleep(0.2)
        assert other.poll() is None  # never signalled
    assert G.read_card(lone, "00001-t-kill")["note"] == (
        "cancelled: the machine rebooted while it ran")


def test_a_new_pause_within_the_second_keeps_the_job_it_names(lone, sleepers, monkeypatch):
    """pause now, Resume and pause now again, all within one second: the first pause's last step
    (it clears the name of a job that ended on its own) must tell its pause from the new one, by
    its time to full precision."""
    x = sleepers("00001-t-x")
    _running(lone, "00001-t-x", x)
    y = sleepers("00002-t-y")
    _running(lone, "00002-t-y", y)  # runs once x is stopped (a stand-in: no dispatcher here)
    real = G.interrupt
    second = []

    def resumed_and_paused_again(p, job, why):
        done = real(p, job, why)
        _reaped(x)
        G.clean(p)
        G.unpause(p)  # x requeued: waiting
        monkeypatch.setattr(G, "interrupt", real)
        second.append(G.pause(p, True, "a second test", ""))  # names y, the local GPU's job now
        return done

    monkeypatch.setattr(G, "interrupt", resumed_and_paused_again)
    first = G.pause(lone, True, "a test", "")
    assert first.endswith("; the pause was lifted meanwhile"), first
    assert second[0].startswith("paused; 00002-t-y interrupted"), second
    pz = G.pause_info(lone)
    assert pz["interrupted"] == "00002-t-y" and "a second test" in pz["text"]


def test_resume_lifts_a_pause_whose_named_card_is_gone(lone):
    G.write_atomic(lone.paused, b"user: a test\nmode: now\nsince: 1\ninterrupted: 00009-t-gone\n")
    assert G.unpause(lone) == ("resumed: 00009-t-gone, which the pause named, is not in the "
                               "queue: nothing requeued")
    assert not lone.paused.exists()


def test_a_job_starts_with_no_interrupt_asked_whatever_an_older_requeue_left(q):
    """An older gpujob's requeue (a page or a rented host's worker not restarted yet) leaves
    interrupt_requested set on the waiting card: its wrapper clears it as the job starts, so
    the job can be interrupted, and its end is not taken for one that came too late."""
    pause = q / "state" / "paused_user.txt"
    pause.write_text("user: while the card is set up\n")
    a = submit(q, "a")
    p = G.Paths(q / "state")
    with G.locked(p):
        G.update(p, card(q, "a")["id"], interrupt_requested=True)
    pause.unlink()
    wait_for(lambda: ran(q) == ["a"])
    c = card(q, "a")
    assert c["state"] == "running" and c["interrupt_requested"] is False
    assert G.interruptible(c) is None
    release(q, "a", a)
    c = card(q, "a")
    assert c["state"] == "done" and "it had ended by then" not in c["note"]


def test_a_read_only_command_on_a_state_never_used_prints_it_empty_and_makes_nothing(q):
    """Only the commands that write make the state's directories: status and list on a state
    nobody has used yet (the queue's, the broker's) say it is empty, and leave no trace."""
    (q / "state").rmdir()  # the q fixture's
    for script, args in ((GPUJOB, ["status"]), (GPUJOB, ["list", "--all"]),
                         (ROOT / "bin" / "broker", ["status"]),
                         (ROOT / "bin" / "broker", ["status", "--json"])):
        out = cli(q, *args, script=script)
        assert out.returncode == 0, (args, out.stdout + out.stderr)
    s = status(q)
    assert s["running"] == [] and s["waiting"] == [] and s["dispatcher"] is None
    assert not (q / "state").exists() and not (q / "xdg-state").exists()


def dispatch_log(tmp: Path) -> str:
    return (tmp / "state" / "queue" / "logs" / "dispatcher.log").read_text()


def test_a_card_waits_for_its_vram_and_one_that_declares_less_fits_beside_a_game(q):
    """A card is a GPU job like any: the broker starts it when the VRAM it declares (--vram-mib,
    else the card kind's 7000) and the headroom fit, to the MiB; until then the dispatcher says
    the broker's reason. The queue keeps no gate of its own: no setting, no `gpujob gate`."""
    gpu(q, 8291)  # a game holds the GPU: 1949 MiB free
    a = submit(q, "a")
    why = ("VRAM: needs 7000 MiB + 500 headroom, 1949 of 10240 MiB free (8291 MiB in other "
           "programs, 0 held by GPU jobs)")
    wait_for(lambda: dispatcher(q)["status"] == f"holding: {why}")
    assert state(q, "a") == "waiting" and ran(q) == []
    assert status(q)["holding"] == why and why in cli(q, "status").stdout
    gpu(q, 2741)  # 7499 free: one MiB short
    wait_for(lambda: "7499 of 10240 MiB free" in dispatcher(q)["status"])
    gpu(q, 2740)
    wait_for(lambda: ran(q) == ["a"])
    gpu(q, 8291)
    b = submit(q, "b", "--vram-mib", "1449")  # 1449 + 500: it fits beside the game
    assert card(q, "b")["min_free_mib"] == 1449
    release(q, "a", a)
    wait_for(lambda: ran(q) == ["a", "b"])
    release(q, "b", b)
    log = dispatch_log(q)
    assert "GPU busy" not in log and "VRAM gate" not in log, log
    out = cli(q, "gate")
    assert out.returncode == 2 and "gpujob gate" not in out.stderr


@pytest.mark.parametrize("given", [["--vram-mib", "3000"], ["--min-free-mib", "3000"]])
def test_submit_takes_the_vram_a_card_declares_under_either_name(q, given):
    out = cli(q, "submit", "--agent", "t", "--name", "x", "--est-min", "1", "--lane", "remote",
              "--detach", *given, "--", "true")
    assert out.returncode == 0, out.stdout + out.stderr
    assert card(q, "x")["min_free_mib"] == 3000


@pytest.mark.parametrize("given", [["--vram-mib", "0"], ["--min-free-mib", "0"],
                                   ["--vram-mib", "-1"]])
def test_submit_refuses_a_card_that_declares_no_vram(q, given):
    out = cli(q, "submit", "--agent", "t", "--name", "x", "--est-min", "1", "--detach", *given,
              "--", "true")
    assert out.returncode == 1 and card(q, "x") is None
    assert "--vram-mib must be above 0: a GPU job declares the VRAM it needs" in out.stderr


def test_the_last_check_before_the_exec_reads_the_gpu_too(q, capsys):
    p = G.Paths(q / "state")
    p.queue.mkdir()
    G.write_json(G.card_path(p, "00001-t-a"), _card("00001-t-a", "waiting",
                                                    log=str(q / "a.log")))
    with G.locked(p):  # the dispatcher picked a with the GPU free; then a game starts
        assert G.pick(p, G.cards(p), A.gpu_reading())[0]["id"] == "00001-t-a"
    gpu(q, 8291)
    handlers = {sig: signal.getsignal(sig) for sig in G.STOP_SIGNALS}  # run_job sets its own
    try:
        assert G.run_job(p, "00001-t-a", -1) == 0
    finally:
        for sig, h in handlers.items():
            signal.signal(sig, h)
    assert G.read_card(p, "00001-t-a")["state"] == "waiting"
    assert ("no longer due (VRAM: needs 7000 MiB + 500 headroom, 1949 of 10240 MiB free (8291 MiB "
            "in other programs, 0 held by GPU jobs))") in capsys.readouterr().out


def test_the_broker_judges_a_card_by_the_reading_the_dispatcher_publishes(q):
    """The dispatcher reads the GPU (G.reading, adapters.gpu_reading) only while a card is due,
    publishes it and hands it to the broker: what programs can have is the device's memory less
    the driver's reservation, which the device's own count takes for free."""
    p = G.Paths(q / "state")
    p.queue.mkdir()
    (q / "gpu_reserved.txt").write_text("335\n")
    (q / "gpu_procs.txt").write_text(f"{2**22 + 1} 300 /usr/bin/game G\n")  # no real pid
    gpu(q, 300)
    assert G.reading(p, G.cards(p)) is None and smi_calls(q) == 0  # no card due: no reading
    c = _card("00001-t-a", "waiting", log=str(q / "a.log"), min_free_mib=9200)
    G.write_json(G.card_path(p, c["id"]), c)
    count = {"used": 300, "total": 10240, "processes": [], "at": time.time()}  # the device's
    assert B.card_why(p, c, count) is None  # 9940 MiB "free": the card would start
    mem = G.reading(p, G.cards(p))
    assert smi_calls(q) == 1
    assert (mem["total"], mem["used"], mem["reserved"]) == (9905, 300, 335)
    assert mem["processes"] == [{"pid": 2**22 + 1, "mib": 300, "name": "game", "type": "G"}]
    assert G.published_gpu(p) == mem  # what status, the submitters and the page see
    assert B.card_why(p, c, mem) == ("VRAM: needs 9200 MiB + 500 headroom, 9605 of 9905 MiB free "
                                     "(300 MiB in other programs, 0 held by GPU jobs)")
    judged = []
    real = B.card_why
    with G.locked(p):
        G.write_json(G.card_path(p, c["id"]), c | {"min_free_mib": 9105})
        with pytest.MonkeyPatch.context() as m:
            m.setattr(B, "card_why", lambda p, card, gpu: judged.append(gpu) or real(p, card, gpu))
            assert G.pick(p, G.cards(p), mem) == (G.read_card(p, c["id"]), None)
            assert G.pick(p, G.cards(p), mem, machine=False)[0]["id"] == c["id"]
    assert judged == [mem]  # machine=False asks only whose turn it is


def test_a_failing_nvidia_smi_holds_the_gpu_jobs_until_it_answers(q):
    """The GPU that cannot be read fails closed (docs/DESIGN.md section 5): the job waits, says
    why, and starts once nvidia-smi answers again."""
    (q / "gpu_fail").touch()
    a = submit(q, "a")
    wait_for(lambda: "NVIDIA-SMI has failed" in (dispatcher(q).get("status") or ""))
    time.sleep(0.5)  # ten rounds of the dispatcher: a waits
    assert ran(q) == [] and state(q, "a") == "waiting"
    assert dispatcher(q)["status"] == ("holding: GPU: nvidia-smi failed: exit 9: NVIDIA-SMI has "
                                       "failed: a test says so")
    (q / "gpu_fail").unlink()
    wait_for(lambda: ran(q) == ["a"])
    release(q, "a", a)


# A job whose attempts follow a plan (argv[3], one word per attempt): "game" (a game takes the
# GPU and the job dies of an OOM), "oom" (an OOM of its own, the GPU otherwise free), "cuda" (the
# CUDA driver's OOM, the GPU otherwise free), "late" (an OOM of its own 1.5 s after its start),
# "bug" (the game holds the GPU, but the job fails on its own, exit 2) or "ok".
PLANNED = """
import pathlib, sys, time
d, n, plan = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(",")
k = len(list(d.glob(f"try_{n}_*"))) + 1
(d / f"try_{n}_{k}").write_text("1")
step = plan[k - 1]
print(f"attempt {k}: {step}", flush=True)
if step in ("game", "bug"):
    (d / "gpu.txt").write_text("8291, 10240\\n")
if step == "late":
    time.sleep(1.5)
if step in ("game", "oom", "late"):
    print("jax.errors.JaxRuntimeError: RESOURCE_EXHAUSTED: Out of memory while trying to "
          "allocate 2.40GiB with allocator GPU_0_bfc on device 0.", flush=True)
    sys.exit(1)
if step == "cuda":
    print("RuntimeError: Unable to initialize backend 'cuda': INTERNAL: no supported devices "
          "found for platform CUDA: CUDA_ERROR_OUT_OF_MEMORY: out of memory", flush=True)
    sys.exit(1)
sys.exit(2 if step == "bug" else 0)
"""


def planned_command(tmp: Path, name: str, plan: str) -> list[str]:
    return [sys.executable, "-c", PLANNED, str(tmp), name, plan]


def planned(tmp: Path, name: str, plan: str, *opts: str,
            extra_env: dict | None = None) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, str(GPUJOB), "submit", "--agent", "t", "--name",
                             name, "--est-min", "1", *opts, "--",
                             *planned_command(tmp, name, plan)],
                            env=env(tmp) | (extra_env or {}), cwd=tmp,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


CROWDED = "OOM while 8291 MiB was held by others (1949 MiB free, it declared 7000)"


def test_an_oom_while_other_programs_hold_the_gpu_goes_back_to_wait_for_its_vram(q):
    """Crowded out: less VRAM is free after its OOM than its lease declared (the card kind's
    7000), so it did not fail on its own."""
    sub = planned(q, "crowded", "game,bug")
    wait_for(lambda: card(q, "crowded") is not None and card(q, "crowded")["attempts"])
    c = card(q, "crowded")  # crowded out: back in the queue, not failed
    assert c["state"] == "waiting" and CROWDED in c["note"]
    [first] = c["attempts"]
    assert first["state"] == "interrupted" and first["exit_code"] == 1
    assert first["note"] == CROWDED
    wait_for(lambda: dispatcher(q)["status"].startswith("holding: VRAM: needs 7000 MiB"))
    assert not (q / "try_crowded_2").exists()
    gpu(q, 300)  # the game is over
    # the rerun fails on its own while the game is back: its own output holds no OOM (the first
    # attempt's, earlier in the same log, does not count), so it is a failure
    assert sub.wait(TIMEOUT) == 2, sub.stdout.read()
    c = card(q, "crowded")
    assert c["state"] == "failed" and c["exit_code"] == 2 and len(c["attempts"]) == 1
    assert f"again: interrupted ({CROWDED})" in dispatch_log(q)


def test_an_oom_with_the_vram_it_declared_free_is_its_own(q):
    """The game leaves 1949 MiB free, and the card declared 1449: no other program kept it from
    what it asked for, so its OOM is its own (an early one: its one rerun, which fits beside the
    game)."""
    sub = planned(q, "small", "game,ok", "--vram-mib", "1449")
    assert sub.wait(TIMEOUT) == 0, sub.stdout.read()
    c = card(q, "small")
    [first] = c["attempts"]
    assert c["state"] == "done" and first["state"] == "failed" and first["early_oom_rerun"]
    assert first["note"].startswith("early OOM ") and first["note"].endswith(
        "; 9940 MiB free at its start, 1949 MiB free after it")


def test_an_early_oom_with_the_gpu_otherwise_free_reruns_once_and_never_again(q):
    sub = planned(q, "own", "oom,oom")
    assert sub.wait(TIMEOUT) == 1, sub.stdout.read()  # the submitter waited for the rerun
    c = card(q, "own")
    assert c["state"] == "failed" and c["exit_code"] == 1  # the rerun's own result
    [first] = c["attempts"]  # one automatic rerun, then a failure like any other
    assert first["state"] == "failed" and first["exit_code"] == 1 and first["early_oom_rerun"]
    assert first["note"].startswith("early OOM ") and first["note"].endswith(
        " s after its start; 9940 MiB free at its start, 9940 MiB free after it")
    assert (q / "try_own_2").exists() and not (q / "try_own_3").exists()
    assert c["command"] == first["command"] == planned_command(q, "own", "oom,oom")
    log = Path(c["log"]).read_text().splitlines()  # both attempts, the wrapper's word between
    said = [ln for ln in log if ln.startswith("attempt ")
            or ln.startswith("jax.errors.JaxRuntimeError: RESOURCE_EXHAUSTED")]
    assert [ln.split(":")[0] for ln in said] == ["attempt 1", "jax.errors.JaxRuntimeError",
                                                 "attempt 2", "jax.errors.JaxRuntimeError"]
    words = [ln for ln in log if ln.startswith(f"{G.WRAPPER_TAG} {c['id']} failed")]
    assert len(words) == 2 and "requeued automatically, once, after an early OOM" in words[0]
    assert ": waiting again: requeued automatically, once, after an early OOM" in dispatch_log(q)


def test_an_early_oom_reruns_the_same_command_as_a_failed_requeue_would(q):
    for name in ("fit", "res"):  # what the first attempts left in their run dirs
        (q / "runs" / name).mkdir()
        (q / "runs" / name / "config.json").write_text(name)
    fit = planned(q, "fit", "cuda,ok", "--run-dir", "runs/fit")
    res = planned(q, "res", "oom,ok", "--run-dir", "runs/res", "--resumable")
    assert fit.wait(TIMEOUT) == 0, fit.stdout.read()
    assert res.wait(TIMEOUT) == 0, res.stdout.read()
    c = card(q, "fit")  # the CUDA driver's OOM counts too
    [first] = c["attempts"]
    assert c["state"] == "done" and first["state"] == "failed" and first["early_oom_rerun"]
    assert c["command"] == first["command"] == planned_command(q, "fit", "cuda,ok")
    [old] = (q / "runs").glob("fit.failed-*")  # a fresh rerun: the old run dir moved aside
    assert (old / "config.json").read_text() == "fit" and not (q / "runs" / "fit").exists()
    assert f"fresh rerun; the old run dir is {old}" in c["note"]
    c = card(q, "res")  # a resumable job reruns with --resume, in its own run dir
    [first] = c["attempts"]
    assert c["state"] == "done" and first["early_oom_rerun"]
    assert c["command"] == [*planned_command(q, "res", "oom,ok"), "--resume"]
    assert (q / "runs" / "res" / "config.json").read_text() == "res"
    assert not list((q / "runs").glob("res.*"))


def test_an_oom_later_in_a_run_is_a_failure_with_no_rerun(q):
    sub = planned(q, "late", "late", extra_env={"CONTROLROOM_EARLY_OOM_S": "0.5"})
    assert sub.wait(TIMEOUT) == 1, sub.stdout.read()
    c = card(q, "late")
    assert c["state"] == "failed" and c["attempts"] == [] and c["exit_code"] == 1


def test_a_crowded_out_attempt_does_not_use_up_the_early_oom_rerun(q):
    sub = planned(q, "both", "game,oom,oom")
    wait_for(lambda: card(q, "both") is not None and card(q, "both")["attempts"])
    wait_for(lambda: dispatcher(q)["status"].startswith("holding: VRAM: needs 7000 MiB"))
    gpu(q, 300)  # the game is over: the rerun dies of an OOM of its own, early
    assert sub.wait(TIMEOUT) == 1, sub.stdout.read()
    c = card(q, "both")
    crowded, early = c["attempts"]
    assert crowded["state"] == "interrupted" and "early_oom_rerun" not in crowded
    assert early["state"] == "failed" and early["early_oom_rerun"]
    assert c["state"] == "failed" and (q / "try_both_3").exists()
    assert not (q / "try_both_4").exists()


def test_requeue_failed_reruns_a_failed_job_in_its_place(q):
    flaky = ("if [ -e marker_$0 ]; then echo second run; "
             "else touch marker_$0; echo first run; exit 3; fi")
    for name in ("f1", "f2"):
        out = cli(q, "submit", "--agent", "t", "--name", name, "--est-min", "1", "--",
                  "sh", "-c", flaky, name)
        assert out.returncode == 3, out.stdout + out.stderr
    f1, f2 = card(q, "f1")["id"], card(q, "f2")["id"]
    out = cli(q, "submit", "--agent", "t", "--name", "fine", "--est-min", "1", "--", "true")
    assert out.returncode == 0
    refused = cli(q, "requeue", "--failed", card(q, "fine")["id"], "--agent", "t")
    assert refused.returncode != 0 and "is done: --failed requeues only a failed" in refused.stderr
    refused = cli(q, "requeue", "--failed", f1, "--agent", "other")
    assert refused.returncode != 0 and "only t or the orchestrator" in refused.stderr
    refused = cli(q, "requeue", "--failed", f1)
    assert refused.returncode != 0 and "--agent" in refused.stderr
    refused = cli(q, "requeue", f1)  # a plain requeue is for interrupted jobs
    assert refused.returncode != 0 and "requeue --failed" in refused.stderr
    block = submit(q, "block")  # the GPU is busy with another job while they requeue
    wait_for(lambda: ran(q) == ["block"])
    later = cli(q, "submit", "--agent", "t", "--name", "later", "--est-min", "1", "--detach",
                "--", "true")
    assert later.returncode == 0
    assert cli(q, "requeue", "--failed", f1, "--agent", "t").returncode == 0  # its owner
    assert cli(q, "requeue", "--failed", f2, "--agent", "orchestrator").returncode == 0
    order = [c["id"] for c in status(q)["waiting"]]
    assert order.index(f1) < order.index(card(q, "later")["id"])  # its place: before later
    assert order.index(f2) < order.index(card(q, "later")["id"])
    release(q, "block", block)
    wait_for(lambda: all(card(q, n)["state"] == "done" for n in ("f1", "f2", "later")))
    for name in ("f1", "f2"):
        c = card(q, name)
        assert c["agent"] == "t" and c["exit_code"] == 0
        [before] = c["attempts"]
        assert before["state"] == "failed" and before["exit_code"] == 3
        assert before["log"] == c["log"] + ".1"
        def said(log):  # the job's own lines (the wrapper's quote the command)
            return [ln for ln in Path(log).read_text().splitlines()
                    if not ln.startswith(G.WRAPPER_TAG)]
        assert said(before["log"]) == ["first run"] and said(c["log"]) == ["second run"]


BUSY_WHY = ("VRAM: needs 7000 MiB + 500 headroom, 1949 of 10240 MiB free (8291 MiB in other "
            "programs, 0 held by GPU jobs)")


def test_a_card_naming_no_vram_need_declares_the_card_kinds(q):
    p = G.Paths(q / "state")
    p.queue.mkdir()
    G.write_json(G.card_path(p, "00001-t-any"), _card("00001-t-any", "waiting"))
    [c] = G.cards(p)
    assert c["min_free_mib"] is None and config.kinds()["card"]["vram"] == 7000
    busy = {"used": 8291, "total": 10240, "processes": [], "at": time.time()}
    assert G.pick(p, G.cards(p), busy) == (None, BUSY_WHY)
    with G.locked(p):
        G.update(p, "00001-t-any", note="changed")
    # the kind's VRAM is read at each pick, never written onto the card
    assert json.loads(G.card_path(p, "00001-t-any").read_text())["min_free_mib"] is None


def test_lane_parsing():
    for ok in (None, "local", "remote", "remote:a100", "remote:cloud1"):
        G.check_lane(ok)
    for bad in ("", "cloud", "Local", "remote:", "local:cloud1", "none"):  # "none": the CLI's
        with pytest.raises(ValueError, match="--lane must be local, remote or remote:"):
            G.check_lane(bad)
    assert [G.runs_here({"lane": lane}) for lane in (None, "local", "remote", "remote:x")] == [
        True, True, False, False]


def test_lanes_keep_remote_cards_off_the_local_gpu_and_remote_jobs_do_not_hold_it(q):
    """docs/REMOTE_LANE.md: a card with lane remote waits for a rented host's worker (a
    project's own); a job running there leaves the local GPU free."""
    out = cli(q, "submit", "--agent", "test", "--name", "far", "--est-min", "1", "--lane",
              "remote", "--detach", "--", sys.executable, "-c", JOB, str(q), "far")
    assert out.returncode == 0 and "a rented host's worker runs it" in out.stdout, out.stderr
    far = card(q, "far")
    assert far["lane"] == "remote" and far["host"] is None
    p = G.Paths(q / "state")
    assert not G.dispatcher_running(p)  # nothing here runs it: no dispatcher was started
    with G.locked(p):  # a rented host's worker runs it (faked: this test process is its runner)
        G.update(p, far["id"], state="running", host="rented", started=time.time(),
                 boot_id=G.boot_id(), pid=os.getpid(), pid_start=G.proc_start(os.getpid()),
                 pgid=os.getpgid(0))
    near = submit(q, "near")  # no lane: this machine's GPU, at once
    wait_for(lambda: ran(q) == ["near"])
    text = cli(q, "status").stdout
    assert f"remote rented: {far['id']} (other/test) running" in text
    assert f"GPU: {card(q, 'near')['id']} (other/test) running" in text
    assert {(c["name"], c["lane"], c["host"]) for c in status(q)["running"]} == {
        ("far", "remote", "rented"), ("near", None, None)}
    rows = cli(q, "list").stdout.splitlines()
    assert any(r.startswith(far["id"]) and " remote@rented " in r for r in rows), rows
    release(q, "near", near)
    wait_for(lambda: "GPU: no job" in cli(q, "status").stdout)  # the remote job is not this GPU's
    assert f"remote rented: {far['id']}" in cli(q, "status").stdout
    with G.locked(p):  # back in the queue: the local dispatcher never takes it
        G.update(p, far["id"], state="waiting", host=None, started=None, pid=None,
                 pid_start=None, pgid=None)
    wait_for(lambda: not G.dispatcher_running(p))  # near's dispatcher idles out
    out = cli(q, "dispatch")  # a dispatcher in the foreground: idles out, never runs `far`
    assert out.returncode == 0 and "nothing to run" in out.stdout, out.stdout + out.stderr
    assert ran(q) == ["near"] and state(q, "far") == "waiting"
    bad = cli(q, "submit", "--agent", "test", "--name", "bad", "--est-min", "1", "--lane",
              "cloud", "--detach", "--", "true")
    assert bad.returncode != 0 and "--lane must be local, remote or remote:" in bad.stderr


def test_pick_takes_only_this_machines_lanes_and_a_remote_job_leaves_the_gpu_free(tmp_path):
    p = G.Paths(tmp_path / "state")
    p.queue.mkdir(parents=True)
    for i, (name, lane) in enumerate([("far", "remote"), ("tag", "remote:a100"),
                                      ("near", "local"), ("free", None)], 1):
        c = _card(f"{i:05d}-t-{name}", "waiting", ticket=i, order=i, lane=lane)
        G.write_json(G.card_path(p, c["id"]), c)
    ok = {"used": 300, "total": 10240, "processes": [], "at": time.time()}
    busy = {"used": 8291, "total": 10240, "processes": [], "at": time.time()}
    assert [c["id"] for c in G.waiting_order(p, G.cards(p))] == [  # this machine's pool first
        "00003-t-near", "00004-t-free", "00001-t-far", "00002-t-tag"]
    assert G.pick(p, G.cards(p), ok)[0]["id"] == "00003-t-near"
    with G.locked(p):  # a job on a rented host holds neither this GPU nor its VRAM
        G.update(p, "00001-t-far", state="running", host="cloud1")
    assert G.pick(p, G.cards(p), ok)[0]["id"] == "00003-t-near"
    assert G.pick(p, G.cards(p), busy) == (None, BUSY_WHY)
    with G.locked(p):  # a job on this GPU holds it
        G.update(p, "00003-t-near", state="running")
    assert G.pick(p, G.cards(p), ok) == (None, "running job 00003-t-near")
    with G.locked(p):  # only a card for a rented host waits: nothing for this GPU
        G.update(p, "00003-t-near", state="done")
        G.update(p, "00004-t-free", state="done")
    assert G.pick(p, G.cards(p), ok) == (None, None)
    all_cards = G.cards(p)
    assert G.wait_line(p, G.read_card(p, "00002-t-tag"), all_cards) == (
        "gpujob: 00002-t-tag waiting, 1 of 1 for rented hosts; lane remote:a100: a rented "
        "host's worker takes it")
    assert G.wait_line(p, G.read_card(p, "00001-t-far"), all_cards).startswith(
        "gpujob: 00001-t-far running on remote cloud1 (")
    # a card with no lane and no host: this GPU's
    G.write_json(G.card_path(p, "00005-t-any"), _card("00005-t-any", "waiting", ticket=5, order=5))
    c = G.read_card(p, "00005-t-any")
    assert c["lane"] is None and c["host"] is None
    assert G.pick(p, G.cards(p), ok)[0]["id"] == "00005-t-any"


def test_gpujob_lane_changes_the_lane_of_a_waiting_or_held_job_only(q):
    out = cli(q, "submit", "--agent", "test", "--name", "a", "--est-min", "1", "--lane",
              "remote", "--detach", "--", sys.executable, "-c", JOB, str(q), "a")
    assert out.returncode == 0, out.stdout + out.stderr
    p = G.Paths(q / "state")
    job = card(q, "a")["id"]
    out = cli(q, "lane", "1", "remote:a100")  # a bare number names the card too
    assert out.returncode == 0, out.stdout + out.stderr
    assert out.stdout.startswith(f"gpujob: {job}: lane remote:a100 (was remote) ")
    assert card(q, "a")["lane"] == "remote:a100" and not G.dispatcher_running(p)
    same = cli(q, "lane", job, "remote:a100")
    assert same.returncode != 0 and "has lane remote:a100 already" in same.stderr
    bad = cli(q, "lane", job, "cloud")
    assert bad.returncode != 0 and "--lane must be local, remote or remote:" in bad.stderr
    assert cli(q, "hold", "00001").returncode == 0
    out = cli(q, "lane", job, "none")  # held: the lane changes, the hold stays, nothing starts
    assert out.returncode == 0 and "dispatcher" not in out.stdout, out.stdout + out.stderr
    c = card(q, "a")
    assert c["lane"] is None and G.is_held(c) and not G.dispatcher_running(p)
    assert c["note"].startswith("on hold since") and c["note"].endswith(" (gpujob lane)")
    assert "; lane none (was remote:a100) " in c["note"]
    out = cli(q, "release", "1")  # this machine's GPU runs it now
    assert out.returncode == 0 and "started a dispatcher" in out.stdout, out.stdout + out.stderr
    wait_for(lambda: ran(q) == ["a"])
    refused = cli(q, "lane", job, "remote")
    assert refused.returncode != 0
    assert f"{job} is running: only a waiting or held job's lane changes" in refused.stderr
    (q / "go_a").write_text("1")
    assert cli(q, "wait", "00001").returncode == 0
    with pytest.raises(ValueError, match="is done: only a waiting or held job's lane changes"):
        G.set_lane(p, job, "remote", "test")
    # a card for a rented host moved to this machine's GPU runs here
    out = cli(q, "submit", "--agent", "test", "--name", "b", "--est-min", "1", "--lane",
              "remote", "--detach", "--", sys.executable, "-c", JOB, str(q), "b")
    assert out.returncode == 0, out.stdout + out.stderr
    assert cli(q, "lane", "2", "local").returncode == 0
    wait_for(lambda: ran(q) == ["a", "b"])
    (q / "go_b").write_text("1")
    assert cli(q, "wait", card(q, "b")["id"]).returncode == 0


def test_a_bare_number_names_a_job_and_an_unknown_id_is_a_clean_error(q):
    p = G.Paths(q / "state")
    p.queue.mkdir()
    for t in (11, 118):
        c = _card(f"{t:05d}-t-x{t}", "waiting", ticket=t, order=t)
        G.write_json(G.card_path(p, c["id"]), c)
    assert G.job_id(p, "118") == G.job_id(p, "00118") == G.job_id(p, "00118-t-x118")
    assert G.job_id(p, "00118") == "00118-t-x118" and G.job_id(p, "0011") == "00011-t-x11"
    for ref in ("119", "00118-t", "x118", "fair"):
        with pytest.raises(SystemExit, match=f"no job '{ref}'"):
            G.job_id(p, ref)
    for args in (["hold", "00119"], ["release", "119"], ["lane", "119", "remote"],
                 ["wait", "00118-t"], ["cancel", "7"], ["bump", "nope"], ["requeue", "5"]):
        out = cli(q, *args)
        assert out.returncode == 1 and out.stderr.startswith("gpujob: no job"), (args, out.stderr)
        assert "Traceback" not in out.stderr, args
    out = cli(q, "hold", "118")
    assert out.returncode == 0 and out.stdout.startswith("gpujob: 00118-t-x118: on hold since")
    out = cli(q, "cancel", "9" * 5000)  # past int()'s 4300 digits: still a clean error
    assert out.returncode == 1 and out.stderr.startswith("gpujob: no job '999"), out.stderr[-300:]
    # a ticket drawn twice (only a lost runs/.queue/.ticket would do it) names no card for sure
    c = _card("00118-u-dup", "waiting", ticket=118, order=118)
    G.write_json(G.card_path(p, c["id"]), c)
    with pytest.raises(SystemExit, match=r"number 118 names 2 cards .*\(00118-t-x118\.json, "
                                         r"00118-u-dup\.json\): give the full id"):
        G.job_id(p, "118")
    assert G.job_id(p, "00118-u-dup") == "00118-u-dup"


def _until_started(p: G.Paths, target: str | None, remote_on: bool,
                   late: tuple[float, str, float] | None = None) -> float:
    """Serve the queue on this machine's GPU (a card takes its estimate) and, if `remote_on`, on
    a rented host twice as fast, each taking the first card of its pool, with the dispatcher's
    and the worker's fair accounting, on a clock in minutes, until card `target` starts; returns
    that minute. `late`: (minute, agent, est) of a local card queued at that minute: the target,
    when `target` is None."""
    busy: dict[str, tuple[str, float] | None] = {"local": None, "remote": None}
    now = 0.0
    while True:
        for which in busy:
            if busy[which] is not None or (which == "remote" and not remote_on):
                continue
            mine = [c for c in G.waiting_order(p, G.cards(p)) if G.pool(c) == which]
            if not mine:
                continue
            card = _start(p, mine[0]["id"], host=None if which == "local" else "cloud1", at=now)
            if card["id"] == target:
                return now
            busy[which] = (card["id"], now + card["est_min"] * (1 if which == "local" else 0.5))
        ends = [b[1] for b in busy.values() if b is not None]
        if late is not None and late[0] <= min(ends):
            now, target, late = late[0], _queue(p, late[1], late[2])[0], None
            continue
        now = min(ends)
        for which, b in busy.items():
            if b is not None and b[1] == now:
                with G.locked(p):
                    card = G.update(p, b[0], state="done", ended=now * 60)
                    G._fair_stopped(p, card, now * 60)
                busy[which] = None


def _backlogs(p: G.Paths, remote_cards: int) -> None:
    """B and D: 14 one-hour cards each for this machine's GPU; A: one-hour cards for rented
    hosts."""
    for _ in range(14):
        _queue(p, "B", 60, lane="local")
        _queue(p, "D", 60, lane="local")
    _queue(p, "A", 60, n=remote_cards, lane="remote")


def test_a_rented_host_never_delays_this_machines_queue(tmp_path):
    """With one clock for both pools, a rented host racing through A's backlog moved V far
    ahead: C's 30-min card, queued 6 h in, waited 6 h behind B's and D's backlog (none with the
    host off), and A's own local card waited 28 h behind its remote minutes instead of 2 h. Each
    pool keeps its own usages: C comes in level with the least served (less the hour D's running
    card was charged at its start) and is next, with the host on or off."""
    waits = []
    for on in (True, False):
        p = G.Paths(tmp_path / f"c{int(on)}" / "runs")
        _backlogs(p, 30)
        waits.append(_until_started(p, None, on, late=(360.0, "C", 30)) - 360)
    assert waits == [0.0, 0.0]
    starts = []
    for remote_cards, on in ((30, True), (0, False)):
        p = G.Paths(tmp_path / f"a{remote_cards}" / "runs")
        _backlogs(p, remote_cards)
        mine = _queue(p, "A", 30, lane="local")[0]
        assert _usage(p)[1]["p"]["A"] == 0.0
        starts.append(_until_started(p, mine, on))
        assert _usage(p)[1]["p"]["A"] == 30.0  # A's remote minutes are not counted here
    assert starts == [120.0, 120.0]  # after B's and D's first cards, with the host on or off


def test_each_pool_keeps_its_own_usages_in_fair_json(tmp_path):
    p = G.Paths(tmp_path / "state")
    assert G.read_fair(p) == {"local": EMPTY_POOL, "remote": EMPTY_POOL}  # no fair.json yet
    a = _queue(p, "a", 30, n=2)  # this machine's pool
    r = _queue(p, "a", 30, n=2, lane="remote")  # the rented hosts'
    level = {"projects": {"p": 0.0}, "agents": {"p": {"a": 0.0}}, "active": {"p": ["a"]}}
    assert G.read_fair(p) == {"local": level, "remote": level}
    assert _next_ids(p, 4) == a + r  # this machine's pool first, then the rented hosts'
    remote = _start(p, r[0], host="cloud1")  # a host's runner starts r[0] ...
    _stop(p, remote, minutes=90)  # ... and it runs 90 minutes of its 30
    assert _usage(p, "remote") == ({"p": 90.0}, {"p": {"a": 90.0}})
    assert _usage(p) == ({"p": 0.0}, {"p": {"a": 0.0}})  # this machine's pool does not move
    for i in a:  # a pool goes idle on its own: r[1] still waits in the other
        _stop(p, _start(p, i))
    assert G.read_fair(p)["local"] == EMPTY_POOL
    assert _usage(p, "remote") == ({"p": 90.0}, {"p": {"a": 90.0}})


def test_a_card_without_a_lane_that_a_rented_host_runs_is_charged_there(tmp_path):
    """A worker started with --any may take a card with no lane: the rented hosts' pool charges
    it, this machine's does not."""
    p = G.Paths(tmp_path / "state")
    a = _queue(p, "a", 30, n=3)  # no lane: this machine's pool
    r = _queue(p, "a", 20, lane="remote")
    card = _start(p, a[0], host="cloud1")  # the --any worker's runner takes a[0]
    assert G.pool(card) == "local" and G.ran_in(card) == "remote"
    assert _usage(p) == ({"p": 0.0}, {"p": {"a": 0.0}})
    assert _usage(p, "remote") == ({"p": 30.0}, {"p": {"a": 30.0}})
    assert _next_ids(p, 3) == [a[1], a[2], r[0]]
    _stop(p, card, minutes=10)  # it ran 10 minutes of its 30
    assert _usage(p, "remote") == ({"p": 10.0}, {"p": {"a": 10.0}})
    assert _usage(p) == ({"p": 0.0}, {"p": {"a": 0.0}})  # untouched
    with G.locked(p):  # interrupted, then requeued: back in this machine's pool, first of a's
        G.update(p, a[0], state="interrupted")
    G.requeue(p, a[0])
    card = G.read_card(p, a[0])
    assert card["host"] is None and G.pool(card) == "local"
    assert card["attempts"][-1]["host"] == "cloud1"
    assert _next_ids(p, 4) == [a[0], a[1], a[2], r[0]]


def test_a_lane_change_across_pools_joins_the_other_pool_level_with_it(tmp_path):
    p = G.Paths(tmp_path / "state")
    a = _queue(p, "a", 30, n=3, project="one")
    b = _queue(p, "b", 30, n=2, lane="remote", project="two")
    _stop(p, _start(p, b[0], host="cloud1"))  # the rented hosts' pool: two has 30 minutes
    G.set_lane(p, a[0], "remote:cloud1", "test")  # a[0] leaves this machine's pool ...
    assert _usage(p, "remote")[0] == {"one": 30.0, "two": 30.0}  # ... and joins level with two
    assert _next_ids(p, 4) == [a[1], a[2], a[0], b[1]]
    assert _usage(p)[0] == {"one": 0.0}
    G.set_lane(p, a[0], "remote", "test")  # the same pool: nothing moves
    assert _usage(p, "remote")[0] == {"one": 30.0, "two": 30.0}
    G.set_lane(p, a[1], "local", "test")
    assert _usage(p)[0] == {"one": 0.0}


def test_a_requeue_keeps_the_lane_and_puts_the_host_in_the_attempt(tmp_path):
    p = G.Paths(tmp_path / "state")
    p.queue.mkdir(parents=True)
    c = _card("00001-t-far", "interrupted", lane="remote", host="cloud1",
              note="interrupted on remote cloud1: its job vanished")
    G.write_json(G.card_path(p, c["id"]), c)
    G.requeue(p, c["id"])
    got = G.read_card(p, c["id"])
    assert got["state"] == "waiting" and got["lane"] == "remote" and got["host"] is None
    assert got["attempts"][-1]["host"] == "cloud1"


def test_a_stale_host_on_a_waiting_card_goes_when_this_machine_runs_it(q):
    """An older copy of gpujob requeueing a card a rented host ran leaves the host's name on it:
    this machine's claim clears it, so status shows the job on this GPU, not on the host."""
    p = G.Paths(q / "state")
    pause = q / "state" / "paused_user.txt"
    pause.write_text("user: hold while the card is faked\n")
    out = cli(q, "submit", "--agent", "test", "--name", "a", "--est-min", "1", "--detach", "--",
              sys.executable, "-c", JOB, str(q), "a")
    assert out.returncode == 0, out.stdout + out.stderr
    job = card(q, "a")["id"]
    with G.locked(p):
        G.update(p, job, host="cloud1", setup_s=4.2)
    pause.unlink()
    wait_for(lambda: ran(q) == ["a"])
    c = card(q, "a")
    assert c["state"] == "running" and c["host"] is None and c["setup_s"] is None
    text = cli(q, "status").stdout
    assert f"GPU: {job} (other/test) running" in text and "remote cloud1" not in text
    (q / "go_a").write_text("1")
    assert cli(q, "wait", job).returncode == 0


def test_status_counts_each_pool_and_asks_for_a_dispatcher_only_for_this_gpu(tmp_path):
    p = G.Paths(tmp_path / "state")
    p.queue.mkdir(parents=True)
    for i, (name, lane, est) in enumerate([("far", "remote", 30), ("tag", "remote:a100", 60)],
                                          1):
        c = _card(f"{i:05d}-t-{name}", "waiting", ticket=i, order=i, lane=lane, est_min=est)
        G.write_json(G.card_path(p, c["id"]), c)
    s = G.snapshot(p)
    assert s["pools"] == {"local": {"waiting": 0, "queued_min": 0},
                          "remote": {"waiting": 2, "queued_min": 90}}
    assert s["queued_min"] == 90 and [c["pool"] for c in s["waiting"]] == ["remote", "remote"]
    text = G.format_status(s)
    assert "queue: 0 waiting for this machine's GPU, 0.0 h estimated" in text
    assert "rented hosts: 2 waiting, 1.5 h estimated, for a rented host's worker" in text
    assert "no dispatcher runs" not in text
    c = _card("00003-t-near", "waiting", ticket=3, order=3, prio=2)
    G.write_json(G.card_path(p, c["id"]), c)
    text = G.format_status(G.snapshot(p))
    assert "queue: 1 waiting for this machine's GPU" in text and "no dispatcher runs" in text
    # bump: to the front of the card's own pool, whose head sets its class (not 00003's prio 2)
    assert G.bump(p, "00002-t-tag")["prio"] == 1
    assert [c["id"] for c in G.waiting_order(p, G.cards(p))] == [
        "00003-t-near", "00002-t-tag", "00001-t-far"]


def test_a_waiting_submit_for_a_rented_host_says_what_it_waits_for(q):
    proc = submit(q, "far", "--lane", "remote")
    assert cli(q, "cancel", card(q, "far")["id"]).returncode == 0
    assert proc.wait(TIMEOUT) == G.EXIT_CANCELLED
    text = proc.stdout.read()
    assert ("gpujob: lane remote: waiting for a rented host's worker to run it; none starts on "
            "its own") in text, text
    assert not G.dispatcher_running(G.Paths(q / "state"))


def test_a_dispatcher_gone_within_the_spawn_gap_leaves_the_next_card_a_dispatcher(q):
    """A dispatcher that exits within SPAWN_GAP_S of its spawn (here: nothing to run) takes its
    spawn mark with it, so the next waiting card starts a dispatcher at once rather than wait for
    one that is no longer starting."""
    p = G.Paths(q / "state")
    p.queue.mkdir(mode=0o700)
    G.write_atomic(p.spawned, json.dumps({"boot_id": G.boot_id(), "time": time.time()}).encode())
    assert G.dispatcher_starting(p)  # as ensure_dispatcher leaves it right after a spawn
    out = cli(q, "dispatch")  # the spawned dispatcher: nothing to run, it exits after IDLE_S
    assert out.returncode == 0 and "nothing to run; exiting" in out.stdout, out.stdout
    assert not p.spawned.exists() and not G.dispatcher_starting(p)
    out = cli(q, "submit", "--agent", "test", "--name", "a", "--est-min", "1", "--detach", "--",
              sys.executable, "-c", JOB, str(q), "a")
    assert out.returncode == 0, out.stdout + out.stderr
    wait_for(lambda: ran(q) == ["a"])
    (q / "go_a").write_text("1")
    assert cli(q, "wait", card(q, "a")["id"]).returncode == 0


# The spawn of a dispatcher fails after its unit started: the dispatcher took the lock and deleted
# the spawn mark, then systemd-run errs, or a ctrl-c lands in the waiting submit's spawn.
SPAWN_RACE = """
import signal, subprocess, sys
sys.path.insert(0, sys.argv[1])
from controlroom import queue as G
p = G.default_paths()
p.queue.mkdir(mode=0o700)
def started_then(exc):
    def spawn(*a):
        with G.locked(p):  # what the started dispatcher does once it holds the dispatch lock
            p.spawned.unlink(missing_ok=True)
        raise exc
    return spawn
G.spawn_unit = started_then(subprocess.CalledProcessError(1, ["systemd-run", "--user"]))
try:
    G.ensure_dispatcher(p)
except subprocess.CalledProcessError as e:
    print(f"spawn error: {e}", flush=True)
G.spawn_unit = lambda *a: "no-unit"
G.submit(p, "test", "w", ["true"], est_min=1, cwd=sys.argv[2], detach=True)
p.spawned.unlink()  # that dispatcher came and went
G.spawn_unit = started_then(G.Stop(signal.SIGINT))
sys.exit(G.wait(p, G.cards(p)[0]["id"], owner=True))
"""


def test_a_spawn_that_fails_after_its_dispatcher_started_reports_its_own_failure(q):
    """The started dispatcher deleted the spawn mark before the spawn failed: the spawn's own
    error is the one raised, and a waiting owner's ctrl-c still cancels its job."""
    out = subprocess.run([sys.executable, "-c", SPAWN_RACE, str(ROOT / "src"), str(q)],
                         env=env(q), cwd=q, capture_output=True, text=True, timeout=TIMEOUT)
    assert out.returncode == 128 + signal.SIGINT, out.stdout + out.stderr
    assert "Traceback" not in out.stderr, out.stderr
    assert "spawn error: Command '['systemd-run', '--user']' returned non-zero" in out.stdout
    assert "got SIGINT: cancelling" in out.stdout, out.stdout
    c = G.cards(G.Paths(q / "state"))[0]
    assert c["state"] == "cancelled" and "its submitter got SIGINT" in c["note"], c["note"]


# --- the hold hook: cards this machine's GPU may not run yet (remote.hold_hook) -----------------


# A hold hook that records each call it gets: (the paths' type, the card, every card's id).
RECORDING_HOOK = HOOK + """
calls = []
_hold = hold
def hold(paths, card, all_cards):
    calls.append((type(paths).__name__, card["id"], [c["id"] for c in all_cards]))
    return _hold(paths, card, all_cards)
"""


def test_a_card_the_hold_hook_holds_waits_here_with_its_reason_and_the_next_one_goes(
        tmp_path, monkeypatch):
    """This machine's GPU obeys the config's hold hook (a project's, say, that knows which run
    dirs a rented host has not given back yet): called as f(paths, card, all_cards) for each card
    due here, a card it gives a reason for waits, with it; the next card goes. With no hook
    configured no card waits on one."""
    monkeypatch.setattr(sys, "path", [*sys.path])  # the hook's pythonpath goes with the test
    p = G.Paths(tmp_path / "state")
    p.queue.mkdir(parents=True)
    for i, name in enumerate(("reads", "own", "free"), 1):
        c = _card(f"{i:05d}-t-{name}", "waiting", ticket=i, order=i, cwd=str(tmp_path))
        G.write_json(G.card_path(p, c["id"]), c)
    module = _hook(tmp_path, RECORDING_HOOK)
    held = module.with_name("held.json")
    reads = "its input runs/a/checkpoint.eqx lies in a run dir r1 has not given back"
    own = "its run dir runs/own did not come back whole from r1"
    held.write_text(json.dumps({"00001-t-reads": reads, "00002-t-own": own}))
    assert G.pick(p, G.cards(p), None)[0]["id"] == "00003-t-free"
    calls = sys.modules[module.stem].calls
    assert [(kind, job) for kind, job, _ in calls] == [
        ("Paths", "00001-t-reads"), ("Paths", "00002-t-own"), ("Paths", "00003-t-free")]
    assert calls[0][2] == ["00001-t-reads", "00002-t-own", "00003-t-free"]
    with G.locked(p):
        G.update(p, "00003-t-free", state="done")
    assert G.pick(p, G.cards(p), None) == (None, f"00001-t-reads waits: {reads}")
    assert G.snapshot(p)["holding"] == f"00001-t-reads waits: {reads}"
    held.write_text(json.dumps({"00002-t-own": own}))  # runs/a came back
    assert G.pick(p, G.cards(p), None)[0]["id"] == "00001-t-reads"
    with G.locked(p):
        G.update(p, "00001-t-reads", state="done")
    assert G.pick(p, G.cards(p), None) == (None, f"00002-t-own waits: {own}")
    assert G.hook_trouble is None
    (tmp_path / "config.json").write_text("{}")  # no hook: nothing waits on one
    assert G.pick(p, G.cards(p), None)[0]["id"] == "00002-t-own"


def test_a_card_held_after_the_pick_still_stops_the_start(q, monkeypatch, capsys):
    """The wrapper's check right before its start (pick, again) obeys the hold hook too."""
    monkeypatch.setattr(sys, "path", [*sys.path])
    module = _hook(q)
    p = G.Paths(q / "state")
    p.queue.mkdir()
    c = _card("00001-t-a", "waiting", cwd=str(q), run_dir=str(q / "runs" / "a"),
              log=str(q / "a.log"))
    G.write_json(G.card_path(p, c["id"]), c)
    with G.locked(p):  # the dispatcher picked a; then a rented host launches a job in runs/a
        assert G.pick(p, G.cards(p), None)[0]["id"] == "00001-t-a"
    module.with_name("held.json").write_text(json.dumps(
        {"00001-t-a": "its run dir runs/a is in use on r1"}))
    handlers = {sig: signal.getsignal(sig) for sig in G.STOP_SIGNALS}  # run_job sets its own
    try:
        assert G.run_job(p, "00001-t-a", -1) == 0
    finally:
        for sig, h in handlers.items():
            signal.signal(sig, h)
    c = G.read_card(p, "00001-t-a")
    assert c["state"] == "waiting" and c["started"] is None
    assert ("00001-t-a: no longer due (00001-t-a waits: its run dir runs/a is in use on r1), "
            "left waiting") in capsys.readouterr().out


def test_a_hold_hook_that_fails_on_one_card_holds_every_card_with_why(tmp_path, monkeypatch):
    """Fail safe: a hook that fails (here on one odd card) cannot tell which cards are safe to
    run, so every card waits with the error, and hook_trouble says it for the dispatcher; once
    the hook answers again, the cards it does not hold go. A malformed hook name holds them
    too."""
    monkeypatch.setattr(sys, "path", [*sys.path])
    p = G.Paths(tmp_path / "state")
    p.queue.mkdir(parents=True)
    for i, name in enumerate(("bad", "good"), 1):
        c = _card(f"{i:05d}-t-{name}", "waiting", ticket=i, order=i, cwd=str(tmp_path))
        G.write_json(G.card_path(p, c["id"]), c)
    module = _hook(tmp_path, HOOK + """
def odd(paths, card, all_cards):
    if card["id"] == "00001-t-bad":
        raise IndexError("an odd command")
    return hold(paths, card, all_cards)
""", fn="odd")
    trouble = f"the hold hook {module.stem}:odd fails: IndexError: an odd command"
    assert G.pick(p, G.cards(p), None) == (None, f"00001-t-bad waits: {trouble}")
    assert G.hook_trouble == trouble
    with G.locked(p):
        G.update(p, "00001-t-bad", state="cancelled")
    assert G.pick(p, G.cards(p), None)[0]["id"] == "00002-t-good"
    assert G.hook_trouble is None
    (tmp_path / "config.json").write_text(json.dumps(
        {"remote": {"pythonpath": [], "hold_hook": "no_function_named"}}))
    assert G.pick(p, G.cards(p), None) == (None, (
        "00002-t-good waits: the hold hook no_function_named does not import: ValueError: "
        "remote.hold_hook must be package.module:function, not 'no_function_named'"))
