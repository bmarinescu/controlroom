"""Tests of the front door, src/controlroom/cli.py: the routing of each command to the queue, the
broker or a module, the exit codes, and the front door's own commands (status, project, kinds,
where, up). Every test runs on the scratch state of tests/conftest.py; the queue's and the
broker's commands themselves are tested in their own files, so here they are stand-ins where a
real one would start a unit."""

import fcntl
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from controlroom import adapters as A
from controlroom import broker as B
from controlroom import cli, config, projects
from controlroom import queue as G

SCRIPT = Path(__file__).resolve().parents[1] / "bin" / "controlroom"


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True,
                          timeout=60)


def _waiting(p: G.Paths, project: str, agent: str, name: str, lane: str | None = None) -> str:
    """A waiting card, written as submit writes one, with no dispatcher."""
    projects.ensure(p, project)
    return G._queue(p, project, agent, name, ["true"], 10.0, 1, "/", {}, [], None, None, None,
                    None, False, None, lane, dict.fromkeys(G.LIMIT_FIELDS))


def test_no_arguments_or_help_print_the_grouped_usage_that_fits_a_screen(capsys):
    for argv in ([], ["-h"], ["--help"], ["help"]):
        assert cli.main(argv) == 0
        assert capsys.readouterr().out == cli.USAGE + "\n"
    lines = cli.USAGE.splitlines()
    assert len(lines) <= 30 and max(len(line) for line in lines) <= 100
    for name in cli.ROUTES:  # every command is in it
        assert re.search(rf"(^|[\s\[`|]){re.escape(name)}\b", cli.USAGE), name


def test_an_unknown_command_prints_the_usage_on_stderr_and_exits_64(capsys):
    assert cli.main(["frobnicate"]) == 64
    cap = capsys.readouterr()
    assert cap.out == "" and "no command 'frobnicate'" in cap.err and cli.USAGE in cap.err
    out = run("frobnicate")  # the script too
    assert out.returncode == 64 and cli.USAGE in out.stderr and out.stdout == ""


def test_each_command_goes_to_the_queue_or_the_broker_by_one_table(monkeypatch):
    calls = []
    monkeypatch.setattr(G, "main", lambda argv: calls.append(("queue", argv)) or 3)
    monkeypatch.setattr(B, "main", lambda argv: calls.append(("broker", argv)) or 4)
    for name in cli.QUEUE:
        assert cli.main([name, "x", "--y"]) == 3
        assert calls.pop() == ("queue", [name, "x", "--y"])
    for name in cli.BROKER:
        assert cli.main([name, "--", "true"]) == 4
        assert calls.pop() == ("broker", [name, "--", "true"])
    # the long way round, for each one's own status (the plain name is the front door's)
    assert cli.main(["queue", "status", "--json"]) == 3
    assert calls.pop() == ("queue", ["status", "--json"])
    assert cli.main(["broker", "status"]) == 4 and calls.pop() == ("broker", ["status"])
    assert cli.main(["queue"]) == 3 and calls.pop() == ("queue", [])
    assert calls == []
    assert not set(cli.QUEUE) & set(cli.BROKER) and "status" not in cli.QUEUE + cli.BROKER


def test_the_routed_names_are_the_queues_and_the_brokers_own_commands():
    for name in cli.QUEUE:
        assert re.search(rf"gpujob (\S+ \S+ / )?{name}\b", G.USAGE), name
    for name in cli.BROKER:
        assert re.search(rf"broker {name}\b", B.USAGE), name


def test_page_and_resume_hand_their_command_line_to_their_module(monkeypatch):
    got = []
    for module in ("room", "resume"):  # stand-ins: nothing starts
        stand_in = types.ModuleType(f"controlroom.{module}")
        stand_in.main = lambda argv, module=module: got.append((module, argv)) or 5
        monkeypatch.setitem(sys.modules, f"controlroom.{module}", stand_in)
    assert cli.main(["page", "--url"]) == 5
    assert cli.main(["resume", "--no-page"]) == 5
    assert got == [("room", ["--url"]), ("resume", ["--no-page"])]


def test_a_command_that_exits_returns_its_code_and_a_refusal_is_one_line(capsys):
    assert cli.main(["wait", "999"]) == 1  # the queue's SystemExit with a message
    assert "no job '999'" in capsys.readouterr().err
    assert cli.main(["submit", "--name", "x", "--est-min", "1"]) == 1  # no "--"
    assert "put the command after --" in capsys.readouterr().err
    assert cli.main(["list", "--bogus"]) == 2  # the queue's own argparse
    capsys.readouterr()
    p = G.default_paths()
    job = _waiting(p, "films", "a", "x")
    G.hold(p, job, "test")
    assert cli.main(["bump", job]) == 1
    err = capsys.readouterr().err
    assert err.startswith("gpujob bump: ") and "release it first" in err
    assert "Traceback" not in err
    assert cli.main(["broker", "end", "000001-nope"]) != 0  # the broker's own refusal


def test_where_says_where_the_state_the_config_and_the_commands_are(capsys, tmp_path):
    for what, path in (("state", tmp_path / "state"), ("config", tmp_path / "config.json"),
                       ("bin", config.BIN)):
        assert cli.main(["where", what]) == 0
        assert capsys.readouterr().out == f"{path}\n"
    assert cli.main(["where"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"state  {tmp_path / 'state'}", f"config {tmp_path / 'config.json'}",
        f"bin    {config.BIN}"]
    assert cli.main(["where", "nowhere"]) == 64
    assert "invalid choice" in capsys.readouterr().err
    assert (config.BIN / "controlroom").exists()


def test_project_lists_and_changes_the_projects(capsys, monkeypatch):
    p = G.default_paths()
    assert cli.main(["project"]) == 0 and "(none yet" in capsys.readouterr().out
    _waiting(p, "films", "a", "x")
    _waiting(p, "films", "b", "y")
    _waiting(p, "games", "c", "z")
    assert cli.main(["project", "films", "--weight", "2", "--tier", "1"]) == 0
    assert capsys.readouterr().out == "films: weight 2, tier 1 (front), not on hold, colour 1\n"
    monkeypatch.setenv("CONTROLROOM_AGENT", "boss")
    assert cli.main(["project", "games", "--hold", "the user plays"]) == 0
    assert capsys.readouterr().out == ("games: weight 1, tier 0 (normal), on hold by boss: the "
                                       "user plays, colour 2\n")
    assert cli.main(["project"]) == 0
    table = capsys.readouterr().out.splitlines()
    assert table[0].split() == ["project", "weight", "tier", "waiting", "running", "colour",
                                "hold"]
    assert table[1].split() == ["films", "2", "front", "2", "0", "1", "-"]
    assert table[2].split()[:6] == ["games", "1", "normal", "1", "0", "2"]
    assert table[2].endswith("on hold by boss: the user plays")
    assert cli.main(["project", "games", "--release"]) == 0
    assert "not on hold" in capsys.readouterr().out
    monkeypatch.delenv("CONTROLROOM_AGENT")
    assert cli.main(["project", "games", "--hold", ""]) == 0
    assert "on hold by the command line," in capsys.readouterr().out
    assert cli.main(["project", "films"]) == 0  # a name alone: its settings
    assert capsys.readouterr().out == "films: weight 2, tier 1 (front), not on hold, colour 1\n"
    for argv, why in ((["films", "--weight", "9"], "weight must be from 0.25 to 8"),
                      (["films", "--tier", "2"], "tier must be one of -1, 0, 1"),
                      (["films", "--color", "17"], "color must be a palette slot"),
                      (["films", "--color", "0"], "color must be a palette slot"),
                      (["no/slash", "--weight", "1"], "not a project name"),
                      (["films", "--hold", "x", "--release"], "not allowed with argument"),
                      (["--weight", "2"], "name the project to change")):
        assert cli.main(["project", *argv]) == 64, argv
        assert why in capsys.readouterr().err, argv
    assert projects.get(p, "films") == {"weight": 2.0, "tier": 1, "hold": None, "color": 1}


def test_kinds_lists_every_kind_with_its_class_and_the_classes_slots(capsys, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "kinds": {"export": {"ram": 2048, "cpus": 2, "about": "a project's own"},
                  "card": {"nice": 7, "affinity": "0"}},
        "classes": {"suite": {"slots": 2}}}))
    assert cli.main(["kinds"]) == 0
    out = capsys.readouterr().out
    head, *lines = out.splitlines()
    assert head.split() == ["kind", "RAM", "GiB", "limit", "swap", "CPUs", "VRAM", "MiB", "gpu",
                            "class", "nice", "what"]
    rows = {line.split()[0]: line for line in lines}
    assert set(config.kinds()) <= set(rows) and "window" not in rows
    # kind, RAM, limit, swap, CPUs, VRAM, gpu, class, nice
    assert rows["export"].split()[:9] == ["export", "2", "0", "0", "2", "0", "-", "-", "-"]
    assert rows["export"].endswith("a project's own")
    assert rows["suite"].split()[:9] == ["suite", "12", "18", "6", "4", "0", "-", "suite", "15"]
    assert rows["render"].split()[5:8] == ["3900", "yes", "-"]
    assert rows["render"].endswith("an offscreen render")
    assert rows["editor"].split()[:9] == ["editor", "12", "18", "4", "12", "3900", "yes",
                                          "editor", "-"]
    assert rows["card"].split()[5:9] == ["7000", "yes", "-", "7"]
    assert rows["card"].endswith("(on CPUs 0) (the broker's own)")
    assert rows["game"].endswith("(no scope: no limits)")
    assert ("classes (a class's slots: how many of its jobs run at once): suite 2, small 2, "
            "editor 1\n" in out)


def test_gate_is_no_command_and_window_still_reaches_the_broker(capsys, tmp_path):
    """The queue's VRAM gate is gone; `window` stays the broker's, which says a render needs none
    and makes nothing."""
    assert "gate" not in cli.ROUTES and "gate" not in cli.QUEUE
    assert cli.main(["gate"]) == 64 and "no command 'gate'" in capsys.readouterr().err
    assert cli.main(["window", "open", "--own-agent", "t", "--ttl-min", "30"]) == 0
    assert capsys.readouterr().out == B.WINDOW_GONE + "\n"
    out = run("window", "status")
    assert out.returncode == 0 and out.stdout == B.WINDOW_GONE + "\n", out.stderr
    p = G.default_paths()
    assert p.paused == tmp_path / "state" / "paused_user.txt"
    assert B.read_leases(p) == [] and not p.paused.exists()


def test_status_shows_both_parts_in_one_screen_and_its_json_carries_both(capsys):
    p = G.default_paths()
    for i in range(60):
        _waiting(p, "films", "a", f"job{i}")
    assert cli.main(["status"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) <= cli.STATUS_LINES
    assert any(line.startswith("RAM ") for line in lines)  # the broker's part
    assert any(line.endswith("more lines: controlroom queue status") for line in lines)
    assert any("job0" in line for line in lines)  # the head of the queue
    assert cli.main(["status", "--json"]) == 0
    s = json.loads(capsys.readouterr().out)
    assert set(s) == {"queue", "broker"}
    assert len(s["queue"]["waiting"]) == 60 and {"memory", "cpu", "gpu"} <= set(s["broker"])


def test_status_shows_the_dispatchers_config_trouble_and_each_gpu_jobs_vram(capsys, monkeypatch,
                                                                            tmp_path):
    """The dispatcher's config trouble (it starts nothing new), and each GPU job's VRAM, declared
    and measured, as the broker judges them (the reading of `nvidia-smi -q -x`)."""
    p = G.default_paths()
    p.queue.mkdir(parents=True)
    trouble = f"the config {tmp_path / 'config.json'} cannot be used: JSONDecodeError: a test's"
    ed = B.new_lease(p, kind="editor", name="ed", project="films", prio=1, owner_pid=os.getpid())
    with B.locked(p):
        ed = B.enter(p, ed)
        B.start(p, ed["id"])
    pid = 2**22 + 7  # past the largest pid_max: never a real process; in the editor's scope
    real = A.pid_cgroup
    monkeypatch.setattr(A, "pid_cgroup",
                        lambda n: f"/user.slice/{ed['scope']}" if n == pid else real(n))
    (tmp_path / "gpu_procs.txt").write_text(f"{pid} 2500 /usr/bin/editor G\n")
    (tmp_path / "gpu.txt").write_text("2800, 10240\n")
    with open(p.dispatch_lock, "a") as lock:  # a dispatcher runs: this test holds its lock
        fcntl.flock(lock, fcntl.LOCK_EX)
        G.write_json(p.dispatcher, {"pid": 4242, "pid_start": None, "boot_id": G.boot_id(),
                                    "since": 0.0, "unit": None, "status": "idle",
                                    "trouble": trouble, "updated": 0.0})
        assert cli.main(["status"]) == 0
        out = capsys.readouterr().out
        assert cli.main(["status", "--json"]) == 0
        s = json.loads(capsys.readouterr().out)
    assert f"dispatcher: pid 4242, starts nothing new: {trouble}" in out.splitlines()
    assert s["queue"]["dispatcher"]["trouble"] == trouble
    line = next(line for line in out.splitlines() if ed["id"] in line)
    assert "films, VRAM 2500 of 3900 MiB" in line, out  # measured of declared
    job = next(j for j in s["broker"]["jobs"] if j["id"] == ed["id"])
    assert (job["vram_used_mib"], job["vram_mib"]) == (2500, 3900)


def test_a_config_that_cannot_be_used_is_one_line_and_exit_70(capsys, tmp_path):
    """controlroom's own commands end with the config's error on one line, as the broker's do: no
    traceback. A project's refusal stays 64."""
    path = tmp_path / "config.json"
    G.write_atomic(path, json.dumps({"gpu": {"adaptor": "none"}}).encode())
    for command in ("status", "kinds"):
        assert cli.main([command]) == cli.EXIT_FAILED == 70
        got = capsys.readouterr()
        assert got.err == f"controlroom {command}: {path}: no such setting: gpu.adaptor\n"
    G.write_atomic(path, b"{}")
    assert cli.main(["kinds"]) == 0
    capsys.readouterr()
    assert cli.main(["project", "films", "--weight", "0"]) == cli.EXIT_USAGE == 64
    assert capsys.readouterr().err.startswith("controlroom project: ")


def test_up_starts_what_has_work_and_says_so(monkeypatch, capsys):
    p = G.default_paths()
    started = []
    monkeypatch.setattr(G, "ensure_dispatcher",
                        lambda p: started.append("dispatcher") or "controlroom-dispatch-1")
    units = ["controlroom-guard-1", None]  # the second: one is starting, or it could not start
    monkeypatch.setattr(B, "ensure_guard", lambda p: started.append("guard") or units.pop(0))
    guard_work = []
    monkeypatch.setattr(B, "anything_to_guard", lambda p: bool(guard_work))
    assert cli.main(["up"]) == 0 and capsys.readouterr().out == "nothing to start\n"
    _waiting(p, "films", "a", "far", lane="remote")  # a rented host's: not this machine's
    assert cli.main(["up"]) == 0 and capsys.readouterr().out == "nothing to start\n"
    job = _waiting(p, "films", "a", "near")
    assert cli.main(["up"]) == 0
    assert capsys.readouterr().out == ("started the dispatcher (controlroom-dispatch-1): 1 "
                                       "job(s) wait for this machine's GPU\n")
    G.hold(p, job, "test")  # held: nothing is due
    guard_work.append("a lease")
    assert cli.main(["up"]) == 0
    assert capsys.readouterr().out == "started the guard (controlroom-guard-1): 0 lease(s) live\n"
    assert cli.main(["up"]) == 0 and capsys.readouterr().out == "nothing to start\n"
    assert started == ["dispatcher", "guard", "guard"]


def test_up_names_the_guard_unit_that_ensure_guard_started(monkeypatch, capsys):
    """broker.ensure_guard returns the unit it started, which `up` prints; a guard spawned within
    SPAWN_GAP_S (it has not taken its lock yet) is not started again, and `up` says nothing of
    it."""
    monkeypatch.setattr(B, "anything_to_guard", lambda p: True)
    spawned = []
    monkeypatch.setattr(G, "spawn_unit",
                        lambda name, argv, log, cwd: spawned.append(argv[-1]) or f"{name}-17")
    assert cli.main(["up"]) == 0
    assert capsys.readouterr().out == f"started the guard ({A.unit('guard')}-17): 0 lease(s) live\n"
    assert cli.main(["up"]) == 0 and capsys.readouterr().out == "nothing to start\n"
    assert spawned == ["guard"]


def test_the_script_and_the_console_entry_run_the_front_door(tmp_path, monkeypatch):
    out = run("where", "state")
    assert out.returncode == 0 and out.stdout == f"{tmp_path / 'state'}\n", out.stderr
    out = run("status")
    assert out.returncode == 0 and "RAM " in out.stdout, out.stderr
    assert not (tmp_path / "state" / "queue").exists()  # a look makes no queue
    monkeypatch.setattr(sys, "argv", ["controlroom", "where", "bin"])
    with pytest.raises(SystemExit) as e:
        cli.entry()
    assert e.value.code == 0
