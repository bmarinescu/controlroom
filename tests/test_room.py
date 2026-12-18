"""The page's state and controls (src/controlroom/room.py): build_state from fixture data
(tests/fixtures/room_inputs.py), field for field against the page's own example
(tests/demo/demo_state.py), so the page and the server cannot drift; the queue's order and start
times, holds, locks, history and pause; the alerts (each raised once, the first start silent,
levels and projects, delivery through adapters.notify, which on a scratch state reaches the
tests' recorder and never the desktop); the token and the one-time codes; the unit's sandbox;
lock users; a card's log; the controls (ids checked before anything is touched, then each one
through the real queue, projects and broker); the collector (one GPU reading per build, shared
with the broker; the watch reads the queue only once it changed, and the GPU at most every
GPU_WATCH_S).

Every test runs on a scratch state (tests/conftest.py). Nothing starts a unit: the controls'
tests put a recording systemctl first on PATH and no guard or dispatcher is started."""

import importlib.util
import json
import os
import re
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
from controlroom import room as R

TESTS = Path(__file__).resolve().parent


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FX = _load(TESTS / "fixtures" / "room_inputs.py")
DEMO = _load(TESTS / "demo" / "demo_state.py")
NOW = FX.NOW


def build(i: dict | None = None) -> dict:
    i = FX.inputs() if i is None else i
    return R.build_state(i["snap"], FX.cards(i), i["panel"], i["gpu"], i["table"], i["alerts"],
                         now=NOW, started=NOW - 100, host="box", disks=i["disks"],
                         locks=i["locks"], kinds=config.kinds(), classes=config.classes(),
                         history=i.get("history", i["panel"]["ended"]))


def rows(state: dict, key: str, field: str = "id") -> list:
    return [r[field] for r in state[key]]


# --- the state's shape ---------------------------------------------------------------------------

# dicts keyed by data (project names, kinds, settings), not by the contract: values only
MAPS = {"machine.gpu.by_project", "machine.ram.by_project", "machine.cpu.by_project",
        "queue.dispatcher", "alert_kinds", "settings", "kinds", "classes"}


def same_shape(mine, demo, path: str = "") -> None:
    """`mine` has the page's example's shape: the same keys at every level, values of the same
    type where both are set (null is allowed for any value: the contract's |null fields), and
    every element of a list shaped like every element of the example's list."""
    if mine is None or demo is None:
        return
    if path in MAPS:
        assert isinstance(mine, dict) and isinstance(demo, dict), path
        return
    if isinstance(demo, bool) or isinstance(mine, bool):
        assert type(mine) is type(demo), path
    elif isinstance(demo, int | float):
        assert isinstance(mine, int | float), (path, mine)
    elif isinstance(demo, str):
        assert isinstance(mine, str), (path, mine)
    elif isinstance(demo, dict):
        assert isinstance(mine, dict), path
        assert set(mine) == set(demo), (path, sorted(set(mine) ^ set(demo)))
        for key in demo:
            same_shape(mine[key], demo[key], f"{path}.{key}".lstrip("."))
    elif isinstance(demo, list):
        assert isinstance(mine, list), path
        for m in mine:
            for d in demo:
                same_shape(m, d, f"{path}[]")
    else:
        raise AssertionError(f"{path}: an example value of type {type(demo)}")


def test_the_state_has_the_pages_shape():
    state = build()
    same_shape(state, DEMO.state(NOW))
    json.dumps(state, allow_nan=False)  # what the server sends
    for key in ("running", "line", "holds", "locks", "notes", "alerts", "alerts_hidden", "history",
                "projects"):
        assert state[key], f"the fixture leaves {key} empty: its shape goes unchecked"
    for key in ("waiting", "held", "interrupted"):
        assert state["queue"][key]
    js = (Path(R.__file__).parent / "web" / "app.js").read_text()
    assert re.search(r"^const API = (\d+);", js, re.M).group(1) == str(R.API) == "1"


def test_a_state_with_nothing_running_and_no_gpu_has_the_pages_shape_too():
    i = FX.inputs()
    i["snap"] |= {"running": [], "waiting": [], "held": [], "interrupted": [], "recent": [],
                  "notes": [], "fair": {}, "dispatcher": None, "next": None}
    i["panel"] |= {"jobs": [], "waiting": [], "ended": [], "classes": [],
                   "gpu": {"total": None, "used": None, "other": None, "held": None,
                           "error": "nvidia-smi failed: exit 9"}}
    i["gpu"] = {"error": "nvidia-smi failed: exit 9", "at": NOW}
    i["locks"] = {"gpu": {"path": "/s/locks/gpu.lock", "users": []}, "files": []}
    state = build(i)
    same_shape(state, DEMO.state(NOW))
    g = state["machine"]["gpu"]
    assert g["error"] == "nvidia-smi failed: exit 9" and g["processes"] == [] and g["vram_used"] is None
    assert state["queue"]["waiting"] == [] and state["pause"]["running"] is None
    assert [p["name"] for p in state["projects"]] == ["alpha", "beta", "delta", "gamma"]


# --- running, projects, the machine --------------------------------------------------------------


def test_one_running_row_per_job_but_reservations():
    state = build()
    by = {r["id"]: r for r in state["running"]}
    assert list(by) == ["00010-a1-train", "000103-build.sh", "000104-pytest", "000105-sim",
                        "000107-game", "00011-b1-remote"]
    train = by["00010-a1-train"]
    assert (train["type"], train["lease"], train["card"], train["name"], train["project"]) == (
        "card", "000101-00010-a1-train", "00010-a1-train", "train", "alpha")
    assert train["progress"]["eta_s"] == 1000.0 and train["last_line"] == "step 500 loss 1.2"
    assert train["vram"] == {"used": 6500, "declared": 7000, "undeclared": False}
    assert (train["gpu"], train["host"]) == (True, None)
    assert train["ram"] == {"used": 9000, "need": 17 * 1024, "max": 26 * 1024, "swap_used": 0,
                            "swap": 8 * 1024, "peak": 9500}
    assert by["000103-build.sh"]["vram"] is None and by["000103-build.sh"]["state"] == "over need"
    assert by["000105-sim"]["vram"] == {"used": 300, "declared": 0, "undeclared": True}
    game = by["000107-game"]
    assert (game["type"], game["state"], game["vram"]["used"]) == ("game", "running", 1200)
    remote = by["00011-b1-remote"]
    assert (remote["type"], remote["lease"], remote["host"], remote["gpu"]) == (
        "card", None, "cloud1", False)
    assert remote["ram"]["used"] is None and remote["progress"]["eta_s"] == 1350.0


def test_a_card_and_a_render_run_side_by_side_as_gpu_jobs():
    i = FX.inputs()
    i["panel"]["jobs"].append(FX.job("000111-shot.sh", "render", "gamma", "c4", vram_mib=3900,
                                     vram_used_mib=3100, gpu=True))
    state = build(i)
    by = {r["id"]: r for r in state["running"]}
    card, render = by["00010-a1-train"], by["000111-shot.sh"]
    assert (card["type"], card["gpu"], render["type"], render["gpu"]) == ("card", True, "run", True)
    assert render["vram"] == {"used": 3100, "declared": 3900, "undeclared": False}
    assert set(card) == set(render)  # one kind of row: no mark of a job alone on the GPU
    assert "alone" not in json.dumps(state["running"])
    # the GPU lock is the card's (the queue's turn), not the render's; the next card still
    # starts after the running card's ETA
    assert [h["job"] for h in state["locks"][0]["holders"]] == ["00010-a1-train"]
    assert state["queue"]["waiting"][0]["starts_at"] == NOW + 1000


def test_projects_with_counts_shares_and_colours():
    state = build()
    by = {p["name"]: p for p in state["projects"]}
    assert [p["name"] for p in state["projects"]] == [
        "alpha", "beta", "delta", "gamma", "epsilon", "zeta"]  # busy ones first, then by name
    assert [(by[n]["running"], by[n]["waiting"], by[n]["queued_min"]) for n in by] == [
        (2, 2, 45), (2, 3, 65), (1, 0, 0), (1, 2, 20), (0, 0, 0), (0, 0, 0)]
    # fair.json holds beta's 200 minutes as 100: its weight is 2
    assert (by["alpha"]["usage_min"], by["beta"]["usage_min"]) == (300.0, 200.0)
    assert (by["alpha"]["share"], by["beta"]["share"], by["gamma"]["share"]) == (0.6, 0.4, 0.0)
    assert (by["beta"]["weight"], by["beta"]["tier"]) == (2.0, 1)
    assert by["gamma"]["hold"]["note"] == "server only" and by["alpha"]["hold"] is None
    assert by["epsilon"]["color"] is None and by["zeta"]["color"] is None  # the Collector's job
    assert R.project_names(FX.inputs()["snap"], FX.inputs()["panel"], FX.inputs()["locks"],
                           FX.inputs()["table"]) == set(by)


def test_the_machine_sums_each_projects_share():
    m = build()["machine"]
    # the VRAM numbers are the broker's, of the same reading: total less the driver's reservation
    assert (m["gpu"]["vram_total"], m["gpu"]["vram_used"], m["gpu"]["name"]) == (
        9905, 8900, "NVIDIA GeForce RTX 3080")
    assert m["gpu"]["by_project"] == {"alpha": 6500, "gamma": 300, "delta": 1200}
    assert (m["gpu"]["vram_other"], m["gpu"]["vram_held"], m["gpu"]["headroom"],
            m["gpu"]["max_jobs"]) == (900, 8500, 800, 2)
    assert [q["job"] for q in m["gpu"]["processes"]] == [
        "00010-a1-train", "000105-sim", "000107-game", None]
    assert m["ram"]["by_project"] == {"alpha": 19000, "beta": 6000, "gamma": 2000}
    assert (m["ram"]["floor"], m["ram"]["soft"], m["ram"]["hard"], m["ram"]["reaper"]) == (
        10240, 8192, 6144, 4096)
    assert m["swap"] == {"total": 65536, "used": 4096}
    assert m["cpu"]["by_project"]["alpha"] == pytest.approx(9.4) and m["cpu"]["budget"] == 30
    assert m["disk"] == [{"mount": "/", "total_gib": 1800.0, "free_gib": 400.0}]


# --- the queue -----------------------------------------------------------------------------------


def test_the_queue_in_order_with_start_times():
    q = build()["queue"]
    w = {c["id"]: c for c in q["waiting"]}
    assert [(c["pos"], c["id"]) for c in q["waiting"]] == [
        (1, "00012-a1-sweep"), (2, "00013-b1-eval"), (3, "00014-a2-probe"), (4, "00019-c1-bots"),
        (5, "00015-b2-cloud")]
    # after the running card's ETA (1000 s), each card after the estimates ahead of it
    assert [w[j]["starts_at"] for j in ("00012-a1-sweep", "00013-b1-eval", "00014-a2-probe")] == [
        NOW + 1000, NOW + 1000 + 30 * 60, NOW + 1000 + 75 * 60]
    held_back = w["00019-c1-bots"]  # its project is on hold: no time, and none added ahead
    assert held_back["starts_at"] is None and held_back["why"].startswith("project gamma is on")
    assert w["00015-b2-cloud"]["starts_at"] is None  # the rented hosts' pool
    assert (w["00012-a1-sweep"]["vram_mib"], w["00013-b1-eval"]["vram_mib"]) == (7000, 4000)
    assert (w["00012-a1-sweep"]["ram_mib"], w["00013-b1-eval"]["ram_mib"]) == (17 * 1024, 8192)
    assert (w["00013-b1-eval"]["eff_prio"], w["00012-a1-sweep"]["queued"]) == (2, NOW - 900)
    assert [(c["id"], c["held_by"]) for c in q["held"]] == [
        ("00016-a1-later", "hold"), ("00018-a2-old", "reboot")]
    assert q["held"][0]["note"].startswith("on hold since") and "Release" in q["held"][1]["note"]
    [cut] = q["interrupted"]
    assert cut["requeue"].startswith("rerun with --resume") and cut["checkpoint"].endswith("118000")
    assert cut["eff_prio"] == 2  # beta is in front: prio 1 + tier 1


def test_the_first_cards_why_is_the_queues():
    i = FX.inputs()
    i["snap"]["holding"] = "GPU busy: 9000 MiB used by other programs"
    w = build(i)["queue"]["waiting"]
    assert [c["why"] for c in w][:3] == ["GPU busy: 9000 MiB used by other programs", None, None]


def test_the_dispatchers_config_trouble():
    i = FX.inputs()
    assert build(i)["queue"]["trouble"] is None
    said = "the config /c.json cannot be used: JSONDecodeError: Expecting value: line 3 column 1"
    i["snap"]["dispatcher"]["trouble"] = said
    assert build(i)["queue"]["trouble"] == said
    i["snap"]["dispatcher"] = None  # no dispatcher: nothing to say
    assert build(i)["queue"]["trouble"] is None


def test_with_nothing_running_the_next_card_starts_now():
    i = FX.inputs()
    i["snap"]["running"] = []
    assert build(i)["queue"]["waiting"][0]["starts_at"] == NOW


def _old_window(i: dict, ttl_left: float = 900.0) -> None:
    """A render window's lease left on file from before windows were gone (an unscoped lease of
    kind window, with a TTL), and the pause it owns."""
    i["panel"]["jobs"].append(FX.job("000120-render_window", "window", "gamma", "coordinator",
                                     state="reserved", limited=False, used_mib=None,
                                     cpu_used=None, ram_mib=0, cpus=0, ttl_left_s=ttl_left,
                                     started=NOW - 1200, note="night shots"))
    i["snap"]["pause"] = {"text": "user: paused 2027-01-15 08:00 from a render window, after "
                                  "the current job: night shots", "mode": "after_job",
                          "since": NOW - 1200, "interrupted": None,
                          "owner": "000120-render_window", "stale": False}


def _user_pause(i: dict, **over) -> None:
    i["snap"]["pause"] = {"text": "user: paused 2027-01-15 08:00 from the control room, now: "
                                  "a film; now from cli 2027-01-15 08:05: later",
                          "mode": "now", "since": NOW - 300, "interrupted": "00009-b1-train2",
                          "owner": None, "stale": False} | over


def test_during_a_pause_the_cards_start_after_the_lease_that_owns_it_or_at_no_known_time():
    i = FX.inputs()
    _old_window(i)
    w = build(i)["queue"]["waiting"]
    assert [c["starts_at"] for c in w[:3]] == [NOW + 900, NOW + 900 + 1800, NOW + 900 + 4500]
    i = FX.inputs()
    _user_pause(i)
    assert {c["starts_at"] for c in build(i)["queue"]["waiting"]} == {None}


# --- pause, holds, locks -------------------------------------------------------------------------


def test_the_pause_state():
    i = FX.inputs()
    off = build(i)["pause"]
    assert (off["on"], off["running"], off["interrupt_refused"]) == (False, "00010-a1-train", None)
    _user_pause(i)
    pz = build(i)["pause"]
    assert (pz["on"], pz["mode"], pz["by"], pz["note"], pz["owner"]) == (
        True, "now", "the control room", "a film", None)
    assert pz["interrupted"] == {"id": "00009-b1-train2", "state": "interrupted"}
    # the running card is the one this GPU runs: Resume waits until it has stopped
    _user_pause(i, interrupted="00010-a1-train")
    assert build(i)["pause"]["resume_refused"].startswith("00010-a1-train is still being")
    _user_pause(i, text="maintenance until noon", mode=None)  # a file written by hand
    pz = build(i)["pause"]
    assert (pz["by"], pz["note"]) == (None, "maintenance until noon")
    i = FX.inputs()
    _old_window(i)  # a pause a lease owns is shown as its
    pz = build(i)["pause"]
    assert (pz["by"], pz["note"], pz["owner"]) == (
        "gamma/coordinator", "night shots", "000120-render_window")
    i["snap"]["running"][0]["wrapper_api"] = None  # an older wrapper: it can only finish
    assert "can only finish" in build(i)["pause"]["interrupt_refused"]


def test_the_holds():
    state = build()
    assert [(h["type"], h["id"]) for h in state["holds"]] == [
        ("reservation", "000106-editor_session"), ("project", "gamma"),
        ("card", "00016-a1-later"), ("card", "00018-a2-old")]
    res, proj = state["holds"][:2]
    assert (res["until"], res["agent"], res["note"], res["detail"]) == (
        NOW + 1800, "b3", "interactive session", "6 GiB RAM, 4 threads")
    assert (proj["agent"], proj["note"], proj["until"]) == ("user", "server only", None)
    assert proj["detail"] == "nothing new of gamma starts; 1 of its cards waits"
    i = FX.inputs()
    _old_window(i)  # an old window's lease is a reservation; it owns the pause: one hold, not two
    state = build(i)
    holds = state["holds"]
    assert [(h["type"], h["id"]) for h in holds] == [
        ("reservation", "000106-editor_session"), ("reservation", "000120-render_window"),
        ("project", "gamma"), ("card", "00016-a1-later"), ("card", "00018-a2-old")]
    assert (holds[1]["title"], holds[1]["until"], holds[1]["project"], holds[1]["agent"],
            holds[1]["note"]) == ("Reservation", NOW + 900, "gamma", "coordinator", "night shots")
    assert holds[1]["detail"] == "0 GiB RAM, 0 threads; the GPU queue stays paused until it ends"
    assert holds[0]["detail"] == "6 GiB RAM, 4 threads"  # it owns no pause
    assert "000120-render_window" not in rows(state, "running")
    i = FX.inputs()
    _user_pause(i)
    pause = build(i)["holds"][0]
    assert (pause["type"], pause["agent"], pause["note"], pause["since"]) == (
        "pause", "the control room", "a film", NOW - 300)
    i = FX.inputs()
    _user_pause(i, owner="room")
    i["panel"]["room"] |= {"on": True, "since": NOW - 60, "until": NOW + 6 * 3600,
                           "by": "the control room",
                           "did": [{"time": NOW - 60, "text": "froze 3 jobs"},
                                   {"time": NOW - 50, "text": "paused the GPU"}]}
    state = build(i)
    assert [h["type"] for h in state["holds"]][:2] == ["reservation", "room"]  # no pause row
    assert state["room"] == {"on": True, "since": NOW - 60, "until": NOW + 6 * 3600,
                             "steps": ["froze 3 jobs", "paused the GPU"]}
    assert state["pause"]["by"] == "the control room"


def test_the_locks():
    gpu, suite, small, editor, merge = build()["locks"]
    assert gpu["holders"] == [{"slot": 0, "job": "00010-a1-train", "name": "train",
                               "project": "alpha", "agent": "a1", "pid": 5001, "outside": False,
                               "since": NOW - 1800}]  # the dispatcher holds it for its card
    assert gpu["waiters"] == [{"name": "flock gpu.lock legacy.sh", "project": "alpha",
                               "pid": 8001}]
    assert (suite["holders"][0]["job"], suite["waiters"]) == (
        "000104-pytest", [{"name": "pytest b", "project": "beta", "pid": 6002}])
    assert small["slots"] == 2 and small["holders"][0]["outside"] is True
    assert (editor["type"], editor["slots"], editor["holders"], editor["waiters"]) == (
        "class", 1, [], [{"name": "editor", "project": "gamma", "pid": 6003}])
    assert (merge["type"], merge["path"], merge["holders"][0]["project"]) == (
        "file", "~/x/.merge.lock", "zeta")
    i = FX.inputs()  # no card runs: two holders from outside, and the queue waits for the lock
    i["snap"]["running"] = i["snap"]["running"][1:]
    i["panel"]["jobs"] = i["panel"]["jobs"][1:]
    i["locks"]["gpu"]["users"] = [
        {"pid": 9001, "role": "holder", "name": "flock gpu.lock a.sh", "job": None,
         "queue": False, "project": "alpha", "since": NOW - 50},
        {"pid": 9002, "role": "holder", "name": "python a.py", "job": None, "queue": False,
         "project": "alpha", "since": NOW - 40},
        {"pid": 4242, "role": "waiter", "name": "python gpujob dispatch", "job": None,
         "queue": True, "project": None, "since": NOW - 1900}]
    gpu = build(i)["locks"][0]
    assert [(h["slot"], h["pid"], h["outside"]) for h in gpu["holders"]] == [
        (0, 9001, True), (1, 9002, True)]
    assert gpu["waiters"] == [{"name": "the queue: sweep", "project": "alpha", "pid": 4242}]


# --- history -------------------------------------------------------------------------------------


def test_the_history_merges_cards_and_leases():
    h = build()["history"]
    assert [(r["id"], r["type"], r["outcome"]) for r in h] == [
        ("000099-shot.sh", "run", "done"), ("00008-a1-done", "card", "done"),
        ("00007-c1-fail", "card", "failed"), ("00006-a2-cut", "card", "cancelled"),
        ("00005-b1-big", "card", "limit"),  # its lease says how it ended: not listed twice
        # a render window's lease, from before windows were gone: a reservation that ended
        ("000097-render_window", "reservation", "ended"), ("000096-hold", "reservation", "ended"),
        ("000094-bake", "run", "shed")]  # no row for the guard's pressure or an undeclared GPU
    by = {r["id"]: r for r in h}
    assert (by["000097-render_window"]["kind"], by["000097-render_window"]["name"]) == (
        "window", "render_window")
    assert (by["00005-b1-big"]["peak_mib"], by["00005-b1-big"]["text"]) == (
        26000, "00005-b1-big stopped at its 26 GiB limit (peak 25.4 GiB)")
    assert by["00007-c1-fail"]["text"] == "exit 1: boom" and by["00008-a1-done"]["text"] == ""
    i = FX.inputs()
    i["panel"]["ended"].append(FX.ended("000090-x", "vanished", "alpha", 9999))
    with pytest.raises(ValueError, match="does not know: 'vanished'"):
        build(i)
    i = FX.inputs()
    i["snap"]["recent"] = [FX.card(f"{n:05d}-a1-n{n}", "done", "alpha", ended=NOW - n)
                           for n in range(100, 160)]
    assert len(build(i)["history"]) == R.HISTORY_ROWS == 40


def test_show_all_has_no_gap_from_recent_runs_to_old_cards():
    """The page's whole history is the broker's history file, not panel["ended"] (its last
    SHOWN_ENDED rows): with 12 runs in the last minutes and cards days old, "Show all" jumped
    from the one to the other."""
    i = FX.inputs()
    i["snap"]["recent"] = [FX.card(f"{n:05d}-a1-old{n}", "done", "alpha",
                                   ended=NOW - 3 * 86400 - n) for n in range(30)]
    i["history"] = [FX.ended(f"{n:06d}-run", "done", "gamma", 60 * n, kind="headless", code=0)
                    for n in range(50)]
    assert i["panel"]["ended"] != i["history"]  # the panel's own rows play no part
    h = build(i)["history"]
    assert len(h) == R.HISTORY_ROWS and all(r["type"] == "run" for r in h)
    # a short history (the file not yet cut) still lists the old cards after its runs
    i["history"] = i["history"][:5]
    h = build(i)["history"]
    assert [r["type"] for r in h] == ["run"] * 5 + ["card"] * 30
    # a history cut at HISTORY_KEEP rows: nothing older than its oldest row, which would reopen
    # the gap (the leases before it are gone)
    i["history"] = [FX.ended(f"{n:06d}-run", "pressure", None, 60 * n)
                    for n in range(B.HISTORY_KEEP - 3)] + i["history"][:3]
    assert [r["type"] for r in build(i)["history"]] == ["run"] * 3


# --- alerts --------------------------------------------------------------------------------------


def notified(tmp: Path) -> list[str]:
    """What reached the tests' notification recorder (conftest): one line per notification."""
    path = tmp / "notified.txt"
    return path.read_text().splitlines() if path.exists() else []


def reading(used: int, *processes: tuple[int, int], total: int = 9905) -> dict:
    """A GPU reading (adapters.gpu_reading) with `used` of `total` MiB in use, and (pid, MiB)
    processes."""
    return {"total": total, "used": used, "reserved": 335, "name": "Stand-in GPU", "util": 50.0,
            "temp_c": 60.0, "power_w": 200.0, "power_limit_w": 320.0, "at": NOW,
            "processes": [{"pid": pid, "mib": mib, "name": "python", "type": "C"}
                          for pid, mib in processes]}


def check(alerts: R.Alerts, i: dict, **over) -> list[dict]:
    kw = {"gpu": reading(1000), "leases": [], "disks": [], "now": NOW} | over
    return alerts.check(i["snap"], FX.cards(i), i["panel"]["ended"], **kw)


def lease(p: config.Paths, name: str, *, project: str = "alpha", owner: int | None = None,
          scoped: bool = False, **more) -> dict:
    """A running lease on file, owned by `owner` (this process unless given): with no scope as
    `broker lease` makes one, or with its scope's name (scoped) as `broker run` does, though no
    scope runs; `more` updates it (gpu, gpu_undeclared...)."""
    c = B.new_lease(p, kind="script", name=name, project=project, agent="t",
                    prio=B.PRIOS["normal"], ram_mib=1024, cpus=1, vram_mib=0,
                    owner_pid=owner or os.getpid(), scoped=scoped)
    with B.locked(p):
        B.enter(p, c)
        B.start(p, c["id"])
        return B.update(p, c["id"], **more)


@pytest.fixture
def sleeper():
    """A process that sleeps until the test ends (a lease's owner, holding VRAM in a reading)."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    yield proc
    proc.kill()
    proc.wait(timeout=10)


def test_alerts_come_once_each_and_the_first_check_only_records(scratch_state):
    p = config.paths()
    i = FX.inputs()
    alerts = R.Alerts(p.room)
    assert check(alerts, i) == [] and notified(scratch_state) == []  # old news
    assert (p.room / "alerts_seen.json").exists()
    i["snap"]["recent"].append(FX.card("00030-c1-new", "failed", "gamma", ended=NOW - 5,
                                       exit_code=2, last_line="Traceback"))
    i["snap"]["recent"].append(FX.card("00031-a1-asked", "interrupted", "alpha", ended=NOW - 4,
                                       interrupt_requested=True, note="interrupted (pause)"))
    i["snap"]["recent"].append(FX.card("00032-a1-cut", "interrupted", "alpha", ended=NOW - 3,
                                       note="interrupted: the machine rebooted"))
    i["panel"]["ended"].insert(0, FX.ended("000140-big", "oom", "beta", 2, text="big killed"))
    i["panel"]["ended"].insert(0, FX.ended("000141-ok", "user", "beta", 1))
    new = check(alerts, i)
    assert [(a["key"].split(":")[0], a["level"], a["project"]) for a in new] == [
        ("broker", "bad", "beta"), ("failed", "bad", "gamma"), ("interrupted", "bad", "alpha")]
    assert [a["title"] for a in new] == ["big killed at its limit", "new failed",
                                         "cut was interrupted"]
    sent = notified(scratch_state)
    assert len(sent) == 3 and "-u critical new failed" in sent[1]
    assert sent[0].startswith("--app-name=controlroom -u normal big killed at its limit")
    assert check(alerts, i) == [] and len(notified(scratch_state)) == 3  # each raised once
    later = R.Alerts(p.room)  # a restart: no repeats, and the page lists them
    assert check(later, i) == []
    assert [a["title"] for a in later.recent(NOW)] == [
        "cut was interrupted", "new failed", "big killed at its limit"]
    assert [a["kind"] for a in later.recent(NOW)] == [
        "job_interrupted", "job_failed", "broker_oom"]
    assert set(later.recent(NOW)[0]) == {"key", "kind", "time", "level", "title", "text", "project"}
    assert later.recent(NOW + R.ALERT_DAYS * 86400 + 1) == []  # the last two days only


def test_the_guards_warnings_memory_short_and_a_job_at_its_limit(scratch_state):
    """The guard's two warnings (history rows of how "pressure"): memory short with nothing to
    stop is no job's; a job that cannot resume at its limit is its own alert, its project's."""
    p = config.paths()
    i = FX.inputs()
    alerts = R.Alerts(p.room)
    assert check(alerts, i) == []
    i["panel"]["ended"].insert(0, FX.ended(
        "outside-1762800000", "pressure", None, 2, name="outside the broker", kind="pressure",
        agent=None, text="only 3.0 GiB of memory available and nothing brokered is left to stop"))
    i["panel"]["ended"].insert(0, FX.ended(
        "limit-000150-00005-b1-big-1762800001", "pressure", "beta", 1, name="00005-b1-big",
        kind=B.NEAR_LIMIT, agent="b1",
        text="00005-b1-big holds 25.3 GiB, at its 26 GiB limit, and cannot resume"))
    new = check(alerts, i)
    assert [(a["key"], a["level"], a["project"], a["title"], a["urgent"]) for a in new] == [
        ("broker:limit-000150-00005-b1-big-1762800001", "bad", "beta",
         "00005-b1-big is at its memory limit", True),
        ("broker:outside-1762800000", "bad", None, "Memory is short", True)]
    assert new[0]["text"] == "00005-b1-big holds 25.3 GiB, at its 26 GiB limit, and cannot resume"
    assert notified(scratch_state) == [
        "--app-name=controlroom -u critical 00005-b1-big is at its memory limit 00005-b1-big holds "
        "25.3 GiB, at its 26 GiB limit, and cannot resume",
        "--app-name=controlroom -u critical Memory is short only 3.0 GiB of memory available and "
        "nothing brokered is left to stop"]
    assert [(r["title"], r["project"]) for r in alerts.recent(NOW)] == [
        ("Memory is short", None), ("00005-b1-big is at its memory limit", "beta")]


def test_the_gpu_unreadable_is_one_alert_per_outage(scratch_state):
    alerts = R.Alerts(config.paths().room)
    i = FX.inputs()
    check(alerts, i)
    down = {"error": "nvidia-smi failed: exit 9", "at": NOW}
    up = reading(100)
    assert [a["level"] for a in check(alerts, i, gpu=down)] == ["warn"]
    assert check(alerts, i, gpu=down, now=NOW + 5) == []
    assert check(alerts, i, gpu=up, now=NOW + 10) == []
    [again] = check(alerts, i, gpu=down, now=NOW + 20)
    assert again["title"] == "The GPU cannot be read" and "exit 9" in again["text"]
    assert len(notified(scratch_state)) == 2


def test_undeclared_vram_is_one_warning_per_lease(scratch_state, sleeper):
    p = config.paths()
    alerts = R.Alerts(p.room)
    i = FX.inputs()
    check(alerts, i)
    # the broker marked it (mark_undeclared): a GPU job from then on; the reading says how much
    sim = lease(p, "sim", project="gamma", owner=sleeper.pid, gpu=True, gpu_undeclared=True)
    lease(p, "quiet", project="beta")
    leases = B.read_leases(p)
    [a] = check(alerts, i, gpu=reading(2000, (sleeper.pid, 700)), leases=leases)
    assert (a["key"], a["level"], a["project"], a["title"]) == (
        f"undeclared:{sim['id']}", "warn", "gamma", "sim holds VRAM it did not declare")
    assert "holds VRAM (700 MiB)" in a["text"]
    # once per lease, whether or not the GPU reads (the watch's and a build's alike)
    assert check(alerts, i, gpu={"error": "x", "at": NOW}, leases=leases)[0]["key"] == (
        "gpu_unreadable:1800000000.0")
    assert check(alerts, i, leases=leases) == []


def test_the_dispatchers_config_trouble_is_one_alert_per_message(scratch_state):
    alerts = R.Alerts(config.paths().room)
    i = FX.inputs()
    check(alerts, i)
    first = "the config /c.json cannot be used: JSONDecodeError: Expecting value: line 3 column 1"
    i["snap"]["dispatcher"]["trouble"] = first
    [a] = check(alerts, i)
    assert (a["level"], a["title"], a["project"]) == ("bad", "The GPU queue starts nothing", None)
    assert a["text"].startswith(first + ". Queued jobs wait")
    assert check(alerts, i) == []
    i["snap"]["dispatcher"]["trouble"] = None
    assert check(alerts, i) == []
    i["snap"]["dispatcher"]["trouble"] = first  # the same message again: said already
    assert check(alerts, i) == []
    i["snap"]["dispatcher"]["trouble"] = first.replace("line 3", "line 9")
    assert [a["title"] for a in check(alerts, i)] == ["The GPU queue starts nothing"]


def test_a_disk_running_full_warns_then_fails_once_per_level(scratch_state):
    alerts = R.Alerts(config.paths().room)
    i = FX.inputs()
    check(alerts, i)

    def disk(free):
        return [{"mount": "/", "total_gib": 1000.0, "free_gib": free}]

    assert [a["level"] for a in check(alerts, i, disks=disk(80.0))] == ["warn"]
    assert check(alerts, i, disks=disk(70.0)) == []
    assert [a["level"] for a in check(alerts, i, disks=disk(40.0))] == ["bad"]
    assert check(alerts, i, disks=disk(80.0)) == []  # back to merely low: warned already
    assert check(alerts, i, disks=disk(300.0)) == []  # room again: both forgotten
    assert [a["level"] for a in check(alerts, i, disks=disk(30.0))] == ["bad"]
    assert check(R.Alerts(config.paths().room), i, disks=disk(30.0)) == []  # kept on disk


def test_the_queue_running_empty_is_listed_but_not_sent(scratch_state):
    alerts = R.Alerts(config.paths().room)
    i = FX.inputs()
    check(alerts, i)
    i["snap"] |= {"running": [], "waiting": []}
    [a] = check(alerts, i)
    assert (a["level"], a["title"]) == ("info", "The GPU queue ran empty")
    assert notified(scratch_state) == [] and alerts.recent(NOW)[0]["level"] == "info"
    i = FX.inputs()
    check(alerts, i)
    _user_pause(i)
    i["snap"] |= {"running": [], "waiting": []}
    assert check(alerts, i) == []  # a pause empties it on purpose


def test_a_failed_delivery_is_shown_and_no_notify_sends_nothing(scratch_state):
    def broken(title, body, urgent, out):
        out(f"notify: notify-send failed: {title}", flush=True)

    p = config.paths()
    i = FX.inputs()
    alerts = R.Alerts(p.room, broken)
    check(alerts, i)
    i["snap"]["recent"].append(FX.card("00030-c1-new", "failed", "gamma", ended=NOW - 5))
    check(alerts, i)
    assert alerts.error == "notify: notify-send failed: new failed"
    quiet = R.Alerts(p.room, None)
    i["snap"]["recent"].append(FX.card("00033-c1-two", "failed", "gamma", ended=NOW - 2))
    assert len(check(quiet, i)) == 1 and notified(scratch_state) == []


def test_dismiss_and_clear_survive_a_restart(scratch_state):
    p = config.paths()
    i = FX.inputs()
    alerts = R.Alerts(p.room)
    check(alerts, i)
    i["snap"]["recent"].append(FX.card("00030-c1-one", "failed", "gamma", ended=NOW - 5))
    i["snap"]["recent"].append(FX.card("00031-a1-two", "failed", "alpha", ended=NOW - 4))
    i["snap"]["recent"].append(FX.card("00032-b1-three", "interrupted", "beta", ended=NOW - 3,
                                       note="reboot"))
    check(alerts, i)
    rows_before = alerts.recent(NOW)
    assert [r["title"] for r in rows_before] == ["three was interrupted", "two failed", "one failed"]
    # Dismiss one alert; it stays gone across a fresh Alerts instance while the rest remain.
    target = rows_before[1]["key"]
    assert alerts.dismiss(target) == "dismissed two failed"
    assert [r["title"] for r in alerts.recent(NOW)] == ["three was interrupted", "one failed"]
    fresh = R.Alerts(p.room)
    assert [r["title"] for r in fresh.recent(NOW)] == ["three was interrupted", "one failed"]
    # Clear filtered to gamma clears gamma's alert (and system-wide ones), leaving beta's.
    assert fresh.clear(NOW, project="gamma") == 1
    assert [r["title"] for r in fresh.recent(NOW)] == ["three was interrupted"]
    # Clear all listed alerts survives a restart, and a new alert at the same time still shows.
    assert fresh.clear(NOW) == 1
    assert fresh.recent(NOW) == [] and R.Alerts(p.room).recent(NOW) == []
    i["snap"]["recent"].append(FX.card("00033-a1-four", "failed", "alpha", ended=NOW - 1))
    assert [a["title"] for a in check(fresh, i)] == ["four failed"]
    assert [r["title"] for r in R.Alerts(p.room).recent(NOW)] == ["four failed"]
    # A repeating disk key dismissed once still shows when it fires again later after recovery.
    disk_low = [{"mount": "/", "total_gib": 1000.0, "free_gib": 80.0}]
    disk_ok = [{"mount": "/", "total_gib": 1000.0, "free_gib": 400.0}]
    check(fresh, i, disks=disk_low, now=NOW + 10)
    assert fresh.dismiss("disk:/:warn") == "dismissed Disk space is low on /"
    assert not [r for r in fresh.recent(NOW + 15) if r["key"] == "disk:/:warn"]
    check(fresh, i, disks=disk_ok, now=NOW + 20)
    check(fresh, i, disks=disk_low, now=NOW + 30)
    assert [r["kind"] for r in fresh.recent(NOW + 30) if r["key"] == "disk:/:warn"] == ["disk_warn"]


def test_hiding_a_kind_stops_listing_and_delivery_and_unhide_restores_it(scratch_state):
    p = config.paths()
    i = FX.inputs()
    alerts = R.Alerts(p.room)
    check(alerts, i)
    # Raise one alert first, then hide its kind: it disappears from the page and persists.
    i["snap"]["recent"].append(FX.card("00030-c1-first", "failed", "gamma", ended=NOW - 5))
    check(alerts, i)
    assert len(alerts.recent(NOW)) == 1 and len(notified(scratch_state)) == 1
    assert alerts.hide("job_failed") == "hiding Queued job failed alerts"
    assert alerts.recent(NOW) == [] and alerts.hidden_kinds() == ["job_failed"]
    # A fresh Alerts instance remembers the hidden kind and neither lists nor delivers new ones.
    restarted = R.Alerts(p.room)
    assert restarted.hidden_kinds() == ["job_failed"] and restarted.recent(NOW) == []
    i["snap"]["recent"].append(FX.card("00031-c1-second", "failed", "gamma", ended=NOW - 2))
    assert check(restarted, i) == []
    assert restarted.recent(NOW) == [] and len(notified(scratch_state)) == 1
    # Another kind is unaffected and still listed and delivered.
    i["snap"]["recent"].append(FX.card("00032-a1-cut", "interrupted", "alpha", ended=NOW - 1,
                                       note="reboot"))
    assert [a["kind"] for a in check(restarted, i)] == ["job_interrupted"]
    assert [r["kind"] for r in restarted.recent(NOW)] == ["job_interrupted"]
    assert len(notified(scratch_state)) == 2
    # Unhide restores listing (recent rows from the last two days appear) and future delivery.
    assert restarted.unhide("job_failed") == "showing Queued job failed alerts again"
    assert restarted.hidden_kinds() == []
    assert [r["title"] for r in R.Alerts(p.room).recent(NOW)] == [
        "cut was interrupted", "second failed", "first failed"]
    assert len(notified(scratch_state)) == 2  # past failures are not re-delivered on unhide
    i["snap"]["recent"].append(FX.card("00033-c1-third", "failed", "gamma", ended=NOW))
    assert [a["title"] for a in check(restarted, i)] == ["third failed"]
    assert len(notified(scratch_state)) == 3


def test_every_alert_gets_a_stable_kind_and_old_rows_without_kind_get_one(scratch_state, sleeper):
    p = config.paths()
    # Write legacy alerts.jsonl rows with no "kind" field, covering every key pattern including
    # old broker:<id> rows (both standard titles and an unrecognized title).
    legacy = [
        {"key": "queue_empty:1799999900.0", "level": "info", "project": None,
         "title": "The GPU queue ran empty", "text": "empty", "urgent": False, "time": NOW - 100},
        {"key": "failed:00001-a-x:1799999901.0", "level": "bad", "project": "alpha",
         "title": "x failed", "text": "exit 1", "urgent": True, "time": NOW - 90},
        {"key": "interrupted:00002-a-y:1799999902.0", "level": "bad", "project": "alpha",
         "title": "y was interrupted", "text": "reboot", "urgent": True, "time": NOW - 80},
        {"key": "broker:000140-big", "level": "bad", "project": "beta",
         "title": "big stopped at its limit", "text": "limit", "urgent": False, "time": NOW - 70},
        {"key": "broker:000141-oom", "level": "bad", "project": "beta",
         "title": "oom killed at its limit", "text": "oom", "urgent": False, "time": NOW - 65},
        {"key": "broker:000142-shed", "level": "bad", "project": "beta",
         "title": "shed stopped: memory was short", "text": "shed", "urgent": False,
         "time": NOW - 60},
        {"key": "broker:outside-1", "level": "bad", "project": None,
         "title": "Memory is short", "text": "mem", "urgent": True, "time": NOW - 55},
        {"key": "broker:limit-1", "level": "bad", "project": "beta",
         "title": "job is at its memory limit", "text": "near", "urgent": True, "time": NOW - 50},
        {"key": "broker:000143-legacy", "level": "bad", "project": "beta",
         "title": "old custom broker row", "text": "legacy", "urgent": False, "time": NOW - 45},
        {"key": "gpu_unreadable:1799999950.0", "level": "warn", "project": None,
         "title": "The GPU cannot be read", "text": "err", "urgent": False, "time": NOW - 40},
        {"key": "undeclared:000144-sim", "level": "warn", "project": "gamma",
         "title": "sim holds VRAM it did not declare", "text": "vram", "urgent": False,
         "time": NOW - 30},
        {"key": "trouble:bad config", "level": "bad", "project": None,
         "title": "The GPU queue starts nothing", "text": "bad", "urgent": False, "time": NOW - 20},
        {"key": "disk:/:warn", "level": "warn", "project": None,
         "title": "Disk space is low on /", "text": "low", "urgent": False, "time": NOW - 15},
        {"key": "disk:/data:bad", "level": "bad", "project": None,
         "title": "/data is almost full", "text": "full", "urgent": True, "time": NOW - 10},
    ]
    p.room.mkdir(parents=True, exist_ok=True)
    (p.room / "alerts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in legacy))
    alerts = R.Alerts(p.room)
    got = {r["key"]: r["kind"] for r in alerts.recent(NOW)}
    assert got == {
        "queue_empty:1799999900.0": "queue_empty",
        "failed:00001-a-x:1799999901.0": "job_failed",
        "interrupted:00002-a-y:1799999902.0": "job_interrupted",
        "broker:000140-big": "broker_limit",
        "broker:000141-oom": "broker_oom",
        "broker:000142-shed": "broker_shed",
        "broker:outside-1": "broker_pressure",
        "broker:limit-1": "broker_near_limit",
        "broker:000143-legacy": "broker",
        "gpu_unreadable:1799999950.0": "gpu_unreadable",
        "undeclared:000144-sim": "undeclared_vram",
        "trouble:bad config": "queue_trouble",
        "disk:/:warn": "disk_warn",
        "disk:/data:bad": "disk_bad",
    }
    assert set(got.values()) == set(R.ALERT_KINDS)
    # Hiding an inferred old broker kind hides the old row, and unhiding brings it back.
    alerts.hide("broker")
    assert "broker:000143-legacy" not in {r["key"] for r in alerts.recent(NOW)}
    alerts.unhide("broker")
    assert "broker:000143-legacy" in {r["key"] for r in alerts.recent(NOW)}
    # New alerts store their "kind" directly in alerts.jsonl.
    i = FX.inputs()
    check(alerts, i)
    sim = lease(p, "sim", project="gamma", owner=sleeper.pid, gpu=True, gpu_undeclared=True)
    i["snap"]["dispatcher"]["trouble"] = "bad json"
    i["panel"]["ended"].insert(0, FX.ended("000150-lim", "limit", "beta", 2))
    i["panel"]["ended"].insert(0, FX.ended("000151-sh", "shed", "beta", 1))
    new = check(alerts, i, gpu=reading(2000, (sleeper.pid, 700)), leases=B.read_leases(p),
                disks=[{"mount": "/", "total_gib": 1000.0, "free_gib": 30.0}])
    assert {a["kind"] for a in new} == {
        "broker_limit", "broker_shed", "undeclared_vram", "queue_trouble", "disk_bad"}
    stored = [json.loads(ln) for ln in (p.room / "alerts.jsonl").read_text().splitlines()[-5:]]
    assert {r["kind"] for r in stored} == {
        "broker_limit", "broker_shed", "undeclared_vram", "queue_trouble", "disk_bad"}
    assert sim["id"] in {a["key"].split(":", 1)[1] for a in new if a["kind"] == "undeclared_vram"}


# --- the GPU, lock users, a card's log -----------------------------------------------------------

def _flock(path: Path, ready: Path | None = None) -> subprocess.Popen:
    """A process that takes a flock of `path` and holds it (touching `ready` once it has)."""
    code = ("import fcntl, sys, time, pathlib\n"
            "f = open(sys.argv[1], 'a')\n"
            "fcntl.flock(f, fcntl.LOCK_EX)\n"
            "len(sys.argv) > 2 and pathlib.Path(sys.argv[2]).touch()\n"
            "time.sleep(120)\n")
    return subprocess.Popen([sys.executable, "-c", code, str(path)]
                            + ([str(ready)] if ready else []), cwd=path.parent)


def test_lock_users_and_the_scan_of_watched_locks(scratch_state, tmp_path):
    lock = tmp_path / "merge.lock"
    assert R.lock_users(lock) == []  # no file: no users
    ready = tmp_path / "ready"
    holder = _flock(lock, ready)
    waiter = None
    try:
        deadline = time.monotonic() + 20
        while not ready.exists():
            assert time.monotonic() < deadline and holder.poll() is None
            time.sleep(0.05)
        waiter = _flock(lock)
        while len(R.lock_users(lock)) < 2:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        users = R.lock_users(lock)
        assert [(u["pid"], u["role"]) for u in users] == sorted(
            [(holder.pid, "holder"), (waiter.pid, "waiter")])
        (scratch_state / "config.json").write_text(json.dumps(
            {"watch_locks": [{"path": str(lock), "label": "merge"}]}))
        own = {"scopes": {}, "groups": {}, "dispatcher": None}
        scan = R.scan_locks(config.paths(), own)
        assert scan["gpu"] == {"path": str(config.paths().gpu_lock), "users": []}
        [f] = scan["files"]
        by = {u["role"]: u for u in f["users"]}
        assert by["holder"]["pid"] == holder.pid and by["holder"]["job"] is None
        assert by["holder"]["project"] == projects.project_of(str(tmp_path))
        assert abs(by["holder"]["since"] - time.time()) < 60 and "fcntl" in by["holder"]["name"]
        own = {"scopes": {}, "groups": {os.getpgid(holder.pid): ("00042-a-x", "alpha")},
               "dispatcher": None}
        held = R.scan_locks(config.paths(), own)["files"][0]["users"]
        assert {(u["role"], u["job"], u["project"]) for u in held} >= {
            ("holder", "00042-a-x", "alpha")}
    finally:
        for proc in (holder, waiter):
            if proc is not None:
                proc.kill()
                proc.wait(timeout=10)


def _put(card: dict) -> None:
    p = config.paths()
    p.queue.mkdir(parents=True, exist_ok=True)
    G.write_json(G.card_path(p, card["id"]), card)


def test_a_cards_log_tail(tmp_path):
    p = config.paths()
    log = tmp_path / "job.log"
    log.write_text("".join(f"line {n}\n" for n in range(500)))
    _put(FX.stored_card("00042-a1-x", "running", "alpha", G.boot_id(), log=str(log)))
    assert R.log_tail(p, "00042-a1-x", "3") == ["line 497", "line 498", "line 499"]
    assert len(R.log_tail(p, "00042-a1-x", 5000)) == R.LOG_LINES_MAX
    for bad in ("../../etc/passwd", "00042-a1-x/../y", "x", ""):
        with pytest.raises(ValueError, match="not a job id"):
            R.log_tail(p, bad, 10)
    for bad in ("0", "-3", "ten"):
        with pytest.raises(ValueError, match="lines"):
            R.log_tail(p, "00042-a1-x", bad)
    with pytest.raises(KeyError):
        R.log_tail(p, "00043-a1-none", 10)
    log.unlink()
    with pytest.raises(ValueError, match="has no log yet"):
        R.log_tail(p, "00042-a1-x", 10)


# --- the token, the one-time codes, the unit -----------------------------------------------------


def test_the_token_is_kept_across_starts_until_rotated():
    path = R.token_path(config.paths())
    first = R.start_token(False, path)  # none yet: a fresh one, 0600
    assert len(first) >= 32 and path.stat().st_mode & 0o777 == 0o600
    assert R.start_token(False, path) == first == R.read_token(path)  # a restart keeps it
    rotated = R.start_token(True, path)  # --new-token
    assert rotated != first and R.start_token(False, path) == rotated
    path.chmod(0o644)
    with pytest.raises(R.PageError, match=f"can be read by others: chmod 600 {path} "):
        R.start_token(False, path)
    assert R.start_token(True, path) != rotated and path.stat().st_mode & 0o777 == 0o600


def test_one_time_codes_are_good_once_and_expire():
    now = [0.0]
    codes = R.OpenCodes(ttl=120.0, clock=lambda: now[0])
    a, b = codes.issue(), codes.issue()
    assert a != b and re.fullmatch(r"[A-Za-z0-9_-]{32}", a)
    assert codes.redeem(a) and not codes.redeem(a)  # once
    now[0] = 120.5
    assert not codes.redeem(b)  # expired
    c = codes.issue()
    assert codes.live == [(c.encode(), 240.5)]  # the dead ones are gone
    assert not codes.redeem("é" * 32) and not codes.redeem("")
    assert codes.redeem(c) and codes.live == []


def test_the_unit_is_sandboxed_and_carries_no_token(monkeypatch):
    p = config.paths()
    token = R.start_token(False, R.token_path(p))
    argv = R.unit_argv("controlroom-page-1", p, 8899, notify=False)
    assert argv[:5] == ["systemd-run", "--user", "--quiet", "--collect",
                        "--unit=controlroom-page-1"]
    props = [argv[n + 1] for n, a in enumerate(argv) if a == "-p"]
    assert props == ["ProtectSystem=strict", "ProtectHome=read-only", "PrivateTmp=yes",
                     "NoNewPrivileges=yes", "RestrictAddressFamilies=AF_UNIX AF_INET AF_NETLINK",
                     f"ReadWritePaths={p.state}", f"StandardOutput=append:{p.room / 'page.log'}",
                     f"StandardError=append:{p.room / 'page.log'}"]
    assert not any(a.startswith(("--property=", "Install", "--enable")) for a in argv)
    tail = argv[argv.index("--") + 1:]
    assert tail == [sys.executable, "-u", str(config.BIN / "controlroom"), "page", "--serve",
                    "--port", "8899", "--no-notify"]
    assert f"--setenv=CONTROLROOM_STATE={p.state}" in argv
    assert token not in " ".join(argv)
    # the unit's name, <unit_prefix>-<scratch tag>page-<ns>: a scratch state's carries its tag,
    # so a test's page is never the user's
    tag = A.scratch_tag()
    assert re.fullmatch(r"s[0-9a-f]{6}-", tag) and A.unit("page") == f"controlroom-{tag}page"
    monkeypatch.delenv("CONTROLROOM_STATE")  # the default state (under conftest's XDG dirs)
    assert A.unit("page") == "controlroom-page"


# --- the controls --------------------------------------------------------------------------------


@pytest.fixture
def queue(monkeypatch):
    """A scratch queue with three waiting cards; no dispatcher is ever started (recorded)."""
    for job, project in (("00001-t-a", "alpha"), ("00002-t-b", "alpha"), ("00003-u-c", "beta")):
        _put(FX.stored_card(job, "waiting", project, G.boot_id(),
                            fair_start=float(job[4]) * 30))
    started = []
    monkeypatch.setattr(G, "ensure_dispatcher", lambda p: started.append(p) or None)
    return config.paths(), started


def test_ids_are_checked_before_anything_is_touched():
    p = config.paths()
    for action, body, said in [
            ("nuke", {}, "unknown action"),
            ("hold", {"id": "../../x"}, "not a job id"),
            ("hold", {"id": 5}, "not a job id"),
            ("cancel", {}, "not a job id"),
            ("kill", {"id": "00001-t-a"}, "confirm step"),
            ("kill", {"id": "00001-t-a", "confirm": "00002-t-b"}, "confirm step"),
            ("stop", {"lease": "000001-x"}, "confirm step"),
            ("stop", {"lease": "00001-x", "confirm": "00001-x"}, "not a lease"),
            ("freeze", {"lease": "000001-../x"}, "not a lease"),
            ("limit", {"lease": None}, "not a lease"),
            ("lane", {"id": "00001-t-a", "lane": "remote:a100"}, "a lane is"),
            ("pause", {"note": "x"}, "now true or false"),
            ("pause", {"now": True, "note": 5}, "note is text"),
            ("project", {"name": "../x", "weight": 2}, "not a project name"),
            ("project", {"name": "alpha"}, "nothing to change"),
            ("project", {"name": "alpha", "tier": True}, "whole number"),
            ("project", {"name": "alpha", "color": 1.0}, "whole number"),
            ("settings", {}, "no setting named"),
            # a card's VRAM is its own (--vram-mib): the queue has no VRAM setting any more
            ("settings", {"min_free_mib": 5000}, "no such setting: min_free_mib"),
            ("alert_dismiss", {}, "not an alert key"),
            ("alert_dismiss", {"key": ""}, "not an alert key"),
            ("alert_dismiss", {"key": "missing:1"}, "no such alert"),
            ("alert_clear", {"project": "../bad"}, "not a project name"),
            ("alert_hide", {"kind": "bogus"}, "unknown alert kind"),
            ("alert_unhide", {"kind": "bogus"}, "unknown alert kind")]:
        with pytest.raises(ValueError, match=said):
            R.act(p, action, {"action": action} | body)
    assert not p.state.exists()  # nothing was written, not even the queue's directory


def test_hold_release_bump_cancel_lane(queue):
    p, started = queue
    assert R.act(p, "hold", {"id": "00001-t-a"}).startswith("on hold since")
    assert G.read_card(p, "00001-t-a")["on_hold"] is True
    with pytest.raises(ValueError, match="on hold already"):
        R.act(p, "hold", {"id": "00001-t-a"})
    assert R.act(p, "release", {"id": "00001-t-a"}).startswith("released")
    assert G.read_card(p, "00001-t-a")["on_hold"] is False and len(started) == 1
    assert R.act(p, "bump", {"id": "00003-u-c"}) == "00003-u-c is next in its class"
    assert G.waiting_order(p, G.cards(p))[0]["id"] == "00003-u-c"
    assert R.act(p, "cancel", {"id": "00002-t-b"}).startswith("cancelled while waiting")
    assert G.read_card(p, "00002-t-b")["state"] == "cancelled"
    with pytest.raises(ValueError):
        R.act(p, "bump", {"id": "00002-t-b"})
    with pytest.raises(KeyError):
        R.act(p, "hold", {"id": "00099-t-none"})
    assert R.act(p, "lane", {"id": "00001-t-a", "lane": "remote"}).startswith("lane remote")
    assert len(started) == 1  # a card for rented hosts needs no dispatcher here
    assert R.act(p, "lane", {"id": "00001-t-a", "lane": None}).startswith("lane none")
    assert len(started) == 2


def test_killing_a_running_card_needs_its_id(queue):
    p, _ = queue
    job = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                           start_new_session=True)
    threading.Thread(target=job.wait, daemon=True).start()  # reaped as soon as it dies
    try:
        _put(FX.stored_card("00004-t-run", "running", "alpha", G.boot_id(), pid=job.pid,
                            pid_start=G.proc_start(job.pid), pgid=job.pid, started=time.time()))
        with pytest.raises(ValueError, match="Kill stops it"):
            R.act(p, "cancel", {"id": "00004-t-run"})
        with pytest.raises(ValueError, match="confirm step"):
            R.act(p, "kill", {"id": "00004-t-run", "confirm": "00003-u-c"})
        assert job.poll() is None
        assert R.act(p, "kill", {"id": "00004-t-run", "confirm": "00004-t-run"}) == (
            "running job killed")
        assert job.wait(timeout=10) == -signal.SIGTERM
        assert G.read_card(p, "00004-t-run")["state"] == "cancelled"
    finally:
        if job.poll() is None:
            job.kill()


def test_pause_and_resume(queue):
    p, started = queue
    assert R.act(p, "pause", {"now": False, "note": "a film\nat 8"}) == (
        "paused: nothing runs on this machine's GPU")
    pz = G.pause_info(p)
    assert pz["mode"] == "after_job" and pz["owner"] is None
    assert R.pause_text(pz["text"]) == ("the control room", "a film at 8")
    with pytest.raises(ValueError, match="paused already"):
        R.act(p, "pause", {"now": False})
    assert R.act(p, "unpause", {}) == "resumed" and G.pause_info(p) is None
    with pytest.raises(ValueError, match="not paused"):
        R.act(p, "unpause", {})


def test_a_projects_settings_from_the_page():
    p = config.paths()
    said = R.act(p, "project", {"action": "project", "name": "alpha", "weight": 2,
                                "tier": 1, "color": 5})
    assert said == "project alpha: weight 2, tier front, not on hold, colour 5"
    assert R.act(p, "project", {"name": "alpha", "hold": "until noon"}).endswith(
        "on hold, colour 5")
    row = projects.read(p)["alpha"]
    assert row["hold"]["by"] == R.WHO and row["hold"]["note"] == "until noon"
    R.act(p, "project", {"name": "alpha", "hold": None})
    assert projects.read(p)["alpha"]["hold"] is None
    with pytest.raises(projects.Refused, match="weight must be"):
        R.act(p, "project", {"name": "alpha", "weight": 99})


def test_an_interrupted_card_is_requeued_by_release(queue):
    p, started = queue
    _put(FX.stored_card("00006-t-cut", "interrupted", "alpha", G.boot_id(), ended=time.time(),
                        note="interrupted (pause)"))
    assert R.act(p, "release", {"id": "00006-t-cut"}).startswith("requeued ")
    assert G.read_card(p, "00006-t-cut")["state"] == "waiting" and len(started) == 1
    assert R.act(p, "cancel", {"id": "00006-t-cut"}).startswith("cancelled while waiting")


@pytest.fixture
def systemd(scratch_state, monkeypatch):
    """systemctl stands in, first on PATH: each call is a line of <tmp>/systemctl.txt (and `show`
    says success). No guard and no dispatcher starts (each start asked for is recorded)."""
    (scratch_state / "bin" / "systemctl").write_text(
        '#!/bin/sh\nd="$(dirname "$0")/.."\necho "$*" >> "$d/systemctl.txt"\n'
        'case " $* " in *" show "*) echo success ;; esac\n')
    (scratch_state / "bin" / "systemctl").chmod(0o755)
    asked = []
    monkeypatch.setattr(B, "ensure_guard", lambda p: asked.append("guard"))
    monkeypatch.setattr(G, "ensure_dispatcher", lambda p: asked.append("dispatcher") or None)

    def calls() -> list[str]:
        path = scratch_state / "systemctl.txt"
        return path.read_text().splitlines() if path.exists() else []

    return calls, asked


def test_the_settings_change_all_together_or_not_at_all(systemd, monkeypatch):
    calls, _ = systemd
    monkeypatch.setenv("CONTROLROOM_SLICE", "controlroomtest.slice")  # applied (to the stand-in)
    p = config.paths()
    said = R.act(p, "settings", {"action": "settings", "gpu_max_jobs": 3})
    assert said == "settings: gpu_max_jobs 3"
    assert B.settings(p)["gpu_max_jobs"] == 3
    assert calls() == ["--user set-property --runtime controlroomtest.slice CPUWeight=50 "
                       "MemoryHigh=49152M MemoryMax=53248M MemorySwapMax=24576M"]
    for body, why in (({"gpu_max_jobs": 9, "floor_gib": 12}, "gpu_max_jobs must be from 1"),
                      ({"nonsense_gib": 3, "floor_gib": 12}, "no such setting: nonsense_gib"),
                      # the queue's old VRAM gate: a card declares its VRAM itself now
                      ({"floor_gib": 12, "min_free_mib": 6000}, "no such setting: min_free_mib"),
                      ({"floor_gib": 12, "gpu_max_jobs": "two"}, "gpu_max_jobs: not a num")):
        with pytest.raises(ValueError, match=why):
            R.act(p, "settings", body)
        assert (B.settings(p)["gpu_max_jobs"], B.settings(p)["floor_gib"]) == (
            3, B.SETTINGS["floor_gib"])  # nothing of it was kept


def test_a_jobs_limits_freeze_thaw_and_stop(systemd):
    calls, _ = systemd
    p = config.paths()
    job = lease(p, "bake", scoped=True)
    scope = job["scope"]
    assert scope == A.scope_unit(job["id"])
    said = R.act(p, "limit", {"lease": job["id"], "ram_gib": 2, "max_gib": 3, "swap_gib": 1,
                              "cpu_limit": 2})
    assert said == "bake: need 2 GiB, limit 3 GiB, swap 1 GiB, at most 2 CPU threads"
    assert calls()[-1] == (f"--user set-property --runtime {scope} MemoryHigh=2048M "
                           "MemoryMax=3072M MemorySwapMax=1024M CPUQuota=200%")
    assert (B.read_lease(p, job["id"])["max_mib"], B.read_lease(p, job["id"])["cpu_limit"]) == (
        3072, 2.0)
    assert R.act(p, "freeze", {"lease": job["id"]}) == "froze bake"
    assert calls()[-1] == f"--user freeze {scope}"
    assert B.read_lease(p, job["id"])["frozen_by"] == "user"
    assert R.act(p, "thaw", {"lease": job["id"]}) == "thawed bake"
    assert calls()[-1] == f"--user thaw {scope}" and B.read_lease(p, job["id"])["frozen_by"] is None
    with pytest.raises(ValueError, match="confirm step"):
        R.act(p, "stop", {"lease": job["id"], "confirm": "000999-other"})
    assert R.act(p, "stop", {"lease": job["id"], "confirm": job["id"]}) == "stopping bake"
    assert calls()[-1] == f"--user stop --no-block {scope}"
    reserved = lease(p, "hold")  # no processes: nothing to freeze; a stop ends it
    with pytest.raises(B.Refused, match="hold has no processes to freeze"):
        R.act(p, "freeze", {"lease": reserved["id"]})
    R.act(p, "stop", {"lease": reserved["id"], "confirm": reserved["id"]})
    assert B.read_lease(p, reserved["id"]) is None
    for action, body in (("freeze", {}), ("thaw", {}), ("stop", {"confirm": "000099-gone"})):
        with pytest.raises(B.Refused, match="no lease 000099-gone"):
            R.act(p, action, {"lease": "000099-gone"} | body)


def test_room_for_the_user_and_back(systemd, queue):
    _, asked = systemd
    p, _ = queue
    said = R.act(p, "room", {"action": "room", "on": True})
    assert "pause" in said or "paused" in said, said
    assert B.room(p)["on"] and G.pause_info(p)["owner"] == "room" and "guard" in asked
    with pytest.raises(B.Refused, match="already"):
        R.act(p, "room", {"on": True})
    R.act(p, "room", {"on": False})
    assert not B.room(p)["on"] and G.pause_info(p) is None


def test_alert_controls_through_act_update_a_running_alerts_instance(scratch_state):
    p = config.paths()
    now = time.time()
    p.room.mkdir(parents=True, exist_ok=True)
    rows = [
        {"key": "queue_empty:1", "kind": "queue_empty", "level": "info", "project": None,
         "title": "The GPU queue ran empty", "text": "empty", "urgent": False, "time": now - 60},
        {"key": "failed:00001-a-one:1", "kind": "job_failed", "level": "bad", "project": "alpha",
         "title": "one failed", "text": "exit 1", "urgent": True, "time": now - 30},
        {"key": "failed:00002-b-two:2", "kind": "job_failed", "level": "bad", "project": "beta",
         "title": "two failed", "text": "exit 2", "urgent": True, "time": now - 10},
    ]
    (p.room / "alerts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    live = R.Alerts(p.room, None)
    assert len(live.recent(now)) == 3
    assert R.act(p, "alert_dismiss", {"key": "failed:00001-a-one:1"}) == "dismissed one failed"
    assert [r["key"] for r in live.recent(now)] == ["failed:00002-b-two:2", "queue_empty:1"]
    assert R.act(p, "alert_hide", {"kind": "queue_empty"}) == "hiding GPU queue ran empty alerts"
    assert [r["key"] for r in live.recent(now)] == ["failed:00002-b-two:2"]
    assert live.hidden_kinds() == ["queue_empty"]
    assert R.act(p, "alert_clear", {}) == "cleared 1 alert"
    assert live.recent(now) == []
    assert R.act(p, "alert_clear", {}) == "no alerts to clear"
    assert R.act(p, "alert_unhide", {"kind": "queue_empty"}) == (
        "showing GPU queue ran empty alerts again")
    assert [r["key"] for r in live.recent(now)] == ["queue_empty:1"]
    assert live.hidden_kinds() == []


def test_alerts_survive_damaged_lines_and_nul_glued_rows(scratch_state):
    p = config.paths()
    now = time.time()
    p.room.mkdir(parents=True, exist_ok=True)
    row1 = {"key": "failed:00001-a-one:1", "kind": "job_failed", "level": "bad",
            "project": "alpha", "title": "one failed", "text": "exit 1",
            "urgent": True, "time": now - 30}
    row2 = {"key": "failed:00002-b-two:2", "kind": "job_failed", "level": "bad",
            "project": "beta", "title": "two failed", "text": "exit 2",
            "urgent": True, "time": now - 10}
    # Valid row, NUL-only line, valid row glued after NULs, torn line, invalid UTF-8,
    # non-object JSON lines, and a trailing NUL run without newline.
    (p.room / "alerts.jsonl").write_bytes(
        json.dumps(row1).encode() + b"\n"
        + b"\0" * 317 + b"\n"
        + b"\0" * 317 + json.dumps(row2).encode() + b"\n"
        + b'{"key": "half-written\n'
        + b"\xff\xfe garbage\n"
        + b"123\n[]\nnull\n\"text\"\n"
        + b"\0" * 317
    )
    alerts = R.Alerts(p.room, None)
    assert [r["key"] for r in alerts.recent(now)] == [
        "failed:00002-b-two:2", "failed:00001-a-one:1"]
    assert alerts.dismiss("failed:00001-a-one:1") == "dismissed one failed"
    assert [r["key"] for r in alerts.recent(now)] == ["failed:00002-b-two:2"]

    # Appending a new alert after a torn last line (no newline) lands on a fresh line.
    (p.room / "alerts.jsonl").write_bytes(
        json.dumps(row2).encode() + b'\n{"key": "torn')
    (p.room / "alerts_seen.json").write_text("[]")
    live = R.Alerts(p.room, None)
    snap = G.snapshot(p)
    live.check(snap, [], [], gpu=A.gpu_reading(), leases=[], disks=[], now=now - 5)
    # Trigger a fresh alert (gpu_unreadable).
    bad_gpu = {"error": "down", "at": now}
    raised = live.check(snap, [], [], gpu=bad_gpu, leases=[], disks=[], now=now)
    assert len(raised) == 1
    assert [r["key"] for r in live.recent(now)] == [raised[0]["key"], row2["key"]]


# --- the collector -------------------------------------------------------------------------------


def smi_xml(used: int, *processes: tuple[int, int], total: int = 10240,
            reserved: int = 335) -> str:
    """`nvidia-smi -q -x` as the real one prints it (the parts adapters.parse_smi reads)."""
    procs = "".join(f"<process_info><pid>{pid}</pid><type>C</type><process_name>/usr/bin/python "
                    f"job.py</process_name><used_memory>{mib} MiB</used_memory></process_info>"
                    for pid, mib in processes)
    return ('<?xml version="1.0" ?>\n<nvidia_smi_log><gpu id="00000000:01:00.0">'
            "<product_name>NVIDIA GeForce RTX 3080</product_name>"
            f"<fb_memory_usage><total>{total} MiB</total><reserved>{reserved} MiB</reserved>"
            f"<used>{used} MiB</used></fb_memory_usage>"
            "<utilization><gpu_util>94 %</gpu_util></utilization>"
            "<temperature><gpu_temp>58 C</gpu_temp></temperature>"
            "<gpu_power_readings><average_power_draw>N/A</average_power_draw>"
            "<instant_power_draw>289.61 W</instant_power_draw>"
            "<current_power_limit>370.00 W</current_power_limit></gpu_power_readings>"
            f"<processes>{procs}</processes></gpu></nvidia_smi_log>")


@pytest.fixture
def gpu(scratch_state, monkeypatch):
    """An nvidia-smi before conftest's on PATH that answers the one reading (-q -x) with smi_xml
    (1504 MiB used until the test says otherwise: set(used, *processes), or fail() for output that
    is no reading), counting its calls (calls())."""
    bindir = scratch_state / "smi-xml"
    bindir.mkdir()
    (bindir / "nvidia-smi").write_text(
        '#!/bin/sh\nd="$(dirname "$0")"\necho x >> "$d/calls.txt"\ncat "$d/smi.xml"\n')
    (bindir / "nvidia-smi").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:{os.environ['PATH']}")

    class Gpu:
        @staticmethod
        def set(used: int, *processes: tuple[int, int]) -> None:
            G.write_atomic(bindir / "smi.xml", smi_xml(used, *processes).encode())

        @staticmethod
        def fail() -> None:
            G.write_atomic(bindir / "smi.xml", b"no reading\n")

        @staticmethod
        def calls() -> int:
            path = bindir / "calls.txt"
            return len(path.read_text().splitlines()) if path.exists() else 0

    Gpu.set(1504)
    return Gpu


def outdate_gpu_reading(p: G.Paths) -> None:
    """Make the state's shared reading of the GPU (broker.shared_gpu_reading) too old for any look,
    as GPU_SHARE_S would: the next look runs nvidia-smi."""
    path = p.broker / "gpu_reading.json"
    G.write_json(path, json.loads(path.read_text()) | {"at": 0})


def test_the_collector_builds_the_state_of_a_scratch_queue(queue, gpu):
    p, _ = queue
    collector = R.Collector(p, R.Alerts(p.room))
    collector.watch()
    assert gpu.calls() == 1  # the watch's own reading
    outdate_gpu_reading(p)  # a build within GPU_SHARE_S of it would share it
    state = json.loads(collector.json())
    assert state["error"] is None, state["error"]
    same_shape(state, DEMO.state(NOW))
    # the queue's own order: fair turns go project by project (alpha, beta, alpha again)
    assert [(c["pos"], c["id"]) for c in state["queue"]["waiting"]] == [
        (n + 1, c["id"]) for n, c in enumerate(G.waiting_order(p, G.cards(p)))]
    assert [c["project"] for c in state["queue"]["waiting"]] == ["alpha", "beta", "alpha"]
    assert state["queue"]["trouble"] is None
    g = state["machine"]["gpu"]
    assert (g["name"], g["vram_total"], g["vram_used"], g["vram_other"], g["vram_held"]) == (
        "NVIDIA GeForce RTX 3080", 10240 - 335, 1504, 1504, 0)
    colours = {r["name"]: r["color"] for r in state["projects"]}
    assert colours == {n: row["color"] for n, row in projects.read(p).items()}
    assert set(colours) >= {"alpha", "beta"} and None not in colours.values()
    assert gpu.calls() == 2  # one reading for the build: the broker's panel and the page's
    assert state["settings"] == B.SETTINGS  # the broker's, and nothing of the queue's
    # a waiting card that declares no VRAM needs the card kind's
    assert {c["vram_mib"] for c in state["queue"]["waiting"]} == {config.kinds()["card"]["vram"]}
    # a project on hold: its card waits last, says why, and has no start time; a note
    projects.change(p, "alpha", by="a test", hold="until the review")
    G.note(p, "u", "evaluating", project="beta")
    outdate_gpu_reading(p)  # a rebuild within GPU_SHARE_S of the build would share its reading
    collector.refresh()
    assert gpu.calls() == 3
    w = collector.state["queue"]["waiting"]
    assert [(c["id"], c["starts_at"] is None) for c in w] == [
        ("00003-u-c", False), ("00001-t-a", True), ("00002-t-b", True)]
    assert w[1]["why"] == w[2]["why"] == "project alpha is on hold (by a test: until the review)"
    assert [(n["project"], n["agent"], n["text"]) for n in collector.state["notes"]] == [
        ("beta", "u", "evaluating")]
    assert [h["id"] for h in collector.state["holds"] if h["type"] == "project"] == ["alpha"]


def test_the_collector_with_no_gpu_adapter(queue, gpu, scratch_state):
    p, _ = queue
    (scratch_state / "config.json").write_text(json.dumps({"gpu": {"adapter": "none"}}))
    state = json.loads(R.Collector(p, R.Alerts(p.room)).json())
    assert state["error"] is None, state["error"]
    g = state["machine"]["gpu"]
    assert (g["error"], g["vram_total"], g["processes"]) == (
        "no GPU adapter is configured", None, [])
    assert gpu.calls() == 0


def test_a_render_windows_lease_left_from_before_is_a_reservation(systemd, queue, gpu):
    """A render window's lease still on file at the upgrade (kind window, no scope, a TTL) and the
    pause it owns: the page shows a reservation that holds the pause, and End (stop) ends it and
    lifts its pause."""
    p, _ = queue
    win = lease(p, "render window", project="gamma", kind="window", ttl_s=1800.0, ram_mib=0,
                cpus=0, note="night shots")
    G.pause(p, False, "a render window", "night shots", owner=win["id"])
    collector = R.Collector(p, R.Alerts(p.room))
    state = json.loads(collector.json())
    assert state["error"] is None, state["error"]
    assert [(h["type"], h["id"]) for h in state["holds"]] == [("reservation", win["id"])]
    assert state["holds"][0]["detail"].endswith("; the GPU queue stays paused until it ends")
    assert win["id"] not in rows(state, "running")
    pz = state["pause"]
    assert (pz["on"], pz["owner"], pz["by"], pz["note"]) == (True, win["id"], "gamma/t",
                                                             "night shots")
    assert R.act(p, "stop", {"lease": win["id"], "confirm": win["id"]})
    assert B.read_lease(p, win["id"]) is None and G.pause_info(p) is None
    collector.refresh()
    assert collector.state["error"] is None, collector.state["error"]
    assert [(h["type"], h["kind"], h["outcome"]) for h in collector.state["history"]] == [
        ("reservation", "window", "ended")]
    assert collector.state["holds"] == [] and not collector.state["pause"]["on"]


def test_the_watch_reads_the_queue_only_once_it_changed(queue, gpu, monkeypatch, scratch_state):
    p, _ = queue
    snaps = []
    real = G.snapshot
    monkeypatch.setattr(G, "snapshot", lambda q, recent: snaps.append(1) or real(q, recent))
    collector = R.Collector(p, R.Alerts(p.room))
    collector.watch()  # the first: it records only
    collector.watch()  # the first read made the queue's lock file: a change
    snaps.clear()
    for _ in range(3):
        collector.watch()
    assert snaps == [] and collector.state == {}  # no build
    assert gpu.calls() == 1  # and one GPU reading, reused for GPU_WATCH_S
    _put(FX.stored_card("00005-t-bad", "failed", "alpha", G.boot_id(), exit_code=1,
                        ended=time.time()))
    collector.watch()
    assert len(snaps) == 1 and notified(scratch_state)[-1].endswith("bad failed 00005-t-bad "
                                                                    "failed, exit 1; last line: -")
    collector.watch()
    G.pause(p, False, "a test", "")
    collector.watch()
    assert len(snaps) == 2 and gpu.calls() == 1
    gpu.fail()  # the GPU cannot be read: with no page open, the watch says so
    collector.gpu_seen["at"] -= R.GPU_WATCH_S  # at its next reading
    outdate_gpu_reading(p)  # by then the state's shared one is old too
    collector.watch()
    assert gpu.calls() == 2
    assert "The GPU cannot be read" in notified(scratch_state)[-1]


def test_the_watch_reads_the_gpu_at_most_every_gpu_watch_s(queue, gpu, scratch_state):
    """With no page open the watch reads the GPU once per GPU_WATCH_S, not at every poll: a
    reading younger than that is the one the alerts judge (a GPU that cannot be read since is not
    said yet); once it is GPU_WATCH_S old, the next watch reads the GPU again and says it."""
    p, _ = queue
    collector = R.Collector(p, R.Alerts(p.room))
    collector.watch()  # the first: it records only
    first = collector.gpu_seen
    assert gpu.calls() == 1 and first["used"] == 1504
    gpu.fail()  # unreadable from now on
    first["at"] = time.time() - R.GPU_WATCH_S + 1  # 1 s short of GPU_WATCH_S old
    collector.watch()
    assert gpu.calls() == 1 and collector.gpu_seen is first
    assert not [n for n in notified(scratch_state) if "The GPU cannot be read" in n]
    first["at"] = time.time() - R.GPU_WATCH_S
    outdate_gpu_reading(p)  # by then the state's shared one is old too
    collector.watch()
    assert gpu.calls() == 2 and "error" in collector.gpu_seen
    assert "The GPU cannot be read" in notified(scratch_state)[-1]
    collector.watch()  # the new reading is reused in turn
    assert gpu.calls() == 2
