"""Fixture inputs of room.build_state: one moment of a busy machine, as plain data shaped like the
queue's snapshot (queue.snapshot), the broker's panel (broker.panel), the GPU reading both were
made from (adapters.gpu_reading, processes flagged), the projects' file, a lock scan and the
disks. `inputs()` returns a fresh copy each call, so a test may change it.

The moment (NOW): alpha's card 00010 trains on this machine's GPU with half its steps done;
beta's card 00011 runs on a rented host; a build (beta), a suite (alpha, in the suite slot), a
sim that holds VRAM it did not declare (gamma), the user's game (delta) and a reservation (beta)
run. Four cards wait (one of them on the remote pool, one of a project on hold), two are
held (a hold, a reboot), one is interrupted. In the broker's line: alpha's head card (its place),
a suite waiting for its slot and an editor waiting for the GPU. gamma is on hold. epsilon appears
only in a note, zeta only as the holder of a watched lock file."""

from __future__ import annotations

import copy

NOW = 1_800_000_000.0
GIB = 1024


def card(job: str, state: str, project: str, **extra) -> dict:
    """A public card (queue.public) with every field."""
    agent = job.split("-")[1]
    return {
        "id": job, "ticket": int(job[:5]), "order": int(job[:5]), "agent": agent,
        "project": project, "name": job.split("-", 2)[2], "command": ["python", "train.py"],
        "cwd": f"/home/user/Projects/{project}", "env_dropped": [], "est_min": 30, "prio": 1,
        "state": state, "boot_id": "boot-now", "submitted": NOW - 3600, "started": None,
        "setup_s": None, "ended": None, "pid": None, "pid_start": None, "pgid": None,
        "exit_code": None, "log": f"/state/queue/logs/{job}.log", "progress_file": None,
        "total_steps": None, "run_dir": None, "resumable": False, "min_free_mib": None,
        "lane": None, "host": None, "bumped": False, "on_hold": False, "note": "",
        "cancel_requested": False, "interrupt_requested": False, "wrapper_api": 2,
        "last_line": None, "checkpoint": None, "attempts": [], "fair_pool": None,
        "fair_start": 0.0, "fair_finish": 30.0, "ram_mib": None, "max_mib": None,
        "swap_mib": None, "cpus": None, "pool": "local",
    } | extra


def stored_card(job: str, state: str, project: str, boot_id: str, **extra) -> dict:
    """A card as the queue writes it to its file: with its environment, without its pool."""
    c = card(job, state, project, boot_id=boot_id, env={}, log="/dev/null",
             started=NOW if state == "running" else None) | extra
    del c["pool"]
    return c


def job(lease: str, kind: str, project: str, agent: str | None, **extra) -> dict:
    """A row of panel["jobs"] (broker.job_row, phase 2 fields included)."""
    return {
        "id": lease, "name": lease.split("-", 1)[1], "kind": kind, "project": project,
        "agent": agent, "note": None, "prio": 1, "card": None, "state": "running",
        "started": NOW - 600, "ram_mib": 4 * GIB, "max_mib": 8 * GIB, "swap_mib": 2 * GIB,
        "cpus": 4, "cpu_limit": None, "vram_mib": 0, "used_mib": 1000, "swap_used_mib": 0,
        "peak_mib": 1100, "cpu_used": 1.0, "vram_used_mib": None, "frozen_by": None,
        "ttl_left_s": None, "limited": True, "resumable": False, "gpu": False,
        "gpu_undeclared": False, "cls": None, "slot": None, "nice": None, "affinity": None,
    } | extra


def ended(lease: str, how: str, project: str, ago: float, **extra) -> dict:
    """A row of the broker's history (broker.finish)."""
    return {"id": lease, "name": lease.split("-", 1)[1], "kind": "script", "project": project,
            "agent": "x1", "card": None, "how": how, "code": None, "ram_mib": 4 * GIB,
            "max_mib": 8 * GIB, "peak_mib": 2000, "started": NOW - ago - 300,
            "ended": NOW - ago, "available_mib": 40000, "text": f"{lease} {how}"} | extra


def _inputs() -> dict:
    running = [
        card("00010-a1-train", "running", "alpha", started=NOW - 1800, est_min=60, pid=5001,
             pgid=5001, pid_start=11, resumable=True, total_steps=1000,
             progress={"frac": 0.5, "step": 500, "total": 1000, "rate": 0.5, "eta_s": 1000.0,
                       "source": "metrics"},
             last_line="step 500 loss 1.2"),
        card("00011-b1-remote", "running", "beta", started=NOW - 600, lane="remote",
             host="cloud1", pool="remote",
             progress={"frac": 0.25, "step": None, "total": None, "rate": None, "eta_s": 1350.0,
                       "source": "estimate"},
             last_line=None),
    ]
    waiting = [
        card("00012-a1-sweep", "waiting", "alpha", submitted=NOW - 900, eff_prio=1,
             project_hold=None),
        card("00013-b1-eval", "waiting", "beta", est_min=45, min_free_mib=4000,
             ram_mib=8 * GIB, eff_prio=2, project_hold=None),
        card("00014-a2-probe", "waiting", "alpha", est_min=15, prio=0, eff_prio=0,
             project_hold=None),
        card("00019-c1-bots", "waiting", "gamma", est_min=20, eff_prio=1,
             project_hold="project gamma is on hold (by user: server only)"),
        card("00015-b2-cloud", "waiting", "beta", est_min=20, lane="remote", pool="remote",
             eff_prio=2, project_hold=None),
    ]
    held = [
        card("00016-a1-later", "waiting", "alpha", on_hold=True, held_by="hold",
             note="on hold since 01-15 09:00 (the control room)"),
        card("00018-a2-old", "waiting", "alpha", boot_id="boot-before", held_by="reboot"),
    ]
    interrupted = [
        card("00009-b1-train2", "interrupted", "beta", started=NOW - 9000, ended=NOW - 7200,
             resumable=True, note="interrupted: the machine rebooted",
             last_line="step 118400 reward 412.7", checkpoint="/runs/train2/resume/step_118000"),
    ]
    recent = [
        card("00008-a1-done", "done", "alpha", started=NOW - 5000, ended=NOW - 4000, exit_code=0,
             note="bumped 08:00"),
        card("00007-c1-fail", "failed", "gamma", started=NOW - 6500, ended=NOW - 6000,
             exit_code=1, last_line="boom"),
        card("00006-a2-cut", "cancelled", "alpha", ended=NOW - 8000,
             note="cancelled while waiting: cancelled from the control room"),
        card("00005-b1-big", "interrupted", "beta", started=NOW - 9500, ended=NOW - 9000,
             exit_code=None, interrupt_requested=False, note="stopped by the broker"),
    ]
    snap = {
        "time": NOW, "boot": {"id": "boot-now", "time": NOW - 86400},
        "dispatcher": {"pid": 4242, "since": NOW - 1900, "status": "running 00010-a1-train",
                       "unit": "controlroom-dispatch-1", "trouble": None},
        "next": "00012-a1-sweep", "holding": None, "paused": None, "pause": None,
        "flags": {"paused": None},
        "running": running, "waiting": waiting,
        "queued_min": sum(c["est_min"] for c in waiting),
        "pools": {"local": {"waiting": 4, "queued_min": 110},
                  "remote": {"waiting": 1, "queued_min": 20}},
        "held": held, "interrupted": interrupted, "legacy": [],
        "fair": {"local": {"projects": {"alpha": 300.0, "beta": 100.0},
                           "agents": {"alpha": {"a1": 250.0, "a2": 50.0}, "beta": {"b1": 200.0}}}},
        "recent": recent,
        "notes": [{"project": "epsilon", "agent": "e1", "text": "hello", "time": NOW - 120},
                  {"project": "alpha", "agent": "a1", "text": "train half way", "time": NOW - 60}],
    }
    settings = {"floor_gib": 10.0, "soft_gib": 8.0, "hard_gib": 6.0, "slice_high_gib": 48.0,
                "slice_max_gib": 52.0, "slice_swap_gib": 24.0, "slice_cpu_weight": 50,
                "cpu_budget": 30, "vram_headroom_mib": 800, "room_target_gib": 16.0,
                "room_hours": 6.0, "gpu_max_jobs": 2}
    panel = {
        "time": NOW,
        "memory": {"total": 64000, "available": 40000, "swap_total": 65536, "swap_free": 61440,
                   "promised": 3000, "jobs": 28000, "reaper_gib": 4.0},
        "cpu": {"threads": 24, "busy": 12.5, "load": 11.0, "promised": 22},
        "settings": settings,
        "jobs": [
            job("000101-00010-a1-train", "card", "alpha", "a1", card="00010-a1-train",
                started=NOW - 1800, ram_mib=17 * GIB, max_mib=26 * GIB, swap_mib=8 * GIB,
                cpus=6, vram_mib=7000, used_mib=9000, peak_mib=9500, cpu_used=5.5,
                vram_used_mib=6500, resumable=True, gpu=True),
            job("000103-build.sh", "build", "beta", "b2", state="over need", used_mib=6000,
                cpu_used=7.0, cpus=8),
            job("000104-pytest", "suite", "alpha", "a2", used_mib=10000, cpu_used=3.9,
                cls="suite", slot=0, started=NOW - 1200),
            job("000105-sim", "headless", "gamma", "c2", used_mib=2000, cpu_used=1.0,
                vram_used_mib=300, gpu=True, gpu_undeclared=True),
            job("000106-editor_session", "script", "beta", "b3", state="reserved",
                limited=False, used_mib=None, cpu_used=None, ram_mib=6 * GIB, cpus=4,
                ttl_left_s=1800.0, started=NOW - 3600, note="interactive session"),
            job("000107-game", "game", "delta", None, state="reserved", limited=False,
                used_mib=None, cpu_used=None, ram_mib=0, max_mib=0, swap_mib=0, cpus=0,
                vram_used_mib=1200, gpu=True),
        ],
        "waiting": [
            {"id": "000108-00012-a1-sweep", "name": "00012-a1-sweep", "kind": "card",
             "project": "alpha", "agent": "a1", "note": None, "prio": 1, "ram_mib": 17 * GIB,
             "cpus": 6, "vram_mib": 7000, "gpu": True, "cls": None,
             "requested": NOW - 30, "why": "next up"},
            {"id": "000109-pytest_b", "name": "pytest b", "kind": "suite", "project": "beta",
             "agent": "b1", "note": None, "prio": 1, "ram_mib": 12 * GIB, "cpus": 4,
             "vram_mib": 0, "gpu": False, "cls": "suite",
             "requested": NOW - 300, "why": "suite: 1 of 1 slots taken (by pytest of alpha)"},
            {"id": "000110-editor", "name": "editor", "kind": "editor", "project": "gamma",
             "agent": "c3", "note": "lighting", "prio": 1, "ram_mib": 12 * GIB, "cpus": 12,
             "vram_mib": 3900, "gpu": True, "cls": "editor", "requested": NOW - 100,
             "why": "VRAM: needs 3900 MiB + 800 headroom, 505 of 9905 MiB free (900 MiB in "
                    "other programs, 8500 held by GPU jobs)"},
        ],
        # broker.gpu_use of the reading below: total is the device's 10240 less the driver's 335
        "gpu": {"total": 9905, "used": 8900, "other": 900, "held": 8500, "error": None},
        "classes": [
            {"name": "suite", "slots": 1,
             "holders": [{"slot": 0, "lease": "000104-pytest", "name": "pytest",
                          "project": "alpha", "agent": "a2", "pid": 6001, "outside": False,
                          "since": NOW - 1200}],
             "waiters": [{"lease": "000109-pytest_b", "name": "pytest b", "project": "beta",
                          "pid": 6002}]},
            {"name": "small", "slots": 2,
             "holders": [{"slot": 1, "lease": None, "name": "flock small.1.lock pytest",
                          "project": "alpha", "agent": None, "pid": 6100, "outside": True,
                          "since": NOW - 500}],
             "waiters": []},
            {"name": "editor", "slots": 1, "holders": [],  # its slot is free: it waits for the GPU
             "waiters": [{"lease": "000110-editor", "name": "editor", "project": "gamma",
                          "pid": 6003}]},
        ],
        "others": [{"name": "firefox", "mib": 5000}, {"name": "terminal tab 42", "mib": 3000}],
        "room": {"on": False, "since": None, "until": None, "by": None, "did": [], "pending": [],
                 "ended": None, "boot_id": None},
        "guard": True,
        "ended": [  # newest first, as broker.ended
            ended("000099-shot.sh", "done", "gamma", 2900, kind="render", code=0, peak_mib=4000),
            ended("000098-00005-b1-big", "limit", "beta", 9000 - 2, kind="card",
                  card="00005-b1-big", code=137, peak_mib=26000,
                  text="00005-b1-big stopped at its 26 GiB limit (peak 25.4 GiB)"),
            # a render window's lease, from before windows were gone: an ended reservation now
            ended("000097-render_window", "ended", "gamma", 9500, kind="window"),
            ended("000096-hold", "owner gone", "beta", 9600),
            ended("000095-pressure", "pressure", None, 9700),
            ended("000094-bake", "shed", "gamma", 9800, kind="bake", code=143, peak_mib=8000),
            ended("000093-sim", "gpu undeclared", "gamma", 9900, kind="headless"),
        ],
    }
    # adapters.gpu_reading, its processes flagged with their job (room.flag_processes)
    gpu = {"total": 9905, "used": 8900, "reserved": 335, "name": "NVIDIA GeForce RTX 3080",
           "util": 90.0, "temp_c": 66.0, "power_w": 250.5, "power_limit_w": 320.0, "at": NOW,
           "processes": [
               {"pid": 5001, "name": "python", "mib": 6500, "type": "C",
                "job": "00010-a1-train", "project": "alpha"},
               {"pid": 7001, "name": "sim", "mib": 300, "type": "C", "job": "000105-sim",
                "project": "gamma"},
               {"pid": 7100, "name": "game.exe", "mib": 1200, "type": "G",
                "job": "000107-game", "project": "delta"},
               {"pid": 2210, "name": "kwin_wayland", "mib": 900, "type": "G", "job": None,
                "project": None}]}
    table = {
        "alpha": {"weight": 1.0, "tier": 0, "hold": None, "color": 1},
        "beta": {"weight": 2.0, "tier": 1, "hold": None, "color": 2},
        "gamma": {"weight": 1.0, "tier": 0, "color": 3,
                  "hold": {"by": "user", "note": "server only", "since": NOW - 3600}},
        "delta": {"weight": 1.0, "tier": -1, "hold": None, "color": 4},
    }
    locks = {
        "gpu": {"path": "/state/locks/gpu.lock", "users": [
            {"pid": 4242, "role": "holder", "name": "python gpujob dispatch", "job": None,
             "queue": True, "project": None, "since": NOW - 1900},
            {"pid": 5001, "role": "holder", "name": "python train.py", "job": "00010-a1-train",
             "queue": False, "project": "alpha", "since": NOW - 1800},
            {"pid": 8001, "role": "waiter", "name": "flock gpu.lock legacy.sh", "job": None,
             "queue": False, "project": "alpha", "since": NOW - 30}]},
        "files": [{"path": "~/x/.merge.lock", "label": "merge", "users": [
            {"pid": 8100, "role": "holder", "name": "git merge", "job": None, "queue": False,
             "project": "zeta", "since": NOW - 90}]}],
    }
    return {
        "snap": snap, "panel": panel, "gpu": gpu, "table": table, "locks": locks,
        "disks": [{"mount": "/", "total_gib": 1800.0, "free_gib": 400.0}],
        "alerts": {"recent": [{"key": "failed:00007-c1-fail:1799994000.0", "kind": "job_failed",
                               "time": NOW - 60, "level": "bad", "title": "fail failed",
                               "text": "00007-c1-fail failed, exit 1", "project": "gamma"}],
                   "hidden": ["queue_empty"],
                   "error": None, "notify": True},
    }


_BASE = _inputs()


def inputs() -> dict:
    return copy.deepcopy(_BASE)


def cards(i: dict) -> list[dict]:
    """Every card of a snapshot, as queue.public lists them."""
    s = i["snap"]
    return [*s["running"], *s["waiting"], *s["held"], *s["interrupted"], *s["recent"]]
