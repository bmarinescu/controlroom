"""A synthetic state of the page (docs/DESIGN.md, section 10), for working on web/ with no queue
behind it: five invented projects, an active GPU training job, a test suite, a compile over its
memory need, a frozen asset bake, waiting reasons, alerts and history.
`state(now)` returns it; serve_demo.py serves it. Standard library only."""

from __future__ import annotations

GIB = 1024


def _card(i, name, project, agent, est, **kw):
    return {"id": f"{i:05d}-{agent}-{name}", "name": name, "project": project, "agent": agent,
            "prio": 1, "eff_prio": 1, "est_min": est, "bumped": False, "lane": None,
            "vram_mib": 7000, "ram_mib": 17 * GIB, "resumable": True} | kw


def state(now: float) -> dict:
    h = 3600.0
    projects = [
        {"name": "birdsong", "color": 1, "weight": 1.0, "tier": 0, "hold": None, "running": 1,
         "waiting": 2, "queued_min": 195, "usage_min": 486, "share": 0.44},
        {"name": "lexikon", "color": 2, "weight": 2.0, "tier": 1, "hold": None, "running": 1,
         "waiting": 2, "queued_min": 150, "usage_min": 364, "share": 0.33},
        {"name": "mapforge", "color": 3, "weight": 1.0, "tier": 0, "hold": None, "running": 1,
         "waiting": 1, "queued_min": 90, "usage_min": 188, "share": 0.17},
        {"name": "kiln", "color": 4, "weight": 1.0, "tier": 0, "hold": None, "running": 1,
         "waiting": 0, "queued_min": 0, "usage_min": 66, "share": 0.06},
        {"name": "drift", "color": 5, "weight": 1.0, "tier": -1,
         "hold": {"by": "user", "note": "waiting on new sensor logs", "since": now - 14 * h},
         "running": 0, "waiting": 1, "queued_min": 60, "usage_min": 0, "share": 0.0},
    ]

    def job(id_, type_, name, project, agent, kind, started, ram, **kw):
        row = {"id": id_, "type": type_, "name": name, "project": project, "agent": agent,
               "kind": kind, "state": "running", "started": now - started, "gpu": False,
               "resumable": False, "prio": 1, "progress": None,
               "ram": {"used": ram[0], "need": ram[1], "max": ram[2], "swap_used": 0,
                       "swap": ram[1] // 2, "peak": int(ram[0] * 1.08)},
               "vram": None, "cpu": {"used": None, "cpus": 4, "limit": None},
               "last_line": None, "note": None, "lease": id_, "card": None, "frozen_by": None,
               "host": None}
        return row | kw

    running = [
        job("00412-trainer-birdsong_v4_ft", "card", "birdsong_v4_ft", "birdsong", "trainer",
            "card", 2580, (11470, 17 * GIB, 26 * GIB), gpu=True, resumable=True,
            lease="020412-birdsong_v4_ft", card="00412-trainer-birdsong_v4_ft",
            vram={"used": 6480, "declared": 7000, "undeclared": False},
            cpu={"used": 4.6, "cpus": 6, "limit": None},
            progress={"frac": 0.62, "step": 12400, "total": 20000, "rate": 4.8, "eta_s": 1580,
                      "source": "metrics"},
            last_line="step 12400  loss 0.418  val_f1 0.891"),
        job("020418-pytest_tests_-n_4", "run", "pytest tests/ -n 4", "lexikon", "tests",
            "suite", 1140, (9830, 12 * GIB, 18 * GIB),
            cpu={"used": 3.9, "cpus": 4, "limit": None},
            progress={"frac": 0.74, "step": None, "total": None, "rate": None, "eta_s": 400,
                      "source": "estimate"},
            last_line="tests/test_retrieval.py ............s....  [ 74%]"),
        job("020429-cmake_--build_build", "run", "cmake --build build -j 8", "kiln", "build",
            "build", 320, (6860, 5 * GIB, 8 * GIB), state="over need",
            cpu={"used": 7.6, "cpus": 8, "limit": None},
            last_line="[412/1180] Building CXX object src/mesh/bvh.cpp.o"),
        job("020411-bake-tiles.py_canyon", "run", "bake-tiles.py canyon", "mapforge", "render",
            "bake", 1920, (4400, 6 * GIB, 9 * GIB), state="frozen", frozen_by="user",
            cpu={"used": 0.0, "cpus": 8, "limit": None},
            last_line="[bake] tile 19/32 cached (out/canyon_019.exr)"),
    ]

    waiting = [
        _card(418, "rag_bench_v3", "lexikon", "eval", 90, eff_prio=2, vram_mib=6000),
        _card(419, "embed_recall_sweep", "lexikon", "eval", 60, eff_prio=2, vram_mib=5000),
        _card(416, "terrain_denoise_xl", "mapforge", "render", 90, bumped=True, vram_mib=4800,
              ram_mib=12 * GIB),
        _card(414, "birdsong_v4_seed2", "birdsong", "trainer", 120),
        _card(415, "birdsong_spec_ablation", "birdsong", "trainer", 75, resumable=False,
              vram_mib=5200, ram_mib=14 * GIB),
    ]
    starts = now + 1580
    for i, c in enumerate(waiting, 1):
        c |= {"pos": i, "starts_at": starts, "queued": now - (7 - i) * 1400, "why": None}
        starts += c["est_min"] * 60
    held = [
        _card(420, "policy_sweep_r2", "drift", "eval", 60, held_by="project",
              note="project drift is on hold (by user: waiting on new sensor logs)",
              queued=now - 3 * h),
    ]
    interrupted = [
        _card(409, "birdsong_v3_eval", "birdsong", "eval", 45,
              last_line="step 48200  val_f1 0.874  5.1 it/s",
              checkpoint="resume/step_00048000", queued=now - 9 * h,
              requeue="reruns with --resume from its newest checkpoint",
              note="stopped at its 18 GiB memory limit"),
    ]
    line = [
        {"id": "020436-render-scene.py_harbor", "name": "render-scene.py harbor",
         "project": "mapforge", "agent": "render", "kind": "render", "prio": 1,
         "ram_mib": 5 * GIB, "cpus": 6, "vram_mib": 3900, "requested": now - 45,
         "why": "VRAM: needs 3900 MiB + 500 headroom, 1345 of 9905 MiB free (1560 MiB in other "
                "programs, 7000 held by GPU jobs)"},
        {"id": "020437-pytest_tests_-n_4", "name": "pytest tests/ -n 4", "project": "birdsong",
         "agent": "tests", "kind": "suite", "prio": 1, "ram_mib": 12 * GIB, "cpus": 4,
         "vram_mib": 0, "requested": now - 390,
         "why": "suite: 1 of 1 slots taken (by pytest tests/ -n 4 of lexikon)"},
        {"id": "020438-cmake_--build_build-rel", "name": "cmake --build build-rel -j 8",
         "project": "kiln", "agent": "build", "kind": "build", "prio": 0, "ram_mib": 5 * GIB,
         "cpus": 8, "vram_mib": 0, "requested": now - 75,
         "why": "CPU: 26 of 30 threads promised, needs 8"},
    ]
    holds = [
        {"type": "project", "id": "drift", "title": "Project on hold", "project": "drift",
         "agent": "user", "note": "waiting on new sensor logs", "since": now - 14 * h,
         "until": None, "detail": "nothing new of drift starts; 1 job waits"},
    ]
    locks = [
        {"name": "gpu", "type": "gpu", "slots": 1, "path": None,
         "holders": [{"slot": 0, "job": "00412-trainer-birdsong_v4_ft", "name": "birdsong_v4_ft",
                      "project": "birdsong", "agent": "trainer", "pid": 41204, "outside": False,
                      "since": now - 2580}],
         "waiters": []},
        {"name": "suite", "type": "class", "slots": 1, "path": None,
         "holders": [{"slot": 0, "job": "020418-pytest_tests_-n_4", "name": "pytest tests/ -n 4",
                      "project": "lexikon", "agent": "tests", "pid": 41822, "outside": False,
                      "since": now - 1140}],
         "waiters": [{"name": "pytest tests/ -n 4", "project": "birdsong", "pid": 51290}]},
        {"name": "small", "type": "class", "slots": 2, "path": None,
         "holders": [], "waiters": []},
        {"name": "editor", "type": "class", "slots": 1, "path": None,
         "holders": [], "waiters": []},
    ]
    notes = [
        {"project": "birdsong", "agent": "trainer", "time": now - 12 * 60,
         "text": "v4 fine-tune at step 12.4k (val_f1 0.891); seed2 and ablation queued behind it"},
        {"project": "lexikon", "agent": "eval", "time": now - 25 * 60,
         "text": "rag_bench_v3 queued in front tier; waiting for current training run"},
        {"project": "mapforge", "agent": "render", "time": now - 6 * 60,
         "text": "canyon bake frozen during build; harbor render waits for VRAM"},
        {"project": "kiln", "agent": "build", "time": now - 19 * 60,
         "text": "debug build compiling on 8 threads; release build queued behind it"},
        {"project": "lexikon", "agent": "tests", "time": now - 21 * 60,
         "text": "full retrieval suite running in the suite slot (12 GiB)"},
    ]
    alerts = [
        {"key": "undeclared:020430-embed-check.py", "kind": "undeclared_vram",
         "time": now - 8 * 60, "level": "warn", "project": "lexikon",
         "title": "embed-check.py holds VRAM it did not declare",
         "text": "embed-check.py declared no GPU but holds 1840 MiB of VRAM: it counts as a GPU "
                 "job from now on. Declare --vram-mib next time."},
        {"key": "broker:020409-cmake_--build", "kind": "broker_limit",
         "time": now - 1.8 * h, "level": "bad", "project": "kiln",
         "title": "cmake --build stopped at its limit",
         "text": "cmake --build stopped at its 8 GiB limit (peak 7.9 GiB); 28 GiB available: "
                 "the machine is fine"},
    ]
    alerts_hidden = ["queue_empty"]
    alert_kinds = {
        "queue_empty": "GPU queue ran empty",
        "job_failed": "Queued job failed",
        "job_interrupted": "Queued job interrupted",
        "broker_limit": "Job stopped at its limit",
        "broker_oom": "Job killed at its limit",
        "broker_shed": "Job stopped: memory was short",
        "broker_pressure": "Memory is short",
        "broker_near_limit": "Job at its memory limit",
        "broker": "Broker alert",
        "gpu_unreadable": "GPU cannot be read",
        "undeclared_vram": "Undeclared VRAM use",
        "queue_trouble": "Queue configuration trouble",
        "disk_warn": "Disk space is low",
        "disk_bad": "Disk is almost full",
    }

    def done(id_, type_, name, project, agent, kind, outcome, ago, dur, **kw):
        return {"id": id_, "type": type_, "name": name, "project": project, "agent": agent,
                "kind": kind, "outcome": outcome, "code": 0, "started": now - ago - dur,
                "ended": now - ago, "text": "", "peak_mib": None} | kw

    history = [
        done("020434-render-tiles.py_ridge", "run", "render-tiles.py ridge", "mapforge", "render",
             "render", "done", 7 * 60, 145, peak_mib=3980),
        done("00411-eval-rag_bench_v2", "card", "rag_bench_v2", "lexikon", "eval", "card", "done",
             46 * 60, 1.4 * h, peak_mib=10420),
        done("020420-pytest_test_io", "run", "pytest tests/test_io.py", "birdsong", "tests",
             "small", "done", 62 * 60, 184, peak_mib=1920),
        done("020409-cmake_--build", "run", "cmake --build build -j 8", "kiln", "build", "build",
             "limit", 1.8 * h, 890, code=143, peak_mib=8090,
             text="stopped at its 8 GiB limit (peak 7.9 GiB)"),
        done("00409-eval-birdsong_v3_eval", "card", "birdsong_v3_eval", "birdsong", "eval", "card",
             "interrupted", 2.4 * h, 52 * 60, code=None,
             text="stopped at its 18 GiB memory limit; requeue resumes it"),
        done("00408-render-terrain_denoise_v1", "card", "terrain_denoise_v1", "mapforge", "render",
             "card", "done", 4.1 * h, 78 * 60, peak_mib=8840),
        done("020388-pytest_tests_-n_4", "run", "pytest tests/ -n 4", "kiln", "tests", "suite",
             "failed", 5.2 * h, 1210, code=1, peak_mib=10850, text="exit 1"),
        done("00405-trainer-birdsong_v3_ft", "card", "birdsong_v3_ft", "birdsong", "trainer",
             "card", "done", 7.3 * h, 2.6 * h, peak_mib=12100),
    ]
    by_vram = {"birdsong": 6480}
    return {
        "api": 1, "started": now - 5 * h, "time": now, "host": "workstation", "error": None,
        "machine": {
            "gpu": {"name": "NVIDIA GeForce RTX 3080", "util": 91, "temp_c": 72, "power_w": 286,
                    "power_limit_w": 320, "vram_total": 9905, "vram_used": 8040,
                    "vram_other": 1560, "vram_held": 7000, "headroom": 500, "max_jobs": 2,
                    "error": None, "by_project": by_vram,
                    "processes": [
                        {"pid": 41204, "name": "python3", "mib": 6480,
                         "job": "00412-trainer-birdsong_v4_ft", "project": "birdsong"},
                        {"pid": 2210, "name": "kwin_wayland", "mib": 620, "job": None,
                         "project": None},
                        {"pid": 3391, "name": "firefox", "mib": 580, "job": None,
                         "project": None},
                        {"pid": 2244, "name": "plasmashell", "mib": 360, "job": None,
                         "project": None}]},
            "ram": {"total": 63900, "available": 24400, "jobs": 32560,
                    "by_project": {"birdsong": 11470, "lexikon": 9830, "kiln": 6860,
                                   "mapforge": 4400},
                    "promised": 10140, "floor": 10240, "soft": 8192, "hard": 6144,
                    "reaper": 4096},
            "swap": {"total": 69600, "used": 1840},
            "cpu": {"threads": 24, "busy": 18.2, "load": 17.6, "promised": 26, "budget": 30,
                    "by_project": {"birdsong": 4.6, "lexikon": 3.9, "kiln": 7.6}},
            "disk": [{"mount": "/", "total_gib": 1833, "free_gib": 428}],
            "others": [{"name": "firefox", "mib": 3600}, {"name": "terminal", "mib": 2100},
                       {"name": "plasmashell", "mib": 1240}]},
        "projects": projects,
        "running": running,
        "queue": {"next": waiting[0]["id"],
                  "holding": None,
                  "dispatcher": {"pid": 40112, "status": "running 00412-trainer-birdsong_v4_ft"},
                  "queued_min": sum(c["est_min"] for c in waiting),
                  "trouble": None,
                  "waiting": waiting, "held": held, "interrupted": interrupted},
        "line": line,
        "pause": {"on": False, "mode": None, "since": None, "by": None, "note": None,
                  "owner": None, "stale": False, "interrupted": None,
                  "running": "00412-trainer-birdsong_v4_ft",
                  "resume_refused": None, "interrupt_refused": None},
        "room": {"on": False, "since": None, "until": None, "steps": []},
        "holds": holds, "locks": locks, "notes": notes, "alerts": alerts,
        "alerts_hidden": alerts_hidden, "alert_kinds": alert_kinds, "alert_error": None,
        "notify": True, "history": history,
        "settings": {"floor_gib": 10.0, "soft_gib": 8.0, "hard_gib": 6.0, "slice_high_gib": 48.0,
                     "slice_max_gib": 52.0, "slice_swap_gib": 24.0, "slice_cpu_weight": 50,
                     "cpu_budget": 30, "overbook_pct": 50, "vram_headroom_mib": 500, "room_target_gib": 16.0,
                     "room_hours": 6.0, "gpu_max_jobs": 2},
        "kinds": {},
        "classes": {"suite": {"slots": 1}, "small": {"slots": 2}, "editor": {"slots": 1}},
    }
