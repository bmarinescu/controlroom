"""The control room's page (docs/DESIGN.md, section 10): the state the page shows, its alerts, its
controls, the token that unlocks them and the launcher that starts its server.

- State: build_state() turns plain data (a queue snapshot, the broker's panel, a GPU reading, the
  projects' settings, a scan of the lock files, the disks, the alerts) into the page's JSON, field
  for field as DESIGN section 10 has it. It reads nothing. The Collector reads (queue.snapshot,
  broker.panel, adapters.gpu_reading, /proc) and calls it, when a page asks (a GET, at most once per
  FRESH_S), never for no page. Its thread raises the alerts every POLL_S, page or no page, and
  reads the queue again only once the queue's files changed.
- Controls (act): the queue's cancel, kill, bump, hold, release, lane, pause and unpause; the
  broker's room, settings, limit, freeze, thaw and stop; a project's weight, tier, hold and
  colour. Ids are checked against their format before anything is touched. Killing a running
  card needs its id echoed back as a confirmation, stopping a broker job its lease.
- Alerts (Alerts): a job failed, a job was interrupted that nobody asked to interrupt, the broker
  stopped a job at its limit or shed it (or the kernel killed it there), memory short with
  nothing to shed, the GPU unreadable, a job holding VRAM it did not declare, the dispatcher's config trouble, a disk running full, the queue run empty. Each is
  raised once, listed on the page, and (but the queue run empty) sent through adapters.notify,
  unless the page was started with --no-notify.
- The launcher (`controlroom page`, main) starts the server as a sandboxed transient user unit
  (systemd-run --user, gone at the next reboot); nothing starts it on its own. `--open` opens the
  page unlocked by a one-time code, so the token is on no command line; only `--url` prints it.

Standard library only: the system python runs it."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import fcntl
import hmac
import http.client
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from controlroom import adapters as A
from controlroom import broker as B
from controlroom import config, projects
from controlroom import queue as G

API = 1  # the state's shape: web/app.js carries the same number and stops on a mismatch
POLL_S = 5.0  # the alerts' watch, and the page's poll (app.js POLL_MS)
FRESH_S = 4.0  # a GET builds the state again once it is older (one build per poll of the page)
HISTORY_ROWS = 40  # finished jobs on the page
ALERT_DAYS = 2.0  # alerts listed on the page
LOG_LINES_MAX = 200  # the most lines GET /api/log returns
LOG_TAIL_BYTES = 262144  # how much of a log's end is read for them
OPEN_CODE_S = 120.0  # a one-time code of `controlroom page --open` is good this long
OPENER = ("xdg-open",)  # opens a link in the default browser (--open)
DISK_WARN = 0.10  # a disk with less free than this share raises a warning
DISK_BAD = 0.05  # and with less than this, a failure
GPU_WATCH_S = 15.0  # with no page open the watch reads the GPU this often, not at every poll
LISTEN_WAIT_S = 10.0  # a started unit that does not listen after this has failed
JOB_ID = re.compile(r"\d{5,}-[A-Za-z0-9_.-]+")  # a card's id (queue: <ticket>-<agent>-<name>)
LEASE_ID = re.compile(r"\d{6}-[A-Za-z0-9_.-]+")  # a lease's id (broker.enter)
WHO = "the control room"
LANE_CHOICES = (None, "local", "remote")  # the page's lane control: either, this GPU, rented
QUEUE_ACTIONS = ("cancel", "kill", "bump", "hold", "release", "lane", "pause", "unpause")
BROKER_ACTIONS = ("room", "settings", "limit", "freeze", "thaw", "stop")
ALERT_ACTIONS = ("alert_dismiss", "alert_clear", "alert_hide", "alert_unhide")
ACTIONS = (*QUEUE_ACTIONS, *BROKER_ACTIONS, *ALERT_ACTIONS, "project")
PROJECT_CHANGES = ("weight", "tier", "hold", "color")
# How a lease ended (broker.finish's `how`) in the page's history words. Two kinds of the broker's
# history rows are no job's end (not_an_end): "pressure", the guard's warnings (memory short with
# nothing to shed, a job that cannot resume at its limit: alerts), and a job found holding VRAM
# it did not declare (its `how` says "gpu undeclared"; alerted from the lease's flag).
OUTCOMES = {"done": "done", "failed": "failed", "cancelled": "cancelled",
            "interrupted": "interrupted", "back in the queue": "interrupted", "limit": "limit",
            "oom": "oom", "shed": "shed", "room": "stopped", "user": "stopped", "ended": "ended",
            "owner gone": "ended"}
CARD_OUTCOMES = ("limit", "oom", "shed")  # a card's lease row that says more than its card's state
CARD_LEASE_SLACK_S = 60.0  # a card's lease ends this close to the card's own end
# The broker's ends the user should hear of: (level, title, urgent). A stop by hand or for the
# user's room raises none: it was asked for. "pressure" is the guard's warning that memory is
# short; B.NEAR_LIMIT, its warning that a job which cannot resume is at its limit (a "pressure"
# row of that kind, which names the job's project).
BROKER_ALERTS = {"limit": ("bad", "{name} stopped at its limit", False),
                 "oom": ("bad", "{name} killed at its limit", False),
                 "shed": ("bad", "{name} stopped: memory was short", False),
                 "pressure": ("bad", "Memory is short", True),
                 B.NEAR_LIMIT: ("bad", "{name} is at its memory limit", True)}
BROKER_ALERT_KINDS = {"limit": "broker_limit",
                      "oom": "broker_oom",
                      "shed": "broker_shed",
                      "pressure": "broker_pressure",
                      B.NEAR_LIMIT: "broker_near_limit"}
# Stable kind identifiers for alerts and their labels on the page (hide / unhide).
ALERT_KINDS = {"queue_empty": "GPU queue ran empty",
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
               "disk_bad": "Disk is almost full"}
# The sandbox of the page's unit (docs/DESIGN.md, section 10): the file system read-only but the
# state directory, a private /tmp, no new privileges, sockets limited to unix, IPv4 and netlink.
# IPAddressDeny= is left out: a user manager cannot enforce it; binding 127.0.0.1 keeps it local.
SANDBOX = ("ProtectSystem=strict", "ProtectHome=read-only", "PrivateTmp=yes",
           "NoNewPrivileges=yes", "RestrictAddressFamilies=AF_UNIX AF_INET AF_NETLINK")
PRIVATE_TMP = (Path("/tmp"), Path("/var/tmp"))  # what PrivateTmp=yes hides from the unit


def token_path(p: config.Paths) -> Path:
    return p.room / "token"


def page_log(p: config.Paths) -> Path:
    """The server's output: errors, and each control done (never a token or a code)."""
    return p.room / "page.log"


def _gib(mib: float) -> str:
    return f"{mib / 1024:.1f}".removesuffix(".0")


# --- processes: whose job, which lock ------------------------------------------------------------


def owners(snap: dict, leases: list[dict]) -> dict:
    """Whose a process is, by what holds it: a lease's scope (a card's lease names the card) or a
    running local card's process group (a card with no lease runs in its wrapper's group); and
    the queue's dispatcher, whose GPU lock its job inherits."""
    scopes = {c["scope"]: (c["card"] or c["id"], c["project"]) for c in leases if c["scope"]}
    groups = {c["pgid"]: (c["id"], c["project"]) for c in snap["running"]
              if c["host"] is None and c["pgid"] is not None}
    disp = snap["dispatcher"]
    return {"scopes": scopes, "groups": groups, "dispatcher": None if disp is None else disp["pid"]}


def owner_of(pid: int, own: dict) -> tuple[str, str] | None:
    """(job id, project) of the job a process belongs to (owners), or None: not a job's, or gone."""
    try:
        cg = Path(f"/proc/{pid}/cgroup").read_text()
        pgid = os.getpgid(pid)
    except (FileNotFoundError, ProcessLookupError):
        return None
    return own["scopes"].get(cg.strip().rsplit("/", 1)[-1]) or own["groups"].get(pgid)


def flag_processes(reading: dict, own: dict) -> dict:
    """Each of a GPU reading's processes (adapters.gpu_reading) gets its job and project (None,
    None: not a job's)."""
    if "error" in reading:
        return reading
    for proc in reading["processes"]:
        hit = owner_of(proc["pid"], own)
        proc["job"], proc["project"] = hit if hit else (None, None)
    return reading


def lock_users(path: Path) -> list[dict]:
    """Processes holding or blocked on a flock of `path`: [{pid, role, cmdline, start, pgid}].
    Waiters come from /proc/locks. Holders are the processes with an open descriptor that carries
    the lock (fdinfo `lock:`): the process that took a flock may be gone while its children hold
    the inherited descriptor, and /proc/locks still names the dead pid. No file: no users."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return []
    key = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    waiters = set()
    for line in Path("/proc/locks").read_text().splitlines():
        tok = line.split()
        if tok[1] == "->" and tok[6] == key:
            waiters.add(int(tok[5]))
    target = str(Path(path).resolve())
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
        start = G.proc_start(pid)
        if start is None:
            continue
        with contextlib.suppress(ProcessLookupError):
            users.append({"pid": pid, "role": "holder" if pid in holders else "waiter",
                          "cmdline": G.cmdline(pid), "start": start, "pgid": os.getpgid(pid)})
    return users


def cwd_project(pid: int) -> str | None:
    """The project of a process's working directory (projects.project_of), or None when it cannot
    be read. A directory whose name is no project name counts as projects.OTHER."""
    try:
        cwd = os.readlink(f"/proc/{pid}/cwd")
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    name = projects.project_of(cwd)
    return name if projects.NAME.fullmatch(name) else projects.OTHER


def scan_locks(p: config.Paths, own: dict) -> dict:
    """The users of the GPU lock and of the config's watch_locks files, each with its job (owners)
    or else its working directory's project, whether it is the queue's dispatcher, and since
    when it runs: the `locks` input of build_state."""
    ticks = os.sysconf("SC_CLK_TCK")
    boot = G.boot_time()

    def user(u: dict) -> dict:
        hit = owner_of(u["pid"], own)
        return {"pid": u["pid"], "role": u["role"], "name": u["cmdline"][:120] or f"pid {u['pid']}",
                "job": hit[0] if hit else None, "queue": u["pid"] == own["dispatcher"],
                "project": hit[1] if hit else cwd_project(u["pid"]),
                "since": boot + u["start"] / ticks}

    files = []
    for w in config.load()["watch_locks"]:
        path = Path(w["path"]).expanduser()
        files.append({"path": w["path"], "label": w["label"],
                      "users": [user(u) for u in lock_users(path)]})
    return {"gpu": {"path": str(p.gpu_lock), "users": [user(u) for u in lock_users(p.gpu_lock)]},
            "files": files}


def disk_usage(mounts: list[str]) -> list[dict]:
    """[{mount, total_gib, free_gib}] of the config's disks (free: what an unprivileged user may
    still write)."""
    rows = []
    for mount in mounts:
        du = shutil.disk_usage(mount)
        rows.append({"mount": mount, "total_gib": round(du.total / 2**30, 1),
                     "free_gib": round(du.free / 2**30, 1)})
    return rows


# --- the page's state: a pure function of plain data ---------------------------------------------


def _is_reservation(job: dict) -> bool:
    """A running lease with no scope that is neither a game nor a card: resources held with no
    process (broker.reserve)."""
    return not job["limited"] and job["kind"] != "game" and job["card"] is None


def _until(job: dict, now: float) -> float | None:
    return None if job["ttl_left_s"] is None else now + job["ttl_left_s"]


def pause_text(text: str) -> tuple[str | None, str | None]:
    """(by, note) of a pause, from the first line queue.pause writes: "user: paused <date> <time>
    from <who>, <how>[: <note>]", then "; now from ..." or "; kept by ..." for each change. A
    pause file written by hand is all note, by nobody known."""
    m = re.fullmatch(r"user: paused \S+ \S+ from (.+?), (?:now|after the current job)"
                     r"(?:: (.*?))?(?:; (?:now from|kept by) .*)?", text)
    if m is None:
        return None, text
    return m.group(1), m.group(2)


def pause_state(snap: dict, cards: list[dict], panel: dict) -> dict:
    """The user's pause of this machine's GPU (queue.pause_info) for the page's Pause and Resume
    controls. by and note: the owning lease's project/agent and note, room's maker, else the
    pause file's (pause_text). interrupted: the job the pause interrupted, {id, state} (state
    None: no such card), which Resume requeues. running: this GPU's job, which a pause after it
    lets finish. resume_refused: why Resume would be refused now (queue.unpause_refused).
    interrupt_refused: why pausing now would not stop the running job (queue.interruptible)."""
    pz = snap["pause"]
    run = next((c for c in snap["running"] if c["host"] is None), None)
    out = {"on": pz is not None, "mode": None, "since": None, "by": None, "note": None,
           "owner": None, "stale": False, "interrupted": None,
           "running": None if run is None else run["id"],
           "resume_refused": None,
           "interrupt_refused": None if run is None else G.interruptible(run)}
    if pz is None:
        return out
    owner = next((j for j in panel["jobs"] if j["id"] == pz["owner"]), None)
    if owner is not None:
        by, note = "/".join(x for x in (owner["project"], owner["agent"]) if x), owner["note"]
    elif pz["owner"] == "room" and panel["room"]["on"]:
        by, note = panel["room"]["by"], "made room for the user"
    else:
        by, note = pause_text(pz["text"])
    state = {c["id"]: c["state"] for c in cards}
    return out | {
        "mode": pz["mode"], "since": pz["since"], "by": by, "note": note, "owner": pz["owner"],
        "stale": pz["stale"],
        "interrupted": None if pz["interrupted"] is None else {
            "id": pz["interrupted"], "state": state.get(pz["interrupted"])},
        "resume_refused": G.unpause_refused(cards, pz)}


def _running(snap: dict, panel: dict) -> list[dict]:
    """One row per job that runs: the broker's jobs but reservations (they are holds), then the
    cards a rented host runs (no lease here)."""
    cards = {c["id"]: c for c in snap["running"]}
    rows = []
    for j in panel["jobs"]:
        if _is_reservation(j):
            continue
        card = cards.get(j["card"]) if j["card"] else None
        kind = "card" if j["card"] else ("game" if j["kind"] == "game" else "run")
        declared, used = j["vram_mib"] or 0, j["vram_used_mib"]
        note = j["note"]
        if j.get("standby_mib"):
            standby = f"RAM standby: throttle at {B.gib(j['standby_mib'])} GiB; may pause for memory"
            note = f"{standby}. {note}" if note else standby
        rows.append({
            "id": j["card"] or j["id"], "type": kind,
            "name": card["name"] if card else j["name"],
            "project": card["project"] if card else j["project"],
            "agent": card["agent"] if card else j["agent"], "kind": j["kind"],
            # a game has no scope, so no reading of its own: it runs as long as its owner does
            "state": "running" if j["kind"] == "game" else j["state"],
            "started": j["started"], "gpu": j["gpu"], "resumable": j["resumable"],
            "prio": j["prio"],
            "progress": card["progress"] if card else None,
            "ram": {"used": j["used_mib"], "need": j["ram_mib"], "max": j["max_mib"],
                    "swap_used": j["swap_used_mib"], "swap": j["swap_mib"],
                    "peak": j["peak_mib"]},
            "vram": None if not declared and not used else {
                "used": used, "declared": declared, "undeclared": j["gpu_undeclared"]},
            "cpu": {"used": j["cpu_used"], "cpus": j["cpus"], "limit": j["cpu_limit"]},
            "last_line": card["last_line"] if card else None, "note": note,
            # a card running with no lease (broker.unlimited_cards) is listed under its own id
            "lease": None if j["state"] == "no limits" else j["id"], "card": j["card"],
            "frozen_by": j["frozen_by"], "host": None})
    for c in snap["running"]:
        if c["host"] is None:
            continue
        rows.append({
            "id": c["id"], "type": "card", "name": c["name"], "project": c["project"],
            "agent": c["agent"], "kind": "card", "state": "running", "started": c["started"],
            "gpu": False, "resumable": c["resumable"], "prio": c["prio"],
            "progress": c["progress"],
            "ram": dict.fromkeys(("used", "need", "max", "swap_used", "swap", "peak")),
            "vram": None, "cpu": dict.fromkeys(("used", "cpus", "limit")),
            "last_line": c["last_line"], "note": None, "lease": None, "card": c["id"],
            "frozen_by": None, "host": c["host"]})
    return rows


def _eff_prio(c: dict, table: dict) -> int:
    """A card's effective class: its priority plus its project's tier (DESIGN section 7); the
    queue gives it for a waiting card, the page works it out for a held or interrupted one."""
    return c["prio"] + projects.get(None, c["project"], table)["tier"]


def _card_row(c: dict, eff_prio: int, card_vram: int) -> dict:
    """What every card row of the queue's tabs carries. card_vram: the `card` kind's VRAM, a
    card's own when it declares none (its min_free_mib, set with --vram-mib)."""
    return {"id": c["id"], "name": c["name"], "project": c["project"], "agent": c["agent"],
            "prio": c["prio"], "eff_prio": eff_prio,
            "est_min": c["est_min"], "bumped": c["bumped"], "lane": c["lane"],
            "vram_mib": card_vram if c["min_free_mib"] is None else c["min_free_mib"],
            "ram_mib": B.card_limits(c)["ram_mib"], "resumable": c["resumable"],
            "queued": c["submitted"]}


def _starts(snap: dict, panel: dict, now: float) -> float | None:
    """When this machine's GPU takes its next card, as far as can be told: after its running
    card's ETA; during a pause, when the lease that owns it ends, else unknown (None)."""
    pz = snap["pause"]
    if pz is not None:
        owner = next((j for j in panel["jobs"] if j["id"] == pz["owner"]), None)
        return None if owner is None else _until(owner, now)
    run = next((c for c in snap["running"] if c["host"] is None), None)
    if run is None:
        return now
    eta = run["progress"]["eta_s"]
    if eta is None:  # a progress file with no rate yet: its estimate
        eta = max(0.0, run["started"] + run["est_min"] * 60 - now)
    return now + eta


def _queue(snap: dict, panel: dict, table: dict, card_vram: int, now: float) -> dict:
    """The queue's tabs. A card whose project is on hold waits last in its pool (project_hold:
    why): it has no start time and adds none to the cards behind it. The first other card of this
    machine's pool says why the queue's head waits (snap["holding"])."""
    t = _starts(snap, panel, now)
    waiting = []
    first = True
    for pos, c in enumerate(snap["waiting"], 1):
        local = G.pool(c) == "local" and c["project_hold"] is None
        why = c["project_hold"]
        if local and first:
            why, first = snap["holding"], False
        waiting.append(_card_row(c, c["eff_prio"], card_vram) | {
            "pos": pos, "starts_at": t if local else None, "why": why})
        if local and t is not None:
            t += c["est_min"] * 60
    held = []
    for c in snap["held"]:
        note = {"hold": c["note"],
                "reboot": "queued before the reboot: Release lets it run (or controlroom resume)",
                }[c["held_by"]]
        held.append(_card_row(c, _eff_prio(c, table), card_vram)
                    | {"held_by": c["held_by"], "note": note})
    interrupted = [_card_row(c, _eff_prio(c, table), card_vram) | {
        "last_line": c["last_line"], "checkpoint": c["checkpoint"],
        "requeue": G.requeue_action(c), "note": c["note"]} for c in snap["interrupted"]]
    return {"next": snap["next"], "holding": snap["holding"], "dispatcher": snap["dispatcher"],
            "trouble": trouble(snap), "queued_min": snap["queued_min"], "waiting": waiting,
            "held": held, "interrupted": interrupted}


def trouble(snap: dict) -> str | None:
    """Why the dispatcher starts nothing new: the config cannot be used (queue.config_trouble, as
    its record says), or None."""
    return None if snap["dispatcher"] is None else snap["dispatcher"]["trouble"]


def _holds(snap: dict, panel: dict, table: dict, now: float) -> list[dict]:
    """What keeps work from starting, each with the control that lifts it."""
    rows = []
    pz = snap["pause"]
    owned = pz is not None and (any(j["id"] == pz["owner"] for j in panel["jobs"])
                                or (pz["owner"] == "room" and panel["room"]["on"]))
    if pz is not None and not owned:
        by, note = pause_text(pz["text"])
        rows.append({"type": "pause", "id": "pause", "title": "GPU queue paused", "project": None,
                     "agent": by, "note": note, "since": pz["since"], "until": None,
                     "detail": ("from before the last reboot; " if pz["stale"] else "")
                     + "no queued job starts until Resume"})
    for j in panel["jobs"]:
        if _is_reservation(j):
            held = [f"{_gib(j['ram_mib'])} GiB RAM", f"{j['cpus']} threads"]
            if j["vram_mib"]:
                held.append(f"{_gib(j['vram_mib'])} GiB VRAM")
            pauses = pz is not None and pz["owner"] == j["id"]  # the pause ends with it
            rows.append({"type": "reservation", "id": j["id"], "title": "Reservation",
                         "project": j["project"], "agent": j["agent"], "note": j["note"],
                         "since": j["started"], "until": _until(j, now),
                         "detail": ", ".join(held)
                         + ("; the GPU queue stays paused until it ends" if pauses else "")})
    room = panel["room"]
    if room["on"]:
        rows.append({"type": "room", "id": "room", "title": "Room made for you", "project": None,
                     "agent": room["by"], "note": None, "since": room["since"],
                     "until": room["until"], "detail": "; ".join(d["text"] for d in room["did"])})
    for name in sorted(table):
        hold = table[name]["hold"]
        if hold is None:
            continue
        n = sum(c["project"] == name for c in snap["waiting"])
        rows.append({"type": "project", "id": name, "title": "Project on hold", "project": name,
                     "agent": hold["by"], "note": hold["note"], "since": hold["since"],
                     "until": None,
                     "detail": f"nothing new of {name} starts; "
                               + (f"{n} of its cards wait" if n != 1 else "1 of its cards waits")})
    for c in snap["held"]:
        rows.append({"type": "card", "id": c["id"],
                     "title": "Card on hold" if c["held_by"] == "hold" else "Held since the reboot",
                     "project": c["project"], "agent": c["agent"],
                     "note": (c["note"] or None) if c["held_by"] == "hold" else None,
                     # a card keeps no time of its hold: its queueing is the nearest it has
                     "since": c["submitted"], "until": None,
                     "detail": f"{c['name']} keeps its place"})
    return rows


def _locks(snap: dict, panel: dict, running: list[dict], locks: dict) -> list[dict]:
    """The GPU lock (held by the card this machine's GPU runs, or from outside the tool), the class
    slots, and the config's watched lock files."""
    jobs = {r["id"]: r for r in running}
    pids = {c["id"]: c["pid"] for c in snap["running"]}
    nxt = next((c for c in snap["waiting"] if c["id"] == snap["next"]), None)

    def holder(slot: int, u: dict) -> dict:
        job = jobs.get(u["job"]) if u["job"] else None
        return {"slot": slot, "job": u["job"], "name": job["name"] if job else u["name"],
                "project": job["project"] if job else u["project"],
                "agent": job["agent"] if job else None, "pid": u["pid"],
                "outside": u["job"] is None, "since": job["started"] if job else u["since"]}

    def waiter(u: dict) -> dict:
        if u["queue"]:  # the dispatcher waits for the lock with the next card
            return {"name": f"the queue: {nxt['name']}" if nxt else "the queue",
                    "project": nxt["project"] if nxt else None, "pid": u["pid"]}
        return {"name": jobs[u["job"]]["name"] if u["job"] in jobs else u["name"],
                "project": u["project"], "pid": u["pid"]}

    holders = [{"slot": 0, "job": r["id"], "name": r["name"], "project": r["project"],
                "agent": r["agent"], "pid": pids.get(r["card"]), "outside": False,
                "since": r["started"]} for r in running if r["card"] and r["host"] is None]
    listed = {h["job"] for h in holders}
    for u in locks["gpu"]["users"]:
        # the dispatcher and a listed job's processes hold the lock as that job
        if u["role"] == "holder" and not u["queue"] and (u["job"] is None
                                                          or u["job"] not in listed):
            holders.append(holder(len(holders), u))
            if u["job"] is not None:
                listed.add(u["job"])
    rows = [{"name": "gpu", "type": "gpu", "slots": 1, "path": locks["gpu"]["path"],
             "holders": holders,
             "waiters": [waiter(u) for u in locks["gpu"]["users"] if u["role"] == "waiter"]}]
    for cls in panel["classes"]:
        rows.append({"name": cls["name"], "type": "class", "slots": cls["slots"], "path": None,
                     "holders": [{"slot": h["slot"], "job": h["lease"], "name": h["name"],
                                  "project": h["project"], "agent": h["agent"], "pid": h["pid"],
                                  "outside": h["outside"], "since": h["since"]}
                                 for h in cls["holders"]],
                     "waiters": [{"name": w["name"], "project": w["project"], "pid": w["pid"]}
                                 for w in cls["waiters"]]})
    for f in locks["files"]:
        held = [u for u in f["users"] if u["role"] == "holder"]
        rows.append({"name": f["label"], "type": "file", "slots": 1, "path": f["path"],
                     "holders": [holder(i, u) for i, u in enumerate(held)],
                     "waiters": [waiter(u) for u in f["users"] if u["role"] == "waiter"]})
    return rows


def not_an_end(row: dict) -> bool:
    """A row of the broker's history that records no job's end (OUTCOMES)."""
    return row["how"] == "pressure" or "gpu undeclared" in row["how"]


def _usage(snap: dict, pool: str) -> dict[str, float]:
    """A pool's per-project usage (fair.json; a pool never used has none yet)."""
    return snap["fair"][pool]["projects"] if pool in snap["fair"] else {}


def _history(snap: dict, ended: list[dict], now: float) -> list[dict]:
    """Finished cards and ended leases, newest first, at most HISTORY_ROWS. ended: the broker's
    history, newest first (broker.history reversed; not panel["ended"], whose SHOWN_ENDED rows
    left the page jumping from the last few minutes' runs to cards days old). When it is cut at
    HISTORY_KEEP rows, nothing older than its oldest row is listed: older leases are gone, and
    the cards alone would open the same gap. A card's lease row is not listed beside its card: it
    says how the card's job ended when that is more than the card's state does (stopped at its
    limit, killed there, shed), and gives its peak."""
    by_card: dict[str, list[dict]] = {}
    rows = []
    for e in ended:
        if not_an_end(e):
            continue
        if e["how"] not in OUTCOMES:
            raise ValueError(f"the broker's history: an end the page does not know: {e['how']!r}")
        if e["card"]:
            by_card.setdefault(e["card"], []).append(e)
            continue
        if e["kind"] != "game" and e["code"] is None and e["how"] in ("ended", "owner gone"):
            kind = "reservation"  # no process, so no exit code: it ended or its owner went
        else:
            kind = "run"
        rows.append({"id": e["id"], "type": kind, "name": e["name"], "project": e["project"],
                     "agent": e["agent"], "kind": e["kind"], "outcome": OUTCOMES[e["how"]],
                     "code": e["code"], "started": e["started"], "ended": e["ended"],
                     "text": e["text"], "peak_mib": e["peak_mib"] or None})
    for c in snap["recent"]:
        lease = next((e for e in by_card.get(c["id"], []) if c["ended"] is not None
                      and abs(e["ended"] - c["ended"]) <= CARD_LEASE_SLACK_S), None)
        outcome, text = c["state"], c["note"]
        if c["state"] == "done":
            text = ""  # its note says what was done to it while it waited: old news
        elif c["state"] == "failed":
            text = f"exit {c['exit_code']}" + (f": {c['last_line']}" if c["last_line"] else "")
        if lease is not None and lease["how"] in CARD_OUTCOMES:
            outcome, text = lease["how"], lease["text"]
        rows.append({"id": c["id"], "type": "card", "name": c["name"], "project": c["project"],
                     "agent": c["agent"], "kind": "card", "outcome": outcome,
                     "code": c["exit_code"], "started": c["started"], "ended": c["ended"],
                     "text": text, "peak_mib": (lease["peak_mib"] or None) if lease else None})
    rows.sort(key=lambda r: -(r["ended"] or 0))  # as queue.snapshot
    if len(ended) >= B.HISTORY_KEEP:
        floor = min(e["ended"] for e in ended)
        rows = [r for r in rows if (r["ended"] or 0) >= floor]
    return rows[:HISTORY_ROWS]


def project_names(snap: dict, panel: dict, locks: dict, table: dict) -> set[str]:
    """Every project the state names: on file, on a card, a lease, a note, in the fair queue's
    usage, the broker's history, a class slot or a lock."""
    names = set(table)
    for key in ("running", "waiting", "held", "interrupted", "recent", "notes"):
        names |= {r["project"] for r in snap[key]}
    for pool in G.POOLS:
        names |= set(_usage(snap, pool))
    for key in ("jobs", "waiting", "ended"):
        names |= {r["project"] for r in panel[key]}
    for cls in panel["classes"]:
        names |= {h["project"] for h in cls["holders"] + cls["waiters"]}
    for f in [locks["gpu"], *locks["files"]]:
        names |= {u["project"] for u in f["users"]}
    return names - {None}


def _projects(snap: dict, panel: dict, locks: dict, table: dict, running: list[dict],
              line: list[dict]) -> list[dict]:
    # fair.json keeps a project's minutes divided by its weight (the fair turn's measure); the page
    # shows GPU queue time, so each is its weight times that
    usage = {name: u * projects.get(None, name, table)["weight"]
             for name, u in _usage(snap, "local").items()}
    total = sum(usage.values())
    rows = []
    for name in project_names(snap, panel, locks, table):
        own = projects.get(None, name, table)
        cards = [c for c in snap["waiting"] if c["project"] == name]
        rows.append({"name": name, "color": own["color"], "weight": own["weight"],
                     "tier": own["tier"], "hold": own["hold"],
                     "running": sum(r["project"] == name for r in running),
                     "waiting": len(cards) + sum(w["project"] == name for w in line),
                     "queued_min": sum(c["est_min"] for c in cards),
                     "usage_min": usage.get(name, 0.0),
                     "share": usage.get(name, 0.0) / total if total else 0.0})
    return sorted(rows, key=lambda r: (not (r["running"] or r["waiting"]), r["name"]))


def _by_project(rows: list[dict], key: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for r in rows:
        if r[key] is not None:
            out[r["project"]] = out.get(r["project"], 0) + r[key]
    return out


def _machine(panel: dict, gpu: dict, jobs: list[dict], disks: list[dict]) -> dict:
    # the VRAM numbers are the broker's (panel["gpu"]), made from the same reading as `gpu`, so
    # the page's numbers and the broker's agree
    st, mem, cpu, use = panel["settings"], panel["memory"], panel["cpu"], panel["gpu"]
    error = gpu.get("error")
    g = {"name": None, "util": None, "temp_c": None, "power_w": None, "power_limit_w": None,
         "vram_total": None, "vram_used": None, "vram_other": None, "vram_held": None,
         "headroom": st["vram_headroom_mib"], "max_jobs": st["gpu_max_jobs"], "error": error,
         "by_project": {}, "processes": []}
    if error is None:
        g |= {k: gpu[k] for k in ("name", "util", "temp_c", "power_w", "power_limit_w")}
        g |= {"vram_total": use["total"], "vram_used": use["used"], "vram_other": use["other"],
              "vram_held": use["held"], "by_project": _by_project(jobs, "vram_used_mib"),
              "processes": [{k: q[k] for k in ("pid", "name", "mib", "job", "project")}
                            for q in gpu["processes"]]}
    return {
        "gpu": g,
        "ram": {"total": mem["total"], "available": mem["available"], "jobs": mem["jobs"],
                "by_project": _by_project(jobs, "used_mib"), "promised": mem["promised"],
                "floor": int(st["floor_gib"] * 1024), "soft": int(st["soft_gib"] * 1024),
                "hard": int(st["hard_gib"] * 1024), "reaper": int(mem["reaper_gib"] * 1024)},
        "swap": {"total": mem["swap_total"], "used": mem["swap_total"] - mem["swap_free"]},
        "cpu": {"threads": cpu["threads"], "busy": cpu["busy"], "load": cpu["load"],
                "promised": cpu["promised"], "budget": st["cpu_budget"],
                "by_project": _by_project(jobs, "cpu_used")},
        "disk": disks,
        "others": [{"name": o["name"], "mib": o["mib"]} for o in panel["others"]],
    }


def build_state(snap: dict, cards: list[dict], panel: dict, gpu: dict, table: dict,
                alerts: dict, *, now: float, started: float, host: str, disks: list[dict],
                locks: dict, kinds: dict, classes: dict, history: list[dict]) -> dict:
    """The page's state (docs/DESIGN.md, section 10) from plain data; reads nothing.

    snap: queue.snapshot (its running cards with their log's last line, last_line). cards: every
    card (queue.public). panel: broker.panel, of the same GPU reading as `gpu`. gpu:
    adapters.gpu_reading, its processes flagged (flag_processes), or {"error", "at"}. table:
    projects.read. alerts: {"recent": Alerts.recent rows, "hidden": hidden alert kinds,
    "error": a failed delivery or None, "notify": whether alerts reach the desktop}. disks:
    disk_usage. locks: scan_locks. kinds, classes: config.kinds(), config.classes(). history:
    the broker's history, newest first (_history)."""
    running = _running(snap, panel)
    line = [{k: w[k] for k in ("id", "name", "project", "agent", "kind", "prio", "ram_mib",
                               "cpus", "vram_mib", "requested", "why")}
            for w in panel["waiting"] if w["kind"] != "card"]  # the queue's head card: its tab
    room = panel["room"]
    return {
        "api": API, "started": started, "time": now, "host": host, "error": None,
        "machine": _machine(panel, gpu, _project_jobs(snap, panel), disks),
        "projects": _projects(snap, panel, locks, table, running, line),
        "running": running,
        "queue": _queue(snap, panel, table, kinds["card"]["vram"], now),
        "line": line,
        "pause": pause_state(snap, cards, panel),
        "room": {"on": room["on"], "since": room["since"], "until": room["until"],
                 "steps": [d["text"] for d in room["did"]]},
        "holds": _holds(snap, panel, table, now),
        "locks": _locks(snap, panel, running, locks),
        "notes": [{k: n[k] for k in ("project", "agent", "text", "time")}
                  for n in sorted(snap["notes"], key=lambda n: -n["time"])],
        "alerts": alerts["recent"], "alerts_hidden": alerts["hidden"],
        "alert_kinds": ALERT_KINDS, "alert_error": alerts["error"], "notify": alerts["notify"],
        "history": _history(snap, history, now),
        "settings": panel["settings"],
        "kinds": kinds, "classes": classes,
    }


def _project_jobs(snap: dict, panel: dict) -> list[dict]:
    """The broker's jobs, each under its card's project when it runs a card (the card's word on
    whose it is), for the machine's per-project sums."""
    cards = {c["id"]: c for c in snap["running"]}
    return [j | {"project": cards[j["card"]]["project"]} if j["card"] in cards else j
            for j in panel["jobs"]]


# --- alerts --------------------------------------------------------------------------------------

_OLD_KEY_KINDS = {"queue_empty": "queue_empty", "failed": "job_failed",
                  "interrupted": "job_interrupted", "gpu_unreadable": "gpu_unreadable",
                  "undeclared": "undeclared_vram", "trouble": "queue_trouble"}
_BROKER_TITLE_SUFFIXES = ((" stopped at its limit", "broker_limit"),
                          (" killed at its limit", "broker_oom"),
                          (" stopped: memory was short", "broker_shed"),
                          (" is at its memory limit", "broker_near_limit"))


def alert_kind(row: dict) -> str:
    """Stable kind of an alert row: its stored `kind`, else worked out from `key` (and `title` for
    old broker rows, which only carry `broker:<id>`)."""
    kind = row.get("kind")
    if isinstance(kind, str) and kind:
        return kind
    key = row.get("key", "")
    prefix = key.split(":", 1)[0]
    if prefix in _OLD_KEY_KINDS:
        return _OLD_KEY_KINDS[prefix]
    if prefix == "disk":
        return "disk_bad" if key.rsplit(":", 1)[-1] == "bad" else "disk_warn"
    if prefix == "broker":
        title = row.get("title", "")
        if title == "Memory is short":
            return "broker_pressure"
        for suffix, inferred in _BROKER_TITLE_SUFFIXES:
            if title.endswith(suffix):
                return inferred
        return "broker"
    return prefix or "broker"


class Alerts:
    """Each alert is raised once: the keys already raised live in <room>/alerts_seen.json, the
    alerts in <room>/alerts.jsonl, and the user's dismissals and hidden kinds in
    <room>/alerts_state.json. The very first check only records what is there (no flood of old
    failures). An alert whose kind is not hidden is listed on the page (until dismissed or older
    than ALERT_DAYS) and, but for an "info" one, delivered by `send(title, body, urgent, out)`
    (adapters.notify; None: not delivered, --no-notify), whose failure `out` hears and the page
    shows (error)."""

    def __init__(self, room: Path, send=A.notify) -> None:
        self.room = room
        self.send = send
        self.seen_path = room / "alerts_seen.json"
        self.log = room / "alerts.jsonl"
        self.state_path = room / "alerts_state.json"
        self.state_lock = room / ".alerts.lock"
        self.seed = not self.seen_path.exists()
        self.seen = set() if self.seed else set(json.loads(self.seen_path.read_text()))
        self.busy: bool | None = None  # whether the queue had work at the last check
        self.gpu_down: float | None = None  # since when the GPU cannot be read: its outage's key
        self.error: str | None = None  # the last delivery failure, shown on the page
        self.read: tuple = (None, [])  # alerts.jsonl's file_stamp and its rows
        self.prefs_read: tuple = (None, {"dismissed": {}, "hidden": []})

    def _rows(self) -> list[dict]:
        stamp = B.file_stamp(self.log)
        if stamp != self.read[0]:
            rows = [] if stamp is None else config.read_jsonl(self.log)
            self.read = (stamp, rows)
        return self.read[1]

    def _prefs(self) -> dict:
        stamp = B.file_stamp(self.state_path)
        if stamp != self.prefs_read[0]:
            if stamp is None:
                data = {"dismissed": {}, "hidden": []}
            else:
                raw = json.loads(self.state_path.read_text())
                data = {"dismissed": dict(raw.get("dismissed", {})),
                        "hidden": list(raw.get("hidden", []))}
            self.prefs_read = (stamp, data)
        return self.prefs_read[1]

    @contextlib.contextmanager
    def _locked_prefs(self):
        self.room.mkdir(parents=True, exist_ok=True)
        with open(self.state_lock, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                self.prefs_read = (None, {"dismissed": {}, "hidden": []})
                prefs = self._prefs()
                data = {"dismissed": dict(prefs["dismissed"]), "hidden": list(prefs["hidden"])}
                yield data
                data["hidden"] = sorted(set(data["hidden"]))
                G.write_atomic(self.state_path, json.dumps(data).encode())
                self.prefs_read = (B.file_stamp(self.state_path), data)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def hidden_kinds(self) -> list[str]:
        """Sorted list of alert kinds hidden by the user."""
        return list(self._prefs()["hidden"])

    def dismiss(self, key: str) -> str:
        """Dismiss one alert by its key so it is no longer listed."""
        if not isinstance(key, str) or not key:
            raise ValueError(f"not an alert key: {key!r}")
        matches = [r for r in self._rows() if r["key"] == key]
        if not matches:
            raise ValueError(f"no such alert: {key!r}")
        latest = max(matches, key=lambda r: r["time"])
        with self._locked_prefs() as prefs:
            prefs["dismissed"][key] = max(prefs["dismissed"].get(key, float("-inf")), latest["time"])
        return f"dismissed {latest['title']}"

    def clear(self, now: float | None = None, *, project: str | None = None) -> int:
        """Dismiss all currently listed alerts (optionally limited to `project` and system-wide
        alerts). Returns how many alerts were cleared."""
        if project is not None:
            if not isinstance(project, str):
                raise ValueError(f"not a project name: {project!r}")
            projects.check_name(project)
        ref = time.time() if now is None else now
        rows = self._rows()
        if not rows:
            return 0
        cutoff = ref - ALERT_DAYS * 86400
        with self._locked_prefs() as prefs:
            hidden = set(prefs["hidden"])
            dismissed = prefs["dismissed"]
            listed = [r for r in rows
                      if r["time"] > cutoff
                      and alert_kind(r) not in hidden
                      and r["time"] > dismissed.get(r["key"], float("-inf"))
                      and (project is None or r["project"] in (project, None))]
            for r in listed:
                dismissed[r["key"]] = max(dismissed.get(r["key"], float("-inf")), r["time"])
            newest = max(ref, *(r["time"] for r in rows))
            prune = newest - ALERT_DAYS * 86400
            prefs["dismissed"] = {k: t for k, t in dismissed.items() if t > prune}
        return len(listed)

    def hide(self, kind: str) -> str:
        """Hide alerts of `kind` from the page and from desktop notifications."""
        if not isinstance(kind, str) or kind not in ALERT_KINDS:
            raise ValueError(f"unknown alert kind: {kind!r}")
        with self._locked_prefs() as prefs:
            if kind not in prefs["hidden"]:
                prefs["hidden"].append(kind)
        return f"hiding {ALERT_KINDS[kind]} alerts"

    def unhide(self, kind: str) -> str:
        """Show and deliver alerts of `kind` again."""
        if not isinstance(kind, str) or (kind not in ALERT_KINDS
                                         and kind not in self._prefs()["hidden"]):
            raise ValueError(f"unknown alert kind: {kind!r}")
        label = ALERT_KINDS.get(kind, kind)
        if kind not in self._prefs()["hidden"]:
            return f"{label} alerts are not hidden"
        with self._locked_prefs() as prefs:
            prefs["hidden"] = [k for k in prefs["hidden"] if k != kind]
        return f"showing {label} alerts again"

    def check(self, snap: dict, cards: list[dict], ended: list[dict], *, gpu: dict,
              leases: list[dict], disks: list[dict], now: float) -> list[dict]:
        """Raise what is new (and not of a hidden kind); returns it. ended: the broker's latest
        ends (broker.ended). gpu: a reading (adapters.gpu_reading), measured against `leases`
        (broker.read_leases) as the broker measures it (broker.gpu_use): whose VRAM is whose.
        disks: disk_usage."""
        found = []

        def alert(key: str, kind: str, level: str, project: str | None, title: str, text: str,
                  urgent: bool = False) -> None:
            found.append({"key": key, "kind": kind, "level": level, "project": project,
                          "title": title, "text": text, "urgent": urgent})

        for e in ended:
            near = e["how"] == "pressure" and e["kind"] == B.NEAR_LIMIT
            how = B.NEAR_LIMIT if near else e["how"]
            if how in BROKER_ALERTS:
                level, title, urgent = BROKER_ALERTS[how]
                alert(f"broker:{e['id']}", BROKER_ALERT_KINDS[how], level, e["project"],
                      title.format(name=e["name"]), e["text"], urgent)
        for c in cards:
            if c["state"] == "failed":
                alert(f"failed:{c['id']}:{c['ended']}", "job_failed", "bad", c["project"],
                      f"{c['name']} failed",
                      f"{c['id']} failed, exit {c['exit_code']}; last line: "
                      f"{c['last_line'] or '-'}", True)
            elif c["state"] == "interrupted" and not c["interrupt_requested"]:
                # one asked for (interrupt, the user's pause) is no news
                alert(f"interrupted:{c['id']}:{c['ended']}", "job_interrupted", "bad",
                      c["project"], f"{c['name']} was interrupted",
                      f"{c['id']}: {c['note']}; last line: {c['last_line'] or '-'}", True)
        dirty = False
        use = None
        if "error" in gpu:
            self.gpu_down = self.gpu_down or now
            alert(f"gpu_unreadable:{self.gpu_down}", "gpu_unreadable", "warn", None,
                  "The GPU cannot be read",
                  f"{gpu['error']}: GPU jobs wait until it reads again")
        else:
            self.gpu_down = None
            use = B.gpu_use(gpu, leases)
        for c in leases:  # the broker flags them (mark_undeclared): once per lease
            if c["state"] == "running" and c["gpu_undeclared"]:
                mib = use["meas"].get(c["id"]) if use else None
                held = f" ({mib} MiB)" if mib else ""
                alert(f"undeclared:{c['id']}", "undeclared_vram", "warn", c["project"],
                      f"{c['name']} holds VRAM it did not declare",
                      f"{c['name']} declared no GPU but holds VRAM{held}: it now counts as a GPU "
                      "job. Give it --vram-mib or a GPU kind (render, editor).")
        why = trouble(snap)
        if why is not None:  # once per distinct message
            alert(f"trouble:{why}", "queue_trouble", "bad", None, "The GPU queue starts nothing",
                  f"{why}. Queued jobs wait until it is fixed; a running one runs on.")
        dirty |= self._disks(disks, alert)
        busy = bool(snap["running"] or snap["waiting"])
        if self.busy and not busy and snap["pause"] is None:  # a pause empties it on purpose
            held = f" ({len(snap['held'])} held)" if snap["held"] else ""
            alert(f"queue_empty:{now}", "queue_empty", "info", None, "The GPU queue ran empty",
                  f"no job runs or is ready to run{held}")
        self.busy = busy
        new = [a for a in found if a["key"] not in self.seen]
        if self.seed or new or dirty:
            self.seen |= {a["key"] for a in new}
            self.room.mkdir(parents=True, exist_ok=True)
            G.write_atomic(self.seen_path, json.dumps(sorted(self.seen)).encode())
        if self.seed:  # the first check: what is there now is old news
            self.seed = False
            return []
        hidden = set(self._prefs()["hidden"])
        raised = []
        for a in new:
            a["time"] = now
            config.append_jsonl(self.log, a)
            if a["kind"] in hidden:
                continue
            raised.append(a)
            if a["level"] != "info" and self.send is not None:
                self._deliver(a)
        return raised

    def _disks(self, disks: list[dict], alert) -> bool:
        """A disk under DISK_WARN free warns, under DISK_BAD fails: once per mount and level while
        it stays there (a bad one also counts as warned), again after it had room again. Returns
        whether a key was forgotten or recorded here."""
        dirty = False
        for d in disks:
            frac = d["free_gib"] / d["total_gib"]
            keys = {lvl: f"disk:{d['mount']}:{lvl}" for lvl in ("warn", "bad")}
            text = (f"{d['free_gib']:.0f} GiB of {d['total_gib']:.0f} GiB free on {d['mount']} "
                    f"({100 * frac:.0f}%)")
            if frac < DISK_BAD:
                alert(keys["bad"], "disk_bad", "bad", None, f"{d['mount']} is almost full",
                      text, True)
                dirty |= keys["warn"] not in self.seen
                self.seen.add(keys["warn"])
            elif frac < DISK_WARN:
                alert(keys["warn"], "disk_warn", "warn", None, f"Disk space is low on {d['mount']}",
                      text)
                dirty |= keys["bad"] in self.seen
                self.seen.discard(keys["bad"])
            else:
                dirty |= bool(set(keys.values()) & self.seen)
                self.seen -= set(keys.values())
        return dirty

    def _deliver(self, a: dict) -> None:
        failed: list[str] = []
        self.send(a["title"], a["text"], a["urgent"], lambda text, **_: failed.append(text))
        self.error = failed[0] if failed else None
        if failed:
            print(f"{time.strftime('%F %T')} {failed[0]}", file=sys.stderr, flush=True)

    def recent(self, now: float) -> list[dict]:
        """The alerts of the last ALERT_DAYS, newest first, excluding dismissed alerts and hidden
        kinds, as the page lists them."""
        prefs = self._prefs()
        hidden = set(prefs["hidden"])
        dismissed = prefs["dismissed"]
        cutoff = now - ALERT_DAYS * 86400
        out = []
        for r in reversed(self._rows()):
            if r["time"] <= cutoff:
                continue
            kind = alert_kind(r)
            if kind in hidden or r["time"] <= dismissed.get(r["key"], float("-inf")):
                continue
            out.append({"key": r["key"], "kind": kind,
                        **{k: r[k] for k in ("time", "level", "title", "text", "project")}})
        return out


# --- the collector -------------------------------------------------------------------------------


class Collector:
    """The page's state and the alerts. Nothing is built for a page that does not ask: a GET
    builds the state (collect) when the last one is older than `fresh`, so the page's polls drive
    the builds, one per poll however many tabs poll. A control's POST rebuilds it at once
    (refresh).

    The alerts do not wait for a page: every `poll` the collector's thread watches (watch), unless
    a build did the same within `poll`. A watch is cheap: broker.upkeep (dead leases, a pause
    whose owner is gone, a dead guard), the leases and the broker's history, the disks, the GPU
    (broker.recent_gpu_reading, the state's reading shared with the broker's waiters, looked at
    again only once the watch's last one is GPU_WATCH_S old; a build looks at its own), and the
    queue read
    again (queue.snapshot, which settles dead cards) only when it may have changed: a card or
    another file in <state>/queue was written
    (each is written by a rename there, which changes the directory's broker.file_stamp), the
    pause or the projects' file changed, the boot time a pause's staleness is measured against
    moved (a clock step), or the wrapper of a running job died (snapshot settles it)."""

    def __init__(self, p: config.Paths, alerts: Alerts, poll: float = POLL_S,
                 fresh: float = FRESH_S) -> None:
        self.p = p
        self.alerts = alerts
        self.poll = poll
        self.fresh = fresh
        self.state: dict = {}
        self.body = b""  # the state as JSON, made once per build
        self.lock = threading.Lock()  # one build or watch at a time
        self.stop = threading.Event()
        self.started = time.time()  # in the state: the page checks its token again on a change
        self.built: float | None = None  # time.monotonic() of the last build
        self.queue: tuple | None = None  # (queue_stamp, snap, cards) of the last read_queue
        self.cards: tuple = (None, [])  # (file_stamp of the queue's directory, public cards)
        self.gpu_seen: dict | None = None  # the watch's last GPU reading (GPU_WATCH_S)

    def queue_stamp(self) -> tuple:
        return (*(B.file_stamp(f) for f in (self.p.queue, self.p.paused, self.p.projects)),
                G.boot_time())

    def read_queue(self) -> tuple[dict, list[dict]]:
        """The queue now: queue.snapshot (which settles dead cards) and every card (queue.public;
        read again only once a card changed, which the snapshot's settling may do)."""
        stamp = self.queue_stamp()  # before the read: a write after it shows in the next stamp
        snap = G.snapshot(self.p, recent=HISTORY_ROWS)
        cards_stamp = B.file_stamp(self.p.queue)
        if cards_stamp != self.cards[0]:
            self.cards = (cards_stamp, [G.public(c) for c in G.cards(self.p)])
        self.queue = (stamp, snap, self.cards[1])
        return snap, self.cards[1]

    def queue_moved(self) -> bool:
        if self.queue is None:
            return True
        stamp, _, cards = self.queue
        return stamp != self.queue_stamp() or any(
            c["state"] == "running" and c["host"] is None and not G.wrapper_alive(c)
            for c in cards)

    def watch(self) -> None:
        """Raise the alerts with no page built (see the class): no build, and the GPU's last
        reading until it is GPU_WATCH_S old."""
        with self.lock:
            try:
                B.upkeep(self.p)
                snap, cards = self.read_queue() if self.queue_moved() else self.queue[1:]
                if self.gpu_seen is None or time.time() - self.gpu_seen["at"] >= GPU_WATCH_S:
                    self.gpu_seen = B.recent_gpu_reading(self.p)
                self.alerts.check(snap, cards, B.ended(self.p), gpu=self.gpu_seen,
                                  leases=B.read_leases(self.p),
                                  disks=disk_usage(config.load()["disks"]), now=time.time())
            except Exception:  # logged; the next watch tries again, and a page shows its own
                print(traceback.format_exc(limit=6), file=sys.stderr, flush=True)

    def collect(self) -> dict:
        snap, cards = self.read_queue()
        snap = snap | {"running": [c | {"last_line": G.last_line(c)} for c in snap["running"]]}
        gpu = B.recent_gpu_reading(self.p)  # this build's one reading: the broker's numbers too
        panel = B.panel(self.p, cards, gpu)
        leases = B.read_leases(self.p)
        own = owners(snap, leases)
        flag_processes(gpu, own)
        locks = scan_locks(self.p, own)
        table = projects.read(self.p)
        for name in sorted(project_names(snap, panel, locks, table)):
            if projects.get(self.p, name, table)["color"] is None:
                projects.ensure(self.p, name)  # its colour, for good
        table = projects.read(self.p)
        disks = disk_usage(config.load()["disks"])
        now = panel["time"]
        self.alerts.check(snap, cards, panel["ended"], gpu=gpu, leases=leases, disks=disks,
                          now=now)
        return build_state(
            snap, cards, panel, gpu, table,
            {"recent": self.alerts.recent(now), "hidden": self.alerts.hidden_kinds(),
             "error": self.alerts.error, "notify": self.alerts.send is not None},
            now=now, started=self.started, host=socket.gethostname(), disks=disks, locks=locks,
            kinds=config.kinds(), classes=config.classes(),
            history=list(reversed(B.history(self.p))))

    def _build(self) -> None:
        try:
            state = self.collect()
        except Exception:  # shown on the page (and logged) with the last good state
            error = traceback.format_exc(limit=6)
            print(error, file=sys.stderr, flush=True)
            state = self.state | {"api": API, "started": self.started, "error": error,
                                  "time": time.time()}
        self.state, self.body = state, json.dumps(state, allow_nan=False).encode()
        self.built = time.monotonic()

    def refresh(self) -> None:
        """Build the state now (after a control)."""
        with self.lock:
            self._build()

    def start(self) -> None:
        self.watch()  # the first check only records what is there (Alerts)
        threading.Thread(target=self._loop, name="controlroom-collector", daemon=True).start()

    def _loop(self) -> None:
        while not self.stop.wait(self.poll):
            if self.built is None or time.monotonic() - self.built >= self.poll:
                self.watch()

    def json(self) -> bytes:
        """The state for a GET: built first when the last build is older than `fresh`."""
        with self.lock:
            if self.built is None or time.monotonic() - self.built >= self.fresh:
                self._build()
            return self.body


# --- unlocking the controls ----------------------------------------------------------------------


class OpenCodes:
    """The one-time codes of `controlroom page --open`. The launcher gets one with the token
    (POST /api/opencode) and opens the page with it (#c=<code>); the page trades it for the token
    (POST /api/redeem). So only the code, good once and for OPEN_CODE_S, is on the browser's
    command line and in its history, never the token."""

    def __init__(self, ttl: float = OPEN_CODE_S, clock=time.monotonic) -> None:
        self.ttl = ttl
        self.clock = clock
        self.live: list[tuple[bytes, float]] = []  # (code, expiry by clock)
        self.lock = threading.Lock()

    def issue(self) -> str:
        code = secrets.token_urlsafe(24)
        with self.lock:
            now = self.clock()
            self.live = [(c, end) for c, end in self.live if end > now] + [
                (code.encode(), now + self.ttl)]
        return code

    def redeem(self, code: str) -> bool:
        """Whether `code` is a live code; it is used up. Each live code is compared in constant
        time, and all of them every time."""
        given = code.encode()
        with self.lock:
            now = self.clock()
            hits = [hmac.compare_digest(c, given) for c, _ in self.live]
            found = any(hit and end > now for hit, (_, end) in zip(hits, self.live, strict=True))
            self.live = [(c, end) for hit, (c, end) in zip(hits, self.live, strict=True)
                         if end > now and not hit]
        return found


@dataclasses.dataclass
class Room:
    """What the page's server serves: the state, the controls' token and the one-time codes that
    stand in for it once."""

    paths: config.Paths
    collector: Collector
    token: str
    codes: OpenCodes = dataclasses.field(default_factory=OpenCodes)


def open_room(notify: bool) -> Room:
    """The state of config.paths(), its collector started, and the saved token."""
    p = config.paths()
    token = start_token(False, token_path(p))
    collector = Collector(p, Alerts(p.room, A.notify if notify else None))
    collector.start()
    return Room(p, collector, token)


# --- the controls --------------------------------------------------------------------------------


def _job(body: dict) -> str:
    job = body.get("id")
    if not isinstance(job, str) or not JOB_ID.fullmatch(job):
        raise ValueError(f"not a job id: {job!r}")
    return job


def _lease(body: dict) -> str:
    lease = body.get("lease")
    if not isinstance(lease, str) or not LEASE_ID.fullmatch(lease):
        raise ValueError(f"not a lease: {lease!r}")
    return lease


def _dispatched(p: config.Paths, done: str) -> str:
    started = G.ensure_dispatcher(p)
    return done + ("; started a dispatcher" if started else "")


def act(p: config.Paths, action: str, body: dict) -> str:
    """Carry out one control (docs/DESIGN.md, section 10); returns what was done. Raises
    ValueError or KeyError when it does not apply (the page shows the message). Every id is
    checked against its format before anything is touched.

    cancel takes a waiting card out, or drops an interrupted one; kill stops a running card
    (confirm: its id). release lifts a hold, releases a card held since a reboot, or requeues an
    interrupted card, and starts a dispatcher if none runs. lane: None (either), local or remote.
    pause {now, note}: now also interrupts this GPU's card. settings: the broker's. stop: a
    broker job or reservation (confirm: its lease). alert_dismiss {key}, alert_clear [project],
    alert_hide {kind}, alert_unhide {kind}.
    project {name, weight, tier, hold (a note, or None to release), color}."""
    if action not in ACTIONS:
        raise ValueError(f"unknown action {action!r}")
    if action in ("cancel", "kill", "bump", "hold", "release", "lane"):
        job = _job(body)
        if action == "kill":
            if body.get("confirm") != job:
                raise ValueError("killing a running job needs the confirm step (its id echoed)")
            return G.cancel(p, job, kill=True, why=f"killed from {WHO}")
        if action == "cancel":
            if G.read_card(p, job)["state"] == "running":
                raise ValueError(f"{job} is running: Kill stops it")
            return G.cancel(p, job, kill=False, why=f"cancelled from {WHO}")
        if action == "bump":
            G.bump(p, job)
            return f"{job} is next in its class"
        if action == "hold":
            return G.hold(p, job, WHO)
        if action == "lane":
            if "lane" not in body or body["lane"] not in LANE_CHOICES:
                raise ValueError(f"a lane is local, remote or null (either), not "
                                 f"{body.get('lane', 'none named')!r}")
            done = G.set_lane(p, job, body["lane"], WHO)
            card = G.read_card(p, job)
            return done if not G.runs_here(card) or G.is_held(card) else _dispatched(p, done)
        try:
            return _dispatched(p, G.release(p, job, WHO))
        except OSError as e:  # the unit's sandbox: run dirs outside the state are read-only
            raise ValueError(f"{job} cannot be requeued from the page ({e.strerror}: "
                             f"{e.filename}); requeue it from a terminal: controlroom requeue "
                             f"{job}") from e
    if action == "pause":
        if not isinstance(body.get("now"), bool):
            raise ValueError("a pause says whether it stops the running job: now true or false")
        note = body.get("note") or ""
        if not isinstance(note, str):
            raise ValueError("a pause's note is text")
        return G.pause(p, body["now"], WHO, note[:500])
    if action == "unpause":
        try:
            return G.unpause(p)
        except OSError as e:  # the unit's sandbox: run dirs outside the state are read-only
            raise ValueError(f"the interrupted job cannot be requeued from the page "
                             f"({e.strerror}: {e.filename}); lift the pause from a terminal: "
                             "controlroom unpause") from e
    if action == "project":
        return _project(p, body)
    if action in ALERT_ACTIONS:
        return _alert_action(p, action, body)
    if action in ("limit", "freeze", "thaw", "stop"):
        lease = _lease(body)
        if action == "stop" and body.get("confirm") != lease:
            raise ValueError("stopping a job needs the confirm step (its lease echoed)")
    return B.control(p, action, {k: v for k, v in body.items() if k != "action"})


def _alert_action(p: config.Paths, action: str, body: dict) -> str:
    alerts = Alerts(p.room, None)
    if action == "alert_dismiss":
        return alerts.dismiss(body.get("key"))
    if action == "alert_clear":
        project = body.get("project")
        n = alerts.clear(project=project)
        return "no alerts to clear" if n == 0 else (
            "cleared 1 alert" if n == 1 else f"cleared {n} alerts")
    if action == "alert_hide":
        return alerts.hide(body.get("kind"))
    return alerts.unhide(body.get("kind"))


def _project(p: config.Paths, body: dict) -> str:
    name = body.get("name")
    if not isinstance(name, str):
        raise ValueError(f"not a project name: {name!r}")
    projects.check_name(name)
    changes = {k: body[k] for k in PROJECT_CHANGES if k in body}
    if not changes:
        raise ValueError(f"nothing to change: name one of {', '.join(PROJECT_CHANGES)}")
    for key in ("tier", "color"):  # JSON's true would pass for 1, and 1.0 be kept as a float
        if key in changes and (isinstance(changes[key], bool) or not isinstance(changes[key], int)):
            raise ValueError(f"{key} must be a whole number: got {changes[key]!r}")
    row = projects.change(p, name, by=WHO, **changes)
    hold = "on hold" if row["hold"] else "not on hold"
    return (f"project {name}: weight {row['weight']:g}, tier {projects.TIERS[row['tier']]}, "
            f"{hold}, colour {row['color']}")


def log_tail(p: config.Paths, card: str, lines: str | int) -> list[str]:
    """The last `lines` lines (at most LOG_LINES_MAX) of the log that card's card names, read-only.
    The id's format is checked first; nothing but that card's stored log path is read."""
    if not JOB_ID.fullmatch(card):
        raise ValueError(f"not a job id: {card!r}")
    try:
        n = int(lines)
    except ValueError as e:
        raise ValueError(f"lines must be a number: {lines!r}") from e
    if n < 1:
        raise ValueError(f"lines must be 1 or more: {n}")
    log = Path(G.read_card(p, card)["log"])
    try:
        with open(log, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - LOG_TAIL_BYTES))
            text = f.read().decode(errors="replace")
    except FileNotFoundError as e:
        raise ValueError(f"{card} has no log yet ({log})") from e
    rows = text.splitlines()[1 if size > LOG_TAIL_BYTES else 0:]  # the first may be cut
    return [ln[:2000] for ln in rows[-min(n, LOG_LINES_MAX):]]


# --- the token -----------------------------------------------------------------------------------


class PageError(Exception):
    """`controlroom page` cannot do what it was asked: the message says why and what fixes it
    (main prints it on stderr and exits 1)."""


def read_token(path: Path) -> str:
    token = path.read_text().strip()
    if len(token) < 32:
        raise PageError(f"{path} holds no usable token: start with --new-token to write one")
    return token


def write_token(path: Path) -> str:
    """A fresh random token in a 0600 file."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)  # a file that existed keeps its mode through O_CREAT
    with open(fd, "w") as f:
        f.write(token + "\n")
    return token


def start_token(new: bool, path: Path) -> str:
    """The token a start uses: the saved one, so a browser that holds it keeps control across
    restarts; a fresh one when there is none yet or `new` (--new-token rotates it). A saved token
    that others can read is refused."""
    if new or not path.exists():
        return write_token(path)
    if path.stat().st_mode & 0o077:
        raise PageError(f"the token file {path} can be read by others: chmod 600 {path} (and "
                        "start with --new-token if anyone may have read it)")
    return read_token(path)


# --- the launcher --------------------------------------------------------------------------------


def page_url(port: int, token: str) -> str:
    """The page with the controls unlocked: the token rides in the fragment, which the browser
    never sends; the page keeps it (localStorage, for 127.0.0.1:<port> only) and drops it from
    the address bar."""
    return f"http://127.0.0.1:{port}/#t={token}"


def _request(port: int, method: str, path: str, token: str | None = None) -> tuple[int, dict]:
    """One request to the server on 127.0.0.1:port as the page sends it (Host, Origin, the token,
    a JSON body for a POST): the status and the JSON answer."""
    headers = {"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}"}
    if token is not None:
        headers["X-CR-Token"] = token
    body = None
    if method == "POST":
        body = b"{}"
        headers["Content-Type"] = "application/json"
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request(method, path, body, headers)
        r = conn.getresponse()
        return r.status, json.loads(r.read())
    finally:
        conn.close()


def open_code(port: int, token: str) -> str:
    """A one-time code from the server on `port` (OpenCodes). Raises PageError when that server
    runs other code (another API: restart it) or refuses."""
    _, state = _request(port, "GET", "/api/state")
    if state["api"] != API:
        raise PageError("the server runs other code than this command: restart it "
                        "(controlroom page --stop; controlroom page --open)")
    status, out = _request(port, "POST", "/api/opencode", token)
    if status != 200:
        raise PageError(f"the server refused a one-time code: {out['error']}")
    return out["code"]


def open_page(port: int, token: str) -> str:
    """Open the page on `port` in the default browser (OPENER), its controls unlocked by a
    one-time code: the token is on no command line and in no history, and nothing prints it.
    Returns what to tell the user."""
    code = open_code(port, token)
    done = subprocess.run([*OPENER, f"http://127.0.0.1:{port}/#c={code}"],
                          stdin=subprocess.DEVNULL)
    if done.returncode != 0:  # its own message is above; the code expires unused
        raise PageError(f"{OPENER[0]} failed (exit {done.returncode}): open the link that "
                        "controlroom page --url prints")
    return (f"controlroom page: opened http://127.0.0.1:{port}/ in the default browser; a "
            f"one-time code (good once, for {OPEN_CODE_S:.0f} s) unlocks that browser for good")


def listening(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def server_argv(port: int, notify: bool) -> list[str]:
    return [sys.executable, "-u", str(config.BIN / "controlroom"), "page", "--serve",
            "--port", str(port)] + ([] if notify else ["--no-notify"])


def unit_argv(unit: str, p: config.Paths, port: int, notify: bool) -> list[str]:
    """The systemd-run command that starts the page as a sandboxed transient user unit (SANDBOX;
    the state directory is its one writable path). Nothing enables it: it is gone at the next
    reboot. It runs no token: the server reads the 0600 file."""
    log = page_log(p)
    argv = ["systemd-run", "--user", "--quiet", "--collect", f"--unit={unit}"]
    for prop in (*SANDBOX, f"ReadWritePaths={p.state}", f"StandardOutput=append:{log}",
                 f"StandardError=append:{log}"):
        argv += ["-p", prop]
    return [*argv, f"--working-directory={config.ROOT}", *A.unit_env(), "--",
            *server_argv(port, notify)]


def start_unit(port: int, notify: bool, new_token: bool) -> str:
    """Start the page as a unit (unit_argv); returns its name. Raises PageError when the port is
    taken, the state is under a directory the unit's sandbox hides, the token file is unsafe,
    systemd-run fails or the unit does not listen after LISTEN_WAIT_S."""
    if listening(port):
        raise PageError(f"127.0.0.1:{port} is taken already (running? `controlroom page --stop` "
                        "stops it)")
    p = config.paths()
    state = p.state.resolve()
    for tmp in PRIVATE_TMP:
        if state.is_relative_to(tmp):
            raise PageError(f"the state ({state}) is under {tmp}, which the page's unit cannot "
                            "see (its sandbox has a private /tmp): keep the state elsewhere, or "
                            "run the page in this terminal with --foreground")
    start_token(new_token, token_path(p))
    unit = f"{A.unit('page')}-{time.time_ns()}"
    try:
        subprocess.run(unit_argv(unit, p, port, notify), check=True, stdin=subprocess.DEVNULL,
                       timeout=A.UNIT_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as e:  # its own message is above, if any
        raise PageError(f"systemd-run could not start unit {unit}: {e}") from e
    end = time.monotonic() + LISTEN_WAIT_S
    while not listening(port):  # its first watch reads the queue: a moment
        if time.monotonic() > end:
            raise PageError(f"unit {unit} started but does not listen after {LISTEN_WAIT_S:g} s; "
                            f"see {page_log(p)} and `journalctl --user -u {unit}`")
        time.sleep(0.1)
    return unit


def launch(port: int, notify: bool, new_token: bool) -> str:
    """Start the page (start_unit); returns what to tell the user, which is not the token.
    Raises PageError when it cannot."""
    unit = start_unit(port, notify, new_token)
    return (f"controlroom page: http://127.0.0.1:{port}/ (unit {unit}; log "
            f"{page_log(config.paths())})\n  unlock its controls in your browser: controlroom "
            "page --open; stop it: controlroom page --stop")


def running_units() -> list[str]:
    try:
        out = subprocess.run(["systemctl", "--user", "list-units", "--plain", "--no-legend",
                              f"{A.unit('page')}-*"], capture_output=True, text=True, check=True,
                             stdin=subprocess.DEVNULL, timeout=A.SYSTEMCTL_TIMEOUT_S).stdout
    except (OSError, subprocess.SubprocessError) as e:
        raise PageError(f"systemctl --user list-units failed: {e}") from e
    return [ln.split()[0] for ln in out.splitlines() if ln.strip()]


def serve(port: int, notify: bool) -> None:
    """Run the page's server in this process until it is stopped (the unit's, or --foreground)."""
    from controlroom import server

    httpd = server.make_server(port, open_room(notify))
    print(f"{time.strftime('%F %T')} controlroom page on http://127.0.0.1:{port}/ "
          "(127.0.0.1 only)", flush=True)
    try:
        # the interval only paces checks for shutdown(), which nothing here calls: an idle
        # server then sleeps until a request comes
        httpd.serve_forever(poll_interval=3600)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main(argv: list[str]) -> int:
    """`controlroom page`: start the page (prints its address, never the token), --open it
    unlocked, --url (the one thing that prints the token), --stop."""
    port = config.load()["port"]
    ap = argparse.ArgumentParser(prog="controlroom page", description=main.__doc__)
    ap.add_argument("--port", type=int, default=port, help=f"default {port} (config: port)")
    ap.add_argument("--no-notify", action="store_true",
                    help="alerts on the page only, none to the desktop")
    ap.add_argument("--stop", action="store_true", help="stop the page's units")
    ap.add_argument("--url", action="store_true",
                    help="print the running page's link with its key (it unlocks a browser)")
    ap.add_argument("--open", action="store_true",
                    help="open the page in the default browser, its controls unlocked by a "
                    "one-time code (the token on no command line); starts it first unless it runs")
    ap.add_argument("--new-token", action="store_true",
                    help="replace the saved token: browsers that hold the old one lock")
    ap.add_argument("--foreground", action="store_true",
                    help="run the server in this terminal instead of a unit (ctrl-c stops)")
    ap.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)  # what the unit runs
    a = ap.parse_args(argv)
    try:
        return _run(a, config.paths())
    except (PageError, A.Failed) as e:  # one line that says why; no traceback
        print(f"controlroom page: {e}", file=sys.stderr)
        return 1


def _run(a: argparse.Namespace, p: config.Paths) -> int:
    if a.stop:
        units = running_units()
        for u in units:
            A.systemctl("stop", u)
        print(f"stopped {', '.join(units)}" if units else "no page unit runs")
        return 0
    if a.url:
        if not listening(a.port):
            raise PageError(f"nothing listens on 127.0.0.1:{a.port} (start it: controlroom page)")
        print(page_url(a.port, read_token(token_path(p))))
        return 0
    if a.open:
        if a.new_token or not listening(a.port):
            unit = start_unit(a.port, not a.no_notify, a.new_token)
            print(f"controlroom page: started unit {unit}; log {page_log(p)}; stop it: "
                  "controlroom page --stop")
        print(open_page(a.port, read_token(token_path(p))))
        return 0
    if a.serve or a.foreground:
        if a.foreground:
            start_token(a.new_token, token_path(p))
            print(f"controlroom page: http://127.0.0.1:{a.port}/ ; unlock it from another "
                  "terminal: controlroom page --open", flush=True)
        serve(a.port, not a.no_notify)
        return 0
    print(launch(a.port, not a.no_notify, a.new_token))
    return 0
