"""Everything machine-specific (docs/DESIGN.md, sections 1 and 2): the GPU's reading (NVIDIA's
nvidia-smi, or none), desktop notifications (notify-send, or none) and systemd (transient user
units, the cgroup scopes jobs run in, their slice, systemctl). queue.py and broker.py call these
and never run those programs themselves, so a machine without a GPU or without a desktop changes
its config (config.load()["gpu"], ["notify"]), not the code. There is one implementation of the
systemd part: controlroom needs a user manager.

On a scratch state (config.scratch(): the tests' and demos') no notification ever reaches the
desktop, and the test variables count: CONTROLROOM_SLICE names the slice, and units get the
caller's PATH (a test's stand-in nvidia-smi comes first on it). A scratch state's units and scopes
carry a tag of their own (scratch_tag): unit names are one namespace in the user manager, so a
test's job 000001 must not collide with the real job 000001, nor a test's page with the real page.

Standard library only: the system python and the tests' venv both run it."""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from controlroom import config

SMI_TIMEOUT_S = 10.0  # an nvidia-smi that takes longer has failed
NOTIFY_TIMEOUT_S = 10.0
UNIT_TIMEOUT_S = 30  # a systemd-run that takes longer has failed
SYSTEMCTL_TIMEOUT_S = 30.0  # a systemctl that takes longer has failed (Failed)
SHOW_TIMEOUT_S = 10.0  # reading a scope's Result, which happens under the broker's lock
SCRATCH_SLICE = "controlroomscratch.slice"  # a scratch state's slice, unless a test names one
# What a unit inherits from its caller (unit_env). Always, when set: where the state and the
# config are (the unit then works on the caller's, whatever the user manager's environment says)
# and the queue's timings. On a scratch state only, as only there do they count: the stand-in
# boot id, notifier, meminfo and slice, the broker's timings, and PATH. A unit of the real state
# keeps the user manager's PATH. Never BROKER_LEASE (the caller's lease, not the unit's), nor
# CONTROLROOM_PROJECT or CONTROLROOM_AGENT (the caller's: a dispatcher or a guard serves everyone).
UNIT_ENV = ("CONTROLROOM_STATE", "CONTROLROOM_CONFIG", "XDG_STATE_HOME", "XDG_CONFIG_HOME",
            "CONTROLROOM_POLL", "CONTROLROOM_IDLE_S", "CONTROLROOM_EARLY_OOM_S")
UNIT_ENV_SCRATCH = ("CONTROLROOM_BOOT_ID", "CONTROLROOM_NOTIFY", "CONTROLROOM_MEMINFO",
                    "CONTROLROOM_SLICE", "CONTROLROOM_BROKER_POLL", "CONTROLROOM_GUARD_IDLE_S",
                    "PATH")


class Failed(ValueError):
    """systemd refused something that should work (the CLI's exit 70, the page's refusal)."""


# --- the GPU -------------------------------------------------------------------------------------


NO_ADAPTER = "no GPU adapter is configured"


def gpu_adapter() -> str | None:
    """The config's GPU adapter: "nvidia", or None on a machine the config gives none."""
    adapter = config.load()["gpu"]["adapter"]
    if adapter == "none":
        return None
    if adapter != "nvidia":
        raise ValueError(f"{config.config_path()}: gpu.adapter must be nvidia or none, not "
                         f"{adapter!r}")
    return adapter


def _smi(args: list[str]) -> tuple[str | None, str | None]:
    """nvidia-smi's output, as (stdout, None), or (None, what failed)."""
    try:
        r = subprocess.run(["nvidia-smi", *args], stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, timeout=SMI_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"nvidia-smi failed: {e}"
    if r.returncode != 0:
        said = (r.stderr.strip() or r.stdout.strip())[:200]
        return None, f"nvidia-smi failed: exit {r.returncode}: {said}"
    return r.stdout, None


def gpu_reading() -> dict:
    """The GPU now, with the processes that hold its memory, or {"error", "at"} when it cannot be
    read (or the config names no GPU adapter). From `nvidia-smi -q -x`: --query-compute-apps
    misses the graphics processes (type G: a Vulkan or OpenGL program, an offscreen game-engine render
    among them), which hold VRAM all the same. One reading serves the broker and the page:
      total, used     MiB; total is what programs can have: the device's memory less the driver's
                      reservation, which no program ever gets
      reserved        MiB the driver keeps (the device's memory is total + reserved)
      processes       [{"pid", "mib", "name", "type"}]: type G graphics, C compute, C+G both
      name, util (%), temp_c, power_w, power_limit_w: the page's; None where the GPU says N/A
      at              when it was read"""
    at = time.time()
    if gpu_adapter() is None:
        return {"error": NO_ADAPTER, "at": at}
    out, error = _smi(["-q", "-x"])
    if error is not None:
        return {"error": error, "at": at}
    try:
        return parse_smi(out) | {"at": at}
    except (ET.ParseError, ValueError) as e:
        return {"error": f"nvidia-smi printed no GPU reading ({e}): {out.strip()[:120]!r}",
                "at": at}


def _smi_mib(text: str | None) -> int:
    """'1323 MiB' -> 1323. Raises ValueError for anything else ('N/A': no reading)."""
    m = re.fullmatch(r"\s*(\d+)\s*MiB\s*", text or "")
    if m is None:
        raise ValueError(f"not a size in MiB: {text!r}")
    return int(m.group(1))


def _smi_number(text: str | None) -> float | None:
    """'31 %', '45 C', '107.23 W' -> the number; None for 'N/A' or nothing (a GPU that does not
    say: no fan reading, no power limit)."""
    m = re.match(r"\s*(-?\d+(?:\.\d+)?)", text or "")
    return float(m.group(1)) if m else None


def parse_smi(xml_text: str) -> dict:
    """The first GPU of `nvidia-smi -q -x` as gpu_reading gives it (without "at"). A process's
    memory may read "N/A" (a driver that cannot account it, as in some containers): it counts 0
    here, and its memory stays in the device's `used`. Raises ET.ParseError for output that is not
    XML, ValueError for XML that holds no memory reading."""
    gpu = ET.fromstring(xml_text).find("gpu")
    if gpu is None:
        raise ValueError("no <gpu> in it")
    fb = gpu.find("fb_memory_usage")
    if fb is None:
        raise ValueError("no <fb_memory_usage> in it")
    reserved = fb.findtext("reserved")
    kept = 0 if reserved is None else _smi_mib(reserved)  # older drivers do not say
    processes = []
    for pi in gpu.iter("process_info"):
        used = pi.findtext("used_memory")
        processes.append({
            "pid": int(pi.findtext("pid")),
            "mib": 0 if (used or "").strip() == "N/A" else _smi_mib(used),
            "name": Path((pi.findtext("process_name") or "?").split(" ")[0]).name[:80],
            "type": pi.findtext("type")})
    draw = (_smi_number(gpu.findtext("gpu_power_readings/average_power_draw"))
            or _smi_number(gpu.findtext("gpu_power_readings/instant_power_draw")))
    return {"total": _smi_mib(fb.findtext("total")) - kept, "used": _smi_mib(fb.findtext("used")),
            "reserved": kept, "processes": processes, "name": gpu.findtext("product_name"),
            "util": _smi_number(gpu.findtext("utilization/gpu_util")),
            "temp_c": _smi_number(gpu.findtext("temperature/gpu_temp")), "power_w": draw,
            "power_limit_w": _smi_number(gpu.findtext("gpu_power_readings/current_power_limit"))}


def oom_marks() -> tuple[bytes, ...]:
    """What an out-of-memory error on the GPU looks like in a job's output (the config's
    gpu.oom_marks: XLA's, the CUDA driver's, PyTorch's)."""
    return tuple(mark.encode() for mark in config.load()["gpu"]["oom_marks"])


# --- notifications -------------------------------------------------------------------------------


def notify(title: str, body: str, urgent: bool, out) -> None:
    """A desktop notification, by the config's notify adapter: notify-send (as the config's
    app_name), or none. On a scratch state none reaches the desktop: the program
    $CONTROLROOM_NOTIFY names gets notify-send's arguments (the tests' recorder), else the
    notification is appended to <state>/notify.log as a JSON line. A failure is said with `out`
    and the caller goes on: a missing notification must not stop the queue."""
    cfg = config.load()["notify"]
    level = "critical" if urgent else "normal"
    if config.scratch():
        program = config.test_var("CONTROLROOM_NOTIFY")
    elif cfg["adapter"] == "none":
        return
    elif cfg["adapter"] == "notify-send":
        program = "notify-send"
    else:
        raise ValueError(f"{config.config_path()}: notify.adapter must be notify-send or none, "
                         f"not {cfg['adapter']!r}")
    try:
        if program is None:  # a scratch state with no recorder: kept, never shown
            path = config.state_dir() / "notify.log"
            path.parent.mkdir(parents=True, exist_ok=True)
            config.append_jsonl(path, {"time": time.time(), "title": title, "body": body,
                                       "urgency": level})
            return
        subprocess.run([program, f"--app-name={cfg['app_name']}", "-u", level, title, body],
                       stdin=subprocess.DEVNULL, capture_output=True, check=True,
                       timeout=NOTIFY_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as e:
        out(f"notify: {program or 'notify.log'} failed: {e}", flush=True)


# --- systemd: units ------------------------------------------------------------------------------


def scratch_tag() -> str:
    """What a scratch state puts after the unit prefix of its units and scopes: "s" and 6 hex
    digits of a hash of its path, then "-"; nothing for the user's own state."""
    if not config.scratch():
        return ""
    digest = hashlib.sha256(str(config.state_dir().resolve()).encode()).hexdigest()
    return f"s{digest[:6]}-"


def unit(name: str) -> str:
    """A transient unit's name before its start time: the config's unit_prefix, the scratch tag,
    then `name` (dispatch, guard, page)."""
    return f"{config.load()['unit_prefix']}-{scratch_tag()}{name}"


def spawn_unit(name: str, argv: list[str], log: Path, cwd: Path) -> str:
    """Start argv as a transient user unit: it outlives the caller and its terminal, and it is
    gone at the next reboot (never enabled, no [Install]). KillMode=process: stopping the unit
    stops its main process only, never a job the process started. Nice=0: the GPU jobs it
    starts run at full priority whatever the caller's niceness. Returns the unit's name."""
    name = f"{name}-{time.time_ns()}"
    subprocess.run(
        ["systemd-run", "--user", "--quiet", "--collect", f"--unit={name}",
         "-p", "KillMode=process", "-p", "Nice=0", "-p", f"StandardOutput=append:{log}",
         "-p", f"StandardError=append:{log}", f"--working-directory={cwd}", *unit_env(), "--",
         *argv],
        check=True, stdin=subprocess.DEVNULL, timeout=UNIT_TIMEOUT_S,
    )
    return name


def unit_env() -> list[str]:
    """The variables a unit inherits (--setenv): UNIT_ENV's, and on a scratch state
    UNIT_ENV_SCRATCH's too."""
    names = UNIT_ENV + (UNIT_ENV_SCRATCH if config.scratch() else ())
    return [f"--setenv={k}={os.environ[k]}" for k in names if k in os.environ]


def own_cgroup() -> str:
    return Path("/proc/self/cgroup").read_text()


def unit_name() -> str | None:
    """The systemd service this process runs in (from its cgroup), if any."""
    cg = own_cgroup().strip().rsplit("/", 1)[-1]
    return cg if cg.endswith(".service") else None


def check_session() -> None:
    """A scope needs this process inside the user manager's tree: systemd-run --user --scope cannot
    move one out of a login session's cgroup (an ssh or tty login, cron). Say so before it waits
    in the line for nothing."""
    if f"/user@{os.getuid()}.service/" not in own_cgroup():
        raise Failed("this shell is outside the user manager (an ssh or tty login, or cron), so a "
                     "job started here cannot get its limits: run it from a desktop terminal, or "
                     "as a user unit (systemd-run --user)")


def systemctl(*args: str) -> None:
    """systemctl --user. A failure of any kind, a timeout too, is Failed, saying what it was."""
    what = f"systemctl {' '.join(args)}"
    try:
        r = subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True,
                           timeout=SYSTEMCTL_TIMEOUT_S, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as e:
        raise Failed(f"{what}: {e}") from e
    if r.returncode != 0:
        raise Failed(f"{what}: {(r.stderr or r.stdout).strip()[:200]}")


# --- systemd: the slice and its scopes -----------------------------------------------------------


def slice_name() -> str:
    """The slice every brokered job's scope lives in: the config's; on a scratch state its own,
    never the real one (CONTROLROOM_SLICE, else SCRATCH_SLICE)."""
    if config.scratch():
        return config.test_var("CONTROLROOM_SLICE") or SCRATCH_SLICE
    return config.load()["slice"]


def manager_cgroup() -> Path:
    uid = os.getuid()
    return Path(f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service")


def scope_unit(lease: str) -> str:
    """The scope of a lease's job: <unit_prefix>-<lease id>.scope (a scratch state's tag after the
    prefix). The prefix keeps it apart from any other tool's scopes, as unit names are one
    namespace in the user manager."""
    return f"{config.load()['unit_prefix']}-{scratch_tag()}{lease}.scope"


def scope_dir(scope: str) -> Path:
    return manager_cgroup() / slice_name() / scope


def scope_argv(scope: str, description: str, properties: list[str],
               command: list[str]) -> list[str]:
    """The command in a scope of its own, under the slice. systemd-run --scope registers the
    scope and execs the command in place, so its pid, process group, session, descriptors,
    environment and directory are the caller's. properties: NAME=VALUE, as -p takes them."""
    argv = ["systemd-run", "--user", "--scope", "--quiet", f"--slice={slice_name()}",
            f"--unit={scope}", f"--description={description}"]
    for prop in properties:
        argv += ["-p", prop]
    return [*argv, "--", *command]


def pid_cgroup(pid: int) -> str | None:
    """The cgroup (v2) a process lives in, as a path below /sys/fs/cgroup, or None once it is
    gone."""
    try:
        return Path(f"/proc/{pid}/cgroup").read_text().strip().split("::", 1)[1]
    except (FileNotFoundError, ProcessLookupError):
        return None


def pid_parent(pid: int) -> int | None:
    """A process's parent, or None once it is gone."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return int(stat.rsplit(")", 1)[1].split()[1])  # the name, in (), may hold anything


def flocks(path: Path) -> list[dict]:
    """The flocks held on a file now: [{"pid": the process that took it, "holders": [the live
    processes whose descriptors carry it]}], none when the file does not exist. /proc/locks says
    cheaply whether the file is locked at all; it names only the process that took a lock, which
    may be gone while its children hold the inherited descriptor, so the holders are found by
    their descriptors (fdinfo's `lock:` lines, which name the taker too). Another user's processes
    cannot be looked into: a lock of theirs has no holders listed."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return []
    key = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"

    def taker(line: str) -> int | None:  # "1: FLOCK  ADVISORY  WRITE 4242 00:2b:73255 0 EOF"
        tok = line.split()
        held = len(tok) > 5 and tok[1] == "FLOCK" and tok[5] == key  # "->": a waiter
        return int(tok[4]) if held else None

    found: dict[int, set[int]] = {}
    for line in Path("/proc/locks").read_text().splitlines():
        took = taker(line)
        if took is not None:
            found.setdefault(took, set())
    if not found:
        return []
    target = str(Path(path).resolve())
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
                break  # a process we may list but not inspect (not dumpable): not ours to read
            for line in info.splitlines():
                took = taker(line.removeprefix("lock:")) if line.startswith("lock:") else None
                if took is not None:
                    found.setdefault(took, set()).add(int(d.name))
    return [{"pid": took, "holders": sorted(pids)} for took, pids in sorted(found.items())]


def unit_result(scope: str) -> str | None:
    """systemd's Result of a scope, or None if it does not answer: a lease ends all the same. One
    that ended badly stays loaded as failed, which is how a kernel kill can be read (and why no
    scope is started with --collect)."""
    try:
        r = subprocess.run(["systemctl", "--user", "show", scope, "-pResult", "--value"],
                           capture_output=True, text=True, timeout=SHOW_TIMEOUT_S,
                           stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"[broker] {scope}: how it ended is unknown: {e}", file=sys.stderr, flush=True)
        return None
    return r.stdout.strip() or None


# --- kernel: core scheduling ---------------------------------------------------------------------

PR_SCHED_CORE = 62
PR_SCHED_CORE_GET = 0
PR_SCHED_CORE_CREATE = 1
PIDTYPE_PID = 0
PIDTYPE_TGID = 1

_LIBC: ctypes.CDLL | None = None


def _libc() -> ctypes.CDLL:
    global _LIBC
    if _LIBC is None:
        _LIBC = ctypes.CDLL(None, use_errno=True)
    return _LIBC


def set_core_cookie() -> str | None:
    """Give this process a fresh core-scheduling cookie (PR_SCHED_CORE_CREATE, PIDTYPE_TGID),
    keeping processes without the same cookie off its sibling hardware threads. Survives exec and
    is inherited by children. Returns None on success, or the OS error string if the kernel
    refuses."""
    if _libc().prctl(PR_SCHED_CORE, PR_SCHED_CORE_CREATE, 0, PIDTYPE_TGID, 0) != 0:
        return os.strerror(ctypes.get_errno())
    return None


def get_core_cookie() -> int:
    """This thread's core-scheduling cookie (0: none). Raises OSError if the kernel refuses."""
    cookie = ctypes.c_uint64(0)
    if _libc().prctl(PR_SCHED_CORE, PR_SCHED_CORE_GET, 0, PIDTYPE_PID, ctypes.byref(cookie)) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return cookie.value
