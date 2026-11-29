#!/usr/bin/env python3
"""The whole tool, end to end, on a scratch state: real queued jobs, a real dispatcher, real
brokered jobs in cgroup scopes, class slots, an outside flock, holds, notes, and the real page in
its sandboxed unit. Every job is a `sleep`; the GPU is a stand-in nvidia-smi (a 10 GB card with a
desktop on it), so nothing touches the real GPU, the real queue or the desktop.

    tests/demo/seed_real.py start DIR [PORT]    build the scene under DIR, page on PORT (8792)
    tests/demo/seed_real.py stop DIR            stop everything it started, by pid and unit name

DIR must be a new directory outside the default state (a scratch state: its units and scopes are
named apart and live in controlroomscratch.slice; no desktop notification is sent from one) and
not under /tmp, which the page's sandboxed unit cannot see: <repo>/.scratch/NAME is the place.
Standard library only."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CR = str(ROOT / "bin" / "controlroom")
PROJECTS = ("birdsong", "lexikon", "mapforge", "kiln", "drift")

# nvidia-smi for the scene: -q -x with the desktop's processes (a 10 GiB card whose driver keeps
# 335 MiB). DIR/gpu_used.txt holds the MiB in use.
SMI = r"""#!/bin/sh
d="$(dirname "$0")/.."
used=$(cat "$d/gpu_used.txt")
case "$*" in
  *-q*) cat <<EOF
<?xml version="1.0" ?>
<nvidia_smi_log><gpu id="00000000:01:00.0">
 <product_name>NVIDIA GeForce RTX 3080</product_name>
 <fb_memory_usage><total>10240 MiB</total><reserved>335 MiB</reserved><used>$used MiB</used></fb_memory_usage>
 <utilization><gpu_util>64 %</gpu_util></utilization>
 <temperature><gpu_temp>66 C</gpu_temp></temperature>
 <gpu_power_readings><average_power_draw>231.40 W</average_power_draw><current_power_limit>320.00 W</current_power_limit></gpu_power_readings>
 <processes>
  <process_info><pid>1</pid><type>G</type><process_name>/usr/bin/kwin_wayland</process_name><used_memory>540 MiB</used_memory></process_info>
  <process_info><pid>1</pid><type>G</type><process_name>/usr/lib/firefox/firefox</process_name><used_memory>720 MiB</used_memory></process_info>
 </processes>
</gpu></nvidia_smi_log>
EOF
  ;;
  *) echo "$used, 10240" ;;
esac
"""

# The machine's memory for the scene (a scratch state reads $CONTROLROOM_MEMINFO): the jobs are
# sleeps, so what they declare must not meet the real machine's load of the moment.
MEMINFO = """MemTotal: 65740000 kB
MemAvailable: 61900000 kB
SwapTotal: 71300000 kB
SwapFree: 68900000 kB
"""


def env_for(d: Path) -> dict:
    return os.environ | {
        "CONTROLROOM_STATE": str(d / "state"), "CONTROLROOM_CONFIG": str(d / "config.json"),
        "CONTROLROOM_MEMINFO": str(d / "meminfo"),
        "PATH": f"{d / 'bin'}:{os.environ['PATH']}", "CONTROLROOM_POLL": "1",
        "CONTROLROOM_IDLE_S": "3600", "CONTROLROOM_GUARD_IDLE_S": "3600"}


def cr(d: Path, *args: str, project: str | None = None, check: bool = True) -> str:
    """One controlroom command in the scene, from the project's directory (so the project is the
    directory's, as for a real caller)."""
    r = subprocess.run([CR, *args], env=env_for(d), cwd=d / "projects" / (project or "birdsong"),
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if check and r.returncode != 0:
        raise SystemExit(f"controlroom {' '.join(args)}: exit {r.returncode}\n{r.stderr}")
    return (r.stdout + r.stderr).strip()


def run_bg(d: Path, project: str, *args: str) -> int:
    """`controlroom run ...` left running (or waiting in the line): its pid, kept for `stop`."""
    log = open(d / "logs" / f"run-{time.time_ns()}.log", "w")
    proc = subprocess.Popen([CR, "run", *args], env=env_for(d), cwd=d / "projects" / project,
                            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True)
    with open(d / "pids", "a") as f:
        f.write(f"{proc.pid}\n")
    return proc.pid


def wait_for(what: str, test, seconds: float = 60) -> None:
    end = time.time() + seconds
    while not test():
        if time.time() > end:
            raise SystemExit(f"seed: gave up waiting for {what}")
        time.sleep(0.5)


def status(d: Path) -> dict:
    return json.loads(cr(d, "status", "--json"))


def start(d: Path, port: int) -> None:
    if d.exists():
        raise SystemExit(f"seed: {d} exists: give a new directory (or `stop` the old scene first)")
    for sub in ("bin", "logs", *(f"projects/{name}" for name in PROJECTS)):
        (d / sub).mkdir(parents=True)
    (d / "bin" / "nvidia-smi").write_text(SMI)
    (d / "bin" / "nvidia-smi").chmod(0o755)
    (d / "gpu_used.txt").write_text("1260\n")
    (d / "meminfo").write_text(MEMINFO)
    (d / "config.json").write_text(json.dumps({
        "port": port, "projects_dirs": [str(d / "projects")]}))
    (d / "pids").touch()

    # 1. queued jobs that finish first: one done, one failed (raises an alert)
    cr(d, "submit", "--agent", "trainer", "--name", "birdsong_v3_ft", "--est-min", "1", "--detach",
       "--", "sh", "-c", "echo step 1800 of 1800; sleep 2")
    cr(d, "submit", "--agent", "eval", "--name", "rag_bench_v2", "--est-min", "1", "--detach",
       "--", "sh", "-c", "echo 'FileNotFoundError: runs/rag_v2/index.faiss' >&2; exit 1",
       project="lexikon")
    wait_for("the first two jobs to end", lambda: len(status(d)["queue"]["recent"]) >= 2, 120)

    # 2. project weights, tiers and holds
    cr(d, "project", "lexikon", "--weight", "2", "--tier", "1")
    cr(d, "project", "drift", "--tier", "-1", "--hold", "waiting on new sensor logs")

    # 3. two GPU renders, then a third GPU job waiting for VRAM
    run_bg(d, "mapforge", "--kind", "render", "--agent", "render", "--name",
           "render-tiles.py canyon", "--", "sleep", "3600")
    run_bg(d, "mapforge", "--kind", "render", "--agent", "render", "--name",
           "render-tiles.py ridge", "--", "sleep", "3600")
    wait_for("both renders to run",
             lambda: sum(j["kind"] == "render" for j in status(d)["broker"]["jobs"]) == 2)
    run_bg(d, "mapforge", "--kind", "render", "--agent", "render", "--name",
           "render-scene.py harbor", "--wait-s", "7200", "--", "sleep", "3600")

    # 4. CPU work: a suite and a second one waiting behind it, small jobs, an outside flock
    run_bg(d, "lexikon", "--kind", "suite", "--agent", "tests", "--name", "pytest tests/ -n 4",
           "--", "sleep", "3600")
    run_bg(d, "birdsong", "--kind", "small", "--agent", "tests", "--name",
           "pytest tests/test_io.py", "--", "sleep", "3600")
    wait_for("the suite and the small job to run",
             lambda: {j["kind"] for j in status(d)["broker"]["jobs"]} >= {"suite", "small"})
    outside = subprocess.Popen(["flock", str(d / "state" / "locks" / "small.1.lock"), "sleep", "3600"],
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, start_new_session=True)
    with open(d / "pids", "a") as f:
        f.write(f"{outside.pid}\n")
    time.sleep(1)
    run_bg(d, "birdsong", "--kind", "suite", "--agent", "tests", "--name", "pytest tests/ -n 4",
           "--wait-s", "7200", "--", "sleep", "3600")
    run_bg(d, "kiln", "--kind", "small", "--agent", "tests", "--name", "pytest -n 1 tests/test_mesh.py",
           "--wait-s", "7200", "--", "sleep", "3600")

    # 5. a reservation with a note, held with no process
    cr(d, "lease", "--ttl-min", "90", "--ram-gib", "6", "--cpus", "1", "--agent", "build",
       "--name", "interactive debug session", "--note",
       "holding 6 GiB RAM for a local debugger session", project="kiln")

    # 6. queued GPU jobs across projects, one bumped, one on hold, one on a held project
    def submit_job(project: str, agent: str, name: str, est: int, *more: str) -> str:
        out = cr(d, "submit", "--agent", agent, "--name", name, "--est-min", str(est), "--detach",
                 *more, "--", "sleep", "600", project=project)
        return out.split()[-1] if out else ""

    submit_job("birdsong", "trainer", "birdsong_v4_ft", 95, "--resumable")
    submit_job("lexikon", "eval", "rag_bench_v3", 90, "--resumable")
    submit_job("mapforge", "render", "terrain_denoise_xl", 90)
    submit_job("lexikon", "eval", "embed_recall_sweep", 60)
    submit_job("birdsong", "trainer", "birdsong_v4_seed2", 120)
    submit_job("birdsong", "trainer", "birdsong_long_context", 150, "--prio", "0")
    submit_job("birdsong", "trainer", "birdsong_spec_ablation", 75)
    submit_job("drift", "eval", "policy_sweep_r2", 60)
    ids = {c["name"]: c["id"] for c in status(d)["queue"]["waiting"]}
    cr(d, "bump", ids["terrain_denoise_xl"])
    cr(d, "hold", ids["birdsong_spec_ablation"])

    # 7. agents' notes
    for project, agent, text in (
            ("birdsong", "trainer", "v4 fine-tune queued with --resumable; seed2 follows"),
            ("lexikon", "eval", "rag_bench_v3 queued in front tier"),
            ("mapforge", "render", "canyon and ridge tiles rendering; harbor waits for VRAM"),
            ("kiln", "build", "holding 6 GiB for local debug session")):
        cr(d, "note", "--agent", agent, text, project=project)

    # 8. the page, as its real sandboxed unit
    print(cr(d, "page", "--no-notify", "--port", str(port)))
    wait_for("the page to listen", lambda: "nothing listens" not in cr(d, "page", "--url", "--port",
                                                                    str(port)), 30)
    (d / "url").write_text(cr(d, "page", "--url", "--port", str(port)) + "\n")
    print(f"seed: the scene stands; the page's link (with its key) is in {d / 'url'}")
    print(cr(d, "status"))


def stop(d: Path) -> None:
    env = env_for(d)
    print(subprocess.run([CR, "page", "--stop"], env=env, capture_output=True, text=True).stdout.strip())
    for line in (d / "pids").read_text().split():
        try:
            os.killpg(int(line), signal.SIGTERM)  # each was started as its own session's leader
        except ProcessLookupError:
            pass
    time.sleep(2)
    sys.path.insert(0, str(ROOT / "src"))
    os.environ.update({k: env[k] for k in ("CONTROLROOM_STATE", "CONTROLROOM_CONFIG")})
    from controlroom import adapters

    tag = f"controlroom-{adapters.scratch_tag()}"
    listed = subprocess.run(["systemctl", "--user", "list-units", "--all", "--plain", "--no-legend",
                             f"{tag}*"], capture_output=True, text=True, check=True).stdout
    for unit in [ln.split()[0] for ln in listed.splitlines() if ln.strip()]:
        subprocess.run(["systemctl", "--user", "stop", unit], check=False)
        subprocess.run(["systemctl", "--user", "reset-failed", unit], check=False,
                       capture_output=True)
        print(f"stopped {unit}")
    left = subprocess.run(["systemctl", "--user", "list-units", "--all", "--plain", "--no-legend",
                           f"{tag}*"], capture_output=True, text=True, check=True).stdout.strip()
    print("seed: nothing of the scene is left" if not left else f"seed: STILL THERE:\n{left}")


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("start", "stop"):
        raise SystemExit(__doc__)
    target = Path(sys.argv[2]).resolve()
    if sys.argv[1] == "start":
        start(target, int(sys.argv[3]) if len(sys.argv) > 3 else 8792)
    else:
        stop(target)
