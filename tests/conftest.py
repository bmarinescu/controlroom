"""Pytest setup: every test runs on a scratch state of its own, and nothing a test does can reach
the user's state, config, GPU or desktop. These fixtures are autouse, so a new test cannot forget
them:
  * CONTROLROOM_STATE is <tmp>/state: a scratch state (config.scratch()), so only there do the test
    variables count, and no notification is ever sent. XDG_STATE_HOME and XDG_CONFIG_HOME point
    into <tmp> too, so even a test that drops CONTROLROOM_STATE (to see the real state's rules)
    has a "default" state under <tmp>, never the user's.
  * CONTROLROOM_CONFIG is <tmp>/config.json, absent until a test writes one: the user's own config
    never leaks into a test.
  * A stand-in nvidia-smi comes first on PATH, for this process and the units it starts (they get
    PATH on a scratch state). It answers the one reading (adapters.gpu_reading's `-q -x`) in the
    real XML's shape, with <tmp>/gpu.txt's numbers ("used, total" in MiB; 300 of 10240 without
    it), whose processes are <tmp>/gpu_procs.txt's lines ("pid mib name type") and whose driver
    keeps <tmp>/gpu_reserved.txt's MiB (none without it). It fails while <tmp>/gpu_fail exists,
    and counts its calls in <tmp>/smi_calls.txt.
  * CONTROLROOM_NOTIFY is a recorder: each notification is a line of <tmp>/notified.txt.
  * CONTROLROOM_MEMINFO is a stand-in /proc/meminfo with plenty free, which a test may rewrite.
  * Every CONTROLROOM_* variable of the caller's shell is dropped first, and BROKER_LEASE and
    GPUJOB_ID with them (pytest run inside a brokered job or a card must not look nested).
  * At the end every process that carries the test's CONTROLROOM_STATE (dispatchers, guards,
    wrappers, jobs, submitters) is killed, whatever the test left; and at the end of the session
    the tests' slices are stopped (no_slice_left)."""

import contextlib
import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

from controlroom import adapters as A

# The slices the tests' real scopes run in: a scratch state's own (the queue's jobs), and the one
# tests/test_broker.py names for its test_real_ ones (CONTROLROOM_SLICE).
TEST_SLICES = (A.SCRATCH_SLICE, "controlroomtest.slice")

FAKE_SMI = """#!/bin/sh
d="$(dirname "$0")/.."
echo x >> "$d/smi_calls.txt"
if [ -e "$d/gpu_fail" ]; then echo "NVIDIA-SMI has failed: a test says so" >&2; exit 9; fi
mem=$(cat "$d/gpu.txt" 2>/dev/null || echo "300, 10240")
used=${mem%%,*}
total=${mem##*, }
kept=$(cat "$d/gpu_reserved.txt" 2>/dev/null || echo 0)
printf '<?xml version="1.0" ?>\\n<nvidia_smi_log><gpu id="00000000:01:00.0">'
printf '<product_name>Stand-in GPU</product_name><fb_memory_usage><total>%s MiB</total>' "$total"
printf '<reserved>%s MiB</reserved><used>%s MiB</used><free>0 MiB</free></fb_memory_usage>' \\
  "$kept" "$used"
printf '<processes>\\n'
if [ -e "$d/gpu_procs.txt" ]; then
  while read -r pid mib name type; do
    printf '<process_info><pid>%s</pid><type>%s</type><process_name>%s</process_name>' \\
      "$pid" "$type" "$name"
    printf '<used_memory>%s MiB</used_memory></process_info>\\n' "$mib"
  done < "$d/gpu_procs.txt"
fi
printf '</processes></gpu></nvidia_smi_log>\\n'
"""
NOTIFY = """#!/bin/sh
printf '%s\\n' "$*" >> "$(dirname "$0")/../notified.txt"
"""
MEMINFO = """MemTotal: 65000000 kB
MemAvailable: 60000000 kB
SwapTotal: 70000000 kB
SwapFree: 70000000 kB
"""


def kill_all(state: Path) -> None:
    """SIGKILL every process (but this one) whose environment names `state` as its
    CONTROLROOM_STATE, until none is left."""
    mark = f"CONTROLROOM_STATE={state}".encode()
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
            return
        for pid in hit:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        time.sleep(0.05)


@pytest.fixture(scope="session", autouse=True)
def no_slice_left():
    """At the end of the session the tests' slices go, with any property a test set on one; but
    not one a scope still runs in, which is another session's (two sessions may run at once)."""
    yield
    for name in TEST_SLICES:
        cg = A.manager_cgroup() / name
        if cg.is_dir() and any(d.is_dir() for d in cg.iterdir()):
            continue
        for verb in ("stop", "revert"):  # a slice not loaded: nothing to do, and that is fine
            subprocess.run(["systemctl", "--user", verb, name], capture_output=True, check=False)


@pytest.fixture(autouse=True)
def scratch_state(tmp_path, monkeypatch):
    """The guarantees above, for one test. Yields <tmp>."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, text in (("nvidia-smi", FAKE_SMI), ("notify", NOTIFY)):
        (bindir / name).write_text(text)
        (bindir / name).chmod(0o755)
    (tmp_path / "meminfo").write_text(MEMINFO)
    for key in [k for k in os.environ if k.startswith("CONTROLROOM_")]:
        monkeypatch.delenv(key)
    for key in ("BROKER_LEASE", "GPUJOB_ID"):
        monkeypatch.delenv(key, raising=False)
    state = tmp_path / "state"
    for key, value in {
            "XDG_STATE_HOME": str(tmp_path / "xdg-state"),
            "XDG_CONFIG_HOME": str(tmp_path / "xdg-config"),
            "CONTROLROOM_STATE": str(state), "CONTROLROOM_CONFIG": str(tmp_path / "config.json"),
            "CONTROLROOM_NOTIFY": str(bindir / "notify"),
            "CONTROLROOM_MEMINFO": str(tmp_path / "meminfo"),
            "PATH": f"{bindir}:{os.environ['PATH']}"}.items():
        monkeypatch.setenv(key, value)
    yield tmp_path
    kill_all(state)
