"""adapters.py's own parts (src/controlroom/adapters.py): the GPU's reading from `nvidia-smi -q -x`
(parsed from a sample in the real one's shape, and read through a stand-in), the unit and scope
names a scratch state keeps apart from the real ones, who holds a flock on a file, and a process's
parent and cgroup. On conftest's scratch state; no test touches the GPU."""

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

from controlroom import adapters as A
from controlroom import config

# The shape of `nvidia-smi -q -x` (driver 615, an RTX 3080), cut to what the reading takes and a
# little around it: a power limit under gpu_ceiling_power_limit too, which is not the one shown.
SAMPLE = """<?xml version="1.0" ?>
<!DOCTYPE nvidia_smi_log SYSTEM "nvsmi_device_v13.dtd">
<nvidia_smi_log>
\t<driver_version>615.78.08</driver_version>
\t<attached_gpus>1</attached_gpus>
\t<gpu id="00000000:05:00.0">
\t\t<product_name>NVIDIA GeForce RTX 3080</product_name>
\t\t<fb_memory_usage>
\t\t\t<total>10240 MiB</total>
\t\t\t<reserved>335 MiB</reserved>
\t\t\t<used>1323 MiB</used>
\t\t\t<free>8582 MiB</free>
\t\t</fb_memory_usage>
\t\t<utilization>
\t\t\t<gpu_util>7 %</gpu_util>
\t\t\t<memory_util>3 %</memory_util>
\t\t</utilization>
\t\t<temperature>
\t\t\t<gpu_temp>39 C</gpu_temp>
\t\t\t<gpu_temp_max>N/A</gpu_temp_max>
\t\t</temperature>
\t\t<gpu_power_readings>
\t\t\t<average_power_draw>14.49 W</average_power_draw>
\t\t\t<instant_power_draw>14.41 W</instant_power_draw>
\t\t\t<gpu_ceiling_power_limit>
\t\t\t\t<current_power_limit>999.00 W</current_power_limit>
\t\t\t</gpu_ceiling_power_limit>
\t\t\t<current_power_limit>370.00 W</current_power_limit>
\t\t</gpu_power_readings>
\t\t<processes>
\t\t\t<process_info>
\t\t\t\t<pid>1501</pid>
\t\t\t\t<type>G</type>
\t\t\t\t<process_name>/usr/lib/Xorg</process_name>
\t\t\t\t<used_memory>4 MiB</used_memory>
\t\t\t</process_info>
\t\t\t<process_info>
\t\t\t\t<pid>2602</pid>
\t\t\t\t<type>G</type>
\t\t\t\t<process_name>/app/chat/Chat --type=gpu-process --user-data-dir=/x y</process_name>
\t\t\t\t<used_memory>110 MiB</used_memory>
\t\t\t</process_info>
\t\t\t<process_info>
\t\t\t\t<pid>3703</pid>
\t\t\t\t<type>C</type>
\t\t\t\t<process_name>./trainer</process_name>
\t\t\t\t<used_memory>N/A</used_memory>
\t\t\t</process_info>
\t\t\t<process_info>
\t\t\t\t<pid>4804</pid>
\t\t\t\t<type>C+G</type>
\t\t\t\t<process_name>GameEditor</process_name>
\t\t\t\t<used_memory>3900 MiB</used_memory>
\t\t\t</process_info>
\t\t</processes>
\t</gpu>
</nvidia_smi_log>
"""

# Stands in for nvidia-smi: the one reading (`-q -x`) prints <tmp>/smi.xml; fails while
# <tmp>/gpu_fail exists; counts its calls in <tmp>/smi_calls.txt.
SMI = """#!/bin/sh
d="$(dirname "$0")/.."
echo x >> "$d/smi_calls.txt"
if [ -e "$d/gpu_fail" ]; then echo "NVIDIA-SMI has failed: a test says so" >&2; exit 9; fi
cat "$d/smi.xml"
"""

READING = {
    "total": 10240 - 335, "used": 1323, "reserved": 335,
    "processes": [
        {"pid": 1501, "mib": 4, "name": "Xorg", "type": "G"},
        {"pid": 2602, "mib": 110, "name": "Chat", "type": "G"},
        {"pid": 3703, "mib": 0, "name": "trainer", "type": "C"},
        {"pid": 4804, "mib": 3900, "name": "GameEditor", "type": "C+G"}],
    "name": "NVIDIA GeForce RTX 3080", "util": 7.0, "temp_c": 39.0, "power_w": 14.49,
    "power_limit_w": 370.0}


@pytest.fixture
def smi(scratch_state) -> Path:
    """SMI over conftest's stand-in, answering with SAMPLE until a test writes another."""
    tmp = scratch_state
    (tmp / "bin" / "nvidia-smi").write_text(SMI)
    (tmp / "smi.xml").write_text(SAMPLE)
    return tmp


def flock_holder(path: Path) -> tuple[subprocess.Popen, int]:
    """`flock path sleep 60` in a session of its own: (flock(1), the sleep it runs, which inherits
    the lock), once the lock is taken."""
    proc = subprocess.Popen(["flock", str(path), "sleep", "60"], start_new_session=True)
    children = Path(f"/proc/{proc.pid}/task/{proc.pid}/children")
    end = time.time() + 10
    while not (A.flocks(path) and children.read_text().split()):
        assert time.time() < end, "flock never took the lock"
        time.sleep(0.02)
    return proc, int(children.read_text().split()[0])


# --- the GPU's reading ---------------------------------------------------------------------------


def test_the_reading_is_parsed_from_nvidia_smis_xml():
    """total is what programs can have: the device's memory less the driver's reservation. A
    process whose memory reads N/A counts 0 (its memory stays in `used`); a name is its program's
    file name, without its arguments."""
    assert A.parse_smi(SAMPLE) == READING


def test_what_the_gpu_does_not_say_is_none():
    text = (SAMPLE.replace("<gpu_util>7 %", "<gpu_util>N/A")
            .replace("<average_power_draw>14.49 W", "<average_power_draw>N/A"))
    got = A.parse_smi(text)
    assert got["util"] is None and got["power_w"] == 14.41  # the instant draw, then
    got = A.parse_smi(text.replace("<instant_power_draw>14.41 W", "<instant_power_draw>N/A")
                      .replace("<reserved>335 MiB</reserved>", ""))
    assert got["power_w"] is None
    assert (got["total"], got["reserved"]) == (10240, 0)  # an older driver says no reservation


@pytest.mark.parametrize("text,says", [
    ("<nvidia_smi_log></nvidia_smi_log>", "no <gpu> in it"),
    ("<nvidia_smi_log><gpu></gpu></nvidia_smi_log>", "no <fb_memory_usage> in it"),
    (SAMPLE.replace("<used>1323 MiB", "<used>N/A"), "not a size in MiB: 'N/A'"),
])
def test_a_reading_with_no_memory_in_it_is_refused(text, says):
    with pytest.raises(ValueError, match=says):
        A.parse_smi(text)


def test_gpu_reading_reads_nvidia_smi(smi):
    got = A.gpu_reading()
    assert time.time() - 5 < got.pop("at") <= time.time()
    assert got == READING


def test_a_gpu_that_cannot_be_read_says_what_failed(smi):
    (smi / "smi.xml").write_text("NVIDIA-SMI couldn't find libnvidia-ml.so library\n")
    got = A.gpu_reading()
    assert got["error"].startswith("nvidia-smi printed no GPU reading (syntax error: line 1")
    assert got["error"].endswith("\"NVIDIA-SMI couldn't find libnvidia-ml.so library\"")
    (smi / "gpu_fail").write_text("1")
    got = A.gpu_reading()
    assert got["error"] == "nvidia-smi failed: exit 9: NVIDIA-SMI has failed: a test says so"
    assert set(got) == {"error", "at"}


def test_a_machine_with_no_gpu_adapter_reads_none(smi):
    (smi / "config.json").write_text(json.dumps({"gpu": {"adapter": "none"}}))
    assert A.gpu_adapter() is None
    assert A.gpu_reading()["error"] == A.NO_ADAPTER
    assert not (smi / "smi_calls.txt").exists()  # nvidia-smi is never run
    (smi / "config.json").write_text(json.dumps({"gpu": {"adapter": "amd"}}))
    with pytest.raises(ValueError, match="gpu.adapter must be nvidia or none, not 'amd'"):
        A.gpu_reading()


# --- unit and scope names ------------------------------------------------------------------------


def test_a_scratch_states_units_never_take_the_real_ones_names(scratch_state, monkeypatch):
    """Unit names are one namespace in the user manager: a test's job 000001 and its page must not
    be the real job 000001 and the real page, nor another test's."""
    tag = A.scratch_tag()
    assert len(tag) == 8 and tag[0] == "s" and tag[-1] == "-" and int(tag[1:7], 16) >= 0
    assert A.scope_unit("000001-x") == f"controlroom-{tag}000001-x.scope"
    assert A.unit("page") == f"controlroom-{tag}page"
    monkeypatch.setenv("CONTROLROOM_STATE", str(scratch_state / "other"))
    assert A.scratch_tag() not in ("", tag)
    monkeypatch.delenv("CONTROLROOM_STATE")  # the user's own state
    assert A.scratch_tag() == ""
    assert A.scope_unit("000001-x") == "controlroom-000001-x.scope"
    assert A.unit("page") == "controlroom-page"
    (scratch_state / "config.json").write_text(json.dumps({"unit_prefix": "cr"}))
    assert A.scope_unit("000001-x") == "cr-000001-x.scope"


# --- flocks --------------------------------------------------------------------------------------


def test_who_holds_a_flock(scratch_state):
    """The process that took it and every live process whose descriptor carries it; the taker is
    still named after it is gone while a child holds the lock; a process waiting for the lock is
    not a holder."""
    path = scratch_state / "x.lock"
    assert A.flocks(path) == []  # no file
    path.touch()
    assert A.flocks(path) == []  # nobody
    taker, child = flock_holder(path)
    assert A.flocks(path) == [{"pid": taker.pid, "holders": sorted([taker.pid, child])}]
    waiter = subprocess.Popen(["flock", str(path), "true"])
    key = f"{os.major(path.stat().st_dev):02x}:{os.minor(path.stat().st_dev):02x}:"
    key += str(path.stat().st_ino)
    end = time.time() + 10
    while not any("->" in line and key in line for line in open("/proc/locks")):
        assert time.time() < end, "the waiter never waited"
        time.sleep(0.02)
    assert A.flocks(path) == [{"pid": taker.pid, "holders": sorted([taker.pid, child])}]
    os.kill(taker.pid, signal.SIGKILL)
    taker.wait()
    assert A.flocks(path) == [{"pid": taker.pid, "holders": [child]}]
    os.kill(child, signal.SIGKILL)
    assert waiter.wait(10) == 0  # it got the lock, ran `true` and let it go
    end = time.time() + 10
    while A.flocks(path):
        assert time.time() < end, "the lock outlived its holders"
        time.sleep(0.02)
    link = scratch_state / "alias.lock"  # a symlink to the lock file names the same lock
    link.symlink_to(path)
    taker, child = flock_holder(link)
    assert A.flocks(path) == A.flocks(link) == [
        {"pid": taker.pid, "holders": sorted([taker.pid, child])}]
    os.killpg(taker.pid, signal.SIGKILL)
    taker.wait()


# --- processes -----------------------------------------------------------------------------------


def test_a_processes_parent_and_cgroup(scratch_state):
    """The parent is read past the process's name, which may hold spaces and parentheses."""
    odd = scratch_state / "a) b 9 ("
    odd.symlink_to("/usr/bin/sleep")
    proc = subprocess.Popen([str(odd), "60"])
    try:
        end = time.time() + 10
        while Path(f"/proc/{proc.pid}/comm").read_text().strip() != "a) b 9 (":
            assert time.time() < end, "the process never ran"
            time.sleep(0.02)
        assert A.pid_parent(proc.pid) == os.getpid()
        assert A.pid_cgroup(proc.pid) == A.pid_cgroup(os.getpid())
    finally:
        proc.kill()
        proc.wait()
    assert A.pid_parent(os.getpid()) == os.getppid()
    assert A.pid_cgroup(os.getpid()) == A.own_cgroup().strip().split("::", 1)[1]
    assert A.pid_parent(proc.pid) is None and A.pid_cgroup(proc.pid) is None  # gone


def test_notify_log_starts_on_a_fresh_line_past_torn_tail(scratch_state, monkeypatch):
    monkeypatch.delenv("CONTROLROOM_NOTIFY", raising=False)
    path = config.state_dir() / "notify.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'{"title": "old"}\n{"title": "torn')
    A.notify("fresh", "body", False, lambda *a, **kw: None)
    assert [r["title"] for r in config.read_jsonl(path)] == ["old", "fresh"]
