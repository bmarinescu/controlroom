"""The config file (src/controlroom/config.py, load): DEFAULTS with the file's keys over them, one
level deep for the settings made of settings (gpu, notify, remote), and a key DEFAULTS lacks, at
either level, refused: a typo must not pass for a setting. On conftest's scratch state, whose
CONTROLROOM_CONFIG each test points at a file of its own."""

import json

import pytest

from controlroom import config


@pytest.fixture
def write(scratch_state, monkeypatch):
    """write(name, data): data as the config file <tmp>/<name>.json, which load() reads from
    now on. Returns its path."""

    def put(name: str, data) -> str:
        path = scratch_state / f"{name}.json"
        path.write_text(json.dumps(data))
        monkeypatch.setenv("CONTROLROOM_CONFIG", str(path))
        return str(path)

    return put


def test_nested_settings_are_merged_one_level_deep(write):
    write("partial", {"gpu": {"adapter": "none"}, "notify": {"app_name": "box"},
                      "remote": {"hold_hook": "pkg.mod:hold"}, "disks": ["/", "/data"]})
    cfg = config.load()
    assert cfg["gpu"] == {"adapter": "none", "oom_marks": config.DEFAULTS["gpu"]["oom_marks"]}
    assert cfg["notify"] == {"adapter": "notify-send", "app_name": "box"}
    assert cfg["remote"] == {"pythonpath": [], "hold_hook": "pkg.mod:hold"}
    assert cfg["disks"] == ["/", "/data"] and cfg["port"] == 8770
    assert config.DEFAULTS["gpu"]["adapter"] == "nvidia"  # the defaults stay as they were


@pytest.mark.parametrize(("data", "unknown"), [
    ({"gpu": {"oom_mark": ["CUDA out of memory"]}}, "gpu.oom_mark"),
    ({"notify": {"adapter": "none", "app": "box"}}, "notify.app"),
    ({"remote": {"python_path": ["~/x/src"]}}, "remote.python_path"),
    ({"gpus": {}, "gpu": {"oom_mark": [], "adaptor": "none"}, "notify": {"urgent": True}},
     "gpus, gpu.adaptor, gpu.oom_mark, notify.urgent"),
])
def test_an_unknown_key_is_refused_at_either_level(write, data, unknown):
    path = write("typo", data)
    with pytest.raises(ValueError) as e:
        config.load()
    assert str(e.value) == f"{path}: no such setting: {unknown}"


@pytest.mark.parametrize("key", config.NESTED)
@pytest.mark.parametrize("value", ["none", None, [], 1])
def test_a_nested_setting_that_is_not_an_object_is_refused(write, key, value):
    path = write("flat", {key: value})
    with pytest.raises(ValueError) as e:
        config.load()
    assert str(e.value) == f"{path}: {key}: not a JSON object"


def test_a_file_that_is_not_an_object_is_refused(write):
    path = write("list", ["gpu"])
    with pytest.raises(ValueError) as e:
        config.load()
    assert str(e.value) == f"{path}: not a JSON object"


@pytest.mark.parametrize(("row", "unknown"), [
    ({"exclusive": True}, "exclusive"), ({"window": False}, "window"),
    ({"vram": 6000, "gpu": True, "window": True, "exclusive": True}, "exclusive, window")])
def test_a_kind_naming_exclusive_or_window_is_refused(write, row, unknown):
    """A GPU job runs beside others when its VRAM fits, and needs no window: neither field is a
    kind's any more, on a kind of the table or one of the config's own."""
    for name in ("render", "sim"):
        path = write(name, {"kinds": {name: row}})
        with pytest.raises(ValueError) as e:
            config.kinds()
        assert str(e.value) == f"{path}: kind {name}: no such field: {unknown}"


def test_the_kinds_have_no_window_and_a_card_is_a_plain_gpu_kind(write):
    write("empty", {})
    rows = config.kinds()
    assert "window" not in rows and not {"exclusive", "window"} & set(rows["card"])
    assert (rows["card"]["gpu"], rows["card"]["vram"]) == (True, 7000)
    assert (rows["render"]["gpu"], rows["render"]["vram"]) == (True, 3900)


def test_jsonl_helpers_survive_damage_and_start_fresh_lines(tmp_path):
    path = tmp_path / "rows.jsonl"
    assert config.read_jsonl(path) == []

    path.write_bytes(
        b'{"id": "a"}\n'
        + b"\0" * 317 + b"\n"
        + b"\0" * 317 + b'{"id": "after_nul"}\n'
        + b'{"id": "before_nul"}' + b"\0" * 40 + b"\n"
        + b'{"id": "torn\n'
        + b"\xff\xfe not json\n"
        + b"123\nnull\ntrue\n\"str\"\n[1, 2]\n"
        + b"\n   \t\n"
        + b"\0" * 317
    )
    assert [r["id"] for r in config.read_jsonl(path)] == ["a", "after_nul", "before_nul"]

    # Appending after a torn last line (no newline) or NUL tail starts on a fresh line so the
    # damaged tail cannot swallow the next good row.
    torn = tmp_path / "torn.jsonl"
    torn.write_bytes(b'{"id": "ok1"}\n{"id": "half')
    config.append_jsonl(torn, {"id": "ok2"})
    assert [r["id"] for r in config.read_jsonl(torn)] == ["ok1", "ok2"]

    nul_tail = tmp_path / "nul_tail.jsonl"
    nul_tail.write_bytes(b'{"id": "ok1"}\n' + b"\0" * 100)
    config.append_jsonl(nul_tail, {"id": "ok2"})
    assert nul_tail.read_bytes().endswith(b'\n{"id": "ok2"}\n')
    assert [r["id"] for r in config.read_jsonl(nul_tail)] == ["ok1", "ok2"]

    fresh = tmp_path / "fresh.jsonl"
    config.append_jsonl(fresh)
    assert not fresh.exists()
    config.append_jsonl(fresh, {"id": "first"})
    config.append_jsonl(fresh, {"id": "second"})
    assert fresh.read_text() == '{"id": "first"}\n{"id": "second"}\n'
