"""A working directory's project (src/controlroom/projects.py, project_of): the config's `paths`,
else a git worktree's main checkout, else the first directory below `projects_dirs`, else
"other". On real git repos and worktrees under <tmp>, with conftest's scratch config."""

import json
import subprocess

import pytest

from controlroom import projects


def git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env={"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null",
                        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
                        "PATH": "/usr/bin:/bin"})


@pytest.fixture
def home(tmp_path, monkeypatch):
    """<tmp>/home with Projects/birdsong (a repo with one commit), Projects/kiln-engine (a repo
    the config maps to "kiln") and the config naming them; returns the home directory."""
    h = tmp_path / "home"
    for name in ("birdsong", "kiln-engine"):
        repo = h / "Projects" / name
        (repo / "src").mkdir(parents=True)
        git("init", "-q", "-b", "main", cwd=repo)
        git("commit", "-q", "--allow-empty", "-m", "first", cwd=repo)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({
        "projects_dirs": [str(h / "Projects")],
        "projects": {"kiln": {"paths": [str(h / "Projects" / "kiln-engine")]}}}))
    monkeypatch.setenv("CONTROLROOM_CONFIG", str(cfg))
    return h


def worktree(home, repo, name):
    wt = home / "worktrees" / repo / name
    wt.parent.mkdir(parents=True, exist_ok=True)
    git("worktree", "add", "-q", "-b", name, str(wt), cwd=home / "Projects" / repo)
    return wt


def test_a_main_checkout_and_its_subdirectories_are_its_projects(home):
    assert projects.project_of(str(home / "Projects" / "birdsong")) == "birdsong"
    assert projects.project_of(str(home / "Projects" / "birdsong" / "src")) == "birdsong"
    assert projects.project_of(str(home / "Projects" / "kiln-engine")) == "kiln"


def test_a_linked_worktree_is_its_main_checkouts_project(home):
    wt = worktree(home, "birdsong", "feat1")
    (wt / "src").mkdir(exist_ok=True)
    assert projects.project_of(str(wt)) == "birdsong"
    assert projects.project_of(str(wt / "src")) == "birdsong"


def test_a_worktree_takes_the_config_name_of_its_main_checkout(home):
    assert projects.project_of(str(worktree(home, "kiln-engine", "fix1"))) == "kiln"


def test_a_worktree_inside_projects_dirs_is_still_its_main_checkouts_project(home):
    wt = home / "Projects" / "birdsong-wt"
    git("worktree", "add", "-q", "-b", "wt", str(wt), cwd=home / "Projects" / "birdsong")
    assert projects.project_of(str(wt)) == "birdsong"


def test_a_config_path_on_the_worktree_itself_wins(home, monkeypatch, tmp_path):
    wt = worktree(home, "birdsong", "side")
    cfg = json.loads((tmp_path / "cfg.json").read_text())
    cfg["projects"]["sideline"] = {"paths": [str(wt)]}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    assert projects.project_of(str(wt)) == "sideline"


def test_a_worktree_of_a_repo_outside_every_project_is_other(home):
    repo = home / "scratch"
    repo.mkdir()
    git("init", "-q", "-b", "main", cwd=repo)
    git("commit", "-q", "--allow-empty", "-m", "first", cwd=repo)
    wt = home / "worktrees" / "scratch" / "a"
    wt.parent.mkdir(parents=True)
    git("worktree", "add", "-q", "-b", "a", str(wt), cwd=repo)
    assert projects.project_of(str(wt)) == projects.OTHER


@pytest.mark.parametrize("dotgit", ["gitdir: ../.git/modules/sub\n", "", "not a gitdir line\n"])
def test_a_dotgit_file_that_is_no_worktrees_falls_through(home, dotgit):
    d = home / "worktrees" / "odd"
    d.mkdir(parents=True)
    (d / ".git").write_text(dotgit)
    assert projects.main_checkout(d) is None
    assert projects.project_of(str(d)) == projects.OTHER


def test_outside_every_repo_and_directory_is_other(home):
    (home / "elsewhere").mkdir()
    assert projects.project_of(str(home / "elsewhere")) == projects.OTHER


def test_a_path_pattern_folds_every_matching_directory_into_one_project(home, tmp_path):
    for name in ("mapforge", "mapforge-fix-host", "mapforge-perf3"):
        (home / "Projects" / name / "src").mkdir(parents=True)
    cfg = json.loads((tmp_path / "cfg.json").read_text())
    cfg["projects"]["mapforge"] = {"paths": [str(home / "Projects" / "mapforge"),
                                             str(home / "Projects" / "mapforge-*")]}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    assert projects.project_of(str(home / "Projects" / "mapforge")) == "mapforge"
    assert projects.project_of(str(home / "Projects" / "mapforge-fix-host")) == "mapforge"
    assert projects.project_of(str(home / "Projects" / "mapforge-perf3" / "src")) == "mapforge"
    assert projects.project_of(str(home / "Projects" / "birdsong")) == "birdsong"  # no match: as before


def test_no_project_is_grey_past_the_last_free_slot(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"projects_dirs": [], "projects": {}}))
    monkeypatch.setenv("CONTROLROOM_CONFIG", str(cfg))
    from controlroom import config
    p = config.Paths(tmp_path / "state")
    got = [projects.ensure(p, f"p{n}")["color"] for n in range(projects.SLOTS + 3)]
    assert got[:projects.SLOTS] == list(range(1, projects.SLOTS + 1))  # in order, hatched after
    assert got[projects.SLOTS:] == [1, 2, 3]  # then the least shared slots, never 0
    with pytest.raises(projects.Refused, match="1 to 16"):
        projects.change(p, "p0", by="t", color=0)
