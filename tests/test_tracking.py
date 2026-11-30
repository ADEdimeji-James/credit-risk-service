"""git_commit (tracking.py): runs from uncommitted code are marked "-dirty"."""

import shutil
import subprocess

import pytest

from credit_risk.tracking import git_commit

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
                   cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A throwaway repository: <tmp>/configs/base.yaml committed once."""
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))  # never find an outer repo
    (tmp_path / "configs").mkdir()
    config_path = tmp_path / "configs" / "base.yaml"
    config_path.write_text("seed: 1\n", encoding="utf-8")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "init")
    return config_path


def test_clean_tree_gives_plain_hash(repo):
    commit = git_commit(repo)
    assert len(commit) >= 7 and not commit.endswith("-dirty")


def test_modified_tracked_file_marks_dirty(repo):
    repo.write_text("seed: 2\n", encoding="utf-8")
    assert git_commit(repo).endswith("-dirty")


def test_untracked_file_does_not_mark_dirty(repo):
    (repo.parent.parent / "report.csv").write_text("a\n", encoding="utf-8")
    assert not git_commit(repo).endswith("-dirty")


def test_not_a_repository(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    (tmp_path / "configs").mkdir()
    assert git_commit(tmp_path / "configs" / "base.yaml") == "unknown"
