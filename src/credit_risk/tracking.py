"""Run traceability: which code produced a run, and where MLflow stores it.

Kept separate from train.py so that modules the API imports (policy.py, explain.py) do
not pull in MLflow. MLflow is a training-only dependency (the `train` extra); the API image
installs only the runtime dependencies. mlflow is therefore imported inside setup_mlflow(),
not at the top of this module.
"""

import subprocess
from pathlib import Path

from credit_risk.config import Config, project_root_for


def _git(args: list[str], cwd: Path) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True)
    return out.stdout.strip()


def git_commit(config_path: str | Path) -> str:
    """Short hash of the current commit, with "-dirty" if tracked files have uncommitted changes.

    Without the marker, a run made from edited-but-uncommitted code is tagged with the hash of
    the last commit, which did NOT produce it. "-dirty" says: this run cannot be reproduced
    from the commit alone.

    Untracked files (e.g. reports/, new notebooks) do not count as dirty: they are outputs or
    scratch, not code the run executed. A new, never-committed module that the run imports
    would be missed, but `git add` before running fixes that, and counting untracked files
    would mark almost every run dirty, which makes the flag useless.
    """
    root = project_root_for(Path(config_path))
    try:
        commit = _git(["rev-parse", "--short", "HEAD"], root)
        changes = _git(["status", "--porcelain", "--untracked-files=no"], root)
    except (OSError, subprocess.CalledProcessError):
        return "unknown"  # git not installed, or not a repository
    return f"{commit}-dirty" if changes else commit


def setup_mlflow(config: Config) -> None:
    """Point MLflow at the project's SQLite database and experiment."""
    import mlflow  # train extra; imported here so the API never needs it

    mlflow.set_tracking_uri(config.mlflow.tracking_uri)
    name = config.mlflow.experiment_name
    if mlflow.get_experiment_by_name(name) is None:
        # Pin the artifact folder to the project root (otherwise it depends on the cwd).
        config.mlflow.artifact_dir.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(name, artifact_location=config.mlflow.artifact_dir.as_uri())
    mlflow.set_experiment(name)
