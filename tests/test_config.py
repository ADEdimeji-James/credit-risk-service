"""Config loading: the real file loads, and typos or bad values fail BEFORE any data is read."""

from pathlib import Path

import pytest
import yaml

from credit_risk.config import ConfigError, apply_overrides, load_config

from conftest import BASE_CONFIG


@pytest.fixture
def raw_config() -> dict:
    """configs/base.yaml as a plain dict, so each test can break one thing."""
    return yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))


def write_config(tmp_path: Path, raw: dict) -> Path:
    """Write to <tmp>/configs/test.yaml, so <tmp> becomes the project root."""
    path = tmp_path / "configs" / "test.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_base_config_loads(config):
    assert config.model.name == "lightgbm"
    assert config.costs.threshold == pytest.approx(125_000 / 475_000)  # p* = 0.2632
    assert config.model.active_params["subsample_freq"] == 1


def test_relative_paths_resolve_against_project_root(tmp_path, raw_config):
    config = load_config(write_config(tmp_path, raw_config))
    assert config.paths.raw_dir == (tmp_path / "data" / "raw").resolve()
    assert config.mlflow.tracking_uri.startswith("sqlite:///")


@pytest.mark.parametrize(
    "section, key",
    [
        (None, "sede"),              # typo at the top level
        ("split", "cv_fold"),        # typo inside a section
        ("costs", "c_fn_typo"),
    ],
)
def test_unknown_key_rejected(tmp_path, raw_config, section, key):
    target = raw_config if section is None else raw_config[section]
    target[key] = 1
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(write_config(tmp_path, raw_config))


def test_missing_key_rejected(tmp_path, raw_config):
    del raw_config["costs"]["c_fp"]
    with pytest.raises(ConfigError, match="missing key"):
        load_config(write_config(tmp_path, raw_config))


@pytest.mark.parametrize(
    "section, key, value, message",
    [
        ("split", "cv_folds", "five", "expected an integer"),
        ("split", "cv_folds", True, "expected an integer"),      # bool is an int in Python; rejected on purpose
        ("split", "cv_folds", 1, "cv_folds must be >= 2"),
        ("split", "holdout_size", 1.5, "holdout_size must be in"),
        ("costs", "c_fn", -1, "must be positive"),
        ("bureau", "enabled", "yes", "expected true/false"),
        ("policy", "method", "platt", "policy.method must be one of"),
        ("calibration", "methods", ["platt"], "unknown"),
        ("model", "name", "xgboost", "has no block under model.params"),
    ],
)
def test_bad_value_rejected(tmp_path, raw_config, section, key, value, message):
    raw_config[section][key] = value
    with pytest.raises(ConfigError, match=message):
        load_config(write_config(tmp_path, raw_config))


def test_config_is_read_only(config):
    with pytest.raises(AttributeError):  # frozen dataclass
        config.split.cv_folds = 3


# --------------------------------------------------------------------------------------
# --set overrides
# --------------------------------------------------------------------------------------
def test_override_changes_value_with_yaml_types():
    config = load_config(BASE_CONFIG, ["split.cv_folds=3", "bureau.enabled=false"])
    assert config.split.cv_folds == 3 and isinstance(config.split.cv_folds, int)
    assert config.bureau.enabled is False


def test_override_inside_model_params_may_add_a_key():
    config = load_config(BASE_CONFIG, ["model.params.lightgbm.max_depth=6"])
    assert config.model.active_params["max_depth"] == 6


@pytest.mark.parametrize(
    "override, message",
    [
        ("split.cv_fold=3", "unknown key"),      # typo must not silently add a setting
        ("splits.cv_folds=3", "no section"),
        ("split.cv_folds", "must look like"),     # no "="
    ],
)
def test_bad_override_rejected(raw_config, override, message):
    with pytest.raises(ConfigError, match=message):
        apply_overrides(raw_config, [override])


def test_override_value_is_still_validated():
    with pytest.raises(ConfigError, match="cv_folds must be >= 2"):
        load_config(BASE_CONFIG, ["split.cv_folds=1"])


def test_missing_file_rejected(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")
