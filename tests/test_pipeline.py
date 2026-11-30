"""Model pipelines (pipeline.py): fit on synthetic data, survive what the API will send."""

import numpy as np
import pandas as pd
import pytest

from credit_risk.pipeline import build_pipeline, build_tree_preprocessor

from conftest import FAST_LGBM


def new_applicant_with_unseen_and_missing(X: pd.DataFrame) -> pd.DataFrame:
    """Two rows the model never saw: an unseen category, and missing text + numbers."""
    rows = X.iloc[[10, 11]].copy()
    rows.iloc[0, rows.columns.get_loc("ORGANIZATION_TYPE")] = "Space agency"  # not in training
    rows.iloc[1, rows.columns.get_loc("NAME_EDUCATION_TYPE")] = np.nan
    rows.iloc[1, rows.columns.get_loc("EXT_SOURCE_2")] = np.nan
    return rows


@pytest.fixture(scope="module")
def fitted_lr(model_data, config):
    X, y, groups = model_data
    params = config.model.params["logistic_regression"]
    return build_pipeline("logistic_regression", params, groups, config.seed).fit(X, y)


def test_lr_probabilities_valid(fitted_lr, model_data):
    X, _, _ = model_data
    proba = fitted_lr.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.all((proba >= 0) & (proba <= 1))
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_lr_survives_unseen_category_and_missing_values(fitted_lr, model_data):
    X, _, _ = model_data
    p = fitted_lr.predict_proba(new_applicant_with_unseen_and_missing(X))[:, 1]
    assert p.shape == (2,) and np.all(np.isfinite(p))


def test_lr_learns_the_planted_signal(fitted_lr, model_data):
    """Synthetic TARGET falls with EXT_SOURCE_2, so its coefficient must be negative."""
    names = fitted_lr.named_steps["preprocess"].get_feature_names_out()
    coef = dict(zip(names, fitted_lr.named_steps["model"].coef_[0]))
    assert coef["numeric__EXT_SOURCE_2"] < 0


def test_tree_preprocessor_names_and_unknown_codes(model_data):
    X, _, groups = model_data
    pre = build_tree_preprocessor(groups).fit(X)
    out = pre.transform(new_applicant_with_unseen_and_missing(X))
    # Real feature names, in a fixed order: what LightGBM, SHAP and /explain will report.
    assert list(out.columns) == groups.money + groups.numeric + groups.categorical
    assert out.iloc[0]["ORGANIZATION_TYPE"] == -1      # unseen category
    assert out.iloc[1]["NAME_EDUCATION_TYPE"] == -1    # missing text
    assert np.isnan(out.iloc[1]["EXT_SOURCE_2"])       # numbers keep NaN for LightGBM


def test_seed_from_config_overrides_params(model_data):
    _, _, groups = model_data
    pipe = build_pipeline("logistic_regression", {"max_iter": 100}, groups, seed=123)
    assert pipe.named_steps["model"].random_state == 123


def test_unknown_model_name_raises(model_data):
    _, _, groups = model_data
    with pytest.raises(ValueError, match="unknown model.name"):
        build_pipeline("xgboost", {}, groups, seed=0)


def test_lightgbm_pipeline_fits_and_survives_unseen(model_data, config):
    pytest.importorskip("lightgbm")
    X, y, groups = model_data
    pipe = build_pipeline("lightgbm", FAST_LGBM, groups, config.seed).fit(X, y)
    p = pipe.predict_proba(new_applicant_with_unseen_and_missing(X))[:, 1]
    assert np.all((p > 0) & (p < 1))
    assert list(pipe.named_steps["model"].feature_name_) == groups.money + groups.numeric + groups.categorical


def test_lightgbm_is_reproducible_with_same_seed(model_data, config):
    pytest.importorskip("lightgbm")
    X, y, groups = model_data
    params = {**FAST_LGBM, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8}
    p1 = build_pipeline("lightgbm", params, groups, seed=7).fit(X, y).predict_proba(X)[:, 1]
    p2 = build_pipeline("lightgbm", params, groups, seed=7).fit(X, y).predict_proba(X)[:, 1]
    np.testing.assert_array_equal(p1, p2)
