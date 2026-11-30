"""Reason codes (explain.py): what /explain will return."""

import numpy as np
import pandas as pd
import pytest

from credit_risk.explain import reason_codes, shap_contributions
from credit_risk.pipeline import build_pipeline

from conftest import FAST_LGBM


def test_reason_codes_largest_upward_pushes_first():
    contrib = pd.DataFrame({
        "EXT_SOURCE_2": [0.30, -0.40],
        "AMT_ANNUITY": [-0.10, -0.05],
        "CREDIT_TO_GOODS": [0.50, -0.20],
        "YEARS_EMPLOYED": [0.05, -0.01],
        "base_value": [5.0, 5.0],   # positive on purpose: it is not a feature, never a reason
    })
    codes = reason_codes(contrib, top_k=2)
    assert codes[0] == [("CREDIT_TO_GOODS", 0.50), ("EXT_SOURCE_2", 0.30)]   # top_k respected
    assert codes[1] == []   # nothing pushed risk up: no reasons, not the "least negative" ones


def test_reason_codes_fewer_positive_than_top_k():
    contrib = pd.DataFrame({"a": [0.2], "b": [-0.3], "base_value": [-2.0]})
    assert reason_codes(contrib, top_k=5) == [[("a", 0.2)]]


def test_contributions_add_up_to_raw_score(model_data, config):
    """TreeSHAP additivity on a tiny LightGBM: features + base_value = raw log-odds score."""
    pytest.importorskip("lightgbm")
    X, y, groups = model_data
    pipe = build_pipeline("lightgbm", FAST_LGBM, groups, config.seed).fit(X, y)
    X_few = X.iloc[:25]

    contrib = shap_contributions(pipe, X_few)

    assert list(contrib.columns) == [*groups.money, *groups.numeric, *groups.categorical, "base_value"]
    assert contrib.index.equals(X_few.index)
    X_model = pipe.named_steps["preprocess"].transform(X_few)
    raw = pipe.named_steps["model"].predict(X_model, raw_score=True)
    np.testing.assert_allclose(contrib.sum(axis=1).to_numpy(), raw, atol=1e-6)
    # And the raw score maps to the model's probability through the sigmoid.
    np.testing.assert_allclose(1 / (1 + np.exp(-raw)), pipe.predict_proba(X_few)[:, 1], atol=1e-9)
