"""Request -> feature frame: the training-serving skew guard. No LightGBM needed."""

import json

import numpy as np
import pandas as pd
import pytest

from conftest import REPO_ROOT
from credit_risk.api.schemas import CATEGORICAL_FIELDS, BureauSummary, ScoringRequest
from credit_risk.bureau import add_bureau_features, aggregate_bureau
from credit_risk.predict import MISSING, _display_value, requests_to_frame, serving_columns
from payloads import random_requests, valid_request

ENGINEERED = ["EMPLOYED_PLACEHOLDER", "YEARS_EMPLOYED", "HAS_HOUSING_DATA", "CREDIT_TO_INCOME",
              "ANNUITY_TO_INCOME", "CREDIT_TO_GOODS", "HAS_BUREAU_RECORD", "BUREAU_DEBT_TO_INCOME",
              "BUREAU_ACTIVE_DEBT_TO_CREDIT"]


def frame_for(*bodies: dict) -> pd.DataFrame:
    return requests_to_frame([ScoringRequest.model_validate(b) for b in bodies], serving_columns())


def test_serving_columns_are_the_104_model_inputs():
    cols = serving_columns()
    assert len(cols) == len(set(cols)) == 104
    assert set(ENGINEERED) <= set(cols)
    assert not {"DAYS_EMPLOYED", "AMT_GOODS_PRICE", "SK_ID_CURR"} & set(cols)


def test_serving_columns_match_the_real_model_when_present():
    """Runs on the dev machine (models/ exists); skipped in CI, where there is no model."""
    path = REPO_ROOT / "models" / "model_metadata.json"
    if not path.is_file():
        pytest.skip("real model not available")
    meta = json.loads(path.read_text(encoding="utf-8"))
    assert set(serving_columns()) == set(meta["input_columns"])
    assert set(CATEGORICAL_FIELDS) == set(meta["column_groups"]["categorical"])


def test_no_bureau_record_matches_training_convention():
    row = frame_for(valid_request(with_bureau=False)).iloc[0]
    assert row["HAS_BUREAU_RECORD"] == 0
    assert row["BUREAU_N_CREDITS"] == 0 and row["BUREAU_N_ACTIVE"] == 0  # counts: 0
    for col in ["BUREAU_ACTIVE_DEBT_SUM", "BUREAU_DAYS_SINCE_LAST_CREDIT",
                "BUREAU_ACTIVE_DEBT_TO_CREDIT", "BUREAU_DEBT_TO_INCOME"]:
        assert np.isnan(row[col]), col  # amounts: unknown, not zero


def test_bureau_columns_equal_the_training_path(bureau_hand):
    """Same applicants through training's join and through the API: identical columns.

    Applicants 1, 2, 5 have records (5: no active credit -> NaN ratio); 3 and 4 have none
    (3 only had rows dated after the application).
    """
    agg = aggregate_bureau(bureau_hand)
    ids, incomes = [1, 2, 3, 4, 5], [100_000.0, 250_000.0, 80_000.0, 120_000.0, 60_000.0]
    train_apps = pd.DataFrame({"SK_ID_CURR": ids, "AMT_INCOME_TOTAL": incomes})
    train_frame = add_bureau_features(train_apps, agg, "SK_ID_CURR")

    bodies = []
    for i, income in zip(ids, incomes):
        body = valid_request()
        body["application"]["AMT_INCOME_TOTAL"] = income
        body["bureau"] = (
            {k: agg.loc[i, k].item() for k in BureauSummary.model_fields} if i in agg.index else None
        )
        bodies.append(body)
    served = frame_for(*bodies)

    bureau_cols = [c for c in served.columns if c.startswith("BUREAU_")] + ["HAS_BUREAU_RECORD"]
    pd.testing.assert_frame_equal(
        served[bureau_cols].reset_index(drop=True),
        train_frame[bureau_cols].reset_index(drop=True),
        check_dtype=False,
    )


def test_debt_to_credit_is_nan_when_no_active_credit():
    body = valid_request()
    body["bureau"].update(BUREAU_N_ACTIVE=0, BUREAU_ACTIVE_CREDIT_SUM=0.0, BUREAU_ACTIVE_DEBT_SUM=0.0)
    assert np.isnan(frame_for(body).iloc[0]["BUREAU_ACTIVE_DEBT_TO_CREDIT"])


def test_employment_placeholder_and_ratios():
    body = valid_request()
    body["application"]["DAYS_EMPLOYED"] = 365243
    row = frame_for(body).iloc[0]
    assert row["EMPLOYED_PLACEHOLDER"] == 1 and np.isnan(row["YEARS_EMPLOYED"])
    assert row["CREDIT_TO_GOODS"] == pytest.approx(500_000 / 450_000)


def test_all_null_columns_keep_training_dtypes():
    """One request with nulls: pandas would infer 'object'; the server must not."""
    X = frame_for(valid_request())
    assert X["EXT_SOURCE_1"].dtype == "float64" and np.isnan(X["EXT_SOURCE_1"].iloc[0])
    assert X["FONDKAPREMONT_MODE"].isna().all()
    assert set(X.select_dtypes(exclude="number").columns) == set(CATEGORICAL_FIELDS)


def test_many_requests_in_one_frame():
    bodies, _ = random_requests(50, seed=3)
    X = frame_for(*bodies)
    assert X.shape == (50, 104)
    assert X["HAS_BUREAU_RECORD"].between(0, 1).all()


def test_display_value():
    assert _display_value(np.nan, None) == MISSING
    assert _display_value(None, {"A"}) == MISSING
    assert _display_value("A", {"A"}) == "A"
    assert _display_value("Z", {"A"}) == "Z (unseen in training)"
    assert _display_value(np.int8(1), None) == 1.0
