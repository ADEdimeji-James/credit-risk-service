"""Shared pytest fixtures: SYNTHETIC data only.

The Home Credit licence forbids redistributing the data, so no test reads data/. Every
frame here is generated from a seeded random generator, with a few hand-placed rows for
the edge cases the code must survive (placeholder employment, zero denominators, missing
values, future-dated bureau rows, applicants with no bureau record).

How pytest uses this file: any test that names a fixture as an argument, e.g.
``def test_x(applications):``, receives the fixture's return value. conftest.py is found
automatically; tests never import it.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from credit_risk.bureau import BUREAU_DTYPES, add_bureau_features, aggregate_bureau
from credit_risk.config import CostsConfig, load_config
from credit_risk.features import (
    EMPLOYED_PLACEHOLDER_DAYS,
    add_features,
    resolve_column_groups,
    select_model_inputs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = REPO_ROOT / "configs" / "base.yaml"

HOUSING_BASES = [
    "APARTMENTS", "BASEMENTAREA", "YEARS_BEGINEXPLUATATION", "YEARS_BUILD", "COMMONAREA",
    "ELEVATORS", "ENTRANCES", "FLOORSMAX", "FLOORSMIN", "LANDAREA", "LIVINGAPARTMENTS",
    "LIVINGAREA", "NONLIVINGAPARTMENTS", "NONLIVINGAREA",
]
HOUSING_COLS = [f"{b}{s}" for b in HOUSING_BASES for s in ("_AVG", "_MODE", "_MEDI")]

# Small and fast LightGBM settings: tests check behaviour, not model quality.
FAST_LGBM = {"n_estimators": 20, "learning_rate": 0.1, "num_leaves": 7,
             "min_child_samples": 10, "verbose": -1}

# Row positions of the hand-placed edge cases in make_applications().
ROW_PLACEHOLDER = 0      # DAYS_EMPLOYED = 365243 ("not employed")
ROW_ZERO_INCOME = 1      # AMT_INCOME_TOTAL = 0 -> income ratios must be NaN, not inf
ROW_NO_GOODS_PRICE = 2   # AMT_GOODS_PRICE missing -> CREDIT_TO_GOODS NaN
ROW_NO_HOUSING = 3       # every housing column missing -> HAS_HOUSING_DATA = 0
ROW_MISSING_TEXT = 4     # missing categorical values


def make_applications(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Synthetic application_train rows with every column the code touches.

    TARGET depends on EXT_SOURCE_2 (as in the real data), so a model has something to learn.
    """
    rng = np.random.default_rng(seed)
    income = rng.lognormal(11.8, 0.5, n).round(-2)
    credit = (income * rng.uniform(1, 6, n)).round(-2)
    df = pd.DataFrame({
        "SK_ID_CURR": np.arange(100_001, 100_001 + n),
        "NAME_CONTRACT_TYPE": rng.choice(["Cash loans", "Revolving loans"], n, p=[0.9, 0.1]),
        "CODE_GENDER": rng.choice(["F", "M"], n),
        "NAME_FAMILY_STATUS": rng.choice(["Married", "Single / not married", "Widow"], n),
        "NAME_EDUCATION_TYPE": rng.choice(["Secondary / secondary special", "Higher education"], n),
        "ORGANIZATION_TYPE": rng.choice(["Business Entity Type 3", "Self-employed", "School"], n),
        "DAYS_BIRTH": -rng.integers(21 * 365, 68 * 365, n),
        "DAYS_EMPLOYED": -rng.integers(30, 15 * 365, n),
        "FLAG_EMP_PHONE": rng.integers(0, 2, n),
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": (credit / rng.uniform(10, 30, n)).round(1),
        "AMT_GOODS_PRICE": (credit * rng.uniform(0.8, 1.0, n)).round(-2),
        "EXT_SOURCE_1": np.where(rng.random(n) < 0.5, np.nan, rng.random(n)),
        "EXT_SOURCE_2": rng.random(n),
        "EXT_SOURCE_3": np.where(rng.random(n) < 0.2, np.nan, rng.random(n)),
        "OBS_30_CNT_SOCIAL_CIRCLE": rng.integers(0, 5, n).astype(float),
        "OBS_60_CNT_SOCIAL_CIRCLE": rng.integers(0, 5, n).astype(float),
        "REGION_RATING_CLIENT": rng.choice([1, 2, 3], n, p=[0.1, 0.75, 0.15]),
        "REGION_RATING_CLIENT_W_CITY": rng.choice([1, 2, 3], n, p=[0.1, 0.75, 0.15]),
    })
    has_housing = rng.random(n) < 0.5
    housing = pd.DataFrame(
        np.where(has_housing[:, None], rng.random((n, len(HOUSING_COLS))), np.nan),
        columns=HOUSING_COLS,
    )
    df = pd.concat([df, housing], axis=1)
    logit = -1.0 - 3.5 * df["EXT_SOURCE_2"].to_numpy()
    df["TARGET"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    # Hand-placed edge cases.
    df.loc[ROW_PLACEHOLDER, "DAYS_EMPLOYED"] = EMPLOYED_PLACEHOLDER_DAYS
    df.loc[ROW_ZERO_INCOME, "AMT_INCOME_TOTAL"] = 0.0
    df.loc[ROW_NO_GOODS_PRICE, "AMT_GOODS_PRICE"] = np.nan
    df.loc[ROW_NO_HOUSING, HOUSING_COLS] = np.nan
    df.loc[ROW_MISSING_TEXT, ["NAME_EDUCATION_TYPE", "ORGANIZATION_TYPE"]] = np.nan
    # Both classes guaranteed, whatever the seed.
    df.loc[[5, 6], "TARGET"] = [0, 1]
    return df


def make_random_bureau(ids: np.ndarray, seed: int = 1) -> pd.DataFrame:
    """Random bureau rows for about 70% of the applicants (the rest have no record)."""
    rng = np.random.default_rng(seed)
    with_record = ids[rng.random(len(ids)) < 0.7]
    owner = np.repeat(with_record, rng.integers(1, 5, len(with_record)))
    m = len(owner)
    days_credit = -rng.integers(1, 3000, m)
    return pd.DataFrame({
        "SK_ID_CURR": owner,
        "CREDIT_ACTIVE": rng.choice(["Active", "Closed", "Sold", "Bad debt"], m, p=[0.4, 0.55, 0.03, 0.02]),
        "DAYS_CREDIT": days_credit,
        "CREDIT_DAY_OVERDUE": np.where(rng.random(m) < 0.05, rng.integers(1, 90, m), 0),
        "CNT_CREDIT_PROLONG": np.where(rng.random(m) < 0.05, 1, 0),
        "AMT_CREDIT_SUM": rng.lognormal(12, 1, m).round(-2),
        "AMT_CREDIT_SUM_DEBT": np.where(rng.random(m) < 0.15, np.nan, rng.lognormal(11, 1, m).round(-2)),
        "AMT_CREDIT_SUM_OVERDUE": np.where(rng.random(m) < 0.03, 1000.0, 0.0),
        "DAYS_CREDIT_UPDATE": np.maximum(days_credit, -rng.integers(1, 400, m)),
    }).astype(BUREAU_DTYPES)


# --------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="session")
def config():
    """The real configs/base.yaml (settings only, no data). Frozen, so sharing is safe."""
    return load_config(BASE_CONFIG)


@pytest.fixture(scope="session")
def costs() -> CostsConfig:
    """Stage 1 base-case costs, written out so evaluation tests do not depend on the YAML."""
    return CostsConfig(c_fn=350_000.0, c_fp=125_000.0)


@pytest.fixture
def applications() -> pd.DataFrame:
    """Fresh copy per test, so one test cannot change another's data."""
    return make_applications()


@pytest.fixture
def bureau_hand() -> pd.DataFrame:
    """Small bureau table whose aggregates are worked out by hand in test_bureau.py.

    Applicant 1: one active + one closed credit, plus one row opened AFTER the application.
    Applicant 2: active credit with negative debt and overdue days; active credit with
                 missing debt; one "Bad debt" credit.
    Applicant 3: only rows dated after the application (one by DAYS_CREDIT, one by
                 DAYS_CREDIT_UPDATE) -> must end up with NO bureau record.
    Applicant 5: only a closed credit -> active credit sum 0 -> debt-to-credit NaN, not inf.
    Applicant 4: no rows at all.
    """
    rows = [
        # id, status,    days_credit, day_overdue, prolong, sum,     debt,    sum_overdue, update
        (1, "Active",   -100,  0, 0, 100_000.0, 40_000.0,     0.0,   -10),
        (1, "Closed",   -800,  0, 1,  50_000.0,      0.0,     0.0,  -400),
        (1, "Active",     30,  0, 0, 999_999.0, 999_999.0,    0.0,     0),   # future: dropped
        (2, "Active",  -2000, 15, 0,  20_000.0,   -500.0,  3_000.0,    -5),   # debt clipped to 0
        (2, "Active",   -400,  0, 0,   5_000.0,   np.nan,     0.0,   -20),   # missing debt -> 0
        (2, "Bad debt", -1500, 0, 2,  10_000.0,   np.nan,     0.0, -1000),
        (3, "Active",     -50, 0, 0,  70_000.0, 70_000.0,     0.0,     3),   # future update: dropped
        (3, "Active",      5,  0, 0,  70_000.0, 70_000.0,     0.0,     0),   # future: dropped
        (5, "Closed",   -300,  0, 0,  30_000.0,      0.0,     0.0,  -200),
    ]
    columns = ["SK_ID_CURR", "CREDIT_ACTIVE", "DAYS_CREDIT", "CREDIT_DAY_OVERDUE",
               "CNT_CREDIT_PROLONG", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT",
               "AMT_CREDIT_SUM_OVERDUE", "DAYS_CREDIT_UPDATE"]
    # Same dtypes as load_bureau() produces from the real file.
    return pd.DataFrame(rows, columns=columns).astype(BUREAU_DTYPES)


def build_model_data(config, applications: pd.DataFrame):
    """The same steps as train.prepare_training_data, minus file loading and the hold-out."""
    frame = add_features(applications)
    bureau = make_random_bureau(applications["SK_ID_CURR"].to_numpy())
    frame = add_bureau_features(frame, aggregate_bureau(bureau), config.data.id_col)
    X, y = select_model_inputs(frame, config)
    groups = resolve_column_groups(X, config)
    return X, y, groups


@pytest.fixture(scope="session")
def model_data(config):
    """(X, y, groups) ready for build_pipeline. Session-scoped: built once, never mutated."""
    return build_model_data(config, make_applications())


@pytest.fixture(scope="session")
def served_model_dir(tmp_path_factory, config):
    """A tiny calibrated LightGBM, trained on synthetic REQUESTS and saved like holdout.py
    saves the real model. The API tests serve this; the real model never enters CI.

    Training it through requests_to_frame() also proves that the request schema produces
    a frame the pipeline can fit on.
    """
    pytest.importorskip("lightgbm")
    import json
    import platform

    import joblib
    import lightgbm
    import sklearn
    from sklearn.calibration import CalibratedClassifierCV

    from credit_risk.api.schemas import ScoringRequest
    from credit_risk.pipeline import build_pipeline
    from credit_risk.predict import METADATA_FILE, requests_to_frame, serving_columns
    from payloads import random_requests

    bodies, y = random_requests(400, seed=0)
    X = requests_to_frame([ScoringRequest.model_validate(b) for b in bodies], serving_columns())
    groups = resolve_column_groups(X, config)
    pipeline = build_pipeline("lightgbm", FAST_LGBM, groups, seed=0)
    model = CalibratedClassifierCV(pipeline, method="sigmoid", cv=3, ensemble=False)
    model.fit(X, pd.Series(y, index=X.index))
    p = model.predict_proba(X)[:, 1]

    model_dir = tmp_path_factory.mktemp("model")
    joblib.dump(model, model_dir / "model.joblib")
    metadata = {
        "model_file": "model.joblib",
        "git_commit": "test-model",
        "calibration": "sigmoid",
        "p_star": 0.2632,
        "t_low": float(np.quantile(p, 0.5)),
        "t_high": float(np.quantile(p, 0.8)),
        "input_columns": list(X.columns),
        "column_groups": groups.as_dict(),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "lightgbm": lightgbm.__version__, "pandas": pd.__version__,
                     "numpy": np.__version__},
    }
    (model_dir / METADATA_FILE).write_text(json.dumps(metadata), encoding="utf-8")
    return model_dir
