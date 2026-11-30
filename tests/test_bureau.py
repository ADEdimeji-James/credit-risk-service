"""Bureau aggregation (bureau.py): leak filter, hand-checked aggregates, no-record defaults.

aggregate_bureau() is also the contract for /predict callers (Stage 8), so these numbers
are the specification the lending app must reproduce.
"""

import numpy as np
import pandas as pd
import pytest

from credit_risk.bureau import COUNT_COLS, add_bureau_features, aggregate_bureau


@pytest.fixture
def agg(bureau_hand):
    return aggregate_bureau(bureau_hand)


def test_rows_dated_after_application_are_dropped(agg):
    # Applicant 3 has only future-dated rows (DAYS_CREDIT > 0 or DAYS_CREDIT_UPDATE > 0).
    assert 3 not in agg.index
    # Applicant 1's future row (credit 999,999) must not reach any sum or count.
    assert agg.loc[1, "BUREAU_N_CREDITS"] == 2
    assert agg.loc[1, "BUREAU_ACTIVE_CREDIT_SUM"] == 100_000


def test_one_row_per_applicant(agg):
    assert sorted(agg.index) == [1, 2, 5]
    assert agg.index.is_unique


def test_hand_computed_aggregates_applicant_1(agg):
    row = agg.loc[1]
    assert row["BUREAU_N_ACTIVE"] == 1
    assert row["BUREAU_N_SOLD_OR_BAD"] == 0
    assert row["BUREAU_N_CREDITS_LAST_YEAR"] == 1      # -100 is within 365 days; -800 is not
    assert row["BUREAU_HAS_OVERDUE"] == 0
    assert row["BUREAU_ACTIVE_DEBT_SUM"] == 40_000     # closed credit excluded
    assert row["BUREAU_N_PROLONGED"] == 1
    assert row["BUREAU_ACTIVE_DEBT_TO_CREDIT"] == pytest.approx(0.4)
    assert row["BUREAU_DAYS_SINCE_LAST_CREDIT"] == 100


def test_hand_computed_aggregates_applicant_2(agg):
    row = agg.loc[2]
    assert row["BUREAU_N_CREDITS"] == 3
    assert row["BUREAU_N_ACTIVE"] == 2
    assert row["BUREAU_N_SOLD_OR_BAD"] == 1
    assert row["BUREAU_N_CREDITS_LAST_YEAR"] == 0
    assert row["BUREAU_HAS_OVERDUE"] == 1
    assert row["BUREAU_MAX_DAYS_OVERDUE"] == 15
    assert row["BUREAU_OVERDUE_SUM"] == 3_000
    assert row["BUREAU_ACTIVE_CREDIT_SUM"] == 25_000
    # Negative debt clipped to 0; missing debt on an active credit counts as 0.
    assert row["BUREAU_ACTIVE_DEBT_SUM"] == 0
    assert row["BUREAU_DAYS_SINCE_LAST_CREDIT"] == 400


def test_zero_active_credit_gives_nan_ratio_not_inf(agg):
    assert agg.loc[5, "BUREAU_ACTIVE_CREDIT_SUM"] == 0
    assert np.isnan(agg.loc[5, "BUREAU_ACTIVE_DEBT_TO_CREDIT"])
    assert not np.isinf(agg.to_numpy()).any()


def test_join_keeps_every_applicant_and_fills_no_record_defaults(agg):
    apps = pd.DataFrame({"SK_ID_CURR": [1, 2, 3, 4, 5],
                         "AMT_INCOME_TOTAL": [200_000.0, 100_000.0, 50_000.0, 80_000.0, 0.0]})
    out = add_bureau_features(apps, agg, "SK_ID_CURR")

    assert out["SK_ID_CURR"].tolist() == [1, 2, 3, 4, 5]  # left join, order kept
    no_record = out["SK_ID_CURR"].isin([3, 4])
    assert (out.loc[no_record, "HAS_BUREAU_RECORD"] == 0).all()
    assert (out.loc[~no_record, "HAS_BUREAU_RECORD"] == 1).all()
    # Counts: no record really means 0 credits.
    assert (out.loc[no_record, COUNT_COLS] == 0).all().all()
    # Amounts and ratios: unknown, so NaN, NOT 0 (0 would mean "has bureau debt of zero").
    for col in ["BUREAU_ACTIVE_DEBT_SUM", "BUREAU_ACTIVE_DEBT_TO_CREDIT", "BUREAU_DAYS_SINCE_LAST_CREDIT"]:
        assert out.loc[no_record, col].isna().all(), col
    assert out.loc[0, "BUREAU_DEBT_TO_INCOME"] == pytest.approx(40_000 / 200_000)
    assert np.isnan(out.loc[4, "BUREAU_DEBT_TO_INCOME"])  # income 0 -> NaN, not inf


def test_duplicate_aggregate_rows_rejected(agg):
    apps = pd.DataFrame({"SK_ID_CURR": [1], "AMT_INCOME_TOTAL": [1.0]})
    with pytest.raises(pd.errors.MergeError):
        add_bureau_features(apps, pd.concat([agg, agg.loc[[1]]]), "SK_ID_CURR")
