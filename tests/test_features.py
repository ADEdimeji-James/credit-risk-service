"""Row-wise features (features.py): edge cases from the EDA must not produce inf or wrong flags."""

import numpy as np
import pandas as pd
import pytest

from credit_risk.features import (
    add_features,
    resolve_column_groups,
    safe_ratio,
    select_model_inputs,
)

from conftest import (
    ROW_NO_GOODS_PRICE,
    ROW_NO_HOUSING,
    ROW_PLACEHOLDER,
    ROW_ZERO_INCOME,
)


def test_safe_ratio_zero_and_missing_denominator_give_nan():
    out = safe_ratio(pd.Series([10.0, 10.0, 10.0]), pd.Series([2.0, 0.0, np.nan]))
    assert out.iloc[0] == 5.0
    assert out.iloc[1:].isna().all()
    assert not np.isinf(out).any()


def test_employment_placeholder(applications):
    out = add_features(applications)
    assert out.loc[ROW_PLACEHOLDER, "EMPLOYED_PLACEHOLDER"] == 1
    assert np.isnan(out.loc[ROW_PLACEHOLDER, "YEARS_EMPLOYED"])  # not 1,000 years
    others = out.drop(index=ROW_PLACEHOLDER)
    assert (others["EMPLOYED_PLACEHOLDER"] == 0).all()
    assert (others["YEARS_EMPLOYED"] > 0).all()  # DAYS_EMPLOYED is negative -> years positive


def test_years_employed_value():
    df_one = pd.DataFrame({
        "DAYS_EMPLOYED": [-730.5], "AMT_CREDIT": [1.0], "AMT_INCOME_TOTAL": [1.0],
        "AMT_ANNUITY": [1.0], "AMT_GOODS_PRICE": [1.0], "APARTMENTS_AVG": [np.nan],
    })
    assert add_features(df_one).loc[0, "YEARS_EMPLOYED"] == pytest.approx(2.0)


def test_ratios_never_infinite(applications):
    out = add_features(applications)
    ratios = out[["CREDIT_TO_INCOME", "ANNUITY_TO_INCOME", "CREDIT_TO_GOODS"]]
    assert not np.isinf(ratios.to_numpy()).any()
    assert ratios.loc[ROW_ZERO_INCOME, ["CREDIT_TO_INCOME", "ANNUITY_TO_INCOME"]].isna().all()
    assert np.isnan(ratios.loc[ROW_NO_GOODS_PRICE, "CREDIT_TO_GOODS"])
    expected = applications.loc[10, "AMT_CREDIT"] / applications.loc[10, "AMT_INCOME_TOTAL"]
    assert ratios.loc[10, "CREDIT_TO_INCOME"] == pytest.approx(expected)


def test_housing_flag(applications):
    out = add_features(applications)
    assert out.loc[ROW_NO_HOUSING, "HAS_HOUSING_DATA"] == 0
    any_housing = applications.filter(regex="_(AVG|MODE|MEDI)$").notna().any(axis=1)
    assert (out["HAS_HOUSING_DATA"] == any_housing.astype(int)).all()


def test_add_features_does_not_modify_input(applications):
    before = applications.copy()
    add_features(applications)
    pd.testing.assert_frame_equal(applications, before)


def test_select_model_inputs_drops_id_target_protected_redundant(config, applications):
    frame = add_features(applications)
    X, y = select_model_inputs(frame, config)
    dropped = {config.data.id_col, config.data.target_col,
               *config.features.protected_cols, *config.features.redundant_cols}
    assert dropped.isdisjoint(X.columns)
    assert len(X) == len(y) == len(applications)
    assert set(y.unique()) == {0, 1}


def test_select_model_inputs_missing_config_column_raises(config, applications):
    frame = add_features(applications).drop(columns="FLAG_EMP_PHONE")
    with pytest.raises(KeyError, match="FLAG_EMP_PHONE"):
        select_model_inputs(frame, config)


def test_column_groups_cover_every_input(model_data, config):
    X, _, groups = model_data
    all_grouped = groups.money + groups.numeric + groups.categorical
    assert sorted(all_grouped) == sorted(X.columns)  # each column exactly once
    assert set(config.features.money_cols + config.bureau.money_cols) == set(groups.money)
    assert {"NAME_EDUCATION_TYPE", "ORGANIZATION_TYPE"} <= set(groups.categorical)
    assert "EMPLOYED_PLACEHOLDER" in groups.numeric
