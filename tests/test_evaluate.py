"""Metrics (evaluate.py): naira profit checked by hand, calibration checked on toy data."""

import numpy as np
import pytest

from credit_risk.evaluate import (
    approve_all_profit,
    calibration_metrics,
    calibration_table,
    evaluate_predictions,
    expected_profit_per_application,
    ks_statistic,
)

# Four applicants worked out by hand (c_fp = 125,000, c_fn = 350,000, threshold 0.263):
#   p=0.10 repays    -> approved -> +125,000
#   p=0.50 repays    -> declined ->        0   (the cost of this mistake is the fee forgone)
#   p=0.20 defaults  -> approved -> -350,000
#   p=0.90 defaults  -> declined ->        0
# mean = (125,000 - 350,000) / 4 = -56,250
Y = np.array([0, 0, 1, 1])
P = np.array([0.10, 0.50, 0.20, 0.90])


def test_expected_profit_hand_example(costs):
    assert expected_profit_per_application(Y, P, 0.263, costs) == pytest.approx(-56_250)


def test_approve_all_hand_example(costs):
    # (2 x 125,000 - 2 x 350,000) / 4
    assert approve_all_profit(Y, costs) == pytest.approx(-112_500)


def test_threshold_one_equals_approve_all(costs):
    assert expected_profit_per_application(Y, P, 1.0, costs) == approve_all_profit(Y, costs)


def test_probability_equal_to_threshold_is_approved(costs):
    """Rule: decline only when P > threshold. Same convention as policy.assign_band."""
    assert expected_profit_per_application([0], [0.263], 0.263, costs) == 125_000


def test_decline_all_earns_zero(costs):
    assert expected_profit_per_application(Y, P, -0.01, costs) == 0


def test_evaluate_predictions_summary(costs):
    m = evaluate_predictions(Y, P, 0.263, costs)
    assert m["profit_uplift"] == pytest.approx(-56_250 + 112_500)
    assert m["approval_rate"] == 0.5
    assert m["default_capture_rate"] == 0.5        # one of the two defaulters declined
    assert m["gini"] == pytest.approx(2 * m["roc_auc"] - 1)


def test_ks_perfect_and_useless():
    y = np.array([0, 0, 0, 1, 1, 1])
    assert ks_statistic(y, np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])) == pytest.approx(1.0)
    assert ks_statistic(y, np.full(6, 0.5)) == pytest.approx(0.0)


def test_ece_zero_when_perfectly_calibrated():
    # 10 applicants predicted 0.1 with 1 default; 10 predicted 0.5 with 5 defaults.
    p = np.array([0.1] * 10 + [0.5] * 10)
    y = np.array([1] + [0] * 9 + [1] * 5 + [0] * 5)
    m = calibration_metrics(y, p, n_bins=2)
    assert m["ece"] == pytest.approx(0.0, abs=1e-12)
    assert m["mean_predicted"] == pytest.approx(m["observed_rate"])


def test_ece_measures_the_gap():
    # Everyone predicted 0.5, nobody defaults: off by 0.5 in every bin.
    m = calibration_metrics(np.zeros(20), np.full(20, 0.5), n_bins=4)
    assert m["ece"] == pytest.approx(0.5)


def test_ece_small_for_simulated_calibrated_model():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.4, 50_000)
    y = (rng.random(50_000) < p).astype(int)   # outcomes drawn from the predicted probabilities
    assert calibration_metrics(y, p, n_bins=10)["ece"] < 0.01


def test_calibration_table_equal_count_bins():
    p = np.linspace(0, 1, 20)
    table = calibration_table(np.zeros(20), p, n_bins=4)
    assert table["n"].tolist() == [5, 5, 5, 5]
    assert table["p_max"].is_monotonic_increasing
