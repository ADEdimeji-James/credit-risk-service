"""Decision bands (policy.py). assign_band is what /predict will call."""

import numpy as np
import pytest

from credit_risk.policy import assign_band, choose_band_thresholds, expected_value_of_approval


def test_assign_band_edges():
    t_low, t_high = 0.2, 0.3
    p = np.array([0.0, 0.2, 0.2000001, 0.3, 0.3000001, 1.0])
    expected = ["approve", "approve", "review", "review", "decline", "decline"]
    assert assign_band(p, t_low, t_high).tolist() == expected


def test_assign_band_single_value():
    assert assign_band(np.array([0.05]), 0.2089, 0.3174).tolist() == ["approve"]


def test_expected_value_zero_at_p_star(costs):
    assert expected_value_of_approval(costs.threshold, costs) == pytest.approx(0.0, abs=1e-9)
    assert expected_value_of_approval(0.0, costs) == costs.c_fp     # sure repayer: the fee
    assert expected_value_of_approval(1.0, costs) == -costs.c_fn    # sure defaulter: the loss


def test_review_band_centred_on_p_star_and_sized_to_capacity(costs):
    p = np.linspace(0, 1, 100_001)   # uniform scores: easy to reason about shares
    # approval_floor low enough not to bind (decline share here is ~0.71)
    t_low, t_high = choose_band_thresholds(p, costs, review_share=0.05, approval_floor=0.2)
    assert (t_low + t_high) / 2 == pytest.approx(costs.threshold, abs=1e-6)
    in_review = (p > t_low) & (p <= t_high)
    assert in_review.mean() == pytest.approx(0.05, abs=0.001)


def test_approval_floor_caps_declines(costs):
    p = np.linspace(0, 1, 100_001)
    t_low, t_high = choose_band_thresholds(p, costs, review_share=0.05, approval_floor=0.9)
    assert (p > t_high).mean() <= 0.10 + 1e-4
    assert t_high == pytest.approx(0.9, abs=1e-4)
    assert t_low < costs.threshold < t_high


def test_t_low_never_negative(costs):
    p = np.full(1_000, 0.01)   # everyone far below p*: d is large
    t_low, _ = choose_band_thresholds(p, costs, review_share=0.5, approval_floor=0.9)
    assert t_low >= 0.0
