"""Request contract: required keys, nullability, unknown keys, ranges, bureau consistency."""

import pytest
from pydantic import ValidationError

from credit_risk.api.schemas import Application, BureauSummary, ScoringRequest
from payloads import valid_request


def test_valid_request_with_and_without_bureau():
    assert ScoringRequest.model_validate(valid_request()).bureau is not None
    assert ScoringRequest.model_validate(valid_request(with_bureau=False)).bureau is None


def test_field_counts():
    # 84 raw model inputs + DAYS_EMPLOYED + AMT_GOODS_PRICE; 12 bureau aggregates minus the
    # derived debt-to-credit ratio. Full match against the pipeline's columns: test_predict.
    assert len(Application.model_fields) == 86
    assert len(BureauSummary.model_fields) == 11


@pytest.mark.parametrize("key", ["EXT_SOURCE_2", "AMT_CREDIT"])
def test_missing_key_is_rejected_even_if_nullable(key):
    body = valid_request()
    del body["application"][key]
    with pytest.raises(ValidationError, match=key):
        ScoringRequest.model_validate(body)


def test_missing_bureau_key_is_rejected():
    body = valid_request()
    del body["bureau"]
    with pytest.raises(ValidationError, match="bureau"):
        ScoringRequest.model_validate(body)


def test_null_allowed_only_where_training_had_missing_values():
    body = valid_request()
    body["application"]["EXT_SOURCE_2"] = None
    ScoringRequest.model_validate(body)
    body["application"]["AMT_CREDIT"] = None
    with pytest.raises(ValidationError, match="AMT_CREDIT"):
        ScoringRequest.model_validate(body)


@pytest.mark.parametrize(
    "where, key",
    [("application", "AMT_INCOM_TOTAL"), ("application", "CODE_GENDER"), ("bureau", "BUREAU_X")],
)
def test_unknown_keys_are_rejected(where, key):
    body = valid_request()
    body[where][key] = 1
    with pytest.raises(ValidationError, match=key):
        ScoringRequest.model_validate(body)


def test_unknown_top_level_key_is_rejected():
    body = valid_request()
    body["applicant_id"] = 123
    with pytest.raises(ValidationError, match="applicant_id"):
        ScoringRequest.model_validate(body)


def test_unseen_category_is_accepted():
    body = valid_request()
    body["application"]["OCCUPATION_TYPE"] = "Drone pilot"
    ScoringRequest.model_validate(body)


@pytest.mark.parametrize(
    "key, value",
    [
        ("AMT_INCOME_TOTAL", 0),
        ("EXT_SOURCE_3", 1.5),
        ("DAYS_REGISTRATION", 10),
        ("DAYS_EMPLOYED", 100),
        ("FLAG_PHONE", 2),
        ("FLAG_OWN_CAR", "yes"),
        ("HOUR_APPR_PROCESS_START", 24),
        ("CNT_CHILDREN", -1),
    ],
)
def test_impossible_values_are_rejected(key, value):
    body = valid_request()
    body["application"][key] = value
    with pytest.raises(ValidationError, match=key):
        ScoringRequest.model_validate(body)


@pytest.mark.parametrize(
    "key, value",
    [("DAYS_EMPLOYED", 365243), ("AMT_INCOME_TOTAL", 1e9), ("CNT_CHILDREN", 25)],
)
def test_unusual_but_possible_values_are_accepted(key, value):
    body = valid_request()
    body["application"][key] = value
    ScoringRequest.model_validate(body)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"BUREAU_N_CREDITS": 0}, "BUREAU_N_CREDITS"),
        ({"BUREAU_N_ACTIVE": 9}, "exceeds BUREAU_N_CREDITS"),
        ({"BUREAU_HAS_OVERDUE": 1}, "BUREAU_HAS_OVERDUE"),
        ({"BUREAU_MAX_DAYS_OVERDUE": 30.0}, "BUREAU_HAS_OVERDUE"),
        ({"BUREAU_ACTIVE_DEBT_SUM": None}, "BUREAU_ACTIVE_DEBT_SUM"),
    ],
)
def test_inconsistent_bureau_summaries_are_rejected(changes, message):
    body = valid_request()
    body["bureau"].update(changes)
    with pytest.raises(ValidationError, match=message):
        ScoringRequest.model_validate(body)
