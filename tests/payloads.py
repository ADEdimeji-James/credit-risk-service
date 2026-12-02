"""Valid request bodies for the schema and API tests. Invented values, no real applicant."""

from __future__ import annotations

import copy

import numpy as np

_APPLICATION = {
    "NAME_CONTRACT_TYPE": "Cash loans",
    "AMT_INCOME_TOTAL": 180000.0,
    "AMT_CREDIT": 500000.0,
    "AMT_ANNUITY": 25000.0,
    "AMT_GOODS_PRICE": 450000.0,
    "FLAG_OWN_CAR": "N",
    "FLAG_OWN_REALTY": "Y",
    "CNT_CHILDREN": 1,
    "CNT_FAM_MEMBERS": 3,
    "NAME_TYPE_SUITE": "Unaccompanied",
    "NAME_INCOME_TYPE": "Working",
    "NAME_EDUCATION_TYPE": "Secondary / secondary special",
    "NAME_HOUSING_TYPE": "House / apartment",
    "OCCUPATION_TYPE": "Laborers",
    "ORGANIZATION_TYPE": "Business Entity Type 3",
    "OWN_CAR_AGE": None,
    "DAYS_EMPLOYED": -1200,
    "DAYS_REGISTRATION": -4000.0,
    "DAYS_ID_PUBLISH": -2500.0,
    "DAYS_LAST_PHONE_CHANGE": -600.0,
    "FLAG_MOBIL": 1,
    "FLAG_WORK_PHONE": 0,
    "FLAG_CONT_MOBILE": 1,
    "FLAG_PHONE": 0,
    "FLAG_EMAIL": 0,
    "REGION_POPULATION_RELATIVE": 0.02,
    "REGION_RATING_CLIENT_W_CITY": 2,
    "WEEKDAY_APPR_PROCESS_START": "TUESDAY",
    "HOUR_APPR_PROCESS_START": 11,
    "REG_REGION_NOT_LIVE_REGION": 0,
    "REG_REGION_NOT_WORK_REGION": 0,
    "LIVE_REGION_NOT_WORK_REGION": 0,
    "REG_CITY_NOT_LIVE_CITY": 0,
    "REG_CITY_NOT_WORK_CITY": 0,
    "LIVE_CITY_NOT_WORK_CITY": 0,
    "EXT_SOURCE_1": None,
    "EXT_SOURCE_2": 0.55,
    "EXT_SOURCE_3": 0.48,
    "APARTMENTS_AVG": 0.1,
    "BASEMENTAREA_AVG": None,
    "YEARS_BEGINEXPLUATATION_AVG": 0.98,
    "YEARS_BUILD_AVG": None,
    "COMMONAREA_AVG": None,
    "ELEVATORS_AVG": 0.0,
    "ENTRANCES_AVG": 0.14,
    "FLOORSMAX_AVG": 0.17,
    "FLOORSMIN_AVG": None,
    "LANDAREA_AVG": None,
    "LIVINGAPARTMENTS_AVG": None,
    "LIVINGAREA_AVG": 0.09,
    "NONLIVINGAPARTMENTS_AVG": None,
    "NONLIVINGAREA_AVG": 0.0,
    "TOTALAREA_MODE": 0.08,
    "FONDKAPREMONT_MODE": None,
    "HOUSETYPE_MODE": "block of flats",
    "WALLSMATERIAL_MODE": "Panel",
    "EMERGENCYSTATE_MODE": "No",
    "DEF_30_CNT_SOCIAL_CIRCLE": 0,
    "OBS_60_CNT_SOCIAL_CIRCLE": 2,
    "DEF_60_CNT_SOCIAL_CIRCLE": 0,
    **{f"FLAG_DOCUMENT_{i}": int(i == 3) for i in range(2, 22)},
    "AMT_REQ_CREDIT_BUREAU_HOUR": 0,
    "AMT_REQ_CREDIT_BUREAU_DAY": 0,
    "AMT_REQ_CREDIT_BUREAU_WEEK": 0,
    "AMT_REQ_CREDIT_BUREAU_MON": 0,
    "AMT_REQ_CREDIT_BUREAU_QRT": 0,
    "AMT_REQ_CREDIT_BUREAU_YEAR": 1,
}

_BUREAU = {
    "BUREAU_N_CREDITS": 4,
    "BUREAU_N_ACTIVE": 2,
    "BUREAU_N_SOLD_OR_BAD": 0,
    "BUREAU_N_CREDITS_LAST_YEAR": 1,
    "BUREAU_N_PROLONGED": 0,
    "BUREAU_HAS_OVERDUE": 0,
    "BUREAU_MAX_DAYS_OVERDUE": 0.0,
    "BUREAU_OVERDUE_SUM": 0.0,
    "BUREAU_ACTIVE_CREDIT_SUM": 300000.0,
    "BUREAU_ACTIVE_DEBT_SUM": 120000.0,
    "BUREAU_DAYS_SINCE_LAST_CREDIT": 200.0,
}


def valid_request(with_bureau: bool = True) -> dict:
    """A fresh deep copy each call, so a test can mutate it freely."""
    return {
        "application": copy.deepcopy(_APPLICATION),
        "bureau": copy.deepcopy(_BUREAU) if with_bureau else None,
    }


_HOUSING = [k for k in _APPLICATION if k.endswith("_AVG") or k == "TOTALAREA_MODE"]
_OCCUPATIONS = ["Laborers", "Sales staff", "Core staff", "Drivers", None]
_INCOME_TYPES = ["Working", "Commercial associate", "Pensioner", "State servant"]


def random_requests(n: int, seed: int = 0) -> tuple[list[dict], np.ndarray]:
    """n varied, VALID request bodies and a synthetic default label for each.

    Used to train the tiny model the API tests serve (never the real model). The label
    depends on EXT_SOURCE_2 and the bureau overdue flag, so the model has signal to learn
    and reason codes are not all zero.
    """
    rng = np.random.default_rng(seed)
    bodies, risk = [], []
    for _ in range(n):
        body = valid_request(with_bureau=rng.random() > 0.2)
        app = body["application"]
        income = float(rng.uniform(50_000, 400_000))
        credit = float(rng.uniform(50_000, 1_500_000))
        app.update(
            AMT_INCOME_TOTAL=income,
            AMT_CREDIT=credit,
            AMT_ANNUITY=credit / rng.uniform(10, 40),
            AMT_GOODS_PRICE=None if rng.random() < 0.05 else credit * rng.uniform(0.8, 1.0),
            CNT_CHILDREN=int(rng.integers(0, 4)),
            DAYS_EMPLOYED=365243 if rng.random() < 0.15 else -int(rng.integers(30, 10_000)),
            OCCUPATION_TYPE=_OCCUPATIONS[rng.integers(len(_OCCUPATIONS))],
            NAME_INCOME_TYPE=_INCOME_TYPES[rng.integers(len(_INCOME_TYPES))],
            EXT_SOURCE_1=None if rng.random() < 0.5 else float(rng.uniform(0.05, 0.95)),
            EXT_SOURCE_2=float(rng.uniform(0.0, 0.85)),
            EXT_SOURCE_3=None if rng.random() < 0.2 else float(rng.uniform(0.0, 0.9)),
        )
        if rng.random() < 0.5:  # about half have no building data at all
            app.update({k: None for k in _HOUSING})
        overdue = 0
        if body["bureau"] is not None:
            n_credits = int(rng.integers(1, 10))
            overdue = int(rng.random() < 0.15)
            body["bureau"].update(
                BUREAU_N_CREDITS=n_credits,
                BUREAU_N_ACTIVE=int(rng.integers(0, n_credits + 1)),
                BUREAU_N_CREDITS_LAST_YEAR=int(rng.integers(0, n_credits + 1)),
                BUREAU_HAS_OVERDUE=overdue,
                BUREAU_MAX_DAYS_OVERDUE=float(rng.integers(1, 90)) if overdue else 0.0,
                BUREAU_ACTIVE_CREDIT_SUM=float(rng.choice([0.0, rng.uniform(1e4, 1e6)])),
                BUREAU_ACTIVE_DEBT_SUM=float(rng.uniform(0, 5e5)),
            )
        bodies.append(body)
        risk.append(-1.5 - 4.0 * (app["EXT_SOURCE_2"] - 0.4) + 1.5 * overdue)
    p = 1.0 / (1.0 + np.exp(-np.asarray(risk)))
    return bodies, (rng.random(n) < p).astype(int)
