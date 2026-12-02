"""Request contract for /predict and /explain.

Design rules (Stage 8, see project-status.md):
- The client sends FACTS only: raw application fields plus pre-aggregated bureau summaries.
  Anything derivable (ratios, flags, years employed, HAS_BUREAU_RECORD, debt ratios) is
  computed by the server with the same functions training used, so formulas live in one
  place and training and serving cannot drift apart.
- Every field is REQUIRED. Fields that were missing in training accept null, but the key
  must still be present: a forgotten field is a 422, not a silent NaN that LightGBM would
  read as "unknown" (missingness predicts default, so that would change the score).
- Unknown keys are rejected (extra="forbid"): a typo like "AMT_INCOM_TOTAL" fails loudly.
- Range checks reject IMPOSSIBLE values only (negative income, EXT_SOURCE above 1). Values
  that are merely unusual (income above the training max) are accepted: trees handle them,
  and catching them is drift monitoring, not validation.
- "No bureau record" is `"bureau": null`. A bureau object must describe at least one
  credit, so "no record but non-zero counts" cannot be expressed at all.
- Field names keep the Home Credit spelling (upper case) so they map 1:1 to model columns
  without a renaming table.

Nullability below matches the training data (application_train, checked 2026-12-01).
This module imports pydantic only: no pandas, no FastAPI.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

EMPLOYED_PLACEHOLDER_DAYS = 365243  # Home Credit's code for "not employed" (EDA finding 3)

# Reusable field types. Annotated[type, Field(...)] attaches the constraint to the type,
# so every field declared with it gets the same check and the same JSON-schema entry.
Binary = Annotated[int, Field(ge=0, le=1)]
YesNo = Literal["Y", "N"]
Money = Annotated[float, Field(gt=0, description="Amount in currency units, > 0")]
Count = Annotated[int, Field(ge=0)]
DaysBefore = Annotated[float, Field(le=0, description="Days relative to the application (<= 0)")]
Unit = Annotated[float, Field(ge=0, le=1)]  # normalised scores and housing statistics
NonNegative = Annotated[float, Field(ge=0)]
# Categories stay plain strings: an unseen value (a new occupation) must still score.
# The pipeline's OrdinalEncoder maps unknown values to -1, as it did in training.
Category = Annotated[str, Field(min_length=1)]


class StrictModel(BaseModel):
    """Base for every request model: unknown keys are a 422."""

    model_config = ConfigDict(extra="forbid")


class Application(StrictModel):
    """Raw application fields, as in Home Credit's application table.

    Protected attributes (CODE_GENDER, DAYS_BIRTH, NAME_FAMILY_STATUS) are not accepted.
    """

    # Loan and income
    NAME_CONTRACT_TYPE: Category
    AMT_INCOME_TOTAL: Money
    AMT_CREDIT: Money
    AMT_ANNUITY: Money | None
    AMT_GOODS_PRICE: Money | None  # not a model input; used for CREDIT_TO_GOODS

    # Applicant and household
    FLAG_OWN_CAR: YesNo
    FLAG_OWN_REALTY: YesNo
    CNT_CHILDREN: Count
    CNT_FAM_MEMBERS: Annotated[int, Field(ge=1)] | None
    NAME_TYPE_SUITE: Category | None
    NAME_INCOME_TYPE: Category
    NAME_EDUCATION_TYPE: Category
    NAME_HOUSING_TYPE: Category
    OCCUPATION_TYPE: Category | None
    ORGANIZATION_TYPE: Category
    OWN_CAR_AGE: NonNegative | None

    # Time fields (days before the application)
    DAYS_EMPLOYED: int = Field(
        description=f"Days employed, <= 0; send {EMPLOYED_PLACEHOLDER_DAYS} for 'not employed'"
    )
    DAYS_REGISTRATION: DaysBefore
    DAYS_ID_PUBLISH: DaysBefore
    DAYS_LAST_PHONE_CHANGE: DaysBefore | None

    # Contact flags
    FLAG_MOBIL: Binary
    FLAG_WORK_PHONE: Binary
    FLAG_CONT_MOBILE: Binary
    FLAG_PHONE: Binary
    FLAG_EMAIL: Binary

    # Region and application process
    REGION_POPULATION_RELATIVE: Annotated[float, Field(gt=0, le=1)]
    REGION_RATING_CLIENT_W_CITY: Annotated[int, Field(ge=1, le=3)]
    WEEKDAY_APPR_PROCESS_START: Literal[
        "MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY"
    ]
    HOUR_APPR_PROCESS_START: Annotated[int, Field(ge=0, le=23)]
    REG_REGION_NOT_LIVE_REGION: Binary
    REG_REGION_NOT_WORK_REGION: Binary
    LIVE_REGION_NOT_WORK_REGION: Binary
    REG_CITY_NOT_LIVE_CITY: Binary
    REG_CITY_NOT_WORK_CITY: Binary
    LIVE_CITY_NOT_WORK_CITY: Binary

    # External scores (the strongest predictors; often missing)
    EXT_SOURCE_1: Unit | None
    EXT_SOURCE_2: Unit | None
    EXT_SOURCE_3: Unit | None

    # Building statistics (normalised to [0, 1]; missing for ~half of applicants)
    APARTMENTS_AVG: Unit | None
    BASEMENTAREA_AVG: Unit | None
    YEARS_BEGINEXPLUATATION_AVG: Unit | None
    YEARS_BUILD_AVG: Unit | None
    COMMONAREA_AVG: Unit | None
    ELEVATORS_AVG: Unit | None
    ENTRANCES_AVG: Unit | None
    FLOORSMAX_AVG: Unit | None
    FLOORSMIN_AVG: Unit | None
    LANDAREA_AVG: Unit | None
    LIVINGAPARTMENTS_AVG: Unit | None
    LIVINGAREA_AVG: Unit | None
    NONLIVINGAPARTMENTS_AVG: Unit | None
    NONLIVINGAREA_AVG: Unit | None
    TOTALAREA_MODE: Unit | None
    FONDKAPREMONT_MODE: Category | None
    HOUSETYPE_MODE: Category | None
    WALLSMATERIAL_MODE: Category | None
    EMERGENCYSTATE_MODE: Category | None

    # Social circle (counts of acquaintances observed / defaulted)
    DEF_30_CNT_SOCIAL_CIRCLE: Count | None
    OBS_60_CNT_SOCIAL_CIRCLE: Count | None
    DEF_60_CNT_SOCIAL_CIRCLE: Count | None

    # Documents provided
    FLAG_DOCUMENT_2: Binary
    FLAG_DOCUMENT_3: Binary
    FLAG_DOCUMENT_4: Binary
    FLAG_DOCUMENT_5: Binary
    FLAG_DOCUMENT_6: Binary
    FLAG_DOCUMENT_7: Binary
    FLAG_DOCUMENT_8: Binary
    FLAG_DOCUMENT_9: Binary
    FLAG_DOCUMENT_10: Binary
    FLAG_DOCUMENT_11: Binary
    FLAG_DOCUMENT_12: Binary
    FLAG_DOCUMENT_13: Binary
    FLAG_DOCUMENT_14: Binary
    FLAG_DOCUMENT_15: Binary
    FLAG_DOCUMENT_16: Binary
    FLAG_DOCUMENT_17: Binary
    FLAG_DOCUMENT_18: Binary
    FLAG_DOCUMENT_19: Binary
    FLAG_DOCUMENT_20: Binary
    FLAG_DOCUMENT_21: Binary

    # Credit-bureau enquiries before the application (missing together for ~13%)
    AMT_REQ_CREDIT_BUREAU_HOUR: Count | None
    AMT_REQ_CREDIT_BUREAU_DAY: Count | None
    AMT_REQ_CREDIT_BUREAU_WEEK: Count | None
    AMT_REQ_CREDIT_BUREAU_MON: Count | None
    AMT_REQ_CREDIT_BUREAU_QRT: Count | None
    AMT_REQ_CREDIT_BUREAU_YEAR: Count | None

    @field_validator("DAYS_EMPLOYED")
    @classmethod
    def _employed_days(cls, v: int) -> int:
        if v > 0 and v != EMPLOYED_PLACEHOLDER_DAYS:
            raise ValueError(f"must be <= 0, or {EMPLOYED_PLACEHOLDER_DAYS} for 'not employed'")
        return v


class BureauSummary(StrictModel):
    """Credit-bureau aggregates for ONE applicant, computed the way aggregate_bureau() does.

    Only credits known at the application date count (DAYS_CREDIT <= 0 and
    DAYS_CREDIT_UPDATE <= 0). Send this object only when at least one such credit exists;
    otherwise send "bureau": null. BUREAU_ACTIVE_DEBT_TO_CREDIT is not sent: the server
    derives it from the two sums.
    """

    BUREAU_N_CREDITS: Annotated[int, Field(ge=1, description="Credits on record; >= 1")]
    BUREAU_N_ACTIVE: Count
    BUREAU_N_SOLD_OR_BAD: Count
    BUREAU_N_CREDITS_LAST_YEAR: Count
    BUREAU_N_PROLONGED: Count
    BUREAU_HAS_OVERDUE: Binary
    BUREAU_MAX_DAYS_OVERDUE: NonNegative
    BUREAU_OVERDUE_SUM: NonNegative
    BUREAU_ACTIVE_CREDIT_SUM: NonNegative
    BUREAU_ACTIVE_DEBT_SUM: NonNegative
    BUREAU_DAYS_SINCE_LAST_CREDIT: NonNegative

    @model_validator(mode="after")
    def _consistent(self) -> BureauSummary:
        """Cross-field consistency: these relations hold for every applicant in training."""
        n = self.BUREAU_N_CREDITS
        problems = [
            f"{name} ({getattr(self, name)}) exceeds BUREAU_N_CREDITS ({n})"
            for name in ("BUREAU_N_ACTIVE", "BUREAU_N_SOLD_OR_BAD", "BUREAU_N_CREDITS_LAST_YEAR")
            if getattr(self, name) > n
        ]
        if self.BUREAU_HAS_OVERDUE != int(self.BUREAU_MAX_DAYS_OVERDUE > 0):
            problems.append("BUREAU_HAS_OVERDUE must be 1 exactly when BUREAU_MAX_DAYS_OVERDUE > 0")
        if problems:
            raise ValueError("; ".join(problems))
        return self


class ScoringRequest(StrictModel):
    """One loan application. `bureau` is required: null means 'no bureau record'."""

    application: Application
    bureau: BureauSummary | None


# Text columns: kept as strings and encoded by the pipeline's OrdinalEncoder. The service
# checks at startup that this list equals the model's categorical column group.
CATEGORICAL_FIELDS = (
    "NAME_CONTRACT_TYPE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_TYPE_SUITE",
    "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE",
    "WEEKDAY_APPR_PROCESS_START", "ORGANIZATION_TYPE", "FONDKAPREMONT_MODE",
    "HOUSETYPE_MODE", "WALLSMATERIAL_MODE", "EMERGENCYSTATE_MODE",
)

Band = Literal["approve", "review", "decline"]


# ---------------------------------------------------------------------- responses
class PredictionResponse(BaseModel):
    p_default: float = Field(description="Calibrated probability of payment difficulty")
    band: Band = Field(description="approve if p <= t_low; review if p <= t_high; else decline")
    p_star: float = Field(description="Break-even probability from the cost matrix")
    t_low: float
    t_high: float
    model_version: str


class ReasonCode(BaseModel):
    feature: str
    value: str | float = Field(description='The input value; "missing" when null')
    contribution_log_odds: float = Field(description="Push on the log-odds of default (> 0 = riskier)")
    odds_multiplier: float = Field(description="exp(contribution): factor on the odds of default")


class ExplanationResponse(PredictionResponse):
    reasons: list[ReasonCode] = Field(description="Features that pushed risk UP, largest first")
    note: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    model_version: str
    calibration: str
    t_low: float
    t_high: float
    versions: dict[str, str]
