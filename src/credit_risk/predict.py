"""Serving logic without HTTP: load the model, turn requests into model inputs, score, explain.

Kept separate from the FastAPI app so it can be tested and reused without a web server.
Imports no mlflow/shap/matplotlib (enforced by tests/test_imports.py).

Training-serving skew is the main risk here, so every derived column is produced by the
SAME functions training used:
- add_features()        -> employment flag/years, housing flag, the three ratios
- add_bureau_features() -> HAS_BUREAU_RECORD, BUREAU_DEBT_TO_INCOME, counts 0 when no record
- safe_ratio()          -> BUREAU_ACTIVE_DEBT_TO_CREDIT (same formula as aggregate_bureau)
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from credit_risk.api.schemas import CATEGORICAL_FIELDS, Application, BureauSummary, ScoringRequest
from credit_risk.bureau import add_bureau_features
from credit_risk.explain import reason_codes, shap_contributions
from credit_risk.features import add_features, safe_ratio
from credit_risk.policy import assign_band

logger = logging.getLogger("credit_risk.predict")

METADATA_FILE = "model_metadata.json"
_ID = "SK_ID_CURR"  # temporary row id, only to reuse add_bureau_features' left join
MISSING = "missing"


@dataclass(frozen=True)
class LoadedModel:
    """The calibrated model plus everything the API reports or needs to score."""

    model: Any  # CalibratedClassifierCV(sigmoid, ensemble=False) around the LightGBM pipeline
    metadata: dict[str, Any]

    @property
    def input_columns(self) -> list[str]:
        return list(self.metadata["input_columns"])

    @property
    def t_low(self) -> float:
        return float(self.metadata["t_low"])

    @property
    def t_high(self) -> float:
        return float(self.metadata["t_high"])

    @property
    def p_star(self) -> float:
        return float(self.metadata["p_star"])

    @property
    def version(self) -> str:
        return str(self.metadata.get("git_commit", "unknown"))

    @property
    def base_pipeline(self) -> Any:
        """The LightGBM pipeline inside the calibrator (ensemble=False -> exactly one)."""
        return self.model.calibrated_classifiers_[0].estimator


def _major_minor(version: str) -> tuple[str, ...]:
    return tuple(version.split(".")[:2])


def load_model(model_dir: Path) -> LoadedModel:
    """Load model + metadata and refuse to serve anything inconsistent.

    Fails loudly (exception) rather than serving wrong scores: a missing file, a library
    version that cannot safely unpickle the model, or a schema that no longer produces
    the columns the model was trained on.
    """
    model_dir = Path(model_dir)
    meta_path = model_dir / METADATA_FILE
    if not meta_path.is_file():
        raise FileNotFoundError(f"{meta_path} not found (set MODEL_DIR or mount models/)")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    # Pickles are only safe with the library versions that wrote them. Patch releases are
    # allowed (bug fixes); a different minor version is refused.
    import lightgbm  # here, not at module level: only needed once a model is loaded

    for lib, installed in (("scikit-learn", sklearn.__version__), ("lightgbm", lightgbm.__version__)):
        saved = metadata["versions"][lib]
        if _major_minor(installed) != _major_minor(saved):
            raise RuntimeError(f"{lib} {installed} cannot load a model saved with {saved}")
        if installed != saved:
            logger.warning("%s %s differs from the saving version %s (patch only)", lib, installed, saved)

    model = joblib.load(model_dir / metadata["model_file"])
    if len(model.calibrated_classifiers_) != 1:
        raise RuntimeError("expected CalibratedClassifierCV(ensemble=False): one base model")
    loaded = LoadedModel(model=model, metadata=metadata)
    check_schema_matches(loaded)
    logger.info("Loaded model %s from %s", loaded.version, model_dir)
    return loaded


def serving_columns() -> list[str]:
    """Columns the request schema produces after feature engineering (no data needed)."""
    empty = pd.DataFrame({name: [np.nan] for name in Application.model_fields})
    return list(_build_frame(empty, [None]).columns)


def check_schema_matches(loaded: LoadedModel) -> None:
    """The API contract and the model must agree, or the service must not start."""
    produced, expected = set(serving_columns()), set(loaded.input_columns)
    if produced != expected:
        raise RuntimeError(
            "request schema and model disagree: "
            f"model needs but schema lacks {sorted(expected - produced)}; "
            f"schema adds {sorted(produced - expected)}"
        )
    model_categorical = set(loaded.metadata["column_groups"]["categorical"])
    if model_categorical != set(CATEGORICAL_FIELDS):
        diff = sorted(model_categorical ^ set(CATEGORICAL_FIELDS))
        raise RuntimeError(f"categorical columns differ between schema and model: {diff}")


def _build_frame(raw: pd.DataFrame, bureaus: list[BureauSummary | None]) -> pd.DataFrame:
    """Raw application rows + bureau summaries -> every feature, as in training."""
    raw = raw.copy()
    # Explicit dtypes: an all-null column would otherwise come out as 'object'.
    for col in raw.columns:
        if col in CATEGORICAL_FIELDS:
            raw[col] = raw[col].astype("object").where(raw[col].notna(), np.nan).astype("str")
        else:
            raw[col] = raw[col].astype("float64")
    raw[_ID] = np.arange(len(raw))

    frame = add_features(raw)

    present = [(i, b.model_dump()) for i, b in enumerate(bureaus) if b is not None]
    agg = pd.DataFrame(
        [row for _, row in present],
        index=pd.Index([i for i, _ in present], name=_ID),
        columns=list(BureauSummary.model_fields),
        dtype="float64",
    )
    agg["BUREAU_ACTIVE_DEBT_TO_CREDIT"] = safe_ratio(
        agg["BUREAU_ACTIVE_DEBT_SUM"], agg["BUREAU_ACTIVE_CREDIT_SUM"]
    )
    frame = add_bureau_features(frame, agg, _ID)
    # Training replaces these with engineered columns (and never uses the id).
    return frame.drop(columns=[_ID, "AMT_GOODS_PRICE", "DAYS_EMPLOYED"])


def requests_to_frame(requests: list[ScoringRequest], input_columns: list[str]) -> pd.DataFrame:
    """Validated requests -> model input frame, columns in the model's order."""
    raw = pd.DataFrame([r.application.model_dump() for r in requests])
    frame = _build_frame(raw, [r.bureau for r in requests])
    return frame[input_columns]


@dataclass(frozen=True)
class Score:
    p_default: float
    band: str


def score(loaded: LoadedModel, X: pd.DataFrame) -> list[Score]:
    """Calibrated P(default) and the policy band for each row."""
    p = loaded.model.predict_proba(X)[:, 1]
    bands = assign_band(p, loaded.t_low, loaded.t_high)
    return [Score(float(pi), str(bi)) for pi, bi in zip(p, bands)]


@dataclass(frozen=True)
class Reason:
    feature: str
    value: str | float
    contribution_log_odds: float
    odds_multiplier: float


def _display_value(value: Any, known_categories: set[str] | None) -> str | float:
    """Raw input value for a reason code: NaN -> "missing"; unseen categories flagged."""
    if value is None or pd.isna(value):
        return MISSING
    if known_categories is not None:
        return str(value) if str(value) in known_categories else f"{value} (unseen in training)"
    return float(value)


def explain(loaded: LoadedModel, X: pd.DataFrame, top_k: int) -> list[list[Reason]]:
    """Top-k features that pushed each applicant's risk UP (LightGBM TreeSHAP, log-odds).

    Explains the base LightGBM: sigmoid calibration is monotonic, so it rescales the
    probability but never changes which features push risk up.
    """
    pipeline = loaded.base_pipeline
    contributions = shap_contributions(pipeline, X)
    encoder = pipeline.named_steps["preprocess"].named_transformers_["categorical"]
    categories = {
        col: {str(c) for c in cats}
        for col, cats in zip(encoder.feature_names_in_, encoder.categories_)
    }
    out = []
    for (_, row), codes in zip(X.iterrows(), reason_codes(contributions, top_k)):
        out.append([
            Reason(
                feature=name,
                value=_display_value(row[name], categories.get(name)),
                contribution_log_odds=round(push, 6),
                odds_multiplier=round(math.exp(push), 4),
            )
            for name, push in codes
        ])
    return out
