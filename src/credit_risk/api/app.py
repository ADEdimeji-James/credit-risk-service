"""FastAPI service: /health, /predict, /explain.

Run locally (venv active, from the repo root):
    uvicorn credit_risk.api.app:app --port 8000
Then open http://127.0.0.1:8000/docs for the interactive request form.

Design decisions:
- The model is loaded ONCE at startup (lifespan), from MODEL_DIR (default ./models).
  If it is missing or inconsistent, startup fails and the process exits: a service that
  cannot score must not accept traffic. Docker and any orchestrator see the crash at once,
  instead of a "healthy" container that answers every request with 500.
- Endpoints are plain `def`, not `async def`: scoring is CPU work. FastAPI runs plain
  functions in a thread pool, so one slow request does not block the event loop.
- Validation errors (422) come from the pydantic schema before any model code runs.
- Decision support only: the response is a probability, a band and reasons; the lender
  makes the decision (Stage 1: NDPA 2023 s.37, EU AI Act Annex III 5(b)).
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query, Request

from credit_risk import predict
from credit_risk.api.schemas import (
    ExplanationResponse,
    HealthResponse,
    PredictionResponse,
    ReasonCode,
    ScoringRequest,
)

logger = logging.getLogger("credit_risk.api")

REASONS_NOTE = (
    "Reason codes explain why risk is HIGHER than average; they are meant for review and "
    "decline decisions. For an approved applicant they show the main risk factors only."
)


def create_app(model_dir: Path | None = None) -> FastAPI:
    """Build the app. model_dir=None -> read MODEL_DIR at startup (Docker, uvicorn)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        directory = model_dir or Path(os.environ.get("MODEL_DIR", "models"))
        app.state.model = predict.load_model(directory)  # raises -> startup fails
        yield

    app = FastAPI(
        title="Credit Risk Service",
        version="0.1.0",
        description="Probability of default, risk band and reason codes for one loan application.",
        lifespan=lifespan,
    )

    def _prediction(loaded: predict.LoadedModel, s: predict.Score) -> dict:
        return {
            "p_default": s.p_default,
            "band": s.band,
            "p_star": loaded.p_star,
            "t_low": loaded.t_low,
            "t_high": loaded.t_high,
            "model_version": loaded.version,
        }

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        loaded: predict.LoadedModel = request.app.state.model
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_version=loaded.version,
            calibration=str(loaded.metadata.get("calibration", "unknown")),
            t_low=loaded.t_low,
            t_high=loaded.t_high,
            versions={k: str(v) for k, v in loaded.metadata["versions"].items()},
        )

    @app.post("/predict", response_model=PredictionResponse)
    def predict_one(body: ScoringRequest, request: Request) -> PredictionResponse:
        loaded: predict.LoadedModel = request.app.state.model
        X = predict.requests_to_frame([body], loaded.input_columns)
        [result] = predict.score(loaded, X)
        return PredictionResponse(**_prediction(loaded, result))

    @app.post("/explain", response_model=ExplanationResponse)
    def explain_one(
        body: ScoringRequest,
        request: Request,
        top_k: int = Query(5, ge=1, le=20, description="Number of reason codes"),
    ) -> ExplanationResponse:
        loaded: predict.LoadedModel = request.app.state.model
        X = predict.requests_to_frame([body], loaded.input_columns)
        [result] = predict.score(loaded, X)
        [reasons] = predict.explain(loaded, X, top_k)
        return ExplanationResponse(
            **_prediction(loaded, result),
            reasons=[ReasonCode(**vars(r)) for r in reasons],
            note=REASONS_NOTE,
        )

    return app


app = create_app()  # what `uvicorn credit_risk.api.app:app` serves; loads nothing on import
