# Credit Risk Service

[![CI](https://github.com/ADEdimeji-James/credit-risk-service/actions/workflows/ci.yml/badge.svg)](https://github.com/ADEdimeji-James/credit-risk-service/actions/workflows/ci.yml)

A credit default risk model served as a tested, containerised FastAPI service. A lender's
loan-application system sends one application and gets back a **calibrated probability of
default**, a **risk band** (approve / officer review / decline) and **reason codes**.

The model is a calibrated LightGBM trained on the Home Credit Default Risk data. It is
evaluated by **expected profit under a cost matrix**, not just by accuracy-style metrics.

> **Decision support only.** The service recommends; a person or the lender's own policy
> decides. Fully automated credit decisions carry legal duties (Nigeria Data Protection Act
> 2023 s.37; the EU AI Act lists credit scoring as high-risk, Annex III 5(b)).

## Results (hold-out, scored once)

61,503 applicants (20%, stratified) were held out at the start and scored **once**, after
every modelling and policy choice was frozen.

| Metric | Hold-out | 5-fold CV (out-of-fold) |
|---|---|---|
| PR-AUC (random = 0.081) | 0.254 | 0.245 |
| ROC-AUC | 0.762 | 0.760 |
| KS | 0.387 | 0.387 |
| Brier score | 0.0674 | 0.0677 |
| Expected calibration error | 0.0027 | 0.0023 |
| **Profit uplift vs approve-all** | **+₦2,052 per application** | +₦1,792 |
| Approval rate at p* | 95.6% | 95.8% |

**Business framing.** Costs come from a Stage 1 lending scenario: a ₦500,000 six-month loan
with a 25% flat fee and 30% recovery on default. Approving a defaulter costs
C_FN = ₦350,000; declining a good borrower loses the fee, C_FP = ₦125,000. The
profit-optimal threshold is p* = C_FP / (C_FP + C_FN) = 0.263. This is only optimal if the
probabilities are calibrated, which is why calibration was checked first.

The uplift is real but modest (about 2.4% on top of ₦86,654 per application from approving
everyone). The default rate is 8%, and most defaulters look like good borrowers on
application data.

**Risk bands (hold-out).** The bands are set on CV predictions for an assumed officer
capacity of 5% and an approval floor of 90%:

| Band | Rule | Share | Default rate |
|---|---|---|---|
| Approve | p ≤ 0.209 | 92.4% | 6.2% |
| Officer review | 0.209 < p ≤ 0.317 | 5.1% | 25.3% |
| Decline | p > 0.317 | 2.5% | 41.6% |

Plots: [profit curve](reports/policy/profit_curve.png) ·
[hold-out reliability](reports/holdout/reliability_holdout.png) ·
[SHAP summary](reports/explain/beeswarm.png). All tables are in
[`reports/`](reports/) (aggregates only).

## Architecture

```mermaid
flowchart TB
    C["Lender's loan-application system"]

    subgraph SERVE["Serving: Docker image (no data, no model inside)"]
        direction TB
        V["Pydantic schema validation<br/>all keys required, extra=forbid,<br/>impossible values rejected"]
        F["predict.requests_to_frame<br/>same feature functions as training<br/>→ 104 model columns"]
        M["Calibrated LightGBM<br/>(sigmoid, one base model)"]
        S["TreeSHAP on base LightGBM<br/>(pred_contrib) → reason codes"]
        B["assign_band<br/>approve / review / decline"]
        V --> F
        F --> M
        F --> S
        M --> B
    end

    C -->|"POST /predict, /explain"| V
    V -->|"invalid request"| E["422 with field errors"]
    B --> R["JSON response<br/>p_default, band, p*, thresholds,<br/>model_version, reasons"]
    S --> R

    subgraph TRAIN["Training: offline, local only"]
        direction LR
        D[("data/raw/<br/>Home Credit CSVs<br/>(git-ignored)")]
        T["CLI modules<br/>train → calibrate → policy<br/>→ explain → fairness → holdout"]
        ML[("MLflow<br/>mlflow.db + mlartifacts/")]
        RP["reports/<br/>aggregate tables and plots"]
        D --> T
        T --> ML
        T --> RP
    end

    MD[("models/<br/>credit_risk_model.joblib<br/>model_metadata.json<br/>(git-ignored)")]
    T -->|"holdout: final model + metadata"| MD
    MD -.->|"mounted read-only, loaded once at startup;<br/>startup fails on any mismatch"| M
```

Design points:

- **One source of truth for features.** The client sends raw facts only. The server
  computes every derived feature (ratios, employment flags, bureau ratios) with the same
  functions used in training. This prevents training-serving skew.
- **Fail at startup, not per request.** The service refuses to start if the model files are
  missing, if scikit-learn or LightGBM differ from the saving version by a minor version
  (pickle safety), or if the request schema no longer produces exactly the model's 104
  columns. CI checks that the container exits non-zero without a model.
- **Training dependencies stay out of the image.** MLflow, SHAP and matplotlib live in
  the `train`/`dev` extras. Reason codes use LightGBM's built-in TreeSHAP, which gives
  the same values as `shap.TreeExplainer` (checked: max difference 0.0). A test enforces
  that API modules never import training libraries.

## Data and licence

The data comes from the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)
Kaggle competition. The competition rules allow **non-commercial and educational use only,
with no redistribution**. For that reason:

- No data is committed, built into the Docker image, or downloaded in CI. Tests use
  synthetic fixtures only.
- The trained model is derived from the data, so it is **not** in git or in the image.
  It is mounted at run time.
- There is **no public hosted demo**, for the same reason. The service runs locally with
  Docker.
- `reports/` and the EDA notebook show aggregates only.

To get the data: join the competition on Kaggle and accept its rules. Then download
`application_train.csv` and `bureau.csv` into `data/raw/`:

```bash
kaggle competitions download -c home-credit-default-risk -f application_train.csv -p data/raw
kaggle competitions download -c home-credit-default-risk -f bureau.csv -p data/raw
# unzip the downloaded archives in data/raw/ if they arrive zipped
```

## How to run

### 1. Install (Python 3.12)

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -e . --no-deps
```

```bash
# macOS / Linux
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e . --no-deps
```

`requirements.txt` (runtime + API, what Docker installs) and `requirements-dev.txt`
(everything, what CI installs) are lock files compiled with `uv` from `pyproject.toml`.

### 2. Tests (no data needed)

```bash
pytest          # 129 tests, synthetic data only
```

### 3. Train and evaluate (needs the data)

Every step reads `configs/base.yaml`. You can override single values with
`--set key=value`.

```bash
python -m credit_risk.train     --config configs/base.yaml --run-name lgbm_bureau        # creates the hold-out IDs on first run; 5-fold CV
python -m credit_risk.calibrate --config configs/base.yaml --run-name calib_lgbm_bureau  # OOF predictions + calibration (~20 min)
python -m credit_risk.policy    --config configs/base.yaml                               # p*, band thresholds, recovery sensitivity
python -m credit_risk.explain   --config configs/base.yaml                               # global SHAP importance (~3 min)
python -m credit_risk.fairness  --config configs/base.yaml                               # segment and fairness audit
python -m credit_risk.holdout   --config configs/base.yaml                               # RUN ONCE: final model -> models/, hold-out scored
```

Browse the runs with `mlflow ui --backend-store-uri sqlite:///mlflow.db` (from the repo root).

### 4. Serve

```bash
# Local
uvicorn credit_risk.api.app:app --port 8000

# Docker (model mounted read-only, never copied into the image)
docker build -t credit-risk-service .
docker run --rm -p 8000:8000 -v "${PWD}/models:/app/models:ro" credit-risk-service
```

Open http://127.0.0.1:8000/docs for the interactive Swagger UI.

## API

| Endpoint | Returns |
|---|---|
| `GET /health` | status, model version, calibration method, thresholds, library versions |
| `POST /predict` | `p_default`, `band`, `p_star`, `t_low`, `t_high`, `model_version` |
| `POST /explain?top_k=5` | the `/predict` fields plus `reasons` (1–20) and a usage note |

Example call (with the service running):

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d @examples/request.json
```

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict `
  -ContentType "application/json" -InFile examples/request.json
```

**Request contract** ([`examples/request.json`](examples/request.json); values are invented):

```json
{
  "application": { "AMT_INCOME_TOTAL": 180000.0, "AMT_CREDIT": 500000.0, "...": "86 raw fields" },
  "bureau": { "BUREAU_N_CREDITS": 4, "BUREAU_N_ACTIVE": 2, "...": "11 pre-aggregated fields" }
}
```

- **Every key is required.** A field may be `null` only where the training data had
  missing values. A forgotten key returns 422 and is never filled with a silent NaN,
  because missingness itself predicts default.
- **No credit-bureau record means `"bureau": null`**
  ([`examples/request_no_bureau.json`](examples/request_no_bureau.json)), not zero counts.
  A bureau object must describe at least one credit, so contradictory states cannot be
  sent at all.
- **Unknown keys are rejected** (`extra="forbid"`). This catches typos, and it also
  rejects protected attributes (gender, age, family status), which are not model inputs.
- **Range checks reject only impossible values**, such as negative income or an external
  score above 1. Unusual but possible values are accepted. Unseen category values are
  accepted and flagged in `/explain`.
- **422 responses** list each invalid field. No model code runs for an invalid request.
- **Reason codes** show the features that pushed risk *up*, in log-odds and as an odds
  multiplier. They are meant to support review and decline decisions.

**Latency:** p95 is 120 ms for `/predict` and 163 ms for `/explain`, against a target of
under 300 ms. Measured in-process with the real model on a 16 GB Windows laptop
(`scripts/latency_check.py`).

## Methodology highlights

- **Leakage control.** The hold-out was split off first and scored once. All preprocessing
  is fitted inside CV folds. Bureau records are filtered to those dated before the
  application.
- **Model choice.** Models were compared on PR-AUC and expected profit, never on accuracy.
  LightGBM with bureau features beat logistic regression with bureau features in all 5
  folds (PR-AUC 0.245 vs 0.233; uplift ₦1,767 vs ₦1,344).
- **No class weights.** Class weights inflate probabilities, which breaks a cost-based
  threshold (Stage 4 finding). The model is trained on the natural class balance and then
  calibrated.
- **Calibration.** Sigmoid calibration fitted on nested out-of-fold predictions. It keeps
  the ranking (isotonic lost PR-AUC) and fixes over-prediction in the top bin.
- **Recovery sensitivity.** If recovery is 0% rather than 30%, keeping p* = 0.263 costs
  ₦695 per application. At 40% recovery it costs ₦28. Recovery is the assumption most
  worth checking with a real lender.

## Fairness audit and known limitations

Gender, age, family status and region rating are **excluded from inputs** and used only
for auditing. Findings:

- **Age 18–24 is over-predicted.** Predicted 14.3% vs actual 11.7% on the hold-out
  (+2.6 pp; +1.9 pp in CV). Young applicants are pushed toward review and decline more
  than their real risk justifies. `EXT_SOURCE_1` and employment length act as age proxies
  (correlation with age ≈ 0.6). On the hold-out, the "Separated" group (n = 3,930) is
  under-predicted by 1.3 pp.
- **False-positive-rate gaps follow base rates.** Examples: men 10.2% vs women 7.0%
  default; region rating 3 at 11.0% vs rating 1 at 4.7%. When base rates differ, a
  calibrated model cannot also equalise error rates (impossibility result).
- **No mitigation in v1.** The planned v2 experiment is to drop or constrain
  `EXT_SOURCE_1` and `YEARS_EMPLOYED`, then compare the 18–24 gap and profit on
  out-of-fold predictions.

Other limitations:

- **Approval-floor edge case.** If the 90% approval floor binds,
  `choose_band_thresholds` raises `t_high` but keeps `t_low`. The review band can then
  grow far beyond officer capacity. This does not happen on this data, but it is a known
  gap; v2 should shrink the band or move `t_low` too.
- **Selection bias.** The training data covers approved loans only, with no reject
  inference.
- **Target definition.** `TARGET` means "payment difficulty", which is broader than a
  write-off, so C_FN is an upper bound.
- **EDA scope.** EDA looked at all of `application_train`, including the hold-out rows.
  Only aggregate insights were used, and no tuning was done on the hold-out.
- **Out of scope.** Final decisions, loan limits and pricing, fraud, authentication, drift
  monitoring and retraining, and batch scoring.

## Repository layout

```
src/credit_risk/          package: config, data, features, bureau, pipeline, train,
                          evaluate, calibrate, policy, explain, fairness, holdout,
                          tracking, predict
src/credit_risk/api/      schemas.py (request/response contract), app.py (FastAPI)
configs/base.yaml         every setting: seeds, costs, model params, policy assumptions
tests/                    129 pytest tests on synthetic data
notebooks/01_eda.ipynb    EDA only (aggregates)
reports/                  aggregate evaluation tables and plots
scripts/latency_check.py  p95 latency against the 300 ms target
examples/                 sample requests (invented values)
Dockerfile, .dockerignore image: python:3.12-slim, non-root, healthcheck, no data/model
.github/workflows/ci.yml  tests, image build, "refuses to start without a model" check
pyproject.toml            dependencies and extras (api, train, dev); lock files alongside
```

## Tech stack

Python 3.12 · pandas 3 · scikit-learn 1.9 · LightGBM 4.7 · MLflow 3 · SHAP · FastAPI ·
Pydantic 2 · pytest · Docker · GitHub Actions · uv
