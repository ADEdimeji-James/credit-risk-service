"""SHAP explanations: global importance and per-applicant reason codes (Stage 6, step 4).

Usage (from anywhere, with the venv active):
    python -m credit_risk.explain --config configs/base.yaml

What SHAP gives: for one applicant, how much each feature pushed the model's score up or
down from the average score. The pushes add up exactly to the applicant's score
(log-odds of default). "Top reasons" = the largest upward pushes.

Design decisions:
- Explain the base LightGBM, not the calibrated model. The sigmoid calibrator is a
  monotonic function of the LightGBM score: it changes the probability scale, never which
  features push risk up. TreeSHAP on the trees is exact and fast.
- Two implementations, one answer. The API (Stage 8) uses LightGBM's built-in TreeSHAP,
  predict(..., pred_contrib=True): no shap package in the API image. The shap library is used
  here for the plots, and this script checks that both give the same numbers.
- The model explained is the pipeline refitted on the whole training part. With
  calibration ensemble=false, that is exactly the base model inside the calibrated model.
- Units are log-odds. A push of +0.2 multiplies the odds of default by e^0.2 ~= 1.22.
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from credit_risk.config import load_config, project_root_for
from credit_risk.pipeline import build_pipeline
from credit_risk.tracking import git_commit, setup_mlflow

logger = logging.getLogger("credit_risk.explain")

# Proxies flagged in the EDA (age, region); checked for rank in the importance table.
PROXY_FEATURES = ("EXT_SOURCE_1", "EMPLOYED_PLACEHOLDER", "YEARS_EMPLOYED", "REGION_RATING_CLIENT_W_CITY")


def shap_contributions(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP values (log-odds) per model feature, from LightGBM's built-in TreeSHAP.

    One row per applicant; columns = model features + "base_value".
    Each row sums to that applicant's raw log-odds score.
    """
    X_model = pipeline.named_steps["preprocess"].transform(X)  # pandas, real feature names
    contrib = pipeline.named_steps["model"].predict(X_model, pred_contrib=True)
    return pd.DataFrame(contrib, index=X.index, columns=[*X_model.columns, "base_value"])


def reason_codes(contributions: pd.DataFrame, top_k: int) -> list[list[tuple[str, float]]]:
    """For each applicant: the top_k features that pushed P(default) UP, largest first."""
    values = contributions.drop(columns="base_value")
    out = []
    for _, row in values.iterrows():
        up = row[row > 0].sort_values(ascending=False).head(top_k)
        out.append([(name, float(v)) for name, v in up.items()])
    return out


def plot_importance(importance: pd.DataFrame, path: Path, top: int = 20) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = importance.head(top).iloc[::-1]  # largest at the top
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(data.index, data["mean_abs_shap"])
    ax.set(xlabel="mean |SHAP| (log-odds)", title=f"Global feature importance, top {top}")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    # Training-only imports, kept out of module scope so the API can import
    # shap_contributions and reason_codes without mlflow.
    import mlflow

    from credit_risk.train import prepare_training_data

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--run-name", default="shap_lgbm_bureau")
    args = parser.parse_args(argv)
    config = load_config(args.config, args.overrides)
    if config.model.name != "lightgbm":
        raise SystemExit("explain.py uses TreeSHAP: run it with model.name=lightgbm")

    data = prepare_training_data(config)
    pipeline = build_pipeline(config.model.name, config.model.active_params, data.groups, config.seed)
    start = time.perf_counter()
    pipeline.fit(data.X, data.y)
    logger.info("Fitted on %d rows in %.0fs", len(data.X), time.perf_counter() - start)

    # Stratified sample: same default rate as the training part, fixed seed.
    sample_idx, _ = train_test_split(
        data.X.index, train_size=config.explain.sample_size, stratify=data.y, random_state=config.seed
    )
    X_s = data.X.loc[sample_idx]
    start = time.perf_counter()
    contrib = shap_contributions(pipeline, X_s)
    logger.info("LightGBM TreeSHAP on %d rows in %.0fs", len(X_s), time.perf_counter() - start)

    # Check 1: SHAP values add up to the model's raw score (log-odds).
    X_model = pipeline.named_steps["preprocess"].transform(X_s)
    raw_score = pipeline.named_steps["model"].predict(X_model, raw_score=True)
    additivity_error = float(np.abs(contrib.sum(axis=1).to_numpy() - raw_score).max())

    # Check 2: the shap library gives the same values (and draws the beeswarm plot).
    import shap  # train extra; not needed by the API

    start = time.perf_counter()
    explanation = shap.TreeExplainer(pipeline.named_steps["model"])(X_model)
    if len(explanation.shape) == 3:  # some versions return both classes for binary models
        explanation = explanation[:, :, 1]
    logger.info("shap.TreeExplainer on %d rows in %.0fs", len(X_s), time.perf_counter() - start)
    library_error = float(np.abs(explanation.values - contrib.drop(columns="base_value").to_numpy()).max())

    # Global importance: average size of the push (mean |SHAP|) and its average direction.
    values = contrib.drop(columns="base_value")
    importance = pd.DataFrame({
        "mean_abs_shap": values.abs().mean(),
        "mean_shap": values.mean(),
    }).sort_values("mean_abs_shap", ascending=False)
    importance["rank"] = np.arange(1, len(importance) + 1)
    importance["share_of_total"] = importance["mean_abs_shap"] / importance["mean_abs_shap"].sum()

    # Local examples: applicants whose raw P(default) is closest to low / near p* / high.
    p_s = pipeline.predict_proba(X_s)[:, 1]
    targets = {"low_risk": 0.03, "near_p_star": config.costs.threshold, "high_risk": 0.50}
    examples = []
    for label, target in targets.items():
        pos = int(np.argmin(np.abs(p_s - target)))
        codes = reason_codes(contrib.iloc[[pos]], config.explain.top_k)[0]
        for rank, (feature, push) in enumerate(codes, start=1):
            examples.append({
                "example": label, "p_raw": float(p_s[pos]), "rank": rank, "feature": feature,
                "value": X_model.iloc[pos][feature], "shap": push,
                "odds_multiplier": float(np.exp(push)),
            })
    examples_df = pd.DataFrame(examples)

    report_dir = project_root_for(Path(args.config)) / "reports" / "explain"
    report_dir.mkdir(parents=True, exist_ok=True)
    importance.to_csv(report_dir / "global_importance.csv", index_label="feature")
    plot_importance(importance, report_dir / "importance_bar.png")
    import matplotlib.pyplot as plt

    shap.plots.beeswarm(explanation, max_display=20, show=False)
    plt.gcf().set_size_inches(9, 8)
    plt.tight_layout()
    plt.savefig(report_dir / "beeswarm.png", dpi=120)
    plt.close("all")
    # Per-applicant rows (real feature values) -> git-ignored data/, not reports/.
    examples_path = config.paths.processed_dir / "shap_examples.csv"
    examples_df.to_csv(examples_path, index=False)

    setup_mlflow(config)
    with mlflow.start_run(run_name=args.run_name) as run:
        mlflow.set_tags({"stage": "6", "step": "shap", "git_commit": git_commit(args.config)})
        mlflow.log_params({"sample_size": config.explain.sample_size, "top_k": config.explain.top_k,
                           "shap_version": shap.__version__})
        mlflow.log_metrics({"additivity_error": additivity_error, "library_vs_lightgbm_error": library_error})
        mlflow.log_artifacts(str(report_dir), artifact_path="explain")

    pd.set_option("display.width", 160)
    print("\n=== SHAP checks ===")
    print(f"max |sum(SHAP) - raw score|         : {additivity_error:.2e}  (should be ~0)")
    print(f"max |shap library - LightGBM contrib|: {library_error:.2e}  (should be ~0)")
    print("\n=== Global importance, top 20 ===")
    print(importance.head(20).to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nProxy features (EDA): rank of", ", ".join(PROXY_FEATURES))
    print(importance.loc[[f for f in PROXY_FEATURES if f in importance.index], ["rank", "mean_abs_shap"]]
          .to_string(float_format=lambda v: f"{v:.4f}"))
    print("\n=== Reason codes (top pushes UP) for three applicants ===")
    print(examples_df.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    print(f"\nreports: {report_dir} | examples: {examples_path} | MLflow run id: {run.info.run_id}")


if __name__ == "__main__":
    main()
