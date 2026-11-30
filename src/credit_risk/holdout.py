"""Final model and the one-time hold-out evaluation (Stage 6, step 6).

Usage (from anywhere, with the venv active). RUN ONCE, after the policy is frozen:
    python -m credit_risk.holdout --config configs/base.yaml

Flow:
    training part (246,008 rows) -> fit the FINAL model: the LightGBM pipeline wrapped in
        CalibratedClassifierCV(method=policy.method, ensemble=false) -- exactly the set-up chosen
        on OOF predictions
    band thresholds t_low / t_high -> recomputed from the OOF file (same function, same inputs,
        so the same numbers as credit_risk.policy): frozen BEFORE the hold-out is scored
    hold-out (61,503 rows, untouched since Stage 4) -> scored once: ranking, calibration,
        profit at p*, bands, officer scenarios, fairness table; OOF numbers printed alongside
    final model saved to models/ (git-ignored) + metadata JSON for the API, and logged to MLflow

Rule: nothing is tuned after this runs. If the hold-out disagrees with CV, we report it.
"""

import argparse
import json
import logging
import platform
import time
from pathlib import Path

import joblib
import lightgbm
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold

from credit_risk.calibrate import plot_reliability
from credit_risk.config import config_to_dict, load_config, project_root_for
from credit_risk.data import load_applications, load_or_create_holdout_ids, split_train_holdout
from credit_risk.evaluate import calibration_metrics, calibration_table, evaluate_predictions
from credit_risk.fairness import add_age_band, fairness_table, print_table
from credit_risk.features import select_model_inputs
from credit_risk.pipeline import build_pipeline
from credit_risk.policy import assign_band, band_summary, choose_band_thresholds, officer_scenarios
from credit_risk.tracking import git_commit, setup_mlflow
from credit_risk.train import add_all_features, prepare_training_data

logger = logging.getLogger("credit_risk.holdout")

MODEL_FILE = "credit_risk_model.joblib"
METADATA_FILE = "model_metadata.json"


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--run-name", default="holdout_final")
    args = parser.parse_args(argv)
    config = load_config(args.config, args.overrides)
    pol, costs = config.policy, config.costs
    root = project_root_for(Path(args.config))

    # 1. Freeze the policy from OOF predictions (before the hold-out is touched).
    oof = pd.read_parquet(config.paths.processed_dir / f"oof_{pol.oof_run}.parquet")
    y_oof = oof[config.data.target_col].to_numpy()
    p_oof = oof[f"p_{pol.method}"].to_numpy(dtype=np.float64)
    t_low, t_high = choose_band_thresholds(p_oof, costs, pol.review_share, pol.approval_floor)
    logger.info("Policy frozen from OOF: p*=%.4f t_low=%.4f t_high=%.4f", costs.threshold, t_low, t_high)

    # 2. Final model on the whole training part.
    data = prepare_training_data(config)
    pipeline = build_pipeline(config.model.name, config.model.active_params, data.groups, config.seed)
    if pol.method == "raw":
        model = pipeline
    else:
        inner = StratifiedKFold(n_splits=config.calibration.inner_folds, shuffle=True, random_state=config.seed)
        model = CalibratedClassifierCV(pipeline, method=pol.method, cv=inner,
                                       ensemble=config.calibration.ensemble)
    start = time.perf_counter()
    model.fit(data.X, data.y)
    logger.info("Final model fitted in %.0fs", time.perf_counter() - start)

    # 3. The hold-out: same loading and features as training, scored once.
    df = load_applications(config.paths.train_path)
    holdout_ids = load_or_create_holdout_ids(df, config)  # validates the saved file
    _, holdout_df = split_train_holdout(df, holdout_ids, config.data.id_col)
    frame_h = add_all_features(holdout_df, config)
    X_h, y_h = select_model_inputs(frame_h, config)
    if list(X_h.columns) != list(data.X.columns):
        raise ValueError("hold-out columns differ from training columns")
    y_h = y_h.to_numpy()
    p_h = model.predict_proba(X_h)[:, 1]
    logger.info("Scored hold-out: %d rows, default rate %.4f", len(y_h), y_h.mean())

    n_bins = config.calibration.n_bins
    results = {}
    for name, y, p in (("holdout", y_h, p_h), ("oof", y_oof, p_oof)):
        m = evaluate_predictions(y, p, costs.threshold, costs)
        m.update(calibration_metrics(y, p, n_bins))
        m.update({f"band_uplift_{k}": v for k, v in officer_scenarios(y, p, t_low, t_high, costs).items()})
        results[name] = m
    comparison = pd.DataFrame(results)
    bands_h = assign_band(p_h, t_low, t_high)
    bands_table = band_summary(y_h, p_h, bands_h, costs)
    fair = fairness_table(add_age_band(frame_h, config), y_h, p_h, bands_h, config)

    # 4. Save reports (aggregates), predictions (row level -> data/), model (models/).
    report_dir = root / "reports" / "holdout"
    report_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(report_dir / "holdout_vs_oof.csv", index_label="metric")
    bands_table.to_csv(report_dir / "bands_holdout.csv", index=False)
    fair.to_csv(report_dir / "fairness_holdout.csv", index=False)
    plot_reliability({"hold-out": calibration_table(y_h, p_h, n_bins),
                      "OOF (CV)": calibration_table(y_oof, p_oof, n_bins)},
                     report_dir / "reliability_holdout.png")
    keep = [config.data.id_col, config.data.target_col,
            *config.features.protected_cols, *config.features.audit_cols]
    frame_h[keep].assign(p_default=p_h, band=bands_h).to_parquet(
        config.paths.processed_dir / "holdout_predictions.parquet", index=False)

    model_dir = root / "models"
    model_dir.mkdir(exist_ok=True)
    joblib.dump(model, model_dir / MODEL_FILE)
    metadata = {
        "model_file": MODEL_FILE,
        "git_commit": git_commit(args.config),
        "calibration": pol.method,
        "p_star": costs.threshold, "t_low": t_low, "t_high": t_high,
        "bands": "approve if P <= t_low; review if t_low < P <= t_high; decline if P > t_high",
        "input_columns": list(data.X.columns),
        "column_groups": data.groups.as_dict(),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "lightgbm": lightgbm.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "holdout": {k: float(v) for k, v in results["holdout"].items()},
    }
    (model_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    setup_mlflow(config)
    with mlflow.start_run(run_name=args.run_name) as run:
        mlflow.set_tags({"stage": "6", "step": "holdout", "git_commit": metadata["git_commit"]})
        mlflow.log_params({"method": pol.method, "t_low": round(t_low, 4), "t_high": round(t_high, 4),
                           "n_train_rows": len(data.X), "n_holdout_rows": len(y_h)})
        mlflow.log_dict(config_to_dict(config), "config_resolved.yaml")
        mlflow.log_metrics({f"holdout_{k}": float(v) for k, v in results["holdout"].items()})
        mlflow.log_artifacts(str(report_dir), artifact_path="holdout")
        mlflow.log_dict(metadata, METADATA_FILE)
        mlflow.sklearn.log_model(model, name="model", serialization_format="pickle")

    pd.set_option("display.width", 220)
    print(f"\n=== Hold-out ({len(y_h):,} rows, scored once) vs 5-fold OOF ===")
    print(comparison.to_string(float_format=lambda v: f"{v:,.4f}"))
    print(f"\nBands on the hold-out (t_low {t_low:.4f}, t_high {t_high:.4f}):")
    print(bands_table.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    print("\nFairness on the hold-out:")
    print_table(fair)
    print(f"\nmodel: {model_dir / MODEL_FILE} | reports: {report_dir} | MLflow run id: {run.info.run_id}")


if __name__ == "__main__":
    main()
