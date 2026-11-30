"""Out-of-fold predictions and probability calibration (Stage 6, steps 1-2).

Usage (from anywhere, with the venv active):
    python -m credit_risk.calibrate --config configs/base.yaml --run-name calib_lgbm_bureau
    python -m credit_risk.calibrate --config configs/base.yaml --set model.name=logistic_regression --set "calibration.methods=[]" --run-name calib_lr_bureau

Flow:
    same training part and the same 5 outer folds as train.py (hold-out untouched)
    -> in every outer fold, fit on the 4 training folds:
         raw       = the pipeline as in Stage 5
         sigmoid   = CalibratedClassifierCV(pipeline, method="sigmoid")   } calibrator learned from
         isotonic  = CalibratedClassifierCV(pipeline, method="isotonic")  } inner 5-fold CV inside
                                                                           } the training folds only
    -> each model scores the 5th fold, which none of them has seen
       => one out-of-fold (OOF) P(default) per applicant and per method
    -> per-fold metrics: ranking (PR-AUC, ROC-AUC, KS), calibration (Brier, log loss, ECE),
       profit at p* = 0.263; pooled reliability table and plot; best threshold in hindsight
    -> OOF predictions saved to data/processed/ (steps 3-5 read them); results logged to MLflow
"""

import argparse
import logging
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from credit_risk.config import Config, config_to_dict, load_config, project_root_for
from credit_risk.evaluate import (
    approve_all_profit,
    calibration_metrics,
    calibration_table,
    evaluate_predictions,
    expected_profit_per_application,
)
from credit_risk.pipeline import build_pipeline
from credit_risk.tracking import git_commit, setup_mlflow
from credit_risk.train import outer_folds, prepare_training_data

logger = logging.getLogger("credit_risk.calibrate")

RAW = "raw"
# Thresholds tried for the "best threshold in hindsight" check (0.020, 0.025, ..., 0.795).
THRESHOLD_GRID = np.round(np.arange(0.02, 0.80, 0.005), 3)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="path to a YAML config file")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
        help="override one setting, e.g. calibration.inner_folds=3 (repeatable)",
    )
    parser.add_argument(
        "--run-name", default="calibration",
        help="MLflow run name; also names the OOF file and the report folder",
    )
    return parser.parse_args(argv)


def build_candidates(pipeline: Pipeline, config: Config) -> dict[str, BaseEstimator]:
    """The raw pipeline plus one calibrated version per method, all unfitted.

    CalibratedClassifierCV(cv=inner, ensemble=False), when fitted on the training folds:
      1. inner CV: fits the pipeline 5 times, each time predicting the inner part it did
         not see -> an honest raw score for every training row;
      2. fits the calibrator (sigmoid or isotonic) on those scores vs the true labels;
      3. refits the pipeline once on all the training rows.
    Result: ONE pipeline + ONE calibrator. predict_proba = calibrator(pipeline score).
    (ensemble=True would keep 5 pipeline/calibrator pairs and average them: 5x the model
    size and latency in the API, and no single model for SHAP to explain.)
    """
    candidates: dict[str, BaseEstimator] = {RAW: clone(pipeline)}
    for method in config.calibration.methods:
        inner = StratifiedKFold(
            n_splits=config.calibration.inner_folds, shuffle=True, random_state=config.seed
        )
        candidates[method] = CalibratedClassifierCV(
            clone(pipeline), method=method, cv=inner, ensemble=config.calibration.ensemble
        )
    return candidates


def out_of_fold_predictions(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, config: Config
) -> pd.DataFrame:
    """One OOF P(default) per applicant and per candidate, plus the fold it was scored in."""
    names = [RAW, *config.calibration.methods]
    oof = pd.DataFrame(np.nan, index=X.index, columns=[f"p_{name}" for name in names])
    oof.insert(0, "fold", 0)
    n_folds = config.split.cv_folds
    for fold, (train_idx, valid_idx) in enumerate(outer_folds(config).split(X, y), start=1):
        X_train, y_train, X_valid = X.iloc[train_idx], y.iloc[train_idx], X.iloc[valid_idx]
        oof.iloc[valid_idx, oof.columns.get_loc("fold")] = fold
        for name, model in build_candidates(pipeline, config).items():
            start = time.perf_counter()
            model.fit(X_train, y_train)  # learns from the 4 training folds only
            p_default = model.predict_proba(X_valid)[:, 1]  # scores the unseen 5th fold
            oof.iloc[valid_idx, oof.columns.get_loc(f"p_{name}")] = p_default
            logger.info(
                f"fold {fold}/{n_folds}  {name:>8}  mean P(default) {p_default.mean():.4f} "
                f"(observed {y.iloc[valid_idx].mean():.4f})  {time.perf_counter() - start:.0f}s"
            )
    return oof


def per_fold_metrics(
    oof: pd.DataFrame, y: np.ndarray, names: list[str], config: Config
) -> pd.DataFrame:
    """One row per (method, fold): ranking, profit at p* and calibration metrics."""
    rows = []
    for name in names:
        p_all = oof[f"p_{name}"].to_numpy()
        for fold, idx in oof.groupby("fold").indices.items():  # idx = row positions
            row: dict = {"method": name, "fold": int(fold)}
            row.update(evaluate_predictions(y[idx], p_all[idx], config.costs.threshold, config.costs))
            row.update(calibration_metrics(y[idx], p_all[idx], config.calibration.n_bins))
            rows.append(row)
    return pd.DataFrame(rows)


def best_threshold_in_hindsight(
    y: np.ndarray, p_default: np.ndarray, config: Config
) -> tuple[float, float]:
    """Threshold with the highest pooled OOF profit, and that profit.

    Optimistic by construction (chosen after seeing the answers). Used only as a yardstick:
    if p* = 0.263 on calibrated probabilities earns close to this, calibration has done
    its job and no threshold tuning is needed.
    """
    profits = [expected_profit_per_application(y, p_default, t, config.costs) for t in THRESHOLD_GRID]
    best = int(np.argmax(profits))
    return float(THRESHOLD_GRID[best]), float(profits[best])


def summarise_methods(
    fold_df: pd.DataFrame, oof: pd.DataFrame, y: np.ndarray, names: list[str], config: Config
) -> pd.DataFrame:
    """Mean and std over folds per method, plus the pooled hindsight threshold."""
    metric_cols = [c for c in fold_df.columns if c not in ("method", "fold")]
    grouped = fold_df.groupby("method", sort=False)[metric_cols]
    summary = grouped.mean().add_suffix("_mean").join(grouped.std(ddof=1).add_suffix("_std"))
    floor = approve_all_profit(y, config.costs)
    for name in names:
        threshold, profit = best_threshold_in_hindsight(y, oof[f"p_{name}"].to_numpy(), config)
        summary.loc[name, "hindsight_threshold"] = threshold
        summary.loc[name, "hindsight_uplift"] = profit - floor
    return summary


def plot_reliability(tables: dict[str, pd.DataFrame], path: Path) -> None:
    """Reliability curves: full range, and zoomed on 0-0.3 where most applicants are."""
    import matplotlib  # dev extra; imported here so the API never needs it

    matplotlib.use("Agg")  # write a file, no window
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    full_top = max(max(t["mean_predicted"].max(), t["observed_rate"].max()) for t in tables.values())
    for ax, top, title in ((axes[0], full_top, "Full range"), (axes[1], 0.3, "Zoom: 0 to 0.3")):
        ax.plot([0, top], [0, top], ls="--", color="grey", lw=1, label="perfect calibration")
        for name, table in tables.items():
            ax.plot(table["mean_predicted"], table["observed_rate"], marker="o", ms=3, lw=1.5, label=name)
        ax.set(xlim=(0, top), ylim=(0, top), title=title,
               xlabel="mean predicted P(default) in bin", ylabel="observed default rate in bin")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper left")
    fig.suptitle("Reliability on out-of-fold predictions (20 equal-count bins)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    config = load_config(args.config, args.overrides)
    names = [RAW, *config.calibration.methods]

    data = prepare_training_data(config)
    pipeline = build_pipeline(config.model.name, config.model.active_params, data.groups, config.seed)

    oof = out_of_fold_predictions(pipeline, data.X, data.y, config)
    y = data.y.to_numpy()
    fold_df = per_fold_metrics(oof, y, names, config)
    summary = summarise_methods(fold_df, oof, y, names, config)
    tables = {name: calibration_table(y, oof[f"p_{name}"], config.calibration.n_bins) for name in names}

    # OOF file for steps 3-5: ID, target, protected + audit columns, fold, P(default) per method.
    # Row-level data derived from the licensed dataset -> stays in data/ (git-ignored).
    keep = [config.data.id_col, config.data.target_col,
            *config.features.protected_cols, *config.features.audit_cols]
    oof_path = config.paths.processed_dir / f"oof_{args.run_name}.parquet"
    pd.concat([data.frame[keep], oof], axis=1).to_parquet(oof_path, index=False)
    logger.info("Saved OOF predictions: %s", oof_path)

    # Aggregate reports (no row-level data): safe to keep in the repo.
    report_dir = project_root_for(Path(args.config)) / "reports" / "calibration" / args.run_name
    report_dir.mkdir(parents=True, exist_ok=True)
    fold_df.to_csv(report_dir / "metrics_per_fold.csv", index=False)
    summary.to_csv(report_dir / "summary.csv", index_label="method")
    pd.concat(tables, names=["method"]).to_csv(report_dir / "reliability.csv")
    plot_reliability(tables, report_dir / "reliability.png")

    setup_mlflow(config)
    with mlflow.start_run(run_name=args.run_name) as run:
        mlflow.set_tags({"stage": "6", "step": "calibration", "git_commit": git_commit(args.config)})
        mlflow.log_params({
            "model": config.model.name,
            "bureau_enabled": config.bureau.enabled,
            "methods": ",".join(names),
            "inner_folds": config.calibration.inner_folds,
            "ensemble": config.calibration.ensemble,
            "n_bins": config.calibration.n_bins,
            "seed": config.seed,
            "cv_folds": config.split.cv_folds,
            "threshold": round(config.costs.threshold, 4),
            "n_train_rows": len(data.X),
        })
        mlflow.log_dict(config_to_dict(config), "config_resolved.yaml")
        metric_cols = [c for c in fold_df.columns if c not in ("method", "fold")]
        for row in fold_df.to_dict("records"):
            mlflow.log_metrics(
                {f"{row['method']}_fold_{k}": float(row[k]) for k in metric_cols}, step=row["fold"]
            )
        mlflow.log_metrics(
            {f"{name}_{col}": float(value) for name, r in summary.iterrows() for col, value in r.items()}
        )
        mlflow.log_artifacts(str(report_dir), artifact_path="calibration")

    show = [
        "brier_mean", "log_loss_mean", "ece_mean", "mean_predicted_mean", "observed_rate_mean",
        "pr_auc_mean", "roc_auc_mean", "ks_mean",
        "profit_uplift_mean", "profit_uplift_std", "approval_rate_mean", "default_capture_rate_mean",
        "hindsight_threshold", "hindsight_uplift",
    ]
    print("\n=== Calibration summary (5-fold OOF; mean over folds unless 'hindsight') ===")
    print(summary[show].T.to_string(float_format=lambda v: f"{v:,.4f}"))
    print(f"\nthreshold p* = {config.costs.threshold:.4f} | OOF file: {oof_path}")
    print(f"reports: {report_dir} | MLflow run id: {run.info.run_id}")


if __name__ == "__main__":
    main()
