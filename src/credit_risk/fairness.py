"""Segment and fairness audit of the decision policy (Stage 6, step 5).

Usage (from anywhere, with the venv active):
    python -m credit_risk.fairness --config configs/base.yaml

Reads the OOF predictions (credit_risk.calibrate) and applies the bands from credit_risk.policy.
Protected attributes are NOT model inputs; they were kept aside only for this audit.

Per group (gender, age band, family status, region rating):
- default_rate         the group's real base rate (groups differ before any model)
- calibration_gap      mean predicted - observed. ~0 = "a predicted 20% means 20% in every
                       group": equal risk is scored equally. The main fairness check for a score.
- approve/review/decline rates
- fpr  = repayers declined / repayers         harm to good borrowers in the group
- fnr  = defaulters auto-approved / defaulters losses the lender takes on the group
- roc_auc within the group: does the model rank this group's applicants as well as others?
Flags compare each group with the overall rate (tolerances in configs/base.yaml).

Known limit (impossibility result, Kleinberg et al. 2016; Chouldechova 2017): when base rates
differ between groups, a model cannot be calibrated in every group AND have equal FPR and FNR.
This audit reports both and flags gaps; choosing which to prioritise is a policy decision.
"""

import argparse
import logging
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from credit_risk.config import Config, load_config, project_root_for
from credit_risk.policy import assign_band, choose_band_thresholds
from credit_risk.train import _git_commit, _setup_mlflow

logger = logging.getLogger("credit_risk.fairness")

DAYS_PER_YEAR = 365.25


def add_age_band(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """AGE_BAND from DAYS_BIRTH (negative days before the application)."""
    edges = config.fairness.age_bins
    labels = [f"{int(lo)}-{int(hi) - 1}" for lo, hi in zip(edges[:-2], edges[1:-1])] + [f"{int(edges[-2])}+"]
    age = -df["DAYS_BIRTH"] / DAYS_PER_YEAR
    return df.assign(AGE_BAND=pd.cut(age, bins=edges, right=False, labels=labels).astype("str"))


def _rates(y: np.ndarray, p: np.ndarray, band: np.ndarray) -> dict[str, float]:
    repayers, defaulters = y == 0, y == 1
    return {
        "n": int(len(y)),
        "default_rate": float(y.mean()),
        "mean_predicted": float(p.mean()),
        "calibration_gap": float(p.mean() - y.mean()),
        "approve_rate": float((band == "approve").mean()),
        "review_rate": float((band == "review").mean()),
        "decline_rate": float((band == "decline").mean()),
        "fpr": float((band[repayers] == "decline").mean()) if repayers.any() else np.nan,
        "fnr": float((band[defaulters] == "approve").mean()) if defaulters.any() else np.nan,
        "roc_auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan,
    }


def fairness_table(df: pd.DataFrame, y: np.ndarray, p: np.ndarray, band: np.ndarray,
                   config: Config) -> pd.DataFrame:
    """One row per (attribute, group), plus an "ALL" row, with gap flags."""
    fc = config.fairness
    overall = _rates(y, p, band)
    rows = [{"attribute": "ALL", "group": "all", **overall}]
    for attribute in fc.attributes:
        values = df[attribute].astype("str").fillna("missing").to_numpy()
        for group in sorted(pd.unique(values)):
            m = values == group
            rows.append({"attribute": attribute, "group": group, **_rates(y[m], p[m], band[m])})
    table = pd.DataFrame(rows)
    table["share"] = table["n"] / len(y)
    table["fpr_ratio"] = table["fpr"] / overall["fpr"]
    table["fnr_ratio"] = table["fnr"] / overall["fnr"]
    big = table["n"] >= fc.min_group_size
    table["flag_calibration"] = big & (table["calibration_gap"].abs() > fc.calibration_gap_tolerance)
    table["flag_fpr"] = big & (table["fpr_ratio"] > fc.error_ratio_tolerance)
    table["flag_fnr"] = big & (table["fnr_ratio"] > fc.error_ratio_tolerance)
    table["too_small"] = ~big
    return table


def print_table(table: pd.DataFrame) -> None:
    cols = ["attribute", "group", "n", "default_rate", "mean_predicted", "calibration_gap",
            "decline_rate", "review_rate", "fpr", "fpr_ratio", "fnr", "fnr_ratio", "roc_auc",
            "flag_calibration", "flag_fpr", "flag_fnr", "too_small"]
    pd.set_option("display.width", 220)
    print(table[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    config = load_config(args.config, args.overrides)
    pol = config.policy

    oof = add_age_band(pd.read_parquet(config.paths.processed_dir / f"oof_{pol.oof_run}.parquet"), config)
    y = oof[config.data.target_col].to_numpy()
    p = oof[f"p_{pol.method}"].to_numpy(dtype=np.float64)
    t_low, t_high = choose_band_thresholds(p, config.costs, pol.review_share, pol.approval_floor)
    band = assign_band(p, t_low, t_high)
    table = fairness_table(oof, y, p, band, config)

    report_dir = project_root_for(Path(args.config)) / "reports" / "fairness"
    report_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(report_dir / "fairness_oof.csv", index=False)

    flags = table[table[["flag_calibration", "flag_fpr", "flag_fnr"]].any(axis=1)]
    _setup_mlflow(config)
    with mlflow.start_run(run_name=f"fairness_{pol.method}") as run:
        mlflow.set_tags({"stage": "6", "step": "fairness", "git_commit": _git_commit(args.config)})
        mlflow.log_params({"method": pol.method, "t_low": round(t_low, 4), "t_high": round(t_high, 4),
                           "calibration_gap_tolerance": config.fairness.calibration_gap_tolerance,
                           "error_ratio_tolerance": config.fairness.error_ratio_tolerance})
        mlflow.log_metric("n_flagged_groups", len(flags))
        mlflow.log_artifacts(str(report_dir), artifact_path="fairness")

    print(f"\n=== Fairness audit on OOF p_{pol.method} (t_low {t_low:.4f}, t_high {t_high:.4f}) ===")
    print_table(table)
    print(f"\nFlagged groups: {len(flags)} | reports: {report_dir} | MLflow run id: {run.info.run_id}")


if __name__ == "__main__":
    main()
