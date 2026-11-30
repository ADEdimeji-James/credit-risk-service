"""Decision policy: calibrated P(default) -> approve / officer review / decline (Stage 6, step 3).

Usage (from anywhere, with the venv active):
    python -m credit_risk.policy --config configs/base.yaml

Reads the out-of-fold (OOF) predictions saved by credit_risk.calibrate; fits nothing, runs
in seconds. The hold-out is not touched.

Money logic (per application, calibrated p = P(default)):
    expected value of approving  EV(p) = c_fp * (1 - p) - c_fn * p     (declining = 0)
    EV is positive below p* = c_fp / (c_fp + c_fn) = 0.263 and negative above it.
Bands:
    approve  P <= t_low            EV clearly positive
    review   t_low < P <= t_high   EV close to 0: approve/decline is nearly a coin flip in
                                   naira, so a credit officer's extra information is worth most here
    decline  P > t_high            EV clearly negative
Because EV is a straight line in p, "smallest |EV|" = "closest to p*": the review band is
[p* - d, p* + d], with d set so that review_share of applicants fall inside it.

assign_band() is also what the API (Stage 8) will use.
"""

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk.config import Config, CostsConfig, load_config, project_root_for
from credit_risk.evaluate import approve_all_profit, expected_profit_per_application
from credit_risk.tracking import git_commit, setup_mlflow

logger = logging.getLogger("credit_risk.policy")

BANDS = ("approve", "review", "decline")
THRESHOLD_GRID = np.round(np.arange(0.02, 0.80, 0.005), 3)


def assign_band(p_default: np.ndarray, t_low: float, t_high: float) -> np.ndarray:
    """approve if p <= t_low; review if t_low < p <= t_high; decline if p > t_high."""
    p = np.asarray(p_default, dtype=np.float64)
    return np.select([p <= t_low, p <= t_high], ["approve", "review"], default="decline")


def expected_value_of_approval(p_default: np.ndarray, costs: CostsConfig) -> np.ndarray:
    """EV (naira) of approving each applicant, if p is a calibrated probability."""
    p = np.asarray(p_default, dtype=np.float64)
    return costs.c_fp * (1.0 - p) - costs.c_fn * p


def choose_band_thresholds(
    p_default: np.ndarray, costs: CostsConfig, review_share: float, approval_floor: float
) -> tuple[float, float]:
    """Review band centred on p*, sized to officer capacity, capped by the approval floor."""
    p = np.asarray(p_default, dtype=np.float64)
    p_star = costs.threshold
    d = float(np.quantile(np.abs(p - p_star), review_share))  # review_share of applicants within d of p*
    t_low, t_high = max(p_star - d, 0.0), p_star + d
    max_decline = 1.0 - approval_floor
    if (p > t_high).mean() > max_decline:
        t_high = float(np.quantile(p, approval_floor))  # decline only the riskiest (1 - floor)
        logger.warning("approval floor binds: t_high raised to %.4f", t_high)
    return t_low, t_high


def band_summary(y: np.ndarray, p: np.ndarray, bands: np.ndarray, costs: CostsConfig) -> pd.DataFrame:
    """Size, default rate and money per band (realised profit uses the true labels)."""
    ev = expected_value_of_approval(p, costs)
    realised_if_approved = np.where(y == 1, -costs.c_fn, costs.c_fp)
    rows = []
    for band in BANDS:
        m = bands == band
        rows.append({
            "band": band,
            "n": int(m.sum()),
            "share": float(m.mean()),
            "default_rate": float(y[m].mean()) if m.any() else np.nan,
            "share_of_all_defaulters": float(y[m].sum() / y.sum()),
            "p_min": float(p[m].min()) if m.any() else np.nan,
            "p_max": float(p[m].max()) if m.any() else np.nan,
            "mean_predicted": float(p[m].mean()) if m.any() else np.nan,
            # naira per applicant in this band if every one of them were approved
            "expected_value_if_approved": float(ev[m].mean()) if m.any() else np.nan,
            "realised_value_if_approved": float(realised_if_approved[m].mean()) if m.any() else np.nan,
        })
    return pd.DataFrame(rows)


def officer_scenarios(
    y: np.ndarray, p: np.ndarray, t_low: float, t_high: float, costs: CostsConfig
) -> dict[str, float]:
    """Profit per application (vs approve-all) under assumptions about officer decisions.

    We cannot model what officers add, so we bracket it:
      decline_all_review  officers decline everyone sent to them   (= threshold t_low)
      approve_all_review  officers approve everyone sent to them   (= threshold t_high)
      follow_model        officers decide like the model at p*     (= threshold p*)
      perfect_officers    officers know the outcome (upper bound: value at stake in review)
    """
    floor = approve_all_profit(y, costs)
    realised = np.where(y == 1, -costs.c_fn, costs.c_fp)
    approve = p <= t_low
    review = (p > t_low) & (p <= t_high)
    perfect = np.where(approve, realised, 0.0) + np.where(review & (y == 0), costs.c_fp, 0.0)
    return {
        "decline_all_review": expected_profit_per_application(y, p, t_low, costs) - floor,
        "approve_all_review": expected_profit_per_application(y, p, t_high, costs) - floor,
        "follow_model": expected_profit_per_application(y, p, costs.threshold, costs) - floor,
        "perfect_officers": float(perfect.mean()) - floor,
    }


def profit_curve(y: np.ndarray, p: np.ndarray, costs: CostsConfig) -> pd.DataFrame:
    """Uplift vs approve-all, approval rate and default capture at every grid threshold."""
    floor = approve_all_profit(y, costs)
    rows = []
    for t in THRESHOLD_GRID:
        declined = p > t
        rows.append({
            "threshold": float(t),
            "profit_uplift": expected_profit_per_application(y, p, t, costs) - floor,
            "approval_rate": float(1.0 - declined.mean()),
            "default_capture_rate": float(declined[y == 1].mean()),
        })
    return pd.DataFrame(rows)


def recovery_sensitivity(y: np.ndarray, p: np.ndarray, config: Config) -> pd.DataFrame:
    """If recovery is not 30%, how much does keeping the base p* cost us?"""
    base = config.costs
    rows = []
    for c_fn in [base.c_fn, *config.policy.sensitivity_c_fn]:
        costs = replace(base, c_fn=float(c_fn))  # same fee, different loss after recovery
        floor = approve_all_profit(y, costs)
        curve = profit_curve(y, p, costs)
        best = curve.loc[curve["profit_uplift"].idxmax()]
        rows.append({
            "c_fn": float(c_fn),
            "p_star": costs.threshold,
            "uplift_at_own_p_star": expected_profit_per_application(y, p, costs.threshold, costs) - floor,
            "uplift_at_base_p_star": expected_profit_per_application(y, p, base.threshold, costs) - floor,
            "hindsight_threshold": float(best["threshold"]),
            "hindsight_uplift": float(best["profit_uplift"]),
            "approve_all_profit": floor,
        })
    return pd.DataFrame(rows)


def plot_policy(curves: dict[str, pd.DataFrame], sens: pd.DataFrame, t_low: float, t_high: float,
                path: Path) -> None:
    import matplotlib  # dev extra

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    for (label, curve), row in zip(curves.items(), sens.itertuples()):
        line, = ax1.plot(curve["threshold"], curve["profit_uplift"], lw=1.8, label=label)
        ax1.axvline(row.p_star, color=line.get_color(), ls=":", lw=1)
    ax1.axvspan(t_low, t_high, color="grey", alpha=0.15, label="review band")
    ax1.axhline(0, color="black", lw=0.6)
    ax1.set(xlim=(0, 0.6), xlabel="decline threshold on calibrated P(default)",
            ylabel="profit uplift vs approve-all (NGN per application)",
            title="Profit curve (dotted line = p* for each c_fn)")
    ax1.legend(loc="lower right")
    ax1.grid(alpha=0.3)
    base = next(iter(curves.values()))
    ax2.plot(base["threshold"], base["approval_rate"], lw=1.8, label="approval rate")
    ax2.plot(base["threshold"], base["default_capture_rate"], lw=1.8, label="defaulters declined")
    ax2.axvspan(t_low, t_high, color="grey", alpha=0.15, label="review band")
    ax2.set(xlim=(0, 0.6), ylim=(0, 1), xlabel="decline threshold on calibrated P(default)",
            title="Trade-off at each threshold")
    ax2.legend(loc="center right")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    import mlflow  # train extra; kept out of module scope so the API can import assign_band

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args(argv)
    config = load_config(args.config, args.overrides)
    pol, costs = config.policy, config.costs

    oof_path = config.paths.processed_dir / f"oof_{pol.oof_run}.parquet"
    oof = pd.read_parquet(oof_path)
    y = oof[config.data.target_col].to_numpy()
    p = oof[f"p_{pol.method}"].to_numpy(dtype=np.float64)
    logger.info("Read %s: %d rows, using p_%s", oof_path.name, len(oof), pol.method)

    t_low, t_high = choose_band_thresholds(p, costs, pol.review_share, pol.approval_floor)
    bands = assign_band(p, t_low, t_high)
    summary = band_summary(y, p, bands, costs)
    scenarios = officer_scenarios(y, p, t_low, t_high, costs)

    # Stability: the same thresholds applied fold by fold.
    per_fold = pd.concat(
        [band_summary(y[idx], p[idx], bands[idx], costs).assign(fold=int(fold))
         for fold, idx in oof.groupby("fold").indices.items()],
        ignore_index=True,
    )
    sens = recovery_sensitivity(y, p, config)
    curves = {
        f"c_fn {r.c_fn:,.0f} (p* {r.p_star:.3f})": profit_curve(y, p, replace(costs, c_fn=r.c_fn))
        for r in sens.itertuples()
    }

    report_dir = project_root_for(Path(args.config)) / "reports" / "policy"
    report_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(report_dir / "bands.csv", index=False)
    per_fold.to_csv(report_dir / "bands_per_fold.csv", index=False)
    sens.to_csv(report_dir / "recovery_sensitivity.csv", index=False)
    next(iter(curves.values())).to_csv(report_dir / "profit_curve.csv", index=False)
    policy = {
        "method": pol.method, "p_star": costs.threshold, "t_low": t_low, "t_high": t_high,
        "review_share_target": pol.review_share, "approval_floor": pol.approval_floor,
        "officer_scenarios_uplift": scenarios,
    }
    (report_dir / "policy.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
    plot_policy(curves, sens, t_low, t_high, report_dir / "profit_curve.png")

    setup_mlflow(config)
    with mlflow.start_run(run_name=args.run_name or f"policy_{pol.method}") as run:
        mlflow.set_tags({"stage": "6", "step": "policy", "git_commit": git_commit(args.config)})
        mlflow.log_params({"oof_run": pol.oof_run, "method": pol.method, "review_share": pol.review_share,
                           "approval_floor": pol.approval_floor, "p_star": round(costs.threshold, 4)})
        mlflow.log_metrics({"t_low": t_low, "t_high": t_high,
                            **{f"uplift_{k}": v for k, v in scenarios.items()},
                            **{f"{r.band}_share": r.share for r in summary.itertuples()},
                            **{f"{r.band}_default_rate": r.default_rate for r in summary.itertuples()}})
        mlflow.log_artifacts(str(report_dir), artifact_path="policy")

    pd.set_option("display.width", 160)
    print(f"\n=== Policy on OOF p_{pol.method} ===")
    print(f"p* = {costs.threshold:.4f} | t_low = {t_low:.4f} | t_high = {t_high:.4f}")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    print("\nBand default rate per fold:")
    print(per_fold.pivot(index="fold", columns="band", values="default_rate")[list(BANDS)]
          .to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nProfit uplift vs approve-all (NGN/app) by officer behaviour:")
    for k, v in scenarios.items():
        print(f"{k:>20}: {v:,.0f}")
    print("\nRecovery sensitivity:")
    print(sens.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    print(f"\nreports: {report_dir} | MLflow run id: {run.info.run_id}")


if __name__ == "__main__":
    main()
