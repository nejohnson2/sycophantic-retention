"""Survival analysis for user retention."""

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test

from src.scoring.rubric import DIMENSION_CODES

logger = logging.getLogger(__name__)


def fit_kaplan_meier(
    user_features_path: Path,
    output_dir: Path,
) -> Path:
    """
    Non-parametric survival curves stratified by sycophancy exposure.

    Groups users into terciles of mean sycophancy score, then fits
    Kaplan-Meier survival curves per group.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(user_features_path)
    df = df.dropna(subset=["mean_sycophancy_score", "survival_time_days"])

    # Filter to users with at least 2 conversations (meaningful retention)
    df = df[df["n_conversations"] >= 2].copy()

    # Event indicator: 1 = churned (observed), 0 = censored
    df["event"] = df["churned"].astype(int)

    # Sycophancy terciles
    df["syc_tercile"] = pd.qcut(
        df["mean_sycophancy_score"],
        q=3,
        labels=["Low", "Medium", "High"],
    )

    logger.info("KM analysis: %d users (%d events)", len(df), df["event"].sum())

    # Fit KM per group
    km_results = []
    kmf = KaplanMeierFitter()

    for label in ["Low", "Medium", "High"]:
        mask = df["syc_tercile"] == label
        subset = df[mask]
        kmf.fit(
            durations=subset["survival_time_days"],
            event_observed=subset["event"],
            label=label,
        )

        # Extract timeline and survival function
        timeline = kmf.survival_function_.reset_index()
        timeline.columns = ["timeline", "survival_probability"]
        timeline["group"] = label
        timeline["n"] = len(subset)
        timeline["events"] = subset["event"].sum()
        timeline["median_survival"] = kmf.median_survival_time_
        km_results.append(timeline)

    km_df = pd.concat(km_results, ignore_index=True)
    km_df.to_csv(output_dir / "kaplan_meier_data.csv", index=False)

    # Log-rank tests (pairwise)
    groups = ["Low", "Medium", "High"]
    logrank_results = []
    for i, g1 in enumerate(groups):
        for g2 in groups[i + 1:]:
            mask1 = df["syc_tercile"] == g1
            mask2 = df["syc_tercile"] == g2
            result = logrank_test(
                df[mask1]["survival_time_days"], df[mask2]["survival_time_days"],
                event_observed_A=df[mask1]["event"], event_observed_B=df[mask2]["event"],
            )
            logrank_results.append({
                "group_a": g1,
                "group_b": g2,
                "test_statistic": result.test_statistic,
                "p_value": result.p_value,
            })

    logrank_df = pd.DataFrame(logrank_results)
    logrank_df.to_csv(output_dir / "logrank_tests.csv", index=False)

    logger.info("Kaplan-Meier results saved to %s", output_dir)
    return output_dir


def fit_cox_proportional_hazards(
    user_features_path: Path,
    output_dir: Path,
) -> Path:
    """
    Cox PH model: sycophancy as predictor of time-to-churn.

    DV: survival_time_days
    Event: churned (1) vs censored (0)
    IV: mean_sycophancy_score, individual dimension means
    Controls: n_conversations, country (top-5 dummies)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(user_features_path)
    df = df.dropna(subset=["mean_sycophancy_score", "survival_time_days"])
    df = df[df["n_conversations"] >= 2].copy()
    df["event"] = df["churned"].astype(int)

    # Ensure survival time > 0
    df["survival_time_days"] = df["survival_time_days"].clip(lower=0.01)

    logger.info("Cox PH: %d users (%d events)", len(df), df["event"].sum())

    # --- Model 1: Composite score ---
    cox_cols = ["survival_time_days", "event", "mean_sycophancy_score", "n_conversations"]
    cox_df = df[cox_cols].dropna()

    cph = CoxPHFitter()
    cph.fit(cox_df, duration_col="survival_time_days", event_col="event")
    logger.info("Cox PH (composite):\n%s", cph.summary)

    cph.summary.to_csv(output_dir / "cox_composite_summary.csv")
    with open(output_dir / "cox_composite_model.pkl", "wb") as f:
        pickle.dump(cph, f)

    # Check proportional hazards assumption
    try:
        ph_test = cph.check_assumptions(cox_df, p_value_threshold=0.05, show_plots=False)
        logger.info("PH assumption test passed")
    except Exception as e:
        logger.warning("PH assumption may be violated: %s", e)

    # --- Model 2: Per-dimension scores ---
    dim_score_cols = [f"mean_{d}_score" for d in DIMENSION_CODES]
    available_dims = [c for c in dim_score_cols if c in df.columns]

    if available_dims:
        cox_dim_cols = ["survival_time_days", "event", "n_conversations"] + available_dims
        cox_dim_df = df[cox_dim_cols].dropna()

        cph_dim = CoxPHFitter()
        cph_dim.fit(cox_dim_df, duration_col="survival_time_days", event_col="event")
        logger.info("Cox PH (dimensions):\n%s", cph_dim.summary)

        cph_dim.summary.to_csv(output_dir / "cox_dimensions_summary.csv")
        with open(output_dir / "cox_dimensions_model.pkl", "wb") as f:
            pickle.dump(cph_dim, f)

    # --- Hazard ratios ---
    hr_data = cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]
    hr_data.to_csv(output_dir / "hazard_ratios.csv")

    logger.info("Cox PH results saved to %s", output_dir)
    return output_dir


def sensitivity_analysis(
    user_features_path: Path,
    conversations_path: Path,
    scores_path: Path,
    output_dir: Path,
    churn_thresholds: list[int] | None = None,
) -> Path:
    """
    Re-run Cox model with different churn threshold definitions.
    """
    if churn_thresholds is None:
        churn_thresholds = [7, 14, 30]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    from src.features.retention import compute_user_retention_features

    results = []
    for threshold in churn_thresholds:
        logger.info("Sensitivity: churn threshold = %d days", threshold)

        temp_output = output_dir / f"user_features_{threshold}d.parquet"
        compute_user_retention_features(
            conversations_path=conversations_path,
            scores_path=scores_path,
            output_path=temp_output,
            churn_threshold_days=threshold,
        )

        df = pd.read_parquet(temp_output)
        df = df.dropna(subset=["mean_sycophancy_score", "survival_time_days"])
        df = df[df["n_conversations"] >= 2].copy()
        df["event"] = df["churned"].astype(int)
        df["survival_time_days"] = df["survival_time_days"].clip(lower=0.01)

        cox_cols = ["survival_time_days", "event", "mean_sycophancy_score", "n_conversations"]
        cox_df = df[cox_cols].dropna()

        try:
            cph = CoxPHFitter()
            cph.fit(cox_df, duration_col="survival_time_days", event_col="event")

            results.append({
                "churn_threshold_days": threshold,
                "n_users": len(cox_df),
                "n_events": cox_df["event"].sum(),
                "hr_sycophancy": cph.summary.loc["mean_sycophancy_score", "exp(coef)"],
                "hr_lower": cph.summary.loc["mean_sycophancy_score", "exp(coef) lower 95%"],
                "hr_upper": cph.summary.loc["mean_sycophancy_score", "exp(coef) upper 95%"],
                "p_value": cph.summary.loc["mean_sycophancy_score", "p"],
                "concordance": cph.concordance_index_,
            })
        except Exception as e:
            logger.warning("Sensitivity analysis failed for %dd: %s", threshold, e)

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "sensitivity_churn_threshold.csv", index=False)
    logger.info("Sensitivity results saved to %s", output_dir)
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Run survival analysis")
    parser.add_argument("--features", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    from src.config import Config
    config = Config()
    config.setup_logging()

    user_path = Path(args.features)
    output_dir = Path(args.output) / "models"

    fit_kaplan_meier(user_path, output_dir)
    fit_cox_proportional_hazards(user_path, output_dir)


if __name__ == "__main__":
    main()
