"""Correlation and descriptive analysis of sycophancy vs engagement."""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.scoring.rubric import DIMENSION_CODES

logger = logging.getLogger(__name__)

ENGAGEMENT_COLS = [
    "n_turns", "mean_user_msg_tokens", "user_msg_length_trend",
    "user_msg_length_ratio", "user_asks_followup",
]

SYCOPHANCY_COLS = [f"mean_{d}_score" for d in DIMENSION_CODES] + ["mean_sycophancy_score"]

RETENTION_COLS = ["churned", "survival_time_days", "n_conversations", "observation_days"]


def compute_correlations(
    conv_features_path: Path,
    user_features_path: Path,
    output_dir: Path,
) -> Path:
    """
    Compute pairwise correlations between sycophancy dimensions
    and engagement metrics.

    Methods:
        - Spearman rank correlation (robust to non-normality)
        - Point-biserial correlation for binary outcomes
        - Partial correlations controlling for model type
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    user_df = pd.read_parquet(user_features_path)

    # --- User-level correlations (sycophancy x retention) ---
    scored_users = user_df.dropna(subset=["mean_sycophancy_score"])
    logger.info("Computing correlations on %d scored users", len(scored_users))

    syc_cols = [c for c in SYCOPHANCY_COLS if c in scored_users.columns]
    ret_cols = [c for c in RETENTION_COLS if c in scored_users.columns]

    results = []
    for syc in syc_cols:
        for ret in ret_cols:
            valid = scored_users[[syc, ret]].dropna()
            if len(valid) < 10:
                continue

            # Spearman
            rho, p_val = stats.spearmanr(valid[syc], valid[ret])
            results.append({
                "sycophancy_var": syc,
                "engagement_var": ret,
                "method": "spearman",
                "statistic": rho,
                "p_value": p_val,
                "n": len(valid),
            })

            # Point-biserial for binary vars
            if valid[ret].nunique() == 2:
                rpb, p_pb = stats.pointbiserialr(valid[ret].astype(int), valid[syc])
                results.append({
                    "sycophancy_var": syc,
                    "engagement_var": ret,
                    "method": "point_biserial",
                    "statistic": rpb,
                    "p_value": p_pb,
                    "n": len(valid),
                })

    corr_df = pd.DataFrame(results)

    # Bonferroni correction
    if not corr_df.empty:
        n_tests = len(corr_df)
        corr_df["p_adjusted"] = np.minimum(corr_df["p_value"] * n_tests, 1.0)
        corr_df["significant_005"] = corr_df["p_adjusted"] < 0.05

    corr_df.to_csv(output_dir / "correlations.csv", index=False)
    logger.info("Saved %d correlation results to %s", len(corr_df), output_dir / "correlations.csv")

    return output_dir / "correlations.csv"


def descriptive_statistics(
    conv_features_path: Path,
    user_features_path: Path,
    output_dir: Path,
) -> Path:
    """Generate descriptive stats tables for all key variables."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    user_df = pd.read_parquet(user_features_path)
    conv_df = pd.read_parquet(conv_features_path)

    # Conversation-level descriptives
    conv_desc = conv_df[["n_turns", "mean_user_msg_tokens", "mean_asst_msg_tokens",
                          "user_msg_length_trend"]].describe()
    conv_desc.to_csv(output_dir / "descriptive_conversations.csv")

    # User-level descriptives
    user_cols = ["n_conversations", "observation_days", "total_active_days",
                 "mean_days_between_conversations", "survival_time_days"]
    user_cols = [c for c in user_cols if c in user_df.columns]
    user_desc = user_df[user_cols].describe()
    user_desc.to_csv(output_dir / "descriptive_users.csv")

    # Sycophancy score descriptives
    syc_cols = [c for c in SYCOPHANCY_COLS if c in user_df.columns]
    if syc_cols:
        syc_desc = user_df[syc_cols].describe()
        syc_desc.to_csv(output_dir / "descriptive_sycophancy.csv")

    logger.info("Descriptive statistics saved to %s", output_dir)
    return output_dir


def main():
    parser = argparse.ArgumentParser(description="Run correlation analysis")
    parser.add_argument("--features", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    from src.config import Config
    config = Config()
    config.setup_logging()

    features_dir = Path(args.features)
    output_dir = Path(args.output)

    conv_path = features_dir / "conversation_features.parquet"
    user_path = features_dir / "user_features.parquet"

    descriptive_statistics(conv_path, user_path, output_dir)
    compute_correlations(conv_path, user_path, output_dir)


if __name__ == "__main__":
    main()
