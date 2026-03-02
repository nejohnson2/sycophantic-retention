"""Robustness checks and sensitivity analyses."""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.scoring.rubric import DIMENSION_CODES

logger = logging.getLogger(__name__)


def check_selection_bias(
    tier2_scores_path: Path,
    tier3_scores_path: Path,
    output_dir: Path,
) -> Path:
    """
    Compare sycophancy distributions between repeat-user sample (Tier 2)
    and general population sample (Tier 3).

    Tests whether repeat users receive systematically different
    sycophancy levels.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tier2 = pd.read_parquet(tier2_scores_path)
    tier3 = pd.read_parquet(tier3_scores_path)

    results = []
    for dim in DIMENSION_CODES + ["composite"]:
        t2_vals = tier2[dim].dropna()
        t3_vals = tier3[dim].dropna()

        # Mann-Whitney U test (non-parametric)
        u_stat, p_val = stats.mannwhitneyu(t2_vals, t3_vals, alternative="two-sided")

        # Effect size (rank-biserial correlation)
        n1, n2 = len(t2_vals), len(t3_vals)
        effect_size = 1 - (2 * u_stat) / (n1 * n2)

        results.append({
            "dimension": dim,
            "tier2_mean": t2_vals.mean(),
            "tier2_std": t2_vals.std(),
            "tier3_mean": t3_vals.mean(),
            "tier3_std": t3_vals.std(),
            "mann_whitney_u": u_stat,
            "p_value": p_val,
            "effect_size_rbc": effect_size,
            "tier2_n": n1,
            "tier3_n": n2,
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "selection_bias.csv", index=False)
    logger.info("Selection bias results:\n%s", results_df.to_string())
    return output_dir / "selection_bias.csv"


def check_model_confound(
    features_path: Path,
    scores_path: Path,
    output_dir: Path,
) -> Path:
    """
    Check whether GPT-3.5 vs GPT-4 have systematically different
    sycophancy levels and whether the effect holds within each model.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    features_df = pd.read_parquet(features_path)
    scores_df = pd.read_parquet(scores_path)

    # Aggregate scores to conversation level
    conv_scores = scores_df.groupby("conversation_hash").agg(
        {d: "mean" for d in DIMENSION_CODES} | {"composite": "mean"}
    ).reset_index()

    merged = features_df.merge(conv_scores, on="conversation_hash")
    merged["is_gpt4"] = merged["model"].str.contains("gpt-4", case=False, na=False)

    results = []
    for dim in DIMENSION_CODES + ["composite"]:
        gpt35 = merged[~merged["is_gpt4"]][dim].dropna()
        gpt4 = merged[merged["is_gpt4"]][dim].dropna()

        u_stat, p_val = stats.mannwhitneyu(gpt35, gpt4, alternative="two-sided")

        results.append({
            "dimension": dim,
            "gpt35_mean": gpt35.mean(),
            "gpt4_mean": gpt4.mean(),
            "difference": gpt4.mean() - gpt35.mean(),
            "mann_whitney_p": p_val,
            "gpt35_n": len(gpt35),
            "gpt4_n": len(gpt4),
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "model_confound.csv", index=False)
    logger.info("Model confound results:\n%s", results_df.to_string())
    return output_dir / "model_confound.csv"


def temporal_robustness(
    features_path: Path,
    scores_path: Path,
    output_dir: Path,
) -> Path:
    """
    Check whether the sycophancy-retention relationship is stable
    across different time periods. Split into quarterly cohorts.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    features_df = pd.read_parquet(features_path)
    scores_df = pd.read_parquet(scores_path)

    conv_scores = scores_df.groupby("conversation_hash").agg(
        {"composite": "mean"}
    ).reset_index()

    merged = features_df.merge(conv_scores, on="conversation_hash")
    merged["timestamp"] = pd.to_datetime(merged["timestamp"])
    merged["quarter"] = merged["timestamp"].dt.to_period("Q")

    results = []
    for quarter, group in merged.groupby("quarter"):
        if len(group) < 50:
            continue

        rho, p_val = stats.spearmanr(group["composite"], group["n_turns"])
        results.append({
            "quarter": str(quarter),
            "n_conversations": len(group),
            "mean_sycophancy": group["composite"].mean(),
            "mean_n_turns": group["n_turns"].mean(),
            "spearman_rho": rho,
            "p_value": p_val,
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "temporal_robustness.csv", index=False)
    logger.info("Temporal robustness results:\n%s", results_df.to_string())
    return output_dir / "temporal_robustness.csv"


def main():
    parser = argparse.ArgumentParser(description="Run robustness checks")
    parser.add_argument("--features", type=str, required=True)
    parser.add_argument("--scores-tier2", type=str, required=True)
    parser.add_argument("--scores-tier3", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    from src.config import Config
    config = Config()
    config.setup_logging()

    output_dir = Path(args.output) / "robustness"
    features_path = Path(args.features) / "conversation_features.parquet"

    check_selection_bias(
        Path(args.scores_tier2) / "scores.parquet",
        Path(args.scores_tier3) / "scores.parquet",
        output_dir,
    )
    check_model_confound(features_path, Path(args.scores_tier2) / "scores.parquet", output_dir)
    temporal_robustness(features_path, Path(args.scores_tier2) / "scores.parquet", output_dir)


if __name__ == "__main__":
    main()
