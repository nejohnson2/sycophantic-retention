"""Sampling strategy for LLM-as-judge sycophancy scoring."""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Config

logger = logging.getLogger(__name__)


def identify_repeat_users(
    conversations_path: Path,
    min_conversations: int = 2,
) -> pd.DataFrame:
    """
    Identify users with multiple conversations for retention analysis.

    Returns:
        DataFrame with user-level stats: hashed_ip, n_conversations,
        first_seen, last_seen, active_days, models_used.
    """
    df = pd.read_parquet(conversations_path, columns=["hashed_ip", "timestamp", "model"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    user_stats = df.groupby("hashed_ip").agg(
        n_conversations=("hashed_ip", "count"),
        first_seen=("timestamp", "min"),
        last_seen=("timestamp", "max"),
        models_used=("model", lambda x: list(x.unique())),
    ).reset_index()

    user_stats["active_days"] = (
        (user_stats["last_seen"] - user_stats["first_seen"]).dt.total_seconds() / 86400
    ).round(2)

    repeat_users = user_stats[user_stats["n_conversations"] >= min_conversations].copy()
    logger.info(
        "Repeat users (>=%d convos): %d / %d total users (%.1f%%)",
        min_conversations,
        len(repeat_users),
        len(user_stats),
        100 * len(repeat_users) / len(user_stats),
    )
    return repeat_users


def _assign_activity_bucket(n_conversations: pd.Series) -> pd.Series:
    """Assign users to activity buckets for stratification."""
    return pd.cut(
        n_conversations,
        bins=[0, 2, 5, 10, 50, float("inf")],
        labels=["2", "3-5", "6-10", "11-50", "50+"],
    )


def create_scoring_sample(
    conversations_path: Path,
    output_dir: Path,
    config: Config,
) -> dict[str, Path]:
    """
    Create stratified samples for sycophancy scoring.

    Sampling tiers:
        Tier 1 - Calibration (n=500): Random sample for rubric validation.
        Tier 2 - Retention-focused (n=40,000): Stratified from repeat users.
        Tier 3 - Population calibration (n=10,000): Random from all users.

    Returns:
        Dict mapping tier name to saved parquet path.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config.seed_everything()

    conv_df = pd.read_parquet(conversations_path)
    conv_df["timestamp"] = pd.to_datetime(conv_df["timestamp"])

    results = {}

    # --- Tier 1: Calibration sample (random conversations) ---
    tier1_size = min(config.calibration_sample_size, len(conv_df))
    tier1 = conv_df.sample(n=tier1_size, random_state=config.seed)
    tier1_path = output_dir / "tier1_calibration.parquet"
    tier1.to_parquet(tier1_path, index=False)
    results["tier1"] = tier1_path
    logger.info("Tier 1 (calibration): %d conversations", len(tier1))

    # --- Tier 2: Retention-focused sample (repeat users) ---
    repeat_users = identify_repeat_users(conversations_path)
    repeat_users["activity_bucket"] = _assign_activity_bucket(repeat_users["n_conversations"])

    # Sample users proportionally within strata
    target_convos = config.retention_sample_size
    sampled_users = _stratified_user_sample(
        repeat_users, target_convos, config.seed,
    )

    # Get ALL conversations for sampled users
    tier2 = conv_df[conv_df["hashed_ip"].isin(sampled_users["hashed_ip"])]
    tier2_path = output_dir / "tier2_retention.parquet"
    tier2.to_parquet(tier2_path, index=False)
    results["tier2"] = tier2_path
    logger.info(
        "Tier 2 (retention): %d conversations from %d users",
        len(tier2), len(sampled_users),
    )

    # --- Tier 3: Population calibration (random conversations) ---
    tier3_size = min(config.population_sample_size, len(conv_df))
    tier3 = conv_df.sample(n=tier3_size, random_state=config.seed + 1)
    tier3_path = output_dir / "tier3_population.parquet"
    tier3.to_parquet(tier3_path, index=False)
    results["tier3"] = tier3_path
    logger.info("Tier 3 (population): %d conversations", len(tier3))

    # Save sampling metadata
    _save_sample_metadata(results, output_dir, repeat_users, conv_df)

    return results


def _stratified_user_sample(
    user_stats: pd.DataFrame,
    target_conversations: int,
    seed: int,
) -> pd.DataFrame:
    """
    Sample users to achieve approximately target_conversations total.

    Proportional stratification by activity_bucket, sampling entire user histories.
    """
    total_convos = user_stats["n_conversations"].sum()
    sample_fraction = min(target_conversations / total_convos, 1.0)

    sampled = user_stats.groupby("activity_bucket", observed=True).apply(
        lambda g: g.sample(
            n=max(1, int(len(g) * sample_fraction)),
            random_state=seed,
        ),
        include_groups=False,
    ).reset_index(drop=True)

    logger.info(
        "Sampled %d users (expected ~%d conversations, actual ~%d)",
        len(sampled),
        target_conversations,
        sampled["n_conversations"].sum(),
    )
    return sampled


def _save_sample_metadata(
    results: dict[str, Path],
    output_dir: Path,
    repeat_users: pd.DataFrame,
    full_df: pd.DataFrame,
) -> None:
    """Save metadata about the sampling for documentation."""
    metadata = {
        "total_conversations": len(full_df),
        "total_unique_users": full_df["hashed_ip"].nunique(),
        "repeat_users": len(repeat_users),
    }
    for tier, path in results.items():
        tier_df = pd.read_parquet(path)
        metadata[f"{tier}_conversations"] = len(tier_df)
        metadata[f"{tier}_unique_users"] = tier_df["hashed_ip"].nunique()

    meta_df = pd.DataFrame([metadata])
    meta_df.to_csv(output_dir / "sampling_metadata.csv", index=False)
    logger.info("Sampling metadata saved to %s", output_dir / "sampling_metadata.csv")


def main():
    parser = argparse.ArgumentParser(description="Create scoring samples")
    parser.add_argument("--conversations", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--tier1-size", type=int, default=None)
    parser.add_argument("--tier2-size", type=int, default=None)
    parser.add_argument("--tier3-size", type=int, default=None)
    args = parser.parse_args()

    config = Config()
    config.setup_logging()

    if args.tier1_size:
        config.calibration_sample_size = args.tier1_size
    if args.tier2_size:
        config.retention_sample_size = args.tier2_size
    if args.tier3_size:
        config.population_sample_size = args.tier3_size

    create_scoring_sample(
        conversations_path=Path(args.conversations),
        output_dir=Path(args.output_dir),
        config=config,
    )


if __name__ == "__main__":
    main()
