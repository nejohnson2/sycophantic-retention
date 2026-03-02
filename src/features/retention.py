"""Retention and churn feature engineering."""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.config import Config
from src.scoring.rubric import DIMENSION_CODES

logger = logging.getLogger(__name__)


def compute_user_retention_features(
    conversations_path: Path,
    scores_path: Path | None,
    output_path: Path,
    churn_threshold_days: int = 14,
) -> Path:
    """
    Compute user-level retention features.

    Operational definition of churn:
        A user is "churned" if they do not return within churn_threshold_days
        after their last conversation AND there are at least churn_threshold_days
        remaining in the observation window. Otherwise they are right-censored.

    Args:
        conversations_path: Path to conversations.parquet.
        scores_path: Path to scores.parquet (optional, joined if available).
        output_path: Where to save user features.
        churn_threshold_days: Days without activity to define churn.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    conv_df = pd.read_parquet(conversations_path)
    conv_df["timestamp"] = pd.to_datetime(conv_df["timestamp"])

    # Determine dataset observation window
    dataset_end = conv_df["timestamp"].max()
    dataset_start = conv_df["timestamp"].min()
    logger.info("Dataset window: %s to %s", dataset_start, dataset_end)

    # --- User-level aggregation ---
    user_features = conv_df.groupby("hashed_ip").agg(
        n_conversations=("conversation_hash", "nunique"),
        first_seen=("timestamp", "min"),
        last_seen=("timestamp", "max"),
        models_used=("model", lambda x: list(x.unique())),
        countries=("country", lambda x: list(x.unique())),
    ).reset_index()

    # Active days
    user_features["observation_days"] = (
        (user_features["last_seen"] - user_features["first_seen"]).dt.total_seconds() / 86400
    )

    # Unique active days
    active_days = conv_df.groupby("hashed_ip")["timestamp"].apply(
        lambda x: x.dt.date.nunique()
    ).reset_index(name="total_active_days")
    user_features = user_features.merge(active_days, on="hashed_ip")

    # Mean/median days between conversations
    inter_conv = _compute_inter_conversation_gaps(conv_df)
    gap_stats = inter_conv.groupby("hashed_ip")["days_until_next"].agg(
        mean_days_between_conversations="mean",
        median_days_between_conversations="median",
    ).reset_index()
    user_features = user_features.merge(gap_stats, on="hashed_ip", how="left")

    # --- Churn / censoring ---
    days_since_last = (dataset_end - user_features["last_seen"]).dt.total_seconds() / 86400
    user_features["censored"] = days_since_last < churn_threshold_days
    user_features["churned"] = (~user_features["censored"]) & (
        days_since_last >= churn_threshold_days
    )

    # For survival analysis: time from first use to churn/censor
    user_features["survival_time_days"] = np.where(
        user_features["churned"],
        (user_features["last_seen"] - user_features["first_seen"]).dt.total_seconds() / 86400
        + churn_threshold_days,
        (dataset_end - user_features["first_seen"]).dt.total_seconds() / 86400,
    )

    # --- Join sycophancy scores if available ---
    if scores_path and Path(scores_path).exists():
        scores_df = pd.read_parquet(scores_path)
        user_features = _join_sycophancy_scores(user_features, scores_df, conv_df)

    user_features.to_parquet(output_path, index=False)
    logger.info("User retention features: %d users -> %s", len(user_features), output_path)
    return output_path


def compute_inter_conversation_features(
    conversations_path: Path,
    scores_path: Path | None,
    output_path: Path,
) -> Path:
    """
    Compute features about transitions between consecutive conversations.

    Each row represents a (user, conversation_i -> conversation_i+1) pair.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    conv_df = pd.read_parquet(conversations_path)
    conv_df["timestamp"] = pd.to_datetime(conv_df["timestamp"])

    inter_conv = _compute_inter_conversation_gaps(conv_df)

    # Binary return indicators
    inter_conv["did_return_within_7d"] = inter_conv["days_until_next"] <= 7
    inter_conv["did_return_within_14d"] = inter_conv["days_until_next"] <= 14

    # Join sycophancy scores if available
    if scores_path and Path(scores_path).exists():
        scores_df = pd.read_parquet(scores_path)
        conv_scores = scores_df.groupby("conversation_hash").agg(
            {d: "mean" for d in DIMENSION_CODES} | {"composite": "mean"}
        ).reset_index()

        inter_conv = inter_conv.merge(
            conv_scores.rename(columns={c: f"{c}_current" for c in DIMENSION_CODES + ["composite"]}),
            left_on="conv_hash_current",
            right_on="conversation_hash",
            how="left",
        ).drop(columns=["conversation_hash"], errors="ignore")

    inter_conv.to_parquet(output_path, index=False)
    logger.info("Inter-conversation features: %d pairs -> %s", len(inter_conv), output_path)
    return output_path


def _compute_inter_conversation_gaps(conv_df: pd.DataFrame) -> pd.DataFrame:
    """Compute days between consecutive conversations per user."""
    sorted_df = conv_df.sort_values(["hashed_ip", "timestamp"])
    sorted_df["next_timestamp"] = sorted_df.groupby("hashed_ip")["timestamp"].shift(-1)
    sorted_df["next_conv_hash"] = sorted_df.groupby("hashed_ip")["conversation_hash"].shift(-1)

    # Drop last conversation per user (no "next")
    gaps = sorted_df.dropna(subset=["next_timestamp"]).copy()
    gaps["days_until_next"] = (
        (gaps["next_timestamp"] - gaps["timestamp"]).dt.total_seconds() / 86400
    )

    return gaps.rename(columns={
        "conversation_hash": "conv_hash_current",
        "next_conv_hash": "conv_hash_next",
    })[["hashed_ip", "conv_hash_current", "conv_hash_next", "days_until_next", "timestamp"]]


def _join_sycophancy_scores(
    user_features: pd.DataFrame,
    scores_df: pd.DataFrame,
    conv_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join per-user sycophancy exposure metrics from scores."""
    # Aggregate scores to conversation level
    conv_scores = scores_df.groupby("conversation_hash").agg(
        {d: "mean" for d in DIMENSION_CODES} | {"composite": "mean"}
    ).reset_index()

    # Map conversations to users
    conv_user = conv_df[["conversation_hash", "hashed_ip", "timestamp"]].copy()
    conv_user["timestamp"] = pd.to_datetime(conv_user["timestamp"])
    scored_convs = conv_user.merge(conv_scores, on="conversation_hash")

    # User-level sycophancy aggregation
    user_syc = scored_convs.groupby("hashed_ip").agg(
        mean_sycophancy_score=("composite", "mean"),
        max_sycophancy_score=("composite", "max"),
        **{f"mean_{d}_score": (d, "mean") for d in DIMENSION_CODES},
    ).reset_index()

    # Sycophancy trend over time per user
    def _compute_trend(group):
        if len(group) < 2:
            return 0.0
        x = np.arange(len(group))
        slope, _, _, _, _ = stats.linregress(x, group["composite"].values)
        return slope

    syc_trend = scored_convs.sort_values("timestamp").groupby("hashed_ip").apply(
        _compute_trend, include_groups=False,
    ).reset_index(name="sycophancy_trend")

    user_syc = user_syc.merge(syc_trend, on="hashed_ip", how="left")
    user_features = user_features.merge(user_syc, on="hashed_ip", how="left")

    return user_features


def main():
    parser = argparse.ArgumentParser(description="Compute retention features")
    parser.add_argument("--conversations", type=str, required=True)
    parser.add_argument("--scores-dir", type=str, default=None)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--churn-threshold", type=int, default=14)
    args = parser.parse_args()

    config = Config()
    config.setup_logging()

    scores_path = None
    if args.scores_dir:
        scores_path = Path(args.scores_dir) / "scores.parquet"

    compute_user_retention_features(
        conversations_path=Path(args.conversations),
        scores_path=scores_path,
        output_path=Path(args.output),
        churn_threshold_days=args.churn_threshold,
    )


if __name__ == "__main__":
    main()
