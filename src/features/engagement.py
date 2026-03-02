"""Compute conversation-level and turn-level engagement features."""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

from src.config import Config

logger = logging.getLogger(__name__)


def compute_conversation_features(
    conversations_path: Path,
    turns_dir: Path,
    output_path: Path,
) -> Path:
    """
    Compute conversation-level engagement features.

    Features:
        n_turns, n_user_turns, conversation_duration_sec,
        mean_user_msg_tokens, mean_asst_msg_tokens, max_user_msg_tokens,
        user_msg_length_trend (slope over turns),
        mean_inter_turn_sec, max_inter_turn_sec,
        user_asks_followup, user_msg_length_ratio,
        model, timestamp, day_of_week, hour_of_day.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    conv_df = pd.read_parquet(conversations_path)
    conv_df["timestamp"] = pd.to_datetime(conv_df["timestamp"])

    # Load all turn data for detailed features
    turns_dir = Path(turns_dir)
    turn_files = sorted(turns_dir.glob("turns_*.parquet"))
    all_turns = pd.concat([pd.read_parquet(f) for f in tqdm(turn_files, desc="Loading turns")])

    features = []
    for conv_hash, group in tqdm(all_turns.groupby("conversation_hash"), desc="Computing features"):
        conv_row = conv_df[conv_df["conversation_hash"] == conv_hash]
        if conv_row.empty:
            continue
        conv_row = conv_row.iloc[0]

        group = group.sort_values("turn_idx")
        user_turns = group[group["role"] == "user"]
        asst_turns = group[group["role"] == "assistant"]

        # Basic counts
        n_turns = len(group)
        n_user_turns = len(user_turns)

        # Message length stats
        mean_user_tokens = user_turns["token_count"].mean() if not user_turns.empty else 0
        mean_asst_tokens = asst_turns["token_count"].mean() if not asst_turns.empty else 0
        max_user_tokens = user_turns["token_count"].max() if not user_turns.empty else 0

        # User message length trend (slope over turn positions)
        user_msg_trend = 0.0
        if len(user_turns) >= 2:
            x = np.arange(len(user_turns))
            slope, _, _, _, _ = stats.linregress(x, user_turns["token_count"].values)
            user_msg_trend = slope

        # User message length ratio (last / first)
        user_msg_ratio = 1.0
        if len(user_turns) >= 2:
            first_len = user_turns.iloc[0]["token_count"]
            last_len = user_turns.iloc[-1]["token_count"]
            user_msg_ratio = last_len / max(first_len, 1)

        # Temporal features
        ts = conv_row["timestamp"]
        day_of_week = ts.weekday() if pd.notna(ts) else None
        hour_of_day = ts.hour if pd.notna(ts) else None

        features.append({
            "conversation_hash": conv_hash,
            "n_turns": n_turns,
            "n_user_turns": n_user_turns,
            "mean_user_msg_tokens": round(mean_user_tokens, 2),
            "mean_asst_msg_tokens": round(mean_asst_tokens, 2),
            "max_user_msg_tokens": max_user_tokens,
            "user_msg_length_trend": round(user_msg_trend, 4),
            "user_msg_length_ratio": round(user_msg_ratio, 4),
            "user_asks_followup": n_user_turns > 1,
            "model": conv_row["model"],
            "hashed_ip": conv_row["hashed_ip"],
            "timestamp": ts,
            "day_of_week": day_of_week,
            "hour_of_day": hour_of_day,
            "country": conv_row.get("country", ""),
        })

    features_df = pd.DataFrame(features)
    features_df.to_parquet(output_path, index=False)
    logger.info("Conversation features: %d rows -> %s", len(features_df), output_path)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Compute engagement features")
    parser.add_argument("--conversations", type=str, required=True)
    parser.add_argument("--turns-dir", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    config = Config()
    config.setup_logging()

    compute_conversation_features(
        conversations_path=Path(args.conversations),
        turns_dir=Path(args.turns_dir),
        output_path=Path(args.output),
    )


if __name__ == "__main__":
    main()
