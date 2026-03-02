"""Session-level aggregations for engagement analysis."""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def compute_sessions(
    conversations_path: Path,
    session_gap_minutes: int = 30,
) -> pd.DataFrame:
    """
    Group conversations into sessions based on temporal proximity.

    A new session starts when the gap between consecutive conversations
    from the same user exceeds session_gap_minutes.

    Returns:
        DataFrame with session_id assigned to each conversation.
    """
    conv_df = pd.read_parquet(conversations_path)
    conv_df["timestamp"] = pd.to_datetime(conv_df["timestamp"])
    conv_df = conv_df.sort_values(["hashed_ip", "timestamp"])

    # Compute gap to previous conversation per user
    conv_df["prev_timestamp"] = conv_df.groupby("hashed_ip")["timestamp"].shift(1)
    conv_df["gap_minutes"] = (
        (conv_df["timestamp"] - conv_df["prev_timestamp"]).dt.total_seconds() / 60
    )

    # New session if gap exceeds threshold or first conversation
    conv_df["new_session"] = (
        conv_df["gap_minutes"].isna() | (conv_df["gap_minutes"] > session_gap_minutes)
    )
    conv_df["session_id"] = conv_df.groupby("hashed_ip")["new_session"].cumsum()

    # Create a globally unique session identifier
    conv_df["session_uid"] = conv_df["hashed_ip"] + "_" + conv_df["session_id"].astype(str)

    logger.info(
        "Sessions computed: %d conversations -> %d sessions",
        len(conv_df), conv_df["session_uid"].nunique(),
    )

    return conv_df[["conversation_hash", "hashed_ip", "session_uid", "session_id", "timestamp"]]


def compute_session_features(
    conversations_path: Path,
    output_path: Path,
    session_gap_minutes: int = 30,
) -> Path:
    """
    Compute session-level features.

    Features per session:
        session_uid, hashed_ip, n_conversations, session_duration_minutes,
        session_start, session_end.
    """
    sessions = compute_sessions(conversations_path, session_gap_minutes)

    session_features = sessions.groupby("session_uid").agg(
        hashed_ip=("hashed_ip", "first"),
        n_conversations=("conversation_hash", "count"),
        session_start=("timestamp", "min"),
        session_end=("timestamp", "max"),
    ).reset_index()

    session_features["session_duration_minutes"] = (
        (session_features["session_end"] - session_features["session_start"]).dt.total_seconds() / 60
    ).round(2)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    session_features.to_parquet(output_path, index=False)
    logger.info("Session features: %d sessions -> %s", len(session_features), output_path)
    return output_path
