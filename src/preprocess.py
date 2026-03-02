"""Preprocess WildChat conversations: flatten, clean, extract key fields."""

import argparse
import hashlib
import logging
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from src.config import Config

logger = logging.getLogger(__name__)


def preprocess_chunk(input_path: Path, output_dir: Path) -> tuple[Path, Path]:
    """
    Preprocess a single raw parquet chunk.

    Steps:
        1. Filter: remove conversations flagged as toxic.
        2. Filter: keep only English-language conversations.
        3. Flatten conversation turns into a turn-level dataframe.
        4. Create conversation-level metadata dataframe.
        5. Save both as parquet.

    Returns:
        Tuple of (conversation-level path, turn-level path).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_name = input_path.stem

    df = pd.read_parquet(input_path)
    initial_count = len(df)

    # Filter toxic conversations
    if "toxic" in df.columns:
        df = df[~df["toxic"].fillna(False)]
    logger.debug("After toxic filter: %d -> %d", initial_count, len(df))

    # Filter to English only
    if "language" in df.columns:
        df = df[df["language"] == "English"]
    logger.debug("After English filter: %d rows", len(df))

    if df.empty:
        logger.warning("No rows remaining after filtering in %s", input_path)
        return None, None

    # Flatten conversations into turn-level and conversation-level tables
    conv_records = []
    turn_records = []

    for _, row in df.iterrows():
        conversation = row.get("conversation", [])
        if conversation is None or len(conversation) == 0:
            continue

        conv_hash = _conversation_hash(row)
        hashed_ip = row.get("hashed_ip", "")
        model = row.get("model", "")
        country = row.get("country", "")
        state = row.get("state", "")
        timestamp = row.get("timestamp")

        n_user_turns = 0
        n_assistant_turns = 0
        total_user_tokens = 0
        total_assistant_tokens = 0

        for turn_idx, turn in enumerate(conversation):
            role = turn.get("role", "")
            content = turn.get("content", "")
            token_count = len(content.split()) if content else 0

            if role == "user":
                n_user_turns += 1
                total_user_tokens += token_count
            elif role == "assistant":
                n_assistant_turns += 1
                total_assistant_tokens += token_count

            turn_records.append({
                "conversation_hash": conv_hash,
                "turn_idx": turn_idx,
                "role": role,
                "content": content,
                "token_count": token_count,
            })

        n_turns = len(conversation)
        mean_user_msg_len = total_user_tokens / max(n_user_turns, 1)
        mean_asst_msg_len = total_assistant_tokens / max(n_assistant_turns, 1)

        conv_records.append({
            "conversation_hash": conv_hash,
            "model": model,
            "hashed_ip": hashed_ip,
            "n_turns": n_turns,
            "n_user_turns": n_user_turns,
            "n_assistant_turns": n_assistant_turns,
            "timestamp": timestamp,
            "total_user_tokens": total_user_tokens,
            "total_assistant_tokens": total_assistant_tokens,
            "mean_user_msg_length": mean_user_msg_len,
            "mean_assistant_msg_length": mean_asst_msg_len,
            "country": country,
            "state": state,
        })

    # Save conversation-level
    conv_df = pd.DataFrame(conv_records)
    conv_path = output_dir / f"conversations_{chunk_name}.parquet"
    conv_df.to_parquet(conv_path, index=False)

    # Save turn-level
    turn_df = pd.DataFrame(turn_records)
    turns_dir = output_dir / "turns"
    turns_dir.mkdir(exist_ok=True)
    turn_path = turns_dir / f"turns_{chunk_name}.parquet"
    turn_df.to_parquet(turn_path, index=False)

    logger.info(
        "Processed %s: %d conversations, %d turns",
        chunk_name, len(conv_df), len(turn_df),
    )
    return conv_path, turn_path


def _conversation_hash(row: pd.Series) -> str:
    """Generate a deterministic hash for a conversation row."""
    content = str(row.get("conversation", "")) + str(row.get("hashed_ip", "")) + str(row.get("timestamp", ""))
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def build_conversation_table(processed_dir: Path, output_path: Path) -> Path:
    """
    Consolidate all processed conversation chunks into a single parquet file.

    Returns:
        Path to the consolidated conversations.parquet.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    chunk_files = sorted(processed_dir.glob("conversations_*.parquet"))
    if not chunk_files:
        raise FileNotFoundError(f"No conversation chunks found in {processed_dir}")

    logger.info("Consolidating %d conversation chunks", len(chunk_files))
    dfs = []
    for f in tqdm(chunk_files, desc="Loading conversation chunks"):
        dfs.append(pd.read_parquet(f))

    combined = pd.concat(dfs, ignore_index=True)
    combined.to_parquet(output_path, index=False)
    logger.info("Consolidated conversations: %d rows -> %s", len(combined), output_path)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Preprocess WildChat data")
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()

    config = Config()
    config.setup_logging()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    chunk_files = sorted(input_dir.glob("wildchat_chunk_*.parquet"))
    if not chunk_files:
        logger.error("No raw parquet chunks found in %s", input_dir)
        return

    logger.info("Processing %d raw chunks", len(chunk_files))
    for chunk_path in tqdm(chunk_files, desc="Preprocessing"):
        preprocess_chunk(chunk_path, output_dir)

    # Consolidate into single conversation table
    build_conversation_table(output_dir, output_dir / "conversations.parquet")


if __name__ == "__main__":
    main()
