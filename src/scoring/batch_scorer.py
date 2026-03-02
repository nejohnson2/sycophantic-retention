"""Batch scoring orchestrator with checkpointing and progress tracking."""

import json
import logging
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.config import Config
from src.scoring.judge import SycophancyScore, score_conversation

logger = logging.getLogger(__name__)


def run_batch_scoring(
    sample_path: Path,
    turns_dir: Path,
    output_dir: Path,
    model: str = "gpt-oss:20b",
    endpoint: str = "http://localhost:11434",
    checkpoint_every: int = 100,
    config: Config | None = None,
) -> Path:
    """
    Score a sample of conversations with checkpointing.

    Features:
        - Checkpoint every N conversations (saves scored results to disk).
        - Resume from last checkpoint on restart.
        - Progress bar with ETA via tqdm.
        - Logs errors per conversation for debugging.
        - Saves raw judge responses for auditability.

    Args:
        sample_path: Parquet file listing conversations to score.
        turns_dir: Directory with turn-level parquet files.
        output_dir: Where to save scores and checkpoints.
        model: Ollama model name.
        endpoint: Ollama API endpoint.
        checkpoint_every: Save progress every N conversations.
        config: Optional Config object.

    Returns:
        Path to the final scores parquet file.
    """
    if config is None:
        config = Config()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    errors_path = output_dir / "scoring_errors.jsonl"

    # Load sample
    sample_df = pd.read_parquet(sample_path)
    conversation_hashes = sample_df["conversation_hash"].unique().tolist()

    # Load turn data (indexed by conversation_hash for efficient lookup)
    turns_index = _build_turns_index(turns_dir)

    # Determine already-scored conversations from checkpoints
    scored_hashes = _get_scored_hashes(checkpoint_dir)
    remaining = [h for h in conversation_hashes if h not in scored_hashes]

    logger.info(
        "Batch scoring: %d total, %d already scored, %d remaining",
        len(conversation_hashes), len(scored_hashes), len(remaining),
    )

    # Score in batches with checkpointing
    batch_scores: list[dict] = []
    batch_start_idx = len(scored_hashes)

    pbar = tqdm(remaining, desc=f"Scoring ({model})", unit="conv")
    for i, conv_hash in enumerate(pbar):
        try:
            turns = _get_turns(conv_hash, turns_index)
            if not turns:
                logger.warning("No turns found for %s, skipping", conv_hash)
                continue

            scores = score_conversation(
                conversation_hash=conv_hash,
                turns=turns,
                model=model,
                endpoint=endpoint,
                temperature=config.judge_temperature,
                timeout=config.scoring_timeout_sec,
            )
            batch_scores.extend(s.to_dict() for s in scores)

        except Exception as e:
            logger.error("Error scoring %s: %s", conv_hash, e)
            _log_error(errors_path, conv_hash, str(e))
            continue

        # Checkpoint
        if (i + 1) % checkpoint_every == 0 and batch_scores:
            checkpoint_idx = batch_start_idx + i + 1
            _save_checkpoint(batch_scores, checkpoint_dir, checkpoint_idx)
            pbar.set_postfix(checkpointed=checkpoint_idx)
            batch_scores = []

    # Save final batch
    if batch_scores:
        checkpoint_idx = batch_start_idx + len(remaining)
        _save_checkpoint(batch_scores, checkpoint_dir, checkpoint_idx)

    # Merge all checkpoints into final output
    final_path = merge_score_checkpoints(checkpoint_dir, output_dir / "scores.parquet")
    logger.info("Scoring complete. Final scores: %s", final_path)
    return final_path


def _build_turns_index(turns_dir: Path) -> dict[str, list[dict]]:
    """
    Load all turn-level parquet files and build a conversation_hash -> turns index.

    For large datasets, this could be replaced with lazy loading or a database.
    """
    turns_dir = Path(turns_dir)
    turn_files = sorted(turns_dir.glob("turns_*.parquet"))

    if not turn_files:
        raise FileNotFoundError(f"No turn files found in {turns_dir}")

    logger.info("Loading %d turn files into index", len(turn_files))
    index: dict[str, list[dict]] = {}

    for f in tqdm(turn_files, desc="Loading turns", unit="file"):
        df = pd.read_parquet(f)
        for conv_hash, group in df.groupby("conversation_hash"):
            turns = group.sort_values("turn_idx")[["role", "content"]].to_dict("records")
            index[conv_hash] = turns

    logger.info("Turns index: %d conversations", len(index))
    return index


def _get_turns(conv_hash: str, index: dict[str, list[dict]]) -> list[dict]:
    """Get turns for a conversation from the index."""
    return index.get(conv_hash, [])


def _get_scored_hashes(checkpoint_dir: Path) -> set[str]:
    """Collect all conversation_hashes from existing checkpoints."""
    scored = set()
    for f in checkpoint_dir.glob("checkpoint_*.parquet"):
        df = pd.read_parquet(f, columns=["conversation_hash"])
        scored.update(df["conversation_hash"].unique())
    return scored


def _save_checkpoint(scores: list[dict], checkpoint_dir: Path, idx: int) -> Path:
    """Save a batch of scores as a checkpoint parquet file."""
    path = checkpoint_dir / f"checkpoint_{idx:06d}.parquet"
    df = pd.DataFrame(scores)
    df.to_parquet(path, index=False)
    logger.debug("Checkpoint saved: %d scores -> %s", len(scores), path)
    return path


def _log_error(errors_path: Path, conv_hash: str, error_msg: str) -> None:
    """Append an error record to the errors log."""
    with open(errors_path, "a") as f:
        f.write(json.dumps({"conversation_hash": conv_hash, "error": error_msg}) + "\n")


def merge_score_checkpoints(checkpoint_dir: Path, output_path: Path) -> Path:
    """Merge all checkpoint files into a single scores parquet."""
    checkpoint_files = sorted(checkpoint_dir.glob("checkpoint_*.parquet"))
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")

    dfs = [pd.read_parquet(f) for f in checkpoint_files]
    combined = pd.concat(dfs, ignore_index=True)

    # Deduplicate (in case of overlapping checkpoints from restarts)
    combined = combined.drop_duplicates(subset=["conversation_hash", "turn_idx"])

    combined.to_parquet(output_path, index=False)
    logger.info("Merged %d checkpoints: %d scores -> %s", len(checkpoint_files), len(combined), output_path)
    return output_path
