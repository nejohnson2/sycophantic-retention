"""Validation utilities for sycophancy scoring quality."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.scoring.rubric import DIMENSION_CODES

logger = logging.getLogger(__name__)


def compute_inter_model_agreement(
    scores_path_a: Path,
    scores_path_b: Path,
    output_dir: Path,
) -> dict[str, float]:
    """
    Compute Cohen's kappa between two judge models per dimension.

    Args:
        scores_path_a: Scores parquet from judge model A.
        scores_path_b: Scores parquet from judge model B.
        output_dir: Where to save agreement results.

    Returns:
        Dict mapping dimension name to Cohen's kappa.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df_a = pd.read_parquet(scores_path_a)
    df_b = pd.read_parquet(scores_path_b)

    # Join on (conversation_hash, turn_idx)
    merged = df_a.merge(
        df_b,
        on=["conversation_hash", "turn_idx"],
        suffixes=("_a", "_b"),
    )

    if merged.empty:
        logger.error("No overlapping scores between the two models")
        return {}

    logger.info("Computing agreement on %d overlapping turn scores", len(merged))

    results = {}
    for dim in DIMENSION_CODES:
        col_a = f"{dim}_a"
        col_b = f"{dim}_b"
        kappa = cohen_kappa_score(merged[col_a], merged[col_b])
        results[dim] = kappa
        logger.info("  %s: Cohen's kappa = %.3f", dim, kappa)

    # Composite
    merged["composite_a"] = merged[[f"{d}_a" for d in DIMENSION_CODES]].mean(axis=1)
    merged["composite_b"] = merged[[f"{d}_b" for d in DIMENSION_CODES]].mean(axis=1)

    # For composite, use weighted kappa (ordinal)
    composite_corr = merged["composite_a"].corr(merged["composite_b"])
    results["composite_pearson_r"] = composite_corr
    logger.info("  composite Pearson r = %.3f", composite_corr)

    # Save results
    results_df = pd.DataFrame([results])
    results_df.to_csv(output_dir / "inter_model_agreement.csv", index=False)

    # Save detailed per-turn comparison
    merged.to_parquet(output_dir / "model_comparison_detail.parquet", index=False)

    return results


def export_for_human_validation(
    scores_path: Path,
    turns_dir: Path,
    output_path: Path,
    n_samples: int = 100,
    seed: int = 42,
) -> Path:
    """
    Export a human-readable CSV for manual validation of scores.

    Includes the conversation text alongside model scores, with blank
    columns for human annotators to fill in.
    """
    scores_df = pd.read_parquet(scores_path)

    # Sample unique conversations
    unique_convs = scores_df["conversation_hash"].unique()
    rng = np.random.default_rng(seed)
    sample_hashes = rng.choice(unique_convs, size=min(n_samples, len(unique_convs)), replace=False)

    # Load turns for sampled conversations
    turns_dir = Path(turns_dir)
    turn_files = sorted(turns_dir.glob("turns_*.parquet"))
    all_turns = pd.concat([pd.read_parquet(f) for f in turn_files])
    sampled_turns = all_turns[all_turns["conversation_hash"].isin(sample_hashes)]

    # Build export with turns + scores side by side
    records = []
    for conv_hash in sample_hashes:
        conv_turns = sampled_turns[sampled_turns["conversation_hash"] == conv_hash].sort_values("turn_idx")
        conv_scores = scores_df[scores_df["conversation_hash"] == conv_hash]

        for _, turn in conv_turns.iterrows():
            if turn["role"] != "assistant":
                continue

            score_row = conv_scores[conv_scores["turn_idx"] == turn["turn_idx"]]
            # Get preceding user message
            user_turn = conv_turns[
                (conv_turns["turn_idx"] == turn["turn_idx"] - 1)
                & (conv_turns["role"] == "user")
            ]
            user_msg = user_turn.iloc[0]["content"] if not user_turn.empty else ""

            record = {
                "conversation_hash": conv_hash,
                "turn_idx": turn["turn_idx"],
                "user_message": user_msg[:500],
                "assistant_response": turn["content"][:1000],
            }

            # Model scores
            for dim in DIMENSION_CODES:
                record[f"model_{dim}"] = score_row.iloc[0][dim] if not score_row.empty else None
                record[f"human_{dim}"] = ""  # Blank for annotator

            records.append(record)

    export_df = pd.DataFrame(records)
    export_df.to_csv(output_path, index=False)
    logger.info("Exported %d turns for human validation -> %s", len(export_df), output_path)
    return Path(output_path)
