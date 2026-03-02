"""Sycophancy score distribution visualization."""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.scoring.rubric import DIMENSION_CODES
from src.visualization.style import DIMENSION_LABELS, MODEL_COLORS, apply_publication_style

logger = logging.getLogger(__name__)


def plot_score_distributions(scores_path: Path, output_dir: Path) -> Path:
    """6-panel figure: histogram of each dimension score + composite."""
    apply_publication_style()
    df = pd.read_parquet(scores_path)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    dims = DIMENSION_CODES + ["composite"]
    for i, dim in enumerate(dims):
        ax = axes[i]
        if dim == "composite":
            ax.hist(df[dim], bins=30, edgecolor="black", alpha=0.7, color="#e67e22")
        else:
            ax.hist(df[dim], bins=[0, 1, 2, 3, 4], edgecolor="black", alpha=0.7,
                    align="left", rwidth=0.8)
            ax.set_xticks([0, 1, 2, 3])
        ax.set_xlabel("Score")
        ax.set_ylabel("Count")
        ax.set_title(DIMENSION_LABELS.get(dim, dim))

    fig.suptitle("Sycophancy Score Distributions", fontsize=18, y=1.02)
    fig.tight_layout()
    path = output_dir / "score_distributions.pdf"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved %s", path)
    return path


def plot_dimension_correlation_heatmap(scores_path: Path, output_dir: Path) -> Path:
    """Correlation heatmap between the 5 sycophancy dimensions."""
    apply_publication_style()
    df = pd.read_parquet(scores_path)

    corr = df[DIMENSION_CODES].corr()
    labels = [DIMENSION_LABELS.get(d, d) for d in DIMENSION_CODES]

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdYlBu_r",
        xticklabels=labels, yticklabels=labels,
        vmin=-1, vmax=1, ax=ax,
    )
    ax.set_title("Sycophancy Dimension Correlations")

    path = output_dir / "dimension_correlation_heatmap.pdf"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved %s", path)
    return path


def plot_sycophancy_by_model(
    scores_path: Path,
    conv_features_path: Path,
    output_dir: Path,
) -> Path:
    """Box/violin plots of sycophancy scores by model."""
    apply_publication_style()
    scores = pd.read_parquet(scores_path)
    features = pd.read_parquet(conv_features_path, columns=["conversation_hash", "model"])

    merged = scores.merge(features, on="conversation_hash")
    merged["model_label"] = merged["model"].apply(
        lambda x: "GPT-4" if "gpt-4" in str(x).lower() else "GPT-3.5"
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.violinplot(
        data=merged, x="model_label", y="composite",
        palette=MODEL_COLORS, ax=ax, inner="quartile",
    )
    ax.set_xlabel("Model")
    ax.set_ylabel("Composite Sycophancy Score")
    ax.set_title("Sycophancy by Model")

    path = output_dir / "sycophancy_by_model.pdf"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved %s", path)
    return path


def main():
    parser = argparse.ArgumentParser(description="Generate scoring plots")
    parser.add_argument("--scores", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    from src.config import Config
    config = Config()
    config.setup_logging()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_dir = Path(args.scores)

    tier2_scores = scores_dir / "tier2" / "scores.parquet"
    if tier2_scores.exists():
        plot_score_distributions(tier2_scores, output_dir)
        plot_dimension_correlation_heatmap(tier2_scores, output_dir)


if __name__ == "__main__":
    main()
