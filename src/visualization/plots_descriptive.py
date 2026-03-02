"""Descriptive and EDA visualization — reads saved results, generates figures."""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.visualization.style import MODEL_COLORS, apply_publication_style

logger = logging.getLogger(__name__)


def plot_user_activity_distribution(user_features_path: Path, output_dir: Path) -> Path:
    """Histogram of conversations per user (log scale)."""
    apply_publication_style()
    df = pd.read_parquet(user_features_path)

    fig, ax = plt.subplots()
    ax.hist(df["n_conversations"], bins=np.logspace(0, np.log10(df["n_conversations"].max()), 50),
            edgecolor="black", alpha=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Conversations per User")
    ax.set_ylabel("Number of Users")
    ax.set_title("User Activity Distribution")

    path = output_dir / "user_activity_distribution.pdf"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved %s", path)
    return path


def plot_conversation_length_distribution(conv_features_path: Path, output_dir: Path) -> Path:
    """Distribution of n_turns per conversation."""
    apply_publication_style()
    df = pd.read_parquet(conv_features_path)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(df["n_turns"], bins=range(1, min(df["n_turns"].max() + 1, 30)),
                 edgecolor="black", alpha=0.7)
    axes[0].set_xlabel("Number of Turns")
    axes[0].set_ylabel("Number of Conversations")
    axes[0].set_title("Conversation Length Distribution")

    # CDF
    sorted_turns = np.sort(df["n_turns"])
    cdf = np.arange(1, len(sorted_turns) + 1) / len(sorted_turns)
    axes[1].plot(sorted_turns, cdf)
    axes[1].set_xlabel("Number of Turns")
    axes[1].set_ylabel("Cumulative Proportion")
    axes[1].set_title("Conversation Length CDF")
    axes[1].axhline(y=0.5, color="gray", linestyle="--", alpha=0.5)

    fig.tight_layout()
    path = output_dir / "conversation_length_distribution.pdf"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved %s", path)
    return path


def plot_temporal_patterns(conv_features_path: Path, output_dir: Path) -> Path:
    """Conversations by day of week and hour of day."""
    apply_publication_style()
    df = pd.read_parquet(conv_features_path)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Day of week
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    day_counts = df["day_of_week"].value_counts().sort_index()
    axes[0].bar(range(7), [day_counts.get(i, 0) for i in range(7)], alpha=0.7)
    axes[0].set_xticks(range(7))
    axes[0].set_xticklabels(day_names)
    axes[0].set_xlabel("Day of Week")
    axes[0].set_ylabel("Number of Conversations")
    axes[0].set_title("Activity by Day of Week")

    # Hour of day
    hour_counts = df["hour_of_day"].value_counts().sort_index()
    axes[1].bar(range(24), [hour_counts.get(i, 0) for i in range(24)], alpha=0.7)
    axes[1].set_xlabel("Hour of Day (UTC)")
    axes[1].set_ylabel("Number of Conversations")
    axes[1].set_title("Activity by Hour of Day")

    fig.tight_layout()
    path = output_dir / "temporal_patterns.pdf"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved %s", path)
    return path


def plot_model_distribution(conv_features_path: Path, output_dir: Path) -> Path:
    """GPT-3.5 vs GPT-4 usage."""
    apply_publication_style()
    df = pd.read_parquet(conv_features_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["is_gpt4"] = df["model"].str.contains("gpt-4", case=False, na=False)
    df["model_label"] = np.where(df["is_gpt4"], "GPT-4", "GPT-3.5")

    fig, ax = plt.subplots()
    model_counts = df["model_label"].value_counts()
    model_counts.plot(kind="bar", ax=ax, color=[MODEL_COLORS.get("gpt-3.5", "#3498db"),
                                                 MODEL_COLORS.get("gpt-4", "#9b59b6")],
                      alpha=0.8, edgecolor="black")
    ax.set_xlabel("Model")
    ax.set_ylabel("Number of Conversations")
    ax.set_title("Model Usage Distribution")
    ax.tick_params(axis="x", rotation=0)

    path = output_dir / "model_distribution.pdf"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved %s", path)
    return path


def main():
    parser = argparse.ArgumentParser(description="Generate descriptive plots")
    parser.add_argument("--features", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    from src.config import Config
    config = Config()
    config.setup_logging()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    features_dir = Path(args.features)

    conv_path = features_dir / "conversation_features.parquet"
    user_path = features_dir / "user_features.parquet"

    if conv_path.exists():
        plot_conversation_length_distribution(conv_path, output_dir)
        plot_temporal_patterns(conv_path, output_dir)
        plot_model_distribution(conv_path, output_dir)
    if user_path.exists():
        plot_user_activity_distribution(user_path, output_dir)


if __name__ == "__main__":
    main()
