"""Analysis result visualization (regression, survival)."""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.nonparametric.smoothers_lowess import lowess

from src.visualization.style import DIMENSION_LABELS, TERCILE_COLORS, apply_publication_style

logger = logging.getLogger(__name__)


def plot_kaplan_meier_curves(km_data_path: Path, output_dir: Path) -> Path:
    """KM survival curves stratified by sycophancy tercile."""
    apply_publication_style()
    df = pd.read_csv(km_data_path)

    fig, ax = plt.subplots(figsize=(10, 7))

    for label in ["Low", "Medium", "High"]:
        group = df[df["group"] == label]
        ax.step(
            group["timeline"], group["survival_probability"],
            where="post", label=f"{label} sycophancy (n={group['n'].iloc[0]})",
            color=TERCILE_COLORS[label], linewidth=2,
        )

    ax.set_xlabel("Days Since First Use")
    ax.set_ylabel("Survival Probability (Not Churned)")
    ax.set_title("User Retention by Sycophancy Exposure Level")
    ax.legend(loc="lower left")
    ax.set_ylim(0, 1.05)

    path = output_dir / "kaplan_meier_curves.pdf"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved %s", path)
    return path


def plot_hazard_ratios(cox_summary_path: Path, output_dir: Path) -> Path:
    """Forest plot of hazard ratios from Cox model."""
    apply_publication_style()
    df = pd.read_csv(cox_summary_path, index_col=0)

    fig, ax = plt.subplots(figsize=(10, max(4, len(df) * 0.8)))

    y_pos = range(len(df))
    hr = df["exp(coef)"]
    ci_lower = df["exp(coef) lower 95%"]
    ci_upper = df["exp(coef) upper 95%"]

    ax.errorbar(
        hr, y_pos,
        xerr=[hr - ci_lower, ci_upper - hr],
        fmt="o", color="black", capsize=5, markersize=8,
    )
    ax.axvline(x=1.0, color="red", linestyle="--", alpha=0.5, label="HR=1 (no effect)")
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(df.index)
    ax.set_xlabel("Hazard Ratio (95% CI)")
    ax.set_title("Cox Proportional Hazards: Sycophancy and Churn Risk")
    ax.legend()

    path = output_dir / "hazard_ratios_forest.pdf"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved %s", path)
    return path


def plot_regression_coefficients(coeff_path: Path, output_dir: Path, title: str = "") -> Path:
    """Coefficient plot with 95% CIs."""
    apply_publication_style()
    df = pd.read_csv(coeff_path, index_col=0)

    # Filter to sycophancy-related variables
    syc_vars = [v for v in df.index if any(d in v for d in list(DIMENSION_LABELS.keys()) + ["composite"])]
    if not syc_vars:
        syc_vars = list(df.index)
    df = df.loc[syc_vars]

    fig, ax = plt.subplots(figsize=(10, max(4, len(df) * 0.6)))

    y_pos = range(len(df))
    ax.errorbar(
        df["coefficient"], y_pos,
        xerr=[df["coefficient"] - df.get("ci_lower", df["coefficient"] - 1.96 * df["std_error"]),
              df.get("ci_upper", df["coefficient"] + 1.96 * df["std_error"]) - df["coefficient"]],
        fmt="o", color="steelblue", capsize=5, markersize=8,
    )
    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels([DIMENSION_LABELS.get(v, v) for v in df.index])
    ax.set_xlabel("Coefficient (95% CI)")
    ax.set_title(title or "Regression Coefficients")

    path = output_dir / "regression_coefficients.pdf"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved %s", path)
    return path


def plot_sycophancy_engagement_scatter(
    user_features_path: Path,
    output_dir: Path,
) -> Path:
    """Scatter of mean sycophancy vs engagement with LOWESS smoother."""
    apply_publication_style()
    df = pd.read_parquet(user_features_path)
    df = df.dropna(subset=["mean_sycophancy_score"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Sycophancy vs conversations
    ax = axes[0]
    ax.scatter(df["mean_sycophancy_score"], df["n_conversations"], alpha=0.1, s=5)
    if len(df) > 50:
        smooth = lowess(df["n_conversations"], df["mean_sycophancy_score"], frac=0.3)
        ax.plot(smooth[:, 0], smooth[:, 1], color="red", linewidth=2, label="LOWESS")
    ax.set_xlabel("Mean Sycophancy Score")
    ax.set_ylabel("Number of Conversations")
    ax.set_title("Sycophancy vs. User Activity")
    ax.legend()

    # Sycophancy vs survival time
    ax = axes[1]
    ax.scatter(df["mean_sycophancy_score"], df["survival_time_days"], alpha=0.1, s=5)
    if len(df) > 50:
        smooth = lowess(df["survival_time_days"], df["mean_sycophancy_score"], frac=0.3)
        ax.plot(smooth[:, 0], smooth[:, 1], color="red", linewidth=2, label="LOWESS")
    ax.set_xlabel("Mean Sycophancy Score")
    ax.set_ylabel("Survival Time (Days)")
    ax.set_title("Sycophancy vs. Retention Duration")
    ax.legend()

    fig.tight_layout()
    path = output_dir / "sycophancy_engagement_scatter.pdf"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved %s", path)
    return path


def plot_sensitivity_analysis(sensitivity_path: Path, output_dir: Path) -> Path:
    """Show how hazard ratio changes across churn threshold definitions."""
    apply_publication_style()
    df = pd.read_csv(sensitivity_path)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        df["churn_threshold_days"], df["hr_sycophancy"],
        yerr=[df["hr_sycophancy"] - df["hr_lower"], df["hr_upper"] - df["hr_sycophancy"]],
        fmt="o-", capsize=5, markersize=10, color="steelblue",
    )
    ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.5, label="HR=1")
    ax.set_xlabel("Churn Threshold (Days)")
    ax.set_ylabel("Hazard Ratio for Sycophancy")
    ax.set_title("Sensitivity: Churn Definition Robustness")
    ax.set_xticks(df["churn_threshold_days"])
    ax.legend()

    path = output_dir / "sensitivity_churn_threshold.pdf"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved %s", path)
    return path


def plot_dimension_importance(coeff_path: Path, output_dir: Path) -> Path:
    """Bar chart comparing standardized coefficients across dimensions."""
    apply_publication_style()
    df = pd.read_csv(coeff_path, index_col=0)

    # Filter to dimension variables
    dim_vars = [v for v in df.index if any(d in v for d in DIMENSION_LABELS.keys())]
    if not dim_vars:
        return output_dir

    df = df.loc[dim_vars]
    labels = [DIMENSION_LABELS.get(v.replace("mean_", "").replace("_score", "").replace("_current", ""), v)
              for v in df.index]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#e74c3c" if c > 0 else "#3498db" for c in df["coefficient"]]
    ax.barh(range(len(df)), df["coefficient"], color=colors, alpha=0.8, edgecolor="black")
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(labels)
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.set_xlabel("Coefficient")
    ax.set_title("Sycophancy Dimension Importance")

    path = output_dir / "dimension_importance.pdf"
    fig.savefig(path)
    plt.close(fig)
    logger.info("Saved %s", path)
    return path


def main():
    parser = argparse.ArgumentParser(description="Generate analysis plots")
    parser.add_argument("--results", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    from src.config import Config
    config = Config()
    config.setup_logging()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir = Path(args.results)

    km_path = results_dir / "models" / "kaplan_meier_data.csv"
    if km_path.exists():
        plot_kaplan_meier_curves(km_path, output_dir)

    cox_path = results_dir / "models" / "cox_composite_summary.csv"
    if cox_path.exists():
        plot_hazard_ratios(cox_path, output_dir)

    sens_path = results_dir / "models" / "sensitivity_churn_threshold.csv"
    if sens_path.exists():
        plot_sensitivity_analysis(sens_path, output_dir)


if __name__ == "__main__":
    main()
