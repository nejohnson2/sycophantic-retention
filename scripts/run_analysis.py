"""CLI entry point for running the full analysis pipeline."""

import argparse
import logging
from pathlib import Path

from src.analysis.correlation import compute_correlations, descriptive_statistics
from src.analysis.regression import fit_conversation_duration_model, fit_return_probability_model
from src.analysis.robustness import check_model_confound, check_selection_bias, temporal_robustness
from src.analysis.survival import fit_cox_proportional_hazards, fit_kaplan_meier
from src.config import Config

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run full analysis pipeline")
    parser.add_argument("--features-dir", type=str, required=True)
    parser.add_argument("--scores-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()

    config = Config()
    config.setup_logging()
    config.seed_everything()

    features_dir = Path(args.features_dir)
    scores_dir = Path(args.scores_dir)
    output_dir = Path(args.output_dir)

    conv_features = features_dir / "conversation_features.parquet"
    user_features = features_dir / "user_features.parquet"
    inter_conv = features_dir / "inter_conversation_features.parquet"
    tier2_scores = scores_dir / "tier2" / "scores.parquet"
    tier3_scores = scores_dir / "tier3" / "scores.parquet"

    # Descriptive statistics
    logger.info("=== Descriptive Statistics ===")
    descriptive_statistics(conv_features, user_features, output_dir / "tables")

    # Correlations
    logger.info("=== Correlation Analysis ===")
    compute_correlations(conv_features, user_features, output_dir / "tables")

    # Regression models
    logger.info("=== Regression Models ===")
    if tier2_scores.exists():
        fit_conversation_duration_model(conv_features, tier2_scores, output_dir / "models")
    if inter_conv.exists():
        fit_return_probability_model(inter_conv, output_dir / "models")

    # Survival analysis
    logger.info("=== Survival Analysis ===")
    fit_kaplan_meier(user_features, output_dir / "models")
    fit_cox_proportional_hazards(user_features, output_dir / "models")

    # Robustness checks
    logger.info("=== Robustness Checks ===")
    if tier2_scores.exists() and tier3_scores.exists():
        check_selection_bias(tier2_scores, tier3_scores, output_dir / "robustness")
    if tier2_scores.exists():
        check_model_confound(conv_features, tier2_scores, output_dir / "robustness")
        temporal_robustness(conv_features, tier2_scores, output_dir / "robustness")

    logger.info("Analysis pipeline complete. Results in %s", output_dir)


if __name__ == "__main__":
    main()
