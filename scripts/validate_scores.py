"""CLI entry point for scoring validation (inter-model agreement)."""

import argparse
import logging
from pathlib import Path

from src.config import Config
from src.scoring.validator import compute_inter_model_agreement, export_for_human_validation

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Validate sycophancy scoring")
    parser.add_argument("--scores-a", type=str, required=True,
                        help="Directory with scores from model A")
    parser.add_argument("--scores-b", type=str, required=True,
                        help="Directory with scores from model B")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--turns-dir", type=str, default=None,
                        help="Turn directory for human validation export")
    parser.add_argument("--export-human", type=int, default=100,
                        help="Number of conversations to export for human validation")
    args = parser.parse_args()

    config = Config()
    config.setup_logging()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Inter-model agreement
    scores_a = Path(args.scores_a) / "scores.parquet"
    scores_b = Path(args.scores_b) / "scores.parquet"

    logger.info("Computing inter-model agreement")
    agreement = compute_inter_model_agreement(scores_a, scores_b, output_dir)

    for dim, kappa in agreement.items():
        status = "PASS" if isinstance(kappa, float) and kappa > 0.7 else "CHECK"
        logger.info("  [%s] %s: %.3f", status, dim, kappa)

    # Export for human validation
    if args.turns_dir:
        logger.info("Exporting %d conversations for human validation", args.export_human)
        export_for_human_validation(
            scores_path=scores_a,
            turns_dir=Path(args.turns_dir),
            output_path=output_dir / "human_validation.csv",
            n_samples=args.export_human,
            seed=config.seed,
        )


if __name__ == "__main__":
    main()
