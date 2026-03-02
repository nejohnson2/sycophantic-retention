"""CLI entry point for batch sycophancy scoring."""

import argparse
import logging
from pathlib import Path

from src.config import Config
from src.scoring.batch_scorer import run_batch_scoring

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Run batch sycophancy scoring on a sample of conversations",
    )
    parser.add_argument("--sample", type=str, required=True,
                        help="Path to sample parquet file")
    parser.add_argument("--turns-dir", type=str, required=True,
                        help="Directory containing turn-level parquet files")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Directory for scores output and checkpoints")
    parser.add_argument("--model", type=str, default=None,
                        help="Ollama model name (default: from config)")
    parser.add_argument("--checkpoint-every", type=int, default=None,
                        help="Checkpoint interval (default: from config)")
    args = parser.parse_args()

    config = Config()
    config.setup_logging()
    config.seed_everything()
    config.log_config()

    model = args.model or config.judge_model
    checkpoint_every = args.checkpoint_every or config.scoring_checkpoint_interval

    logger.info("Starting batch scoring")
    logger.info("  Sample: %s", args.sample)
    logger.info("  Model: %s", model)
    logger.info("  Checkpoint every: %d conversations", checkpoint_every)

    run_batch_scoring(
        sample_path=Path(args.sample),
        turns_dir=Path(args.turns_dir),
        output_dir=Path(args.output_dir),
        model=model,
        endpoint=config.ollama_endpoint,
        checkpoint_every=checkpoint_every,
        config=config,
    )


if __name__ == "__main__":
    main()
