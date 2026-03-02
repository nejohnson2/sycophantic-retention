"""Central project configuration."""

from dataclasses import dataclass, field
from pathlib import Path
import logging
import random

import numpy as np


@dataclass
class Config:
    """All project parameters in one place for reproducibility."""

    # Paths
    project_root: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = field(init=False)
    results_dir: Path = field(init=False)

    # Reproducibility
    seed: int = 42

    # Dataset
    dataset_name: str = "allenai/WildChat-4.8M"
    language_filter: str = "English"

    # Scoring
    judge_model: str = "llama3.1:latest"
    judge_temperature: float = 0.0
    ollama_endpoint: str = "http://localhost:11434"
    scoring_checkpoint_interval: int = 100
    scoring_timeout_sec: int = 120
    scoring_max_retries: int = 3

    # Sampling
    calibration_sample_size: int = 500
    retention_sample_size: int = 40_000
    population_sample_size: int = 10_000

    # Retention definitions
    churn_threshold_days: int = 14
    session_gap_minutes: int = 30

    # Compute
    chunk_size: int = 50_000

    # Logging
    log_level: str = "INFO"

    def __post_init__(self):
        self.data_dir = self.project_root / "data"
        self.results_dir = self.project_root / "results"

    def seed_everything(self):
        """Set all random seeds for reproducibility."""
        random.seed(self.seed)
        np.random.seed(self.seed)
        try:
            import torch
            torch.manual_seed(self.seed)
        except ImportError:
            pass

    def setup_logging(self):
        """Configure project-wide logging."""
        log_dir = self.results_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        logging.basicConfig(
            level=getattr(logging, self.log_level),
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler(log_dir / "pipeline.log"),
                logging.StreamHandler(),
            ],
        )

    def log_config(self):
        """Log all config values for reproducibility."""
        logger = logging.getLogger(__name__)
        logger.info("Project configuration:")
        for k, v in self.__dict__.items():
            logger.info("  %s = %s", k, v)
