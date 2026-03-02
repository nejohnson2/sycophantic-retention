.PHONY: all dev setup download download-dev preprocess preprocess-dev \
       sample score-calibration score-calibration-120b validate-scoring \
       score-retention score-population score features analyze visualize \
       clean clean-all help

PYTHON = .venv/bin/python
VENV = .venv

# ============================================================
# Setup
# ============================================================

setup: $(VENV)/bin/activate  ## Create venv and install dependencies
$(VENV)/bin/activate: requirements.txt
	python3 -m venv $(VENV)
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

# ============================================================
# Data Pipeline
# ============================================================

download: setup  ## Download WildChat-4.8M (streaming, ~15.3 GB)
	$(PYTHON) -m src.download --output-dir data/raw

download-dev: setup  ## Download dev sample (1000 conversations)
	$(PYTHON) -m src.download --output-dir data/dev --max-rows 1000

preprocess: download  ## Preprocess: filter, clean, extract features
	$(PYTHON) -m src.preprocess --input-dir data/raw --output-dir data/processed

preprocess-dev: download-dev  ## Preprocess dev sample
	$(PYTHON) -m src.preprocess --input-dir data/dev --output-dir data/processed/dev

# ============================================================
# Sampling
# ============================================================

sample: preprocess  ## Create stratified samples for scoring
	$(PYTHON) -m src.sample \
		--conversations data/processed/conversations.parquet \
		--output-dir data/samples

# ============================================================
# Sycophancy Scoring
# ============================================================

score-calibration: sample  ## Score Tier 1 calibration sample (n=500)
	$(PYTHON) -m scripts.run_scoring \
		--sample data/samples/tier1_calibration.parquet \
		--turns-dir data/processed/turns \
		--output-dir data/scores/tier1 \
		--model llama3.1:latest

score-calibration-3b: sample  ## Score calibration with llama3.2 for validation
	$(PYTHON) -m scripts.run_scoring \
		--sample data/samples/tier1_calibration.parquet \
		--turns-dir data/processed/turns \
		--output-dir data/scores/tier1_3b \
		--model llama3.2:latest

validate-scoring: score-calibration score-calibration-3b  ## Inter-model agreement
	$(PYTHON) -m scripts.validate_scores \
		--scores-a data/scores/tier1 \
		--scores-b data/scores/tier1_3b \
		--output-dir results/validation

score-retention: sample  ## Score Tier 2 retention sample (n=40k, long-running)
	$(PYTHON) -m scripts.run_scoring \
		--sample data/samples/tier2_retention.parquet \
		--turns-dir data/processed/turns \
		--output-dir data/scores/tier2 \
		--model llama3.1:latest

score-population: sample  ## Score Tier 3 population sample (n=10k)
	$(PYTHON) -m scripts.run_scoring \
		--sample data/samples/tier3_population.parquet \
		--turns-dir data/processed/turns \
		--output-dir data/scores/tier3 \
		--model llama3.1:latest

score: score-retention score-population  ## Score all main samples

# ============================================================
# Feature Engineering
# ============================================================

features: preprocess score  ## Compute all engagement + sycophancy features
	$(PYTHON) -m src.features.engagement \
		--conversations data/processed/conversations.parquet \
		--turns-dir data/processed/turns \
		--output data/features/conversation_features.parquet
	$(PYTHON) -m src.features.retention \
		--conversations data/processed/conversations.parquet \
		--scores-dir data/scores/tier2 \
		--output data/features/user_features.parquet

# ============================================================
# Analysis
# ============================================================

analyze: features  ## Run all statistical analyses
	$(PYTHON) -m src.analysis.correlation \
		--features data/features \
		--output results/tables
	$(PYTHON) -m src.analysis.regression \
		--features data/features \
		--output results
	$(PYTHON) -m src.analysis.survival \
		--features data/features/user_features.parquet \
		--output results
	$(PYTHON) -m src.analysis.robustness \
		--features data/features \
		--scores-tier2 data/scores/tier2 \
		--scores-tier3 data/scores/tier3 \
		--output results

# ============================================================
# Visualization (reads saved results, generates figures)
# ============================================================

visualize: analyze  ## Generate all publication figures
	$(PYTHON) -m src.visualization.plots_descriptive \
		--features data/features --output results/figures
	$(PYTHON) -m src.visualization.plots_scoring \
		--scores data/scores --output results/figures
	$(PYTHON) -m src.visualization.plots_analysis \
		--results results --output results/figures

# ============================================================
# Full Pipeline
# ============================================================

all: visualize  ## Run complete pipeline

dev: download-dev preprocess-dev  ## Run pipeline on dev sample only
	$(PYTHON) -m src.sample \
		--conversations data/processed/dev/conversations.parquet \
		--output-dir data/samples/dev \
		--tier1-size 20 --tier2-size 50 --tier3-size 30
	$(PYTHON) -m scripts.run_scoring \
		--sample data/samples/dev/tier1_calibration.parquet \
		--turns-dir data/processed/dev/turns \
		--output-dir data/scores/dev \
		--model llama3.1:latest

# ============================================================
# Utilities
# ============================================================

clean:  ## Remove processed data and results (keeps raw data)
	rm -rf data/processed data/features data/scores data/samples
	rm -rf results/tables results/figures results/models

clean-all: clean  ## Remove everything including raw data
	rm -rf data/raw data/dev

help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-25s\033[0m %s\n", $$1, $$2}'
