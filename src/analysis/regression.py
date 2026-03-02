"""Regression models for sycophancy-engagement relationship."""

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from src.scoring.rubric import DIMENSION_CODES

logger = logging.getLogger(__name__)


def fit_conversation_duration_model(
    features_path: Path,
    scores_path: Path,
    output_dir: Path,
) -> Path:
    """
    Model: Does sycophancy predict conversation length?

    DV: n_turns (count)
    IV: sycophancy composite score, individual dimension scores
    Controls: model (GPT-3.5 vs GPT-4), hour_of_day, day_of_week

    Models:
        1. Negative binomial regression (for count data)
        2. OLS on log(n_turns) as robustness check
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    conv_df = pd.read_parquet(features_path)
    scores_df = pd.read_parquet(scores_path)

    # Aggregate scores to conversation level
    conv_scores = scores_df.groupby("conversation_hash").agg(
        {d: "mean" for d in DIMENSION_CODES} | {"composite": "mean"}
    ).reset_index()

    df = conv_df.merge(conv_scores, on="conversation_hash")
    df = df.dropna(subset=["composite", "n_turns"])

    logger.info("Duration model: %d scored conversations", len(df))

    # Prepare controls
    df["is_gpt4"] = (df["model"].str.contains("gpt-4", case=False, na=False)).astype(int)

    # --- Negative Binomial ---
    formula = "n_turns ~ composite + is_gpt4 + C(day_of_week)"
    nb_model = smf.negativebinomial(formula, data=df).fit(disp=False)
    logger.info("NB model summary:\n%s", nb_model.summary())

    # Save
    nb_model.summary().as_csv()
    with open(output_dir / "nb_duration_model.pkl", "wb") as f:
        pickle.dump(nb_model, f)

    _save_model_table(nb_model, output_dir / "nb_duration_coefficients.csv")

    # --- Per-dimension NB ---
    dim_formula = "n_turns ~ " + " + ".join(DIMENSION_CODES) + " + is_gpt4"
    nb_dim_model = smf.negativebinomial(dim_formula, data=df).fit(disp=False)
    _save_model_table(nb_dim_model, output_dir / "nb_duration_dimensions.csv")

    with open(output_dir / "nb_duration_dimensions_model.pkl", "wb") as f:
        pickle.dump(nb_dim_model, f)

    logger.info("Duration models saved to %s", output_dir)
    return output_dir


def fit_return_probability_model(
    inter_conv_features_path: Path,
    output_dir: Path,
) -> Path:
    """
    Model: Does sycophancy in conversation N predict return for N+1?

    DV: did_return_within_14d (binary)
    IV: sycophancy composite/dimension scores
    Controls: model, conversation length

    Models:
        1. Logistic regression
        2. GEE with exchangeable correlation (robust to within-user dependence)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(inter_conv_features_path)
    df = df.dropna(subset=["composite_current", "did_return_within_14d"])

    logger.info("Return model: %d conversation transitions", len(df))

    # --- Logistic regression ---
    formula = "did_return_within_14d ~ composite_current"
    logit_model = smf.logit(formula, data=df).fit(disp=False)
    logger.info("Logistic model:\n%s", logit_model.summary())

    _save_model_table(logit_model, output_dir / "logit_return_coefficients.csv")

    with open(output_dir / "logit_return_model.pkl", "wb") as f:
        pickle.dump(logit_model, f)

    # --- Per-dimension logistic ---
    dim_cols = [f"{d}_current" for d in DIMENSION_CODES if f"{d}_current" in df.columns]
    if dim_cols:
        dim_formula = "did_return_within_14d ~ " + " + ".join(dim_cols)
        logit_dim = smf.logit(dim_formula, data=df).fit(disp=False)
        _save_model_table(logit_dim, output_dir / "logit_return_dimensions.csv")

        with open(output_dir / "logit_return_dimensions_model.pkl", "wb") as f:
            pickle.dump(logit_dim, f)

    # --- GEE (accounts for within-user correlation) ---
    try:
        # GEE needs integer group IDs
        df["user_id"] = pd.Categorical(df["hashed_ip"]).codes
        gee_model = smf.gee(
            "did_return_within_14d ~ composite_current",
            groups="user_id",
            data=df,
            family=sm.families.Binomial(),
            cov_struct=sm.cov_struct.Exchangeable(),
        ).fit()
        _save_model_table(gee_model, output_dir / "gee_return_coefficients.csv")
        logger.info("GEE model fitted successfully")
    except Exception as e:
        logger.warning("GEE fitting failed: %s", e)

    return output_dir


def _save_model_table(model, output_path: Path) -> None:
    """Save model coefficients, SEs, CIs, and p-values as CSV."""
    summary = pd.DataFrame({
        "coefficient": model.params,
        "std_error": model.bse,
        "z_value": model.tvalues,
        "p_value": model.pvalues,
    })
    if hasattr(model, "conf_int"):
        ci = model.conf_int()
        summary["ci_lower"] = ci[0]
        summary["ci_upper"] = ci[1]
    summary.to_csv(output_path)
    logger.info("Model coefficients saved to %s", output_path)


def main():
    parser = argparse.ArgumentParser(description="Run regression models")
    parser.add_argument("--features", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    from src.config import Config
    config = Config()
    config.setup_logging()

    features_dir = Path(args.features)
    output_dir = Path(args.output)

    conv_path = features_dir / "conversation_features.parquet"
    scores_path = features_dir.parent / "scores" / "tier2" / "scores.parquet"
    inter_conv_path = features_dir / "inter_conversation_features.parquet"

    if conv_path.exists() and scores_path.exists():
        fit_conversation_duration_model(conv_path, scores_path, output_dir / "models")

    if inter_conv_path.exists():
        fit_return_probability_model(inter_conv_path, output_dir / "models")


if __name__ == "__main__":
    main()
