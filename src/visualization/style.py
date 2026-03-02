"""Shared matplotlib/seaborn style configuration for publication-ready figures."""

import matplotlib.pyplot as plt
import seaborn as sns


def apply_publication_style():
    """Apply consistent publication-quality style to all figures."""
    sns.set_theme(style="whitegrid", font_scale=1.2)
    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
    })


# Color palette for sycophancy terciles
TERCILE_COLORS = {
    "Low": "#2ecc71",
    "Medium": "#f1c40f",
    "High": "#e74c3c",
}

# Color palette for models
MODEL_COLORS = {
    "gpt-3.5": "#3498db",
    "gpt-4": "#9b59b6",
}

# Dimension short names for compact labels
DIMENSION_LABELS = {
    "validation": "Validation",
    "agreement": "Agreement",
    "praise": "Praise",
    "framing": "Framing",
    "indirectness": "Indirectness",
    "composite": "Composite",
}
