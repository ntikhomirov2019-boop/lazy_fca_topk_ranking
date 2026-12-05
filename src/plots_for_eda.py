"""Plotting helpers for EDA. All labels in English."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TARGET = "class"
BAD = 0  # in load_german_credit: 1 = good, 0 = bad

# ordinal features: display in code order, not by frequency
ORDINAL_COLS = ["checking_status", "savings_status", "employment", "credit_history", "job"]

# features with <= 4 distinct values -> bar chart, not histogram
DISCRETE_NUMERIC = ["installment_commitment", "residence_since", "existing_credits", "num_dependents"]

CONTINUOUS_NUMERIC = ["duration", "credit_amount", "age"]


def plot_class_balance(df: pd.DataFrame, ax=None):
    ax = ax or plt.subplots(figsize=(4.5, 3))[1]
    counts = df[TARGET].map({1: "good", 0: "bad"}).value_counts()
    bars = ax.bar(counts.index, counts.values, color=["#4C72B0", "#C44E52"])
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 8,
                f"{v} ({v / len(df):.0%})", ha="center", fontsize=9)
    ax.set_ylabel("Count")
    ax.set_title("Class balance (1 = good, 0 = bad)")
    ax.set_ylim(0, counts.max() * 1.18)

def plot_correlation(df: pd.DataFrame, cols: list[str], method: str = "spearman"):
    corr = df[cols].corr(method=method)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="white" if abs(corr.iloc[i, j]) > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(f"Numeric feature correlations ({method})")
    fig.tight_layout()
    return fig

def plot_all_categorical(df: pd.DataFrame, ncols: int = 4, figsize=(16, 12)):
    """Distribution of ALL categorical features (13 in German Credit)."""
    cols = [c for c in df.columns if df[c].dtype == object]
    return plot_categorical_grid(df, cols, ncols=ncols, figsize=figsize)

def plot_all_numeric(df: pd.DataFrame, ncols: int = 4, figsize=(16, 8)):
    """Distribution of ALL numeric features (7 in German Credit).

    Features with <=5 distinct values are plotted as bar charts (they are
    effectively categorical), the rest as histograms.
    """
    numeric = [c for c in df.columns
               if c != "class" and pd.api.types.is_numeric_dtype(df[c])]
    discrete = [c for c in numeric if df[c].nunique() <= 5]
    continuous = [c for c in numeric if c not in discrete]

    fig, axes = plt.subplots(
        int(np.ceil(len(numeric) / ncols)), ncols, figsize=figsize
    )
    axes = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes, numeric):
        if col in discrete:
            vc = df[col].value_counts().sort_index()
            ax.bar(vc.index.astype(str), vc.values, color="#4C72B0")
            ax.set_title(f"{col} (discrete)")
        else:
            ax.hist(df[col], bins=30, color="#4C72B0", edgecolor="white")
            ax.set_title(f"{col} (continuous)")
        ax.set_ylabel("Count")

    for ax in axes[len(numeric):]:
        ax.axis("off")
    fig.tight_layout()
    return fig