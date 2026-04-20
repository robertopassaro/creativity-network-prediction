"""
Purpose
-------
Generate performance heatmaps and ranking tables from regression cross-validation results.

The script reads the master_summary.csv produced by regressionsSHAP.py (dataset × model
rows with rmse, mae, pearson_r, spearman_r), aggregates duplicate entries by mean, and:

- Ranks models by their mean within-dataset MAE rank (lower is better), then selects the
  top-K models (TOP_K_MODELS).
- Orders datasets (“builders”) by mean MAE.

It saves two ranking tables and four annotated heatmaps (top-K models × datasets) for:
RMSE, MAE, Pearson r, and Spearman r.

-----------------
Input : results/regression_cv_results/.../master_summary.csv
Output:
  - visualizations/reg_heatmaps/models_ranking_mean_local_rank.csv
  - visualizations/reg_heatmaps/builders_ranking_mean_mae.csv
  - visualizations/reg_heatmaps/heatmap_{RMSE,MAE,Pearson,Spearman}_topK.png
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

# --------------------
# Config
# --------------------
INPUT_CSV = None

OUT_DIR = "visualizations/reg_heatmaps"
TOP_K_MODELS = 10
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "savefig.dpi": 300,
    "figure.dpi": 150,
    "font.family": "DejaVu Sans",
})

# --------------------
# Get input path (master_summary.csv)
# --------------------
if len(sys.argv) > 1:
    # Non-interactive / scripted usage: take the CSV path from argv
    INPUT_CSV = sys.argv[1].strip()
else:
    # Interactive usage: prompt only if stdin is a terminal
    if sys.stdin.isatty():
        INPUT_CSV = input("Path to master_summary.csv: ").strip()
    else:
        raise SystemExit(
            "Missing required input CSV.\n"
            "Usage: python heatmaps.py path/to/master_summary.csv"
        )

if not INPUT_CSV:
    raise SystemExit(
        "Empty input path.\n"
        "Usage: python heatmaps.py path/to/master_summary.csv"
    )

# --------------------
# Load and validate
# --------------------
# Expected schema (from regressionsSHAP master_summary.csv):
#   dataset, model, rmse, mae, pearson_r, spearman_r
df = pd.read_csv(INPUT_CSV)
required = ["dataset", "model", "rmse", "mae", "pearson_r", "spearman_r"]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df[required].copy()
for c in ["rmse", "mae", "pearson_r", "spearman_r"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# Aggregate means over duplicates of (dataset, model)
agg = (df.groupby(["dataset", "model"], as_index=False)
         .agg({"rmse": "mean", "mae": "mean", "pearson_r": "mean", "spearman_r": "mean"}))

# --------------------
# Model selection by mean local MAE rank
# --------------------
def _rank_mae_frac(g: pd.DataFrame) -> pd.DataFrame:
    """
    Within a single dataset:
      - rank models by MAE (lower is better),
      - convert ranks to a [0,1] fraction (0 = best, 1 = worst).
    """
    g = g.copy().dropna(subset=["mae"])
    g["local_rank"] = g["mae"].rank(ascending=True, method="min")
    n = len(g)
    g["rank_frac"] = 0.0 if n <= 1 else (g["local_rank"] - 1) / (n - 1)
    return g

# Rank models within each dataset, then average ranks across datasets
# NOTE: pandas warns groupby.apply behavior may change in future versions; this does not affect results today.
agg_h =(agg.groupby("dataset", group_keys=True)
           .apply(lambda g: _rank_mae_frac(g).assign(dataset=g.name))
           .reset_index(drop=True))

model_rank = (agg_h.groupby("model", as_index=False)["rank_frac"]
                .mean()
                .rename(columns={"rank_frac": "global_model_rank"})
                .sort_values("global_model_rank"))

# --------------------
# Builder ordering by mean MAE (lower is better)
# --------------------
builder_mae = (agg.groupby("dataset", as_index=False)
                 .agg(mean_mae=("mae", "mean"))
                 .sort_values("mean_mae", ascending=True))

# Persist rankings
model_rank.to_csv(os.path.join(OUT_DIR, "models_ranking_mean_local_rank.csv"), index=False)
builder_mae.to_csv(os.path.join(OUT_DIR, "builders_ranking_mean_mae.csv"), index=False)

# Orders for plotting
top_models = model_rank["model"].head(TOP_K_MODELS).tolist()
if not top_models:
    raise ValueError("No models found after ranking.")
top_model_order = [m for m in model_rank["model"].tolist() if m in top_models]
data_order = builder_mae["dataset"].tolist()

# Subset and set categoricals for final sort
agg_top = agg[agg["model"].isin(top_models)].copy()
agg_top["model"] = pd.Categorical(agg_top["model"], categories=top_model_order, ordered=True)
agg_top["dataset"] = pd.Categorical(agg_top["dataset"], categories=data_order, ordered=True)
agg_top = agg_top.sort_values(["model", "dataset"]).reset_index(drop=True)

# --------------------
# Plotting
# --------------------
def plot_heatmap(metric_col: str, title_label: str, cmap: str, better_hint: str,
                 outfile: str, fmt: str = ".3f") -> None:
    """
    Plot a (models × datasets) heatmap for a given metric.
    Cells are annotated with values (or "NA" if missing).
    """
    pivot = agg_top.pivot(index="model", columns="dataset", values=metric_col)
    mat = pivot.values.astype(float)

    vmin = np.nanmin(mat)
    vmax = np.nanmax(mat)
    norm = Normalize(vmin=vmin, vmax=vmax)

    fig_w = max(6.0, 0.6 * pivot.shape[1] + 3.0)
    fig_h = max(4.0, 0.6 * pivot.shape[0] + 2.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")

    ax.set_xticks(
        np.arange(pivot.shape[1]),
        labels=pivot.columns,
        rotation=45,
        ha="right",
        fontsize=14
    )
    ax.set_yticks(
        np.arange(pivot.shape[0]),
        labels=pivot.index,
        fontsize=14
    )

    # gridlines between cells
    ax.set_xticks(np.arange(-0.5, pivot.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, pivot.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="both", length=0)

    # annotate each heatmap cell with the numeric value (or NA)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = mat[i, j]
            if np.isnan(val):
                txt, color = "NA", "black"
            else:
                txt = format(val, fmt)
                rgba = im.cmap(im.norm(val))
                lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                color = "black" if lum > 0.6 else "white"
            ax.text(j, i, txt, ha="center", va="center", fontsize=12, color=color)

    ax.set_title(f"{title_label} by Top-{len(top_models)} Models × Dataset", fontsize=15, pad=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel(better_hint, rotation=90, labelpad=12)

    fig.tight_layout()
    outpath = os.path.join(OUT_DIR, outfile)
    fig.savefig(outpath, format="png")
    plt.close(fig)
    print("Saved:", outpath)

# Generate four heatmaps
plot_heatmap("rmse",       "RMSE",       "plasma_r", "lower is better",  "heatmap_RMSE_topK.png")
plot_heatmap("mae",        "MAE",        "plasma_r", "lower is better",  "heatmap_MAE_topK.png")
plot_heatmap("pearson_r",  "Pearson r",  "viridis",  "higher is better", "heatmap_Pearson_topK.png")
plot_heatmap("spearman_r", "Spearman r", "viridis",  "higher is better", "heatmap_Spearman_topK.png")
