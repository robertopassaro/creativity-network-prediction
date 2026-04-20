#!/usr/bin/env python
"""
Create two publication-quality figures summarising MAE and Spearman
across regression settings and builders using slim boxplot distributions
+ jittered builder points.

Implements:
- Slim boxplot per setting (IQR box, whiskers, median)
- Circle markers for builders
- Small horizontal jitter to avoid overlap
- Emotions-only: all builders forced to TFMN values
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

SETTINGS = [
    ("NetMet_only",      "NetMet-only",       "master_summary_NetMet_Only.csv"),
    ("Spread_only",      "Spread-only",       "master_summary_spread_only.csv"),
    ("Emotions_only",    "Emotions-only",     "master_summary_Emotions_only.csv"),
    ("NetMet+Spread",    "NetMet+Spread",     "master_summary_NetMet+Spread.csv"),
    ("NetMet+Emotions",  "NetMet+Emotions",   "master_summary_NetMet+Emo.csv"),
    ("Spread+Emotions",  "Spread+Emotions",   "master_summary_Spread+Emotions.csv"),
    ("All",              "All predictors",    "master_summary_ALL.csv"),
]

OUT_MAE_PNG    = "figure_MAE_vs_setting.png"
OUT_MAE_PDF    = "figure_MAE_vs_setting.pdf"
OUT_SPEAR_PNG  = "figure_Spearman_vs_setting.png"
OUT_SPEAR_PDF  = "figure_Spearman_vs_setting.pdf"

# Global Matplotlib aesthetic
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ---------------------------------------------------------------------
# LOAD AND PROCESS DATA
# ---------------------------------------------------------------------

def load_setting_stats(setting_key, csv_file):
    """Load one CSV and compute per-builder stats."""
    if not os.path.isfile(csv_file):
        raise FileNotFoundError(f"Missing file: {csv_file}")

    df = pd.read_csv(csv_file)
    required = {"dataset", "model", "mae", "spearman_r"}
    if not required.issubset(df.columns):
        raise ValueError(f"{csv_file} missing {required - set(df.columns)}")

    grp = (
        df.groupby("dataset", as_index=False)
          .agg(
              mae_mean=("mae", "mean"),
              spearman_mean=("spearman_r", "mean"),
          )
    )

    builder_stats = {}
    for _, r in grp.iterrows():
        builder_stats[str(r["dataset"])] = {
            "mae": float(r["mae_mean"]),
            "spearman": float(r["spearman_mean"]),
        }

    return {
        "setting": setting_key,
        "builder_stats": builder_stats,
    }


def collect_all_stats():
    stats_list = []
    for key, _, fname in SETTINGS:
        stats_list.append(load_setting_stats(key, fname))

    all_builders = sorted(
        {b for s in stats_list for b in s["builder_stats"].keys()}
    )

    # Identify TFMN builder automatically
    tfmn = [b for b in all_builders if "tfmn" in b.lower()]
    tfmn = tfmn[0] if tfmn else None

    return stats_list, all_builders, tfmn


# ---------------------------------------------------------------------
# BOXPLOT + POINT OVERLAY
# ---------------------------------------------------------------------

def compute_box_stats(values):
    """Return min, Q1, median, Q3, max."""
    v = np.array(values)
    return {
        "min": np.min(v),
        "q1": np.percentile(v, 25),
        "median": np.percentile(v, 50),
        "q3": np.percentile(v, 75),
        "max": np.max(v),
    }


def plot_metric(
    stats_list,
    builders,
    tfmn_builder,
    metric_key,
    ylabel,
    output_png,
    output_pdf
):
    """
    Create a figure for (MAE or Spearman) with slim boxplots + jittered points.
    """

    # Compute metric per setting
    plot_data = []
    for s in stats_list:
        builder_stats = s["builder_stats"]

        # Emotions-only override: all builders take TFMN value
        if s["setting"] == "Emotions_only" and tfmn_builder is not None:
            tfmn_val = builder_stats.get(tfmn_builder, {}).get(metric_key, None)
            if tfmn_val is not None:
                vals = [tfmn_val] * len(builders)
                per_builder_values = {b: tfmn_val for b in builders}
            else:
                # fallback if TFMN missing
                per_builder_values = {b: builder_stats.get(b, {}).get(metric_key, np.nan)
                                      for b in builders}
                vals = list(per_builder_values.values())
        else:
            per_builder_values = {
                b: builder_stats.get(b, {}).get(metric_key, np.nan)
                for b in builders
            }
            vals = list(per_builder_values.values())

        box = compute_box_stats(vals)

        plot_data.append({
            "setting": s["setting"],
            "label": next(label for key, label, _ in SETTINGS if key == s["setting"]),
            "box": box,
            "builder_vals": per_builder_values
        })

    # Order settings by worst→best
    if metric_key == "mae":
        plot_data.sort(key=lambda d: d["box"]["median"], reverse=True)
    else:
        plot_data.sort(key=lambda d: d["box"]["median"], reverse=False)

    # X positions
    x = np.arange(len(plot_data))

    # Prepare figure
    fig, ax = plt.subplots(figsize=(7, 4))

    # Draw boxplot for each setting
    box_color = "#6c8ead"   # muted bluish
    fill_alpha = 0.25
    whisker_width = 0.1

    for xi, d in enumerate(plot_data):
        b = d["box"]

        # IQR rectangle
        ax.add_patch(plt.Rectangle(
            (xi - 0.15, b["q1"]),
            0.30,
            b["q3"] - b["q1"],
            facecolor=box_color,
            alpha=fill_alpha,
            edgecolor="none"
        ))

        # Median line
        ax.plot([xi - 0.15, xi + 0.15], [b["median"], b["median"]],
                color=box_color, linewidth=2.0)

        # Whiskers
        ax.plot([xi, xi], [b["min"], b["q1"]], color=box_color, linewidth=1.0)
        ax.plot([xi, xi], [b["q3"], b["max"]], color=box_color, linewidth=1.0)

        # Whisker caps
        ax.plot([xi - whisker_width, xi + whisker_width], [b["min"], b["min"]],
                color=box_color, linewidth=1.0)
        ax.plot([xi - whisker_width, xi + whisker_width], [b["max"], b["max"]],
                color=box_color, linewidth=1.0)

    # Draw builder points (jittered)
    cmap = plt.get_cmap("tab10")
    jitter = 0.04

    for bi, builder in enumerate(builders):
        vals = [d["builder_vals"][builder] for d in plot_data]
        xj = x + np.random.uniform(-jitter, jitter, size=len(x))
        ax.scatter(
            xj, vals,
            color=cmap(bi % 10),
            s=22,
            alpha=0.7,
            edgecolors="black",
            linewidths=0.3,
            label=builder
        )

    # Axes / labels
    ax.set_xticks(x)
    ax.set_xticklabels([d["label"] for d in plot_data], rotation=30, ha="right")
    ax.set_ylabel(ylabel)

    # Legend
    leg = ax.legend(
        title="Builder",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=True
    )
    leg.get_frame().set_alpha(0.9)

    fig.tight_layout()
    fig.savefig(output_png, bbox_inches="tight")
    fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

if __name__ == "__main__":
    stats_list, builders, tfmn_builder = collect_all_stats()

    # MAE figure
    plot_metric(
        stats_list,
        builders,
        tfmn_builder,
        metric_key="mae",
        ylabel="MAE (lower is better)",
        output_png=OUT_MAE_PNG,
        output_pdf=OUT_MAE_PDF,
    )

    # Spearman figure
    plot_metric(
        stats_list,
        builders,
        tfmn_builder,
        metric_key="spearman",
        ylabel="Spearman rank correlation (higher is better)",
        output_png=OUT_SPEAR_PNG,
        output_pdf=OUT_SPEAR_PDF,
    )

    print("Saved figures:")
    print(" -", OUT_MAE_PNG)
    print(" -", OUT_MAE_PDF)
    print(" -", OUT_SPEAR_PNG)
    print(" -", OUT_SPEAR_PDF)
