"""
Purpose
-------
Summarize and visualize the empirical distributions of structural network features across
network builders and window sizes.

The script loads all per-builder feature tables produced by the structural-features step
(i.e., CSVs matching:
    net_features/<builder>/*_features.csv
), normalizes them into a single long-format dataframe, and then:

1) Distribution plots (per WS):
   For each window size WS ∈ {2,3,4}, it generates histogram density plots for each
   available structural metric (e.g., n_nodes, n_edges, LCC size/edges, clustering,
   ASPL on the LCC, density, PageRank centralization proxy, diameter).
   Plots overlay all builders with consistent ordering, labels, and colors.
   Output:
     visualizations/distributions/WS{ws}/dist_{metric}_WS{ws}.png

2) Global mean table (across stories; per builder):
   It computes mean ± sd per network_type for a selected subset of metrics and writes a
   single summary CSV:
     results/structural-network_features/NetStr_features_mean_ALL.csv
   The formatting rounds SD to 1 significant figure and rounds the mean to the same
   decimal precision.

-----------------
Input : net_features/<builder>/*_features.csv
Output:
  - visualizations/distributions/WS{2,3,4}/dist_<metric>_WS<ws>.png
  - results/structural-network_features/NetStr_features_mean_ALL.csv

Notes
-----
- TFMN has no intrinsic window size; for plotting comparability it is replicated across
  WS=2/3/4 (i.e., the same TFMN rows appear in each WS group).
"""

import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------
# Config
# --------------------
WS_LIST = [2, 3, 4]

# Input root
FEATURES_ROOT = "net_features"

# Output roots
DIST_OUT_ROOT = os.path.join("visualizations", "distributions")
GLOBAL_MEANS_OUT = os.path.join("results", "structural-network_features", "NetStr_features_mean_ALL.csv")

FIG_NAME = "dist_{col}_WS{ws}.png"

ORDER_7 = [
    "TFMN",
    "coocc_WS2", "coocc_WS3", "coocc_WS4",
    "coocc_pronouns_WS2", "coocc_pronouns_WS3", "coocc_pronouns_WS4",
]

# Metric columns that, if present in the input CSVs, will be plotted
BASE_METRICS = [
    "n_nodes", "n_edges", "lcc_n", "lcc_m",
    "avg_local_clustering", "aspl_lcc", "density",
    "pagerank_s_over_n_lcc", "diameter_lcc",
]

# Aesthetics
colors = {
    "TFMN": "#E6AB02",
    "coocc_WS2": "#1B9E77", "coocc_WS3": "#1B9E77", "coocc_WS4": "#1B9E77",
    "coocc_pronouns_WS2": "#377EB8", "coocc_pronouns_WS3": "#377EB8", "coocc_pronouns_WS4": "#377EB8",
}
labels = {
    "TFMN": "TFMN",
    "coocc_WS2": "co-occ dropped (WS2)",
    "coocc_WS3": "co-occ dropped (WS3)",
    "coocc_WS4": "co-occ dropped (WS4)",
    "coocc_pronouns_WS2": "co-occ kept (WS2)",
    "coocc_pronouns_WS3": "co-occ kept (WS3)",
    "coocc_pronouns_WS4": "co-occ kept (WS4)",
}

plt.rcParams.update({
    "font.size": 20,
    "axes.titlesize": 22,
    "axes.labelsize": 21,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 15,
})

# Regex to infer WS from file names
WS_RE = re.compile(r"_WS(\d)\b", re.IGNORECASE)


# --------------------
# File discovery + parsing (directory-sensitive)
# --------------------
def _find_feature_files() -> list[str]:
    # Find per-builder feature CSVs under FEATURES_ROOT.
    root = Path(FEATURES_ROOT)
    if not root.is_dir():
        raise FileNotFoundError(f"Missing input directory: {FEATURES_ROOT}")

    found = []
    for p in root.glob("*/*_features.csv"):
        if p.is_file():
            found.append(p.as_posix())

    if not found:
        raise FileNotFoundError(
            f"No '*_features.csv' found under '{FEATURES_ROOT}/<builder>/' (e.g., "
            f"'{FEATURES_ROOT}/coocc_p_WS2/coocc_p_WS2_features.csv')."
        )
    return sorted(found)


def _parse_builder_and_ws(path: str) -> tuple[str, int | None, str]:
    """
    Parse file path into:
      builder_family: 'coocc' | 'coocc_pronouns' | 'TFMN'
      ws: 2|3|4 or None (for TFMN)
      network_type: one of ORDER_7 strings, e.g. 'coocc_pronouns_WS2'
    """
    name = os.path.basename(path)
    folder = os.path.basename(os.path.dirname(path))

    # Determine builder family from folder or filename prefix
    if folder.startswith("coocc_p_WS") or name.startswith("coocc_p_WS"):
        builder_family = "coocc_pronouns"
    elif folder.startswith("coocc_WS") or name.startswith("coocc_WS"):
        builder_family = "coocc"
    elif folder.upper().startswith("TFMN") or name.upper().startswith("TFMN"):
        builder_family = "TFMN"
    else:
        raise ValueError(f"Unrecognized builder folder/file: folder='{folder}', file='{name}'")

    # Infer WS if applicable
    m = WS_RE.search(name) or WS_RE.search(folder)
    ws = int(m.group(1)) if m else None

    if builder_family == "TFMN":
        # TFMN is replicated onto WS=2/3/4 for plotting comparability
        return builder_family, None, "TFMN"

    if ws is None:
        raise ValueError(f"Missing WS for co-occurrence features file: {path}")

    network_type = f"{builder_family}_WS{ws}"  # e.g., 'coocc_WS2', 'coocc_pronouns_WS3'
    return builder_family, ws, network_type


def load_all_features() -> pd.DataFrame:
    # Load all per-builder features and normalize into one dataframe with columns
    files = _find_feature_files()
    rows = []

    for fp in files:
        builder_family, ws, network_type = _parse_builder_and_ws(fp)
        df = pd.read_csv(fp)

        if builder_family == "TFMN":
            for w in WS_LIST:
                rows.append(df.assign(network_type="TFMN", ws=w))
        else:
            rows.append(df.assign(network_type=network_type, ws=ws))

    out = pd.concat(rows, ignore_index=True)

    # Ensure consistent categorical ordering for grouping/plots
    out["network_type"] = pd.Categorical(out["network_type"], categories=ORDER_7, ordered=True)
    return out


# --------------------
# Binning helpers (for consistent histograms)
# --------------------
def _finite(x):
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


def fd_bins_clip(x, max_bins=30, clip=0.995):
    x = _finite(x)
    if x.size == 0:
        return np.linspace(0, 1, 11)

    lo_q = (1 - clip) / 2
    lo = np.quantile(x, lo_q)
    hi = np.quantile(x, 1 - lo_q)
    x = x[(x >= lo) & (x <= hi)]
    if x.size == 0:
        return np.linspace(lo, hi, 11)

    q25, q75 = np.percentile(x, [25, 75])
    iqr = max(q75 - q25, 1e-12)
    h = 2 * iqr * (x.size ** (-1/3))
    if x.max() == x.min():
        return np.linspace(x.min() - 0.5, x.max() + 0.5, 11)

    nb = 15 if h <= 0 else int(np.ceil((x.max() - x.min()) / h))
    nb = max(8, min(nb, max_bins))
    return np.linspace(x.min(), x.max(), nb + 1)


def int_bins_step(x, target_bins=30, min_step=1, clip=0.995):
    x = _finite(x)
    if x.size == 0:
        return np.arange(-0.5, 1.5, 1)

    lo_q = (1 - clip) / 2
    lo = np.quantile(x, lo_q)
    hi = np.quantile(x, 1 - lo_q)
    lo, hi = int(np.floor(lo)), int(np.ceil(hi))
    span = max(1, hi - lo + 1)
    step = max(min_step, int(np.ceil(span / target_bins)))
    start = lo - 0.5 if ((lo - 0.5) % step) == 0 else (lo // step) * step - 0.5
    return np.arange(start, hi + step + 0.5, step)


def bins_for(col, vals):
    if col == "avg_local_clustering":
        return fd_bins_clip(vals, max_bins=25, clip=0.997)
    if col == "lcc_n":
        return int_bins_step(vals, target_bins=30, min_step=2, clip=0.995)
    if col == "lcc_m":
        return int_bins_step(vals, target_bins=30, min_step=5, clip=0.995)
    if col == "pagerank_s_over_n_lcc":
        return fd_bins_clip(vals, clip=0.997)
    if col in {"n_nodes", "n_edges", "diameter_lcc"}:
        return int_bins_step(vals, target_bins=35, min_step=1, clip=0.995)
    return fd_bins_clip(vals, max_bins=30, clip=0.995)


# --------------------
# Formatting helpers for means table
# --------------------
def _sd_1sig_str(x: float) -> str:
    # Return SD with 1 significant figure, plain decimal (no scientific notation).
    if not np.isfinite(x) or x == 0:
        return "0"
    s = f"{abs(float(x)):.1g}"
    v = float(s)
    return f"{v:.12f}".rstrip("0").rstrip(".")


def _format_mean_sd(mean: float, sd: float) -> str:
    """
    Format 'mean ± sd' where:
      - sd has 1 significant digit
      - mean rounded to same decimal places as sd
    """
    if not np.isfinite(mean):
        return ""

    sd_str = _sd_1sig_str(sd)
    if sd_str == "0":
        mean_str = f"{mean:.2f}"
        return f"{mean_str} ± {sd_str}"

    dec = len(sd_str.split(".")[1]) if "." in sd_str else 0
    mean_str = f"{mean:.{dec}f}"
    return f"{mean_str} ± {sd_str}"


# --------------------
# Plotting
# --------------------
def plot_distributions_for_ws(df_all: pd.DataFrame, ws: int):
    """
    Create histogram distributions for all NetStr_features (if present) at a given WS.
    Output directory:
      visualizations/distributions/WS{ws}/
    """
    df = df_all[df_all["ws"] == ws].copy()
    out_dir = os.path.join(DIST_OUT_ROOT, f"WS{ws}")
    os.makedirs(out_dir, exist_ok=True)

    net_features = [m for m in BASE_METRICS if m in df.columns]
    present_types = [nt for nt in ORDER_7 if nt in df["network_type"].values]

    # Cache values per (network_type, metric) to avoid repeated filtering
    df_nt_vals = {
        nt: {col: _finite(df.loc[df["network_type"] == nt, col].to_numpy(dtype=float)) for col in net_features}
        for nt in present_types
    }

    # Special x-limits for avg_local_clustering to reduce tail dominance
    acl_series = df["avg_local_clustering"] if "avg_local_clustering" in df.columns else None
    ACL_LO = 0.0
    ACL_HI = float(np.nanpercentile(acl_series, 99.8)) if acl_series is not None else np.nan

    for col in net_features:
        if col == "avg_local_clustering":
            nb = 24
            lo = ACL_LO if np.isfinite(ACL_LO) else float(np.nanmin(df[col].to_numpy(dtype=float)))
            hi_raw = float(np.nanmax(df[col].to_numpy(dtype=float)))
            hi = ACL_HI if np.isfinite(ACL_HI) and ACL_HI > lo else hi_raw
            bins = np.linspace(lo, hi, nb + 1)
            xlim_vals = (lo, hi)
        else:
            bins = bins_for(col, df[col].to_numpy(dtype=float))
            xlim_vals = None

        plt.figure(figsize=(7.2, 6))

        for nt in present_types:
            vals = df_nt_vals[nt][col]
            if vals.size == 0:
                continue

            plt.hist(
                vals,
                bins=bins,
                density=True,
                alpha=0.4,
                color=colors[str(nt)],
                edgecolor=colors[str(nt)],
                linewidth=1.0,
                label=labels[str(nt)],
            )

            mean_val = vals.mean()
            if np.isfinite(mean_val):
                plt.axvline(mean_val, color=colors[str(nt)], linestyle="--", linewidth=1.5)

        plt.xlabel(col)
        plt.ylabel("Density")
        plt.title(f"{col} distribution (WS{ws})")
        plt.grid(True, axis="y", alpha=0.25)

        # Keep the legend only on one plot to avoid repetition
        if col == "aspl_lcc":
            handles, lbls = plt.gca().get_legend_handles_labels()
            uniq = dict(zip(lbls, handles))
            if uniq:
                plt.legend(uniq.values(), uniq.keys(), frameon=False)

        if xlim_vals is not None:
            plt.xlim(*xlim_vals)

        plt.tight_layout()
        out_png = os.path.join(out_dir, FIG_NAME.format(col=col, ws=ws))
        plt.savefig(out_png, dpi=220)
        plt.close()


# --------------------
# Global means table (ONLY output table requested)
# --------------------
def build_global_means_all(df_all: pd.DataFrame, out_csv: str = GLOBAL_MEANS_OUT):
    """
    Compute global mean ± sd per network_type across all stories (and all WS rows present).
    Output:
      results/structural-network_features/NetStr_features_mean_ALL.csv
    """
    # Only include columns that actually exist
    cols = [c for c in ["n_nodes", "n_edges", "aspl_lcc", "avg_local_clustering", "density",
                        "diameter_lcc", "pagerank_s_over_n_lcc"]
            if c in df_all.columns]
    if not cols:
        raise ValueError("No expected metric columns present for global means table.")

    grp = df_all.groupby("network_type", observed=False)
    mu = grp[cols].mean(numeric_only=True).reindex(ORDER_7)
    sd = grp[cols].std(numeric_only=True).fillna(0.0).reindex(ORDER_7)

    out = pd.DataFrame({"network_type": ORDER_7})
    for c in cols:
        m = mu[c].to_numpy(dtype=float)
        s = sd[c].to_numpy(dtype=float)
        out[c] = [_format_mean_sd(mm, ss) for mm, ss in zip(m, s)]

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    out.to_csv(out_csv, index=False)
    print(f"[DONE] Wrote global means: {out_csv}")


# --------------------
# Main
# --------------------
if __name__ == "__main__":
    df_all = load_all_features()

    # 1) Distribution images under visualizations/distributions/...
    for ws in WS_LIST:
        plot_distributions_for_ws(df_all, ws)
    print(f"[DONE] Wrote distributions under: {DIST_OUT_ROOT}")

    # 2) ONE global means table under results/structural-network_features/...
    build_global_means_all(df_all, out_csv=GLOBAL_MEANS_OUT)
