"""
Purpose
-------
Compute a “column-permuted predictors” baseline for the regression pipeline and quantify
how predictive performance and correlations change when feature columns are independently
shuffled across stories.

For each dataset in regressionsSHAP.INPUT_FILES and each regressor in regressionsSHAP.REG_MODELS,
the script:
1) Loads (X, y) using the exact same cleaning rules as regressionsSHAP.load_xy().
2) Creates X_perm by independently permuting each predictor column across stories (fixed RNG seed).
3) Runs cross_val_predict on both X (real) and X_perm (permuted) with the same CV splitter.
4) Records MAE/RMSE and Pearson/Spearman correlations, and computes one-tailed p-values
   for the permuted correlations under H1: r > 0 (negative r → large p-values).
5) Applies BH/FDR correction to permuted-correlation p-values across all (dataset, model) rows.

-----------------
Input : net_features/.../Spread_*_net_features.csv (via regressionsSHAP.INPUT_FILES)
Output:
  - results/regression_cv_results/<timestamp>_PermutationBaseline/baseline_summary.csv
  - results/regression_cv_results/<timestamp>_PermutationBaseline/correlation_sanity_check.csv
    (mean permuted correlations aggregated by dataset)
  - results/regression_cv_results/<timestamp>_PermutationBaseline/wilcoxon_summary.csv
    (global paired Wilcoxon test on MAE_real vs MAE_perm)
  - results/regression_cv_results/<timestamp>_PermutationBaseline/permutation_MAE_distributions/*.png
    (bar plots: MAE real vs permuted for each dataset × model)
"""

import os
import datetime as dt
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from statsmodels.stats.multitest import multipletests
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, spearmanr, wilcoxon
from tqdm import tqdm

from regressionsSHAP import (
    INPUT_FILES,        # dict: key -> csv path
    DISPLAY_NAME,       # dict: key -> pretty name
    REG_MODELS,         # list of (model_name, model_instance)
    CV,                 # CV splitter
    load_xy             # loader: applies same cleaning rules as regressionsSHAP
)

# =====================================================
# Config
# =====================================================
SEED = 46
rng = np.random.RandomState(SEED)

N_JOBS_CV = 1

OUT_DIR = os.path.join(
    "results/regression_cv_results",
    dt.datetime.now().strftime("%Y%m%d_%H%M%S") + "_PermutationBaseline"
)
os.makedirs(OUT_DIR, exist_ok=True)

PLOT_DIR = os.path.join(OUT_DIR, "permutation_MAE_distributions")
os.makedirs(PLOT_DIR, exist_ok=True)

SUMMARY_ROWS: list[dict] = []
TEXT_LINES: list[str] = []


# =====================================================
# Helpers
# =====================================================
def significance(p_val: float) -> str:
    """Significance stars based on corrected p-value."""
    if np.isnan(p_val):
        return ""
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return ""


def safe_tag(s: str) -> str:
    """Filename-safe tag."""
    return s.replace(" ", "_").replace("/", "_")


def p_one_tailed_greater_from_two_sided(r: float, p_two_sided: float) -> float:
    """
    Convert two-sided p-value to one-sided p-value for H1: r > 0.
    - If r > 0: p_one = p_two / 2
    - If r < 0: p_one = 1 - p_two / 2  (so negative correlations get large p-values)
    - If r == 0: p_one = 0.5
    """
    if np.isnan(r) or np.isnan(p_two_sided):
        return np.nan
    if r > 0:
        return p_two_sided / 2.0
    if r < 0:
        return 1.0 - (p_two_sided / 2.0)
    return 0.5


def corr_stats_one_tailed_greater(y_true: np.ndarray, y_pred: np.ndarray):
    """
    Return (pearson_r, pearson_p_one_tailed, spearman_r, spearman_p_one_tailed),
    where p-values test H1: correlation > 0.
    """
    pr, pr_p2 = pearsonr(y_true, y_pred)
    sr, sr_p2 = spearmanr(y_true, y_pred)
    pr_p1 = p_one_tailed_greater_from_two_sided(float(pr), float(pr_p2))
    sr_p1 = p_one_tailed_greater_from_two_sided(float(sr), float(sr_p2))
    return float(pr), float(pr_p1), float(sr), float(sr_p1)


def compute_error_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    """Return (mae, rmse)."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return mae, rmse


# =====================================================
# Main loop: real vs column-permuted predictors baseline
# =====================================================
for key, csv_path in tqdm(INPUT_FILES.items(), desc="Datasets"):
    ds_name = DISPLAY_NAME.get(key, key)

    # Load with the exact same cleaning rules as regressionsSHAP.py
    try:
        X, y, _ = load_xy(csv_path)
    except Exception as e:
        TEXT_LINES.append(f"{ds_name}: ERROR loading/cleaning {csv_path} | {e}")
        continue

    if X.size == 0 or y.size == 0:
        TEXT_LINES.append(f"{ds_name}: EMPTY dataset after load_xy() cleaning")
        continue

    # Column-wise permutation: shuffle each feature independently across stories
    X_perm = X.copy()
    for j in range(X_perm.shape[1]):
        X_perm[:, j] = rng.permutation(X_perm[:, j])

    # Evaluate each regressor on real X and permuted X
    for model_name, model in REG_MODELS:
        try:
            # ---------- Real predictors ----------
            y_pred_real = cross_val_predict(model, X, y, cv=CV, n_jobs=N_JOBS_CV)
            mae_real, rmse_real = compute_error_metrics(y, y_pred_real)
            pr_real, _, sr_real, _ = corr_stats_one_tailed_greater(y, y_pred_real)
            # NOTE: we keep one-tailed p-values only for the permuted baseline (below)

            # ---------- Permuted predictors baseline ----------
            y_pred_perm = cross_val_predict(model, X_perm, y, cv=CV, n_jobs=N_JOBS_CV)
            mae_perm, rmse_perm = compute_error_metrics(y, y_pred_perm)
            pr_perm, pearson_perm_p = corr_stats_one_tailed_greater(y, y_pred_perm)[:2]
            sr_perm = corr_stats_one_tailed_greater(y, y_pred_perm)[2]
            spearman_perm_p = corr_stats_one_tailed_greater(y, y_pred_perm)[3]

            n_entries = int(y.shape[0])

            # ---------- MAE bar plot ----------
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.bar(["Real", "Permuted"], [mae_real, mae_perm])
            ax.set_ylabel("MAE")
            ax.set_title(f"{ds_name} | {model_name}")
            for i, v in enumerate([mae_real, mae_perm]):
                ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
            plt.tight_layout()
            plt.savefig(
                os.path.join(PLOT_DIR, f"{safe_tag(ds_name)}__{safe_tag(model_name)}.png"),
                dpi=200
            )
            plt.close(fig)

            SUMMARY_ROWS.append({
                "dataset": ds_name,
                "model": model_name,
                "n_entries": n_entries,

                # Real performance
                "rmse_real": rmse_real,
                "mae_real": mae_real,
                "pearson_real": pr_real,
                "spearman_real": sr_real,

                # Permuted baseline performance
                "rmse_perm": rmse_perm,
                "mae_perm": mae_perm,
                "pearson_perm": pr_perm,
                "spearman_perm": sr_perm,

                # One-tailed p-values for H1: corr > 0 under permuted baseline
                "pearson_perm_p": pearson_perm_p,
                "spearman_perm_p": spearman_perm_p,
            })

            TEXT_LINES.append(
                f"{ds_name:12s} | {model_name:13s}  "
                f"MAE real={mae_real:.3f}  perm={mae_perm:.3f}  "
                f"Spearman real={sr_real:.3f} perm={sr_perm:.3f}"
            )

        except Exception as e:
            TEXT_LINES.append(f"{ds_name} | {model_name}: ERROR {e}")
            continue


# =====================================================
# Build summary dataframe + global BH correction of permuted-corr p-values
# =====================================================
summary_df = pd.DataFrame(SUMMARY_ROWS)

# Apply BH/FDR across all rows at once (separately for Pearson and Spearman families)
if not summary_df.empty:
    # Pearson
    pvals = summary_df["pearson_perm_p"].to_numpy(dtype=float)
    mask = np.isfinite(pvals)
    pearson_corr = np.full_like(pvals, np.nan, dtype=float)
    if mask.sum() > 0:
        _, pvals_corr, _, _ = multipletests(pvals[mask], method="fdr_bh")
        pearson_corr[mask] = pvals_corr
    summary_df["pearson_corrected_p"] = pearson_corr
    summary_df["pearson_significance"] = [significance(p) for p in pearson_corr]

    # Spearman
    pvals = summary_df["spearman_perm_p"].to_numpy(dtype=float)
    mask = np.isfinite(pvals)
    spearman_corr = np.full_like(pvals, np.nan, dtype=float)
    if mask.sum() > 0:
        _, pvals_corr, _, _ = multipletests(pvals[mask], method="fdr_bh")
        spearman_corr[mask] = pvals_corr
    summary_df["spearman_corrected_p"] = spearman_corr
    summary_df["spearman_significance"] = [significance(p) for p in spearman_corr]


# =====================================================
# Save baseline_summary.csv (+ txt log)
# =====================================================
summary_csv = os.path.join(OUT_DIR, "baseline_summary.csv")
summary_txt = os.path.join(OUT_DIR, "baseline_summary.txt")

summary_df.to_csv(summary_csv, index=False)
with open(summary_txt, "w", encoding="utf-8") as f:
    f.write("\n".join(TEXT_LINES))


# =====================================================
# Correlation sanity check:
# Report mean permuted correlations aggregated by dataset (mean across models).
# =====================================================
corr_check_csv = os.path.join(OUT_DIR, "correlation_sanity_check.csv")
corr_check_txt = os.path.join(OUT_DIR, "correlation_sanity_check.txt")

if summary_df.empty:
    corr_check_df = pd.DataFrame(columns=["dataset", "n_models", "mean_pearson_perm", "mean_spearman_perm"])
else:
    corr_check_df = (
        summary_df
        .groupby("dataset", as_index=False)
        .agg(
            n_models=("model", "count"),
            mean_pearson_perm=("pearson_perm", "mean"),
            mean_spearman_perm=("spearman_perm", "mean"),
        )
        .sort_values("dataset")
        .reset_index(drop=True)
    )

corr_check_df.to_csv(corr_check_csv, index=False)

with open(corr_check_txt, "w", encoding="utf-8") as f:
    f.write("Correlation sanity check (permuted baseline; mean across models within each dataset):\n")
    for _, row in corr_check_df.iterrows():
        f.write(
            f"{row['dataset']}: "
            f"n_models={int(row['n_models'])}, "
            f"mean_pearson_perm={row['mean_pearson_perm']:.6f}, "
            f"mean_spearman_perm={row['mean_spearman_perm']:.6f}\n"
        )


# =====================================================
# Global Wilcoxon: MAE_real vs MAE_perm
# Paired on each (dataset, model) row
# =====================================================
wilcoxon_rows = []
if len(summary_df) > 0:
    try:
        stat_rp, p_rp = wilcoxon(
            summary_df["mae_real"],
            summary_df["mae_perm"],
            alternative="less"  # H1: real < perm
        )
    except ValueError:
        stat_rp, p_rp = np.nan, np.nan
else:
    stat_rp, p_rp = np.nan, np.nan

wilcoxon_rows.append({
    "comparison": "real_vs_permuted",
    "statistic": stat_rp,
    "p_value": p_rp,
    "n_pairs": int(len(summary_df)),
    "significant_p_lt_0.05": bool(p_rp < 0.05) if not np.isnan(p_rp) else False
})

wilcoxon_df = pd.DataFrame(wilcoxon_rows)
wilcoxon_csv = os.path.join(OUT_DIR, "wilcoxon_summary.csv")
wilcoxon_txt = os.path.join(OUT_DIR, "wilcoxon_summary.txt")

wilcoxon_df.to_csv(wilcoxon_csv, index=False)
with open(wilcoxon_txt, "w", encoding="utf-8") as f:
    f.write("=== GLOBAL WILCOXON TEST (REAL VS PERMUTED MAE) ===\n")
    for row in wilcoxon_rows:
        f.write(
            f"{row['comparison']}: "
            f"stat={row['statistic']}, "
            f"p={row['p_value']}, "
            f"n_pairs={row['n_pairs']}, "
            f"significant(p<0.05)={row['significant_p_lt_0.05']}\n"
        )


# =====================================================
# Final logs
# =====================================================
print(f"\nSaved baseline summary: {summary_csv}")
print(f"Saved correlation sanity check: {corr_check_csv}")
print(f"Saved Wilcoxon summary: {wilcoxon_csv}")
print(f"Text summary: {summary_txt}")
print(f"Correlation sanity text: {corr_check_txt}")
print(f"Wilcoxon text summary: {wilcoxon_txt}")
print(f"Plots saved under: {PLOT_DIR}")
print("Permutation baseline completed.")
