import pandas as pd
import numpy as np
from scipy.stats import wilcoxon, t
from pathlib import Path

# === CONSTANTS ===
# Number of observations used to compute each Spearman correlation (stories)
N_SAMPLES = 1029

# === YOUR FILE PATHS ===
PATH_NETMET_ONLY = "../regression_cv_results/20251106_111754/master_summary.csv"  # NetMetrics only
PATH_SPREAD_ONLY = "../regression_cv_results/20251107_113100/master_summary_spread_only.csv"  # Alpha-only
PATH_EMOTION_ONLY = "../regression_cv_results/20251125_225341/master_summary.csv"  # Emotions-only
PATH_SPREAD_NETMET = "../regression_cv_results/20251112_095729/master_summary.csv"  # NetMetrics + Spread
PATH_EMO_NETMET = "../regression_cv_results/20251106_115251/master_summary.csv"  # Emotion+NetMet
PATH_SPREAD_EMO = "../regression_cv_results/20251107_093630/master_summary_ALL_except_NetMet.csv"  # All except NetMet
PATH_ALL = "../regression_cv_results/20251109_150058/master_summary.csv"  # All predictors

# === OUTPUTS ===
OUT_DIR = Path("../regression_cv_results")
OUT_DIR.mkdir(exist_ok=True)
OUT_MAE = OUT_DIR / "MAE_comparison_table.csv"
OUT_WILCOXON = OUT_DIR / "Wilcoxon_results.csv"
OUT_SPEARMAN = OUT_DIR / "Spearman_comparison_table.csv"


# === HELPERS ===
def load_csv(path: str) -> pd.DataFrame:
    """Load and average MAE per dataset. Normalizes column names and dataset labels."""
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    if "dataset" not in df.columns or "mae" not in df.columns:
        raise ValueError(f"{path}: must contain columns 'dataset' and 'mae'")
    df["dataset"] = df["dataset"].astype(str).str.strip()
    # average across models within dataset if multiple rows exist
    return df.groupby("dataset", as_index=False)["mae"].mean()


def load_csv_spearman(path: str) -> pd.DataFrame:
    """
    Load and average Spearman per dataset (and its p-value if available).
    Accepts 'spearman_r' (your current naming) or 'spearman' as the
    correlation column. Returns columns: dataset, spearman, spearman_p
    """
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]

    if "dataset" not in df.columns:
        raise ValueError(f"{path}: must contain a 'dataset' column")

    # Detect the Spearman correlation column
    r_col = None
    for cand in ("spearman", "spearman_r", "spearmanrho", "spearman_rho"):
        if cand in df.columns:
            r_col = cand
            break

    if r_col is None:
        raise ValueError(
            f"{path}: must contain a Spearman column named 'spearman_r' (or 'spearman')"
        )

    df["dataset"] = df["dataset"].astype(str).str.strip()
    # Normalize to a common name
    df = df.rename(columns={r_col: "spearman"})

    # Try to detect a p-value column for Spearman
    p_col = None
    for cand in ("spearman_p", "spearman_pvalue", "spearman_p_value", "spearman_pval"):
        if cand in df.columns:
            p_col = cand
            break

    if p_col is None:
        # If no p-value column is present, create one filled with NaN
        df["spearman_p"] = np.nan
        p_col = "spearman_p"

    grouped = df.groupby("dataset", as_index=False).agg(
        {"spearman": "mean", p_col: "mean"}
    )

    if p_col != "spearman_p":
        grouped = grouped.rename(columns={p_col: "spearman_p"})

    return grouped


def run_wilcoxon(a: pd.Series, b: pd.Series, name_a: str, name_b: str) -> dict:
    """Two-sided Wilcoxon signed-rank on paired MAEs."""
    w, p = wilcoxon(a, b, alternative="two-sided")
    return {
        "Comparison": f"{name_a} \u2192 {name_b}",
        "Mean \u0394MAE": round(float(np.mean(b - a)), 4),
        "W statistic": round(float(w), 2),
        "p-value": round(float(p), 3),
    }


def p_from_r_spearman(r: float, n: int) -> float:
    """Approximate two-sided p-value for Spearman r given sample size n."""
    if pd.isna(r):
        return np.nan
    if n <= 2 or abs(r) >= 1:
        return np.nan
    t_stat = r * np.sqrt((n - 2) / (1 - r ** 2))
    p = 2 * t.sf(np.abs(t_stat), df=n - 2)
    return float(p)


def format_corr(r: float, p: float, n: int | None = None) -> str:
    """Format Spearman correlation with significance stars."""
    if pd.isna(r):
        return ""

    # If no p-value is provided, approximate it from r and n
    if (p is None or pd.isna(p)) and n is not None:
        p = p_from_r_spearman(r, n)

    stars = ""
    if p is not None and not pd.isna(p):
        if p < 0.001:
            stars = "***"
        elif p < 0.01:
            stars = "**"
        elif p < 0.05:
            stars = "*"

    return f"{r:.3f}{stars}"


# === LOAD (MAE) ===
df_netmet_only = load_csv(PATH_NETMET_ONLY).set_index("dataset")
df_spread_only = load_csv(PATH_SPREAD_ONLY).set_index("dataset")
df_emotion_only = load_csv(PATH_EMOTION_ONLY).set_index("dataset")
df_emo_netmet = load_csv(PATH_EMO_NETMET).set_index("dataset")
df_spread_netmet = load_csv(PATH_SPREAD_NETMET).set_index("dataset")
df_spread_emo = load_csv(PATH_SPREAD_EMO).set_index("dataset")
df_all = load_csv(PATH_ALL).set_index("dataset")

# Align datasets via set-style intersections (not "&").
ds = (
    df_netmet_only.index
    .intersection(df_spread_only.index)
    .intersection(df_spread_netmet.index)
    .intersection(df_spread_emo.index)
    .intersection(df_emo_netmet.index)
    .intersection(df_all.index)
)

if len(ds) == 0:
    raise RuntimeError("No common datasets across inputs after normalization.")

# === BUILD MAE TABLE (MAE values only) ===
tab = pd.DataFrame(index=ds)
tab["NetMet_only"] = df_netmet_only.loc[ds, "mae"]
tab["Spread_only"] = df_spread_only.loc[ds, "mae"]
tab["NetMet+Spread"] = df_spread_netmet.loc[ds, "mae"]
tab["Emotions+Spread"] = df_spread_emo.loc[ds, "mae"]
tab["NetMet+Emotions"] = df_emo_netmet.loc[ds, "mae"]
tab["All"] = df_all.loc[ds, "mae"]

# Emotions-only: regression was run only once (TFMN), but the resulting MAE
# applies to all builders, so we reuse the same value for every dataset in `ds`.
if len(df_emotion_only) != 1:
    raise RuntimeError(
        f"Expected a single-row emotions-only summary, found {len(df_emotion_only)} rows."
    )
emo_mae = float(df_emotion_only["mae"].iloc[0])
tab["Emotions_only"] = emo_mae  # scalar → broadcast to all rows

# Order MAE columns by highest average MAE → lowest
mae_cols = ["NetMet_only", "Emotions_only", "Spread_only",
            "NetMet+Spread", "Emotions+Spread", "NetMet+Emotions", "All"]
mae_means = tab[mae_cols].mean().sort_values(ascending=False)
ordered_mae = mae_means.index.tolist()

# Save MAE comparison table (MAE only)
# Round MAE values to two decimals before saving
tab_rounded = tab[ordered_mae].round(3)
tab_rounded.to_csv(OUT_MAE, index=True)


# === SPEARMAN TABLE (with significance stars) ===
df_netmet_s = load_csv_spearman(PATH_NETMET_ONLY).set_index("dataset")
df_spread_s = load_csv_spearman(PATH_SPREAD_ONLY).set_index("dataset")
df_emotion_s = load_csv_spearman(PATH_EMOTION_ONLY)
df_emo_netmet_s = load_csv_spearman(PATH_EMO_NETMET).set_index("dataset")
df_spread_netmet_s = load_csv_spearman(PATH_SPREAD_NETMET).set_index("dataset")
df_spread_emo_s = load_csv_spearman(PATH_SPREAD_EMO).set_index("dataset")
df_all_s = load_csv_spearman(PATH_ALL).set_index("dataset")

spearman_tab = pd.DataFrame(index=ds)
spearman_p_tab = pd.DataFrame(index=ds)

spearman_tab["NetMet_only"] = df_netmet_s.loc[ds, "spearman"]
spearman_p_tab["NetMet_only"] = df_netmet_s.loc[ds, "spearman_p"]

spearman_tab["Spread_only"] = df_spread_s.loc[ds, "spearman"]
spearman_p_tab["Spread_only"] = df_spread_s.loc[ds, "spearman_p"]

spearman_tab["NetMet+Spread"] = df_spread_netmet_s.loc[ds, "spearman"]
spearman_p_tab["NetMet+Spread"] = df_spread_netmet_s.loc[ds, "spearman_p"]

spearman_tab["Emotions+Spread"] = df_spread_emo_s.loc[ds, "spearman"]
spearman_p_tab["Emotions+Spread"] = df_spread_emo_s.loc[ds, "spearman_p"]

spearman_tab["NetMet+Emotions"] = df_emo_netmet_s.loc[ds, "spearman"]
spearman_p_tab["NetMet+Emotions"] = df_emo_netmet_s.loc[ds, "spearman_p"]

spearman_tab["All"] = df_all_s.loc[ds, "spearman"]
spearman_p_tab["All"] = df_all_s.loc[ds, "spearman_p"]

# Emotions-only: summary assumed to be a single row (TFMN) as for MAE
if len(df_emotion_s) != 1:
    raise RuntimeError(
        f"Expected a single-row emotions-only Spearman summary, found {len(df_emotion_s)} rows."
    )
emo_r = float(df_emotion_s["spearman"].iloc[0])
emo_p = float(df_emotion_s["spearman_p"].iloc[0])

spearman_tab["Emotions_only"] = emo_r
spearman_p_tab["Emotions_only"] = emo_p

# Use same column order as MAE table, with stars
formatted_spearman = pd.DataFrame(index=ds)
for col in ordered_mae:
    formatted_spearman[col] = [
        format_corr(
            spearman_tab.loc[dataset, col],
            spearman_p_tab.loc[dataset, col],
            n=N_SAMPLES,
        )
        for dataset in ds
    ]

formatted_spearman.to_csv(OUT_SPEARMAN, index=True)

# === WILCOXON (identical comparisons as requested) ===
wilcoxon_rows = [
    run_wilcoxon(tab["NetMet_only"],     tab["NetMet+Spread"],   "NetMetrics", "NetMetrics + Spread"),
    run_wilcoxon(tab["NetMet_only"],     tab["NetMet+Emotions"], "NetMetrics", "NetMetrics + Emotions"),
    run_wilcoxon(tab["NetMet_only"],     tab["All"],             "NetMetrics", "All"),
    run_wilcoxon(tab["NetMet+Emotions"], tab["All"],             "NetMetrics + Emotions", "All"),
]

pd.DataFrame(wilcoxon_rows).to_csv(OUT_WILCOXON, index=False)

print(f"Saved: {OUT_MAE}")
print(f"Saved: {OUT_SPEARMAN}")
print(f"Saved: {OUT_WILCOXON}")
