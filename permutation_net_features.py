"""
Purpose
-------
Run paired permutation tests to compare structural network features across multiple
network builders.

The script loads one per-builder feature table for each of seven builders
(TFMN; co-occurrence WS2/WS3/WS4 with pronouns retained/dropped) from:
  net_features/<builder>/<builder>_features.csv

For each candidate structural metric present in the tables, it performs all
pairwise builder comparisons using a paired sign-flip permutation test on the
mean within-story difference:
  H0: E[x - y] = 0  (no systematic difference between builders)

It reports, for every (metric × builder-pair):
- n paired stories used
- mean and median paired difference (builder_a − builder_b)
- two-sided permutation p-value (p_perm)
- Benjamini–Hochberg FDR–corrected q-value across all tests (q_perm_bh)
- direction flag indicating whether the mean difference is >0, <0, or 0 (dir_a_gt_b)

All results are written to a single CSV for downstream inspection and reporting.

-----------------
Input : net_features/<builder>/<builder>_features.csv  (7 files; one per builder)
Output: results/structural-network_features/permutation_pairwise_all_builders.csv

"""

import os
import numpy as np
import pandas as pd

# ============================================
# Config
# ============================================

FEATURES_FILES = {
    "coocc_p_WS2": "net_features/coocc_p_WS2/coocc_p_WS2_features.csv",
    "coocc_p_WS3": "net_features/coocc_p_WS3/coocc_p_WS3_features.csv",
    "coocc_p_WS4": "net_features/coocc_p_WS4/coocc_p_WS4_features.csv",
    "coocc_WS2":   "net_features/coocc_WS2/coocc_WS2_features.csv",
    "coocc_WS3":   "net_features/coocc_WS3/coocc_WS3_features.csv",
    "coocc_WS4":   "net_features/coocc_WS4/coocc_WS4_features.csv",
    "TFMN":        "net_features/TFMN/TFMN_features.csv",
}

# Candidate features to test – only those actually present in the CSVs will be used
CANDIDATE_METRICS = [
    "n_nodes",
    "n_edges",
    "avg_local_clustering",
    "aspl_lcc",
    "density",
    "pagerank_s_over_n_lcc",
    "diameter_lcc",
]

# Permutation settings
N_PERM = 10000
SEED = 46
rng = np.random.RandomState(SEED)

STATS_ROOT = os.path.join("results/structural-network_features")
OUT_CSV = os.path.join(STATS_ROOT, "permutation_pairwise_all_builders.csv")


# ============================================
# Helpers
# ============================================

def bh_fdr_series(pvals: pd.Series) -> pd.Series:
    """
    Benjamini–Hochberg FDR correction.
    """
    p = pvals.astype(float)
    out = pd.Series(np.nan, index=p.index, dtype=float)

    mask = p.notna()
    p_nonan = p[mask].values
    m = p_nonan.size
    if m == 0:
        return out

    order = np.argsort(p_nonan)
    p_sorted = p_nonan[order]

    ranks = np.arange(1, m + 1, dtype=float)
    q_sorted = p_sorted * m / ranks
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]   # IMPORTANT: cum-min, not cum-max
    q_sorted = np.clip(q_sorted, 0.0, 1.0)

    q = np.empty_like(q_sorted)
    q[order] = q_sorted

    out.loc[mask] = q
    return out


def paired_permutation_p(x: np.ndarray, y: np.ndarray, n_perm: int, rng) -> float:
    """
    Paired permutation test on mean difference:
    H0: E[x - y] = 0 (no systematic difference between builders)
    Two-sided p-value based on random sign flips.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    assert x.shape == y.shape
    d = x - y
    n = d.size

    # Degenerate cases: too few pairs or no variability
    if n < 2 or np.allclose(d, 0):
        return 1.0

    t_obs = float(np.mean(d))

    perms = np.empty(n_perm, dtype=float)
    for k in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=n)
        perms[k] = float(np.mean(d * signs))

    extreme = np.sum(np.abs(perms) >= abs(t_obs))
    p_val = (extreme + 1) / (n_perm + 1)  # conservative estimate
    return float(p_val)


def load_all_features() -> pd.DataFrame:
    """
    Load all 7 features files into one long dataframe with columns:
      story_id, builder, <features...>
    """
    frames = []
    for builder, path in FEATURES_FILES.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing features file for {builder}: {path}")

        df = pd.read_csv(path)

        # Normalize story id column
        if "story_id" in df.columns:
            pass
        elif "ID" in df.columns:
            df = df.rename(columns={"ID": "story_id"})
        else:
            raise ValueError(f"No 'story_id' or 'ID' column in {path}")

        df["story_id"] = df["story_id"].astype(int)
        df["builder"] = builder

        frames.append(df)

    df_all = pd.concat(frames, ignore_index=True)
    return df_all


# ============================================
# Main analysis
# ============================================

def run_pairwise_permutations(df_all: pd.DataFrame):
    """
    For each metric and each builder pair, run paired permutation tests.
    Save everything in one CSV.
    """
    os.makedirs(STATS_ROOT, exist_ok=True)

    builders = sorted(df_all["builder"].unique())
    # All unordered pairs of builders
    pairs = []
    for i in range(len(builders)):
        for j in range(i + 1, len(builders)):
            pairs.append((builders[i], builders[j]))

    # Which features are actually available (intersection with CANDIDATE_METRICS)
    available_features = [m for m in CANDIDATE_METRICS if m in df_all.columns]
    if not available_features:
        raise ValueError("No candidate features found in the metric files.")

    rows = []

    for metric in available_features:
        # Wide table: rows = stories, columns = builders, cell = metric value
        wide = df_all.pivot(index="story_id", columns="builder", values=metric)

        for a, b in pairs:
            if a not in wide.columns or b not in wide.columns:
                # builder column missing – record NA row
                rows.append({
                    "metric": metric,
                    "builder_a": a,
                    "builder_b": b,
                    "n": 0,
                    "mean_diff_a_minus_b": np.nan,
                    "median_diff_a_minus_b": np.nan,
                    "p_perm": np.nan,
                    "q_perm_bh": np.nan,
                    "dir_a_gt_b": 0,
                })
                continue

            # Select paired rows where both builders have data
            sub = wide[[a, b]].dropna()
            n = len(sub)
            if n < 2:
                rows.append({
                    "metric": metric,
                    "builder_a": a,
                    "builder_b": b,
                    "n": n,
                    "mean_diff_a_minus_b": np.nan,
                    "median_diff_a_minus_b": np.nan,
                    "p_perm": np.nan,
                    "q_perm_bh": np.nan,
                    "dir_a_gt_b": 0,
                })
                continue

            x = sub[a].to_numpy(dtype=float)
            y = sub[b].to_numpy(dtype=float)
            d = x - y

            mean_diff = float(np.mean(d))
            median_diff = float(np.median(d))
            p_val = paired_permutation_p(x, y, N_PERM, rng)

            if mean_diff > 0:
                direction = 1
            elif mean_diff < 0:
                direction = -1
            else:
                direction = 0

            rows.append({
                "metric": metric,
                "builder_a": a,
                "builder_b": b,
                "n": n,
                "mean_diff_a_minus_b": mean_diff,
                "median_diff_a_minus_b": median_diff,
                "p_perm": p_val,
                "q_perm_bh": np.nan,  # to be filled later
                "dir_a_gt_b": direction,
            })

    df_res = pd.DataFrame(rows)

    # BH–FDR over ALL tests (all features × builder pairs)
    if not df_res.empty:
        df_res["q_perm_bh"] = bh_fdr_series(df_res["p_perm"])

    # let's print non-significant comparisons! (BH-corrected)
    alpha = 0.05

    nonsig = df_res[
        df_res["q_perm_bh"].notna() & (df_res["q_perm_bh"] >= alpha)
    ]

    print(f"\nNon-significant comparisons (BH-corrected, alpha={alpha}):")
    for _, r in nonsig.iterrows():
        print(
            f"{r['metric']} | "
            f"{r['builder_a']} vs {r['builder_b']} | "
            f"q={r['q_perm_bh']:.3f}"
        )

    df_res.to_csv(OUT_CSV, index=False)
    print(f"Wrote {OUT_CSV} with {len(df_res)} rows.")


if __name__ == "__main__":
    df_all = load_all_features()
    run_pairwise_permutations(df_all)
