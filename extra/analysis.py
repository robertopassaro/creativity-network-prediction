# Analyze Friedman + Wilcoxon-Holm per window size using the new metrics csv.

import os, re, glob
import numpy as np
import pandas as pd

# -------- config --------
METRICS_ROOT = "metrics"
STATS_ROOT = os.path.join(METRICS_ROOT, "statistical_analysis")
WS_LIST = [2, 3, 4]

GROUPS = ["coocc_pronouns", "coocc", "emoatlas"]
PAIRS = [("coocc_pronouns", "coocc"),
         ("coocc_pronouns", "emoatlas"),
         ("coocc", "emoatlas")]

CANDIDATE = [
    "n_nodes","n_edges","lcc_n","lcc_m",
    "avg_local_clustering","aspl_lcc","avg_degree",
    "pagerank_s_over_n_lcc","diameter_lcc",
]

WS_RE = re.compile(r"_WS(\d)\b", re.I)

# -------- load & normalize the seven metrics files --------
def _find_metric_files():
    files = []
    files.extend(glob.glob(os.path.join(METRICS_ROOT, "*_metrics.csv")))
    files.extend(glob.glob(os.path.join(METRICS_ROOT, "*", "*_metrics.csv")))
    keep = []
    for f in files:
        base = os.path.basename(f)
        if base.startswith("coocc_WS") and base.endswith("_metrics.csv"):
            keep.append(f)
        elif base.startswith("coocc_p_WS") and base.endswith("_metrics.csv"):
            keep.append(f)
        elif base.startswith("TFMN") and base.endswith("_metrics.csv"):
            keep.append(f)
    # de-dup, keep order stable
    out, seen = [], set()
    for f in keep:
        if f not in seen:
            out.append(f); seen.add(f)
    return out

def _parse_builder_and_ws(path):
    name = os.path.basename(path)
    if name.startswith("coocc_p_WS"):
        builder = "coocc_pronouns"
    elif name.startswith("coocc_WS"):
        builder = "coocc"
    elif name.startswith("TFMN"):
        builder = "emoatlas"
    else:
        folder = os.path.basename(os.path.dirname(path))
        if folder.startswith("coocc_p_WS"):
            builder = "coocc_pronouns"
        elif folder.startswith("coocc_WS"):
            builder = "coocc"
        elif folder.upper().startswith("TFMN"):
            builder = "emoatlas"
        else:
            raise ValueError(f"Unrecognized builder: {path}")
    m = WS_RE.search(name) or WS_RE.search(os.path.dirname(path))
    ws = int(m.group(1)) if m else None
    return builder, ws

def load_all_metrics():
    files = _find_metric_files()
    if not files:
        raise FileNotFoundError("No *_metrics.csv found under 'metrics/'.")
    rows = []
    for fp in files:
        builder, ws = _parse_builder_and_ws(fp)
        df = pd.read_csv(fp)
        # normalize ID column
        if "ID" in df.columns and "story_id" not in df.columns:
            df = df.rename(columns={"ID": "story_id"})
        if "story_id" not in df.columns:
            raise ValueError(f"'story_id' or 'ID' column missing in {fp}")
        df["story_id"] = df["story_id"].astype(int)

        if ws is None:
            # replicate TFMN across all WS
            for w in WS_LIST:
                tmp = df.copy()
                tmp["network_type"] = builder
                tmp["ws"] = w
                rows.append(tmp)
        else:
            df["network_type"] = builder
            df["ws"] = ws
            rows.append(df)
    return pd.concat(rows, ignore_index=True)

# -------- BH-FDR --------
def bh_fdr_series(pvals: pd.Series) -> pd.Series:
    p = pvals.to_numpy(dtype=float)
    m = len(p)
    if m == 0:
        return pvals
    order = np.argsort(p)
    ranked = np.empty_like(p, dtype=float)
    ranked[order] = np.minimum(1.0, p[order] * m / (np.arange(m) + 1))
    ranked[order] = np.maximum.accumulate(ranked[order][::-1])[::-1]
    return pd.Series(ranked, index=pvals.index)

# -------- per-WS analysis --------
def analyze_ws(df_all: pd.DataFrame, ws: int):
    # inputs
    ws_dir = os.path.join(STATS_ROOT, f"WS{ws}")
    os.makedirs(ws_dir, exist_ok=True)
    res_path = os.path.join(ws_dir, f"result_WS{ws}.csv")
    if not os.path.isfile(res_path):
        print(f"[WS{ws}] missing {res_path}")
        return

    # df_all already contains metrics from the seven CSV normalized
    df = df_all[df_all["ws"] == ws].copy()
    if df.empty:
        print(f"[WS{ws}] no metrics rows.")
        return

    res = pd.read_csv(res_path)

    metrics = [m for m in CANDIDATE if m in df.columns and m != "n_components"]

    # ---- Friedman table with BH-FDR across metrics ----
    fried = (res[res["test"] == "friedman"]
               .loc[:, ["metric","n","stat","p","kendalls_w"]]
               .rename(columns={"stat":"friedman_Q","p":"friedman_p"}))
    fried = fried[fried["metric"].isin(metrics)].copy()
    fried = fried.sort_values("friedman_p")
    fried["friedman_q_bh"] = bh_fdr_series(fried["friedman_p"])
    fried = fried.sort_values("metric")

    # ---- group medians ----
    med_rows = []
    for col in metrics:
        meds = df.groupby("network_type")[col].median(numeric_only=True)
        med_rows.append({
            "metric": col,
            "median_coocc_pronouns": meds.get("coocc_pronouns", np.nan),
            "median_coocc": meds.get("coocc", np.nan),
            "median_emoatlas": meds.get("emoatlas", np.nan),
        })
    meds_df = pd.DataFrame(med_rows)

    # ---- paired median differences for direction ----
    dir_rows = []
    for col in metrics:
        wide = df.pivot(index="story_id", columns="network_type", values=col)
        if not set(GROUPS).issubset(wide.columns):
            continue
        wide = wide[GROUPS].dropna()
        row = {"metric": col}
        for a, b in PAIRS:
            d = (wide[a] - wide[b]).to_numpy()
            row[f"med_diff_{a}_minus_{b}"] = float(np.median(d)) if d.size else np.nan
        dir_rows.append(row)
    dirs_df = pd.DataFrame(dir_rows)

    # ---- Holm-adjusted pairwise p-values ----
    wilx = res[res["test"] == "wilcoxon"][["metric","pair","p_raw","p_holm"]].copy()
    if not wilx.empty:
        wilx[["a","_","b"]] = wilx["pair"].str.partition(" vs ")
        wilx = wilx.drop(columns=["_"])

    def pick_p(dfw, col, a, b):
        if dfw.empty:
            return np.nan, np.nan
        msk = (dfw["metric"] == col) & (dfw["a"] == a) & (dfw["b"] == b)
        if not msk.any():
            return np.nan, np.nan
        r = dfw.loc[msk].iloc[0]
        return float(r["p_raw"]), float(r["p_holm"])

    # ---- build overview summary ----
    summary_rows = []
    for col in metrics:
        fr = fried[fried["metric"] == col]
        if fr.empty:
            continue
        fr = fr.iloc[0]
        row = {
            "metric": col,
            "n": int(fr["n"]),
            "friedman_p": float(fr["friedman_p"]),
            "friedman_q_bh": float(fr["friedman_q_bh"]),
            "kendalls_w": float(fr["kendalls_w"]),
        }
        mr = meds_df[meds_df["metric"] == col].iloc[0]
        row.update({
            "median_coocc_pronouns": float(mr["median_coocc_pronouns"]),
            "median_coocc": float(mr["median_coocc"]),
            "median_emoatlas": float(mr["median_emoatlas"]),
        })
        dr = dirs_df[dirs_df["metric"] == col]
        for a, b in PAIRS:
            p_raw, p_holm = pick_p(wilx, col, a, b)
            row[f"holm_{a}_vs_{b}"] = p_holm
            if not dr.empty:
                d = float(dr.iloc[0][f"med_diff_{a}_minus_{b}"])
                row[f"dir_{a}_gt_{b}"] = 1 if d > 0 else (-1 if d < 0 else 0)
                row[f"med_diff_{a}_minus_{b}"] = d
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)

    col_order = [
        "metric","n","friedman_p","friedman_q_bh","kendalls_w",
        "median_coocc_pronouns","median_coocc","median_emoatlas",
        "holm_coocc_pronouns_vs_coocc","dir_coocc_pronouns_gt_coocc","med_diff_coocc_pronouns_minus_coocc",
        "holm_coocc_pronouns_vs_emoatlas","dir_coocc_pronouns_gt_emoatlas","med_diff_coocc_pronouns_minus_emoatlas",
        "holm_coocc_vs_emoatlas","dir_coocc_gt_emoatlas","med_diff_coocc_minus_emoatlas",
    ]
    summary = summary[[c for c in col_order if c in summary.columns]]

    # ---- write outputs in statistical_analysis ----
    overview_csv = os.path.join(ws_dir, f"analysis_overview_WS{ws}.csv")
    summary.to_csv(overview_csv, index=False)

    sig_rows = []
    for _, r in summary.iterrows():
        for a, b in PAIRS:
            p = r.get(f"holm_{a}_vs_{b}", np.nan)
            if pd.notna(p) and p < 0.05:
                sign = r.get(f"dir_{a}_gt_{b}", 0)
                diff = r.get(f"med_diff_{a}_minus_{b}", np.nan)
                sig_rows.append({
                    "metric": r["metric"],
                    "pair": f"{a} > {b}" if sign == 1 else (f"{b} > {a}" if sign == -1 else f"{a} = {b}"),
                    "holm_p": p,
                    "median_diff": diff,
                })
    sig_df = pd.DataFrame(sig_rows).sort_values(["metric","holm_p"])
    sig_csv = os.path.join(ws_dir, f"significant_pairs_WS{ws}.csv")
    sig_df.to_csv(sig_csv, index=False)

    print(f"[WS{ws}] wrote {overview_csv}")
    print(f"[WS{ws}] wrote {sig_csv}")

# -------- main --------
if __name__ == "__main__":
    df_all = load_all_metrics()
    for ws in WS_LIST:
        analyze_ws(df_all, ws)
