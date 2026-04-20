# Friedman + Wilcoxon (Holm) per window size, using the seven CSVs from net_features.py.

import os, re, glob
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

# --------------------
# Config
# --------------------
WS_LIST = [2, 3, 4]
METRICS_ROOT = "metrics"
STATS_ROOT = os.path.join(METRICS_ROOT, "statistical_analysis")
OUT_NAME = "result_WS{ws}.csv"


GROUPS = ["coocc_pronouns", "coocc", "emoatlas"]  # pronouns-kept, pronouns-dropped, TFMN
PAIRS = [("coocc_pronouns", "coocc"),
         ("coocc_pronouns", "emoatlas"),
         ("coocc", "emoatlas")]

CANDIDATE = [
    "n_nodes","n_edges","lcc_n","lcc_m","n_components",
    "avg_local_clustering","aspl_lcc","avg_degree",
    "pagerank_s_over_n_lcc","diameter_lcc"
]

# --------------------
# Ingest the seven CSVs built by net_features.py
# --------------------
WS_RE = re.compile(r"_WS(\d)\b", re.I)

def _find_metric_files():
    root = METRICS_ROOT if os.path.isdir(METRICS_ROOT) else "."
    files = []
    # flat files like metrics/coocc_WS2_metrics_RIGHT.csv, metrics/TFMN_metrics.csv
    files.extend(glob.glob(os.path.join(root, "*_metrics.csv")))
    # nested per-builder folders like metrics/coocc_WS2/coocc_WS2_metrics_RIGHT.csv
    files.extend(glob.glob(os.path.join(root, "*", "*_metrics.csv")))
    # de-dup
    out, seen = [], set()
    for f in files:
        if os.path.isfile(f) and f not in seen:
            out.append(f); seen.add(f)
    # keep only the 7 we need
    keep = []
    for f in out:
        base = os.path.basename(f)
        if base.startswith("coocc_WS") and base.endswith("_metrics.csv"):
            keep.append(f)
        elif base.startswith("coocc_p_WS") and base.endswith("_metrics.csv"):
            keep.append(f)
        elif base.startswith("TFMN") and base.endswith("_metrics.csv"):
            keep.append(f)
    return keep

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
            raise ValueError(f"Unrecognized builder for: {path}")

    m = WS_RE.search(name) or WS_RE.search(os.path.dirname(path))
    ws = int(m.group(1)) if m else None  # TFMN has no WS
    return builder, ws

def load_all_metrics():
    files = _find_metric_files()
    if not files:
        raise FileNotFoundError("No *_metrics.csv found under 'metrics/'.")
    rows = []
    for fp in files:
        builder, ws = _parse_builder_and_ws(fp)
        df = pd.read_csv(fp)
        # normalize IDs
        if "ID" in df.columns:
            df = df.rename(columns={"ID": "story_id"})
        if "story_id" not in df.columns:
            raise ValueError(f"'story_id' or 'ID' column missing in {fp}")
        df["story_id"] = df["story_id"].astype(int)

        if ws is None:
            # replicate TFMN across all WS to enable per-WS comparisons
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

# --------------------
# Stats helpers
# --------------------
def holm_adjust(pvals_dict):
    items = sorted(pvals_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for i, (lab, p) in enumerate(items, start=1):
        adj_p = min(1.0, (m - i + 1) * p)
        running_max = max(running_max, adj_p)  # monotone
        adj[lab] = running_max
    return {lab: adj[lab] for lab in pvals_dict.keys()}

def run_ws(df_all: pd.DataFrame, ws: int):
    df = df_all[df_all["ws"] == ws].copy()
    ws_dir = os.path.join (STATS_ROOT, f"WS{ws}")
    os.makedirs(ws_dir, exist_ok=True)
    out_csv = os.path.join(ws_dir, OUT_NAME.format(ws=ws))

    present_groups = [g for g in GROUPS if g in df["network_type"].unique()]
    if len(present_groups) < 3:
        print(f"[WS{ws}] missing groups in data: found {present_groups}")
        pd.DataFrame(columns=["metric","test","comparison","n","stat","p","kendalls_w","pair","stat_pair","p_raw","p_holm"]).to_csv(out_csv, index=False)
        print(f"[WS{ws}] wrote {out_csv}")
        return

    metrics = [m for m in CANDIDATE if m in df.columns]
    rows = []

    for col in metrics:
        wide = (df.pivot(index="story_id", columns="network_type", values=col)
                  .reindex(columns=GROUPS))
        wide = wide.dropna()
        n = len(wide)
        if n < 2:
            rows.append({
                "metric": col, "test": "friedman", "comparison": "all",
                "n": n, "stat": np.nan, "p": np.nan, "kendalls_w": np.nan,
                "pair": "", "stat_pair": np.nan, "p_raw": np.nan, "p_holm": np.nan
            })
            continue

        stat, p = friedmanchisquare(wide[GROUPS[0]], wide[GROUPS[1]], wide[GROUPS[2]])
        k = len(GROUPS)
        kendalls_w = stat / (n * (k - 1))

        rows.append({
            "metric": col, "test": "friedman", "comparison": "all",
            "n": n, "stat": float(stat), "p": float(p), "kendalls_w": float(kendalls_w),
            "pair": "", "stat_pair": np.nan, "p_raw": np.nan, "p_holm": np.nan
        })

        # Wilcoxon with Holm correction
        p_raw, stat_map = {}, {}
        for a, b in PAIRS:
            x = wide[a].astype(float).values
            y = wide[b].astype(float).values
            d = x - y
            if np.allclose(d, 0):
                w_stat, p_w = 0.0, 1.0
            else:
                w = wilcoxon(x, y, zero_method="pratt", alternative="two-sided",
                             correction=False, method="auto")
                w_stat, p_w = float(w.statistic), float(w.pvalue)
            key = f"{a} vs {b}"
            p_raw[key] = p_w
            stat_map[key] = w_stat

        p_holm = holm_adjust(p_raw)
        for key in p_raw:
            rows.append({
                "metric": col, "test": "wilcoxon", "comparison": "pairwise",
                "n": n, "stat": np.nan, "p": np.nan, "kendalls_w": np.nan,
                "pair": key, "stat_pair": stat_map[key],
                "p_raw": p_raw[key], "p_holm": p_holm[key]
            })

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[WS{ws}] wrote {out_csv}")

# --------------------
# Main
# --------------------
if __name__ == "__main__":
    df_all = load_all_metrics()
    for ws in WS_LIST:
        run_ws(df_all, ws)
