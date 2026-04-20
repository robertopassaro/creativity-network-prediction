"""
Purpose
-------
Compute spreading-activation (“alpha”) features for each story-level network and append
them to the per-builder structural-features tables.

For each row (story × builder) in the input net_features table, the script:
- Reads the corresponding edge list (via a path column such as 'source_path')
  and loads it as an undirected NetworkX graph.
- Parses the story prompt into three seed tokens (prompt1/2/3 or a 3-token 'prompt').
- Resolves each seed token to a graph node (case-insensitive)
- Runs a SpreadPy diffusion model (BaseSpreading; decay=0, suppress=0) until convergence
  of the seed-node activation (tolerance + max-steps).
- Stores:
    * alpha_prompt1/2/3  : stationary seed activation values
    * alpha_steps_*      : iteration counts until convergence
    * alpha_mean         : mean(alpha_prompt1..3) per row (when all columns exist)
    * alpha_reason       : 'ok' or a structured seed_issue description

Additionally, it produces diagnostic outputs:
- A global issues log for missing/unreadable edge lists or malformed prompts.
- Per-builder CSVs listing rows with unresolved seeds.
- Per-builder convergence trace plots (log-scale) showing activation over time for each prompt seed.

-----------------
Input :
  - net_features/<builder>/<builder>_features.csv
    (must contain a prompt specification and a column pointing to the edge-list file, e.g. 'source_path')
  - Edge lists referenced by the path column (CSV with at least two node columns: source/target or equivalents)

Output:
  - net_features/<builder>/Spread_<builder>_r<RETENTION*100>_net_features.csv
    (augmented features table with alpha_* columns)
  - net_features/spreading_activation_issues.csv
  - net_features/Spread_issue/<builder>.csv  (rows with seed_issue only)
  - visualizations/spreading_activation_plots/<builder>__activation_over_time__rXX.png
"""

import os
import sys
import re

import numpy as np
import pandas as pd
import networkx as nx
from tqdm import tqdm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ----- SpreadPy import -----
try:
    from SpreadPy.Models.models import BaseSpreading
except Exception as e:
    sys.stderr.write(
        f"[ERROR] Cannot import SpreadPy.Models.models.BaseSpreading: {e}\n"
        "Install with: pip install SpreadPy\n"
    )
    raise

# --------- CONFIG ---------
EDGE_ROOT = "."
RETENTION_VALUES = [0.5]  # add values into that list to try different retention values.
TOL = 1e-9
MAX_STEPS = 20000

# --------- TRACE (for plots only) ---------
# Strategy: compute stationary alpha, also store the convergence step.
# Then, for visualization only, rerun the spreading process for a fixed horizon
# and sample the seed activation every TRACE_EVERY steps.
TRACE_STEPS = 100
TRACE_EVERY = 1
PLOT_MAX_TRACES_PER_PROMPT = 300   # cap faint individual trajectories for readability
PLOT_DIR = os.path.join('visualizations', 'spreading_activation_plots')


FEATURES_FILES = [
    "net_features/coocc_WS2/coocc_WS2_features.csv",
    "net_features/coocc_WS3/coocc_WS3_features.csv",
    "net_features/coocc_WS4/coocc_WS4_features.csv",
    "net_features/coocc_p_WS2/coocc_p_WS2_features.csv",
    "net_features/coocc_p_WS3/coocc_p_WS3_features.csv",
    "net_features/coocc_p_WS4/coocc_p_WS4_features.csv",
    "net_features/TFMN/TFMN_features.csv",
]

ISSUES_OUT = "net_features/spreading_activation_issues.csv"

# ---- prompt lexical alternatives ----
# We manually checked the dataset to spot variations in the code given by TFMN negations
# or by misspelled or lemmatized characters.

ALT_MAP = {
    "detect": ["not-detect", "detected"],
    "stealth": ["stealthily", "stealthy", "not-stealthy"],
    "sing": ["singing", "singe", "not-sing"],
    "embark": ["disembark", "emark", "embarking", "embard", "embarked"],
    "exist": ["not-exist"],
    "gloom": ["gloomy", "gloome", "gloomed"],
    "week": ["weekly"],
    "comply": ["not-comply"],
    "belief": ["believe"]
}

# -----------------------------
# Global matplotlib font scaling
# -----------------------------
BASE_FONT_SIZE = 24

plt.rcParams.update({
    "font.size": BASE_FONT_SIZE,
    "axes.titlesize": BASE_FONT_SIZE,
    "axes.labelsize": BASE_FONT_SIZE,
    "xtick.labelsize": BASE_FONT_SIZE * 0.9,
    "ytick.labelsize": BASE_FONT_SIZE * 0.9,
    "legend.fontsize": BASE_FONT_SIZE * 0.9,
    "legend.title_fontsize": BASE_FONT_SIZE* 0.8,
})

# ---- functions ----
def stationary_spreadpy(model, seed_node, tol=TOL, max_steps=MAX_STEPS):
    """
    Run SpreadPy iterations until the SEED NODE activation converges.
    Returns (stationary_value, n_steps_used).

    Note: uses initialization seed=N, others=0 (as in the original code).
    """
    nodes = list(model.graph.nodes())
    N = float(len(nodes))
    model.status = {n: 0.0 for n in nodes}
    model.status[seed_node] = N

    prev = None
    steps_used = 0
    for k in range(1, max_steps + 1):
        model.iteration()
        cur = model.status[seed_node]
        steps_used = k
        if prev is not None and abs(cur - prev) < tol:
            break
        prev = cur
    return float(model.status[seed_node]), int(steps_used)


def trace_seed_activation_fixed(model, seed_node, steps=TRACE_STEPS, every=TRACE_EVERY):
    """
    For plotting only: run a fixed number of steps and record seed activation every `every` steps.
    Returns (times, values) where times are positive integers (suited for log-x plots).
    """
    nodes = list(model.graph.nodes())
    N = float(len(nodes))
    model.status = {n: 0.0 for n in nodes}
    model.status[seed_node] = N

    times, vals = [1], [model.status[seed_node]]
    for k in range(1, steps + 1):
        model.iteration()
        if (k % every) == 0:
            times.append(k)
            vals.append(float(model.status[seed_node]))
    return times, vals


def norm_token(s):
    return str(s).strip().lower()


def parse_prompt(row):
    """Return 3 normalized prompt tokens or None."""
    p1, p2, p3 = row.get("prompt1"), row.get("prompt2"), row.get("prompt3")
    if pd.notna(p1) and pd.notna(p2) and pd.notna(p3):
        toks = [norm_token(p1), norm_token(p2), norm_token(p3)]
        return toks if all(toks) else None
    prompt = row.get("prompt")
    if pd.isna(prompt):
        return None
    s = str(prompt)
    for sep in ["|", "_", ",", "/"]:
        s = s.replace(sep, "-")
    toks = [t for t in (norm_token(t) for t in s.split("-")) if t]
    return toks if len(toks) == 3 else None


def get_story_text(row):
    for k in ("Story", "story", "text", "story_text"):
        v = row.get(k)
        if pd.notna(v) and str(v).strip():
            return str(v)
    return None


def surface_forms(token: str):
    t = norm_token(token)
    forms = {t, t + "s"}
    for alt in ALT_MAP.get(t, []):
        a = norm_token(alt)
        forms.add(a); forms.add(a + "s")
    return forms


def appears_in_story(token: str, story_lc: str):
    for form in surface_forms(token):
        if re.search(rf"\b{re.escape(form)}\b", story_lc):
            return True
    return False


def parse_missing_from_reason(alpha_reason: str):
    if not isinstance(alpha_reason, str) or not alpha_reason.startswith("seed_issue:"):
        return set()
    tail = alpha_reason.split(":", 1)[1]
    out = set()
    for part in tail.split("|"):
        base = part.split("(", 1)[0].strip().lower()
        if base:
            out.add(base)
    return out


def _resolve_seed(token: str, ci2canon: dict[str, str]) -> str | None:
    """
    Return canonical node name that exists in the graph for token or any acceptable alternative.
    Tries exact match, plural-strip (trailing 's'), then ALT_MAP alternatives (with plural-strip).
    """
    def _try(t: str) -> str | None:
        t = str(t).lower()
        if t in ci2canon:
            return ci2canon[t]
        if t.endswith("s"):
            t2 = t[:-1]
            if t2 in ci2canon:
                return ci2canon[t2]
        return None

    # try token itself
    hit = _try(token)
    if hit is not None:
        return hit

    # try declared alternatives
    for alt in ALT_MAP.get(str(token).lower(), []):
        hit = _try(alt)
        if hit is not None:
            return hit

    return None


def source_path_from_row(row):
    for k in ("source_path", "edge_path", "edge_list_path", "path"):
        v = row.get(k)
        if pd.notna(v) and str(v).strip():
            return str(v).strip()
    return None


def pick_edge_columns(df_edges):
    m = {c.lower(): c for c in df_edges.columns}
    for a, b in (("u","v"), ("source","target"), ("from","to"), ("node1","node2"), ("a","b")):
        if a in m and b in m:
            return m[a], m[b]
    return (df_edges.columns[0], df_edges.columns[1]) if df_edges.shape[1] >= 2 else (None, None)


def load_graph(edge_csv):
    if not os.path.isfile(edge_csv):
        return None, "edge_missing"
    try:
        df_e = pd.read_csv(edge_csv)
    except Exception:
        try:
            df_e = pd.read_csv(edge_csv, engine="python")
        except Exception:
            return None, "edge_unreadable"

    ucol, vcol = pick_edge_columns(df_e)
    if not ucol or not vcol:
        return None, "bad_edge_header"

    G = nx.Graph()
    for a, b in df_e[[ucol, vcol]].itertuples(index=False):
        if pd.isna(a) or pd.isna(b):
            continue
        ua, vb = norm_token(a), norm_token(b)
        if ua and vb and ua != vb:
            G.add_edge(ua, vb)
    if G.number_of_nodes() == 0:
        return None, "empty_graph"
    return G, "ok"


def resolve_seed(G, token):
    t = norm_token(token)
    if t in G:
        return t
    if t.endswith("s") and t[:-1] in G:
        return t[:-1]
    return None


def activation_for_seed(G, seed_token):
    """
    Stationary alpha for one seed node, plus the convergence step count.
    """
    model = BaseSpreading(G, retention=RETENTION, decay=0, suppress=0)
    val, steps_used = stationary_spreadpy(model, seed_token, tol=TOL, max_steps=MAX_STEPS)
    return float(val), int(steps_used)


def plot_builder_traces(builder: str, retention: float, trace_times, traces_by_prompt):
    """
    Save one PNG per builder with three colors (prompt1/2/3).
    `traces_by_prompt[j]` is a list of lists, each inner list length=len(trace_times).
    """
    os.makedirs(PLOT_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 7))

    colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}
    labels = {1: "prompt1", 2: "prompt2", 3: "prompt3"}

    for j in (1, 2, 3):
        traces_all = traces_by_prompt.get(j, [])
        if not traces_all:
            continue

        # cap number of faint trajectories to avoid overplotting
        traces = traces_all[:PLOT_MAX_TRACES_PER_PROMPT]

        # plot individual traces (faint)
        for y in traces:
            ax.plot(trace_times, y, color=colors[j], alpha=0.06, linewidth=1)

        # mean trace (thick) + 95% CI band
        arr = np.asarray(traces_all, dtype=float)
        mean_y = np.nanmean(arr, axis=0)

        # 95% CI of the mean: mean ± 1.96 * SEM
        std_y = np.nanstd(arr, axis=0, ddof=1)
        n_eff = np.sum(~np.isnan(arr), axis=0)  # effective n per timestep
        sem_y = std_y / np.sqrt(np.maximum(n_eff, 1))

        z = 1.96
        lo = mean_y - z * sem_y
        hi = mean_y + z * sem_y

        # log-y requires strictly positive values
        eps = 1e-12
        lo = np.maximum(lo, eps)
        hi = np.maximum(hi, eps)

        # CI band (transparent)
        ax.fill_between(
            trace_times, lo, hi,
            color=colors[j], alpha=0.15, linewidth=0
        )

        # mean line on top
        ax.plot(
            trace_times, mean_y,
            color=colors[j], linewidth=3, marker="o", markersize=4,
            label=f"{labels[j]} (n={len(traces_all)})"
        )

    ax.set_yscale("log")
    ax.set_xlim(left=1, right=TRACE_STEPS)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Activation")
    ax.grid(True, which="both", linestyle="--", linewidth=0.8, alpha=0.4)
    ax.set_title(f"{builder}: prompt activation over time (log-y), retention={retention}")
    ax.legend(loc="upper center", frameon=False, ncol=1)

    out_png = os.path.join(PLOT_DIR, f"{builder}__activation_over_time__r{int(retention*100)}.png")
    plt.tight_layout()
    plt.savefig(out_png, dpi=250)
    plt.close(fig)


def add_activation_columns(net_features_csv, out_csv, issues):
    builder = os.path.basename(os.path.dirname(net_features_csv))
    df = pd.read_csv(net_features_csv)
    for c in ("alpha_prompt1", "alpha_prompt2", "alpha_prompt3",
              "alpha_steps_prompt1", "alpha_steps_prompt2", "alpha_steps_prompt3",
              "alpha_reason"):
        if c not in df.columns:
            df[c] = pd.NA
    # helper cache for per-row N (graph size)
    if "_alpha_N" not in df.columns:
        df["_alpha_N"] = pd.NA

    builder = os.path.basename(net_features_csv).replace("_net_features.csv", "")

    # ---- trace containers for plotting (per builder / per retention) ----
    trace_times = [1] + list(range(TRACE_EVERY, TRACE_STEPS + 1, TRACE_EVERY))
    traces_by_prompt = {1: [], 2: [], 3: []}

    from tqdm import tqdm
    pbar = tqdm(total=len(df), desc=f"{builder}: spreading", unit="row")

    for i, row in df.iterrows():
        spath = source_path_from_row(row)
        toks = parse_prompt(row)

        if not spath or toks is None:
            reason = "missing_source_or_bad_prompt"
            df.at[i, "alpha_reason"] = reason
            issues.append({
                "builder": builder, "net_features_file": net_features_csv,
                "row_index": i, "ID": row.get("ID", pd.NA),
                "source_path": spath, "prompt": row.get("prompt", pd.NA),
                "reason": reason,
            })
            pbar.update(1)
            continue

        edge_csv = os.path.join(EDGE_ROOT, spath)
        G, status = load_graph(edge_csv)
        if status != "ok":
            df.at[i, "alpha_reason"] = status
            issues.append({
                "builder": builder, "net_features_file": net_features_csv,
                "row_index": i, "ID": row.get("ID", pd.NA),
                "source_path": spath, "prompt": row.get("prompt", pd.NA),
                "reason": status,
            })
            pbar.update(1)
            continue

        # cache N for possible isolated assignment later
        df.at[i, "_alpha_N"] = float(G.number_of_nodes())

        ci2canon = {n: n for n in G.nodes()}

        seeds, missing = [], []
        for t in toks:
            s = _resolve_seed(t, ci2canon)
            if s is None:
                seeds.append(None); missing.append(t)
            else:
                seeds.append(s)

        vals = [pd.NA, pd.NA, pd.NA]
        steps_list = [pd.NA, pd.NA, pd.NA]

        for j, s in enumerate(seeds):
            if s is None:
                continue
            try:
                v, steps_used = activation_for_seed(G, s)  # stationary value + convergence step
                vals[j] = v
                steps_list[j] = steps_used

                # --- plotting trace (fixed horizon) ---
                model_t = BaseSpreading(G, retention=RETENTION, decay=0, suppress=0)
                t_rec, y_rec = trace_seed_activation_fixed(
                    model_t, s, steps=TRACE_STEPS, every=TRACE_EVERY
                )
                if t_rec == trace_times and len(y_rec) == len(trace_times):
                    traces_by_prompt[j + 1].append(y_rec)

            except Exception as e:
                vals[j] = pd.NA
                steps_list[j] = pd.NA
                missing.append(f"{toks[j]}(err:{type(e).__name__})")

        df.at[i, "alpha_prompt1"] = vals[0]
        df.at[i, "alpha_prompt2"] = vals[1]
        df.at[i, "alpha_prompt3"] = vals[2]
        df.at[i, "alpha_steps_prompt1"] = steps_list[0]
        df.at[i, "alpha_steps_prompt2"] = steps_list[1]
        df.at[i, "alpha_steps_prompt3"] = steps_list[2]

        df.at[i, "alpha_reason"] = "ok" if not missing else f"seed_issue:{'|'.join(missing)}"
        pbar.update(1)

    pbar.close()

    # ---- builder-level plot (using fixed-horizon traces) ----
    if any(len(v) > 0 for v in traces_by_prompt.values()):
        plot_builder_traces(builder, RETENTION, trace_times, traces_by_prompt)

    # --- second pass: isolated assignment based on story presence, then clean reason ---
    mask = df["alpha_reason"].astype(str).str.startswith("seed_issue", na=False)
    if mask.any():
        sub = df[mask].copy()
        for i, row in sub.iterrows():
            toks = parse_prompt(row)
            if not toks:
                continue
            story = get_story_text(row)
            if not story:
                continue
            story_lc = story.lower()
            missing_before = parse_missing_from_reason(row["alpha_reason"])
            N = row["_alpha_N"]
            if pd.isna(N):
                continue

            remaining = []
            for j, tok in enumerate(toks):
                col = f"alpha_prompt{j+1}"
                if tok in missing_before:
                    if pd.isna(df.at[i, col]) and appears_in_story(tok, story_lc):
                        df.at[i, col] = float(N)
                        # seed missing from graph → no spreading; encode 0 steps
                        df.at[i, f"alpha_steps_prompt{j+1}"] = 0
                    else:
                        if pd.isna(df.at[i, col]):
                            remaining.append(tok)

            df.at[i, "alpha_reason"] = "ok" if not remaining else f"seed_issue:{'|'.join(remaining)}"

    # ---- finalize and save (always) ----
    if "_alpha_N" in df.columns:
        df.drop(columns=["_alpha_N"], inplace=True)

    alpha_cols = [c for c in ["alpha_prompt1", "alpha_prompt2", "alpha_prompt3"] if c in df.columns]
    if len(alpha_cols) == 3:
        df["alpha_mean"] = df[alpha_cols].mean(axis=1, skipna=True)

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)

    # per-builder seed issues export
    bad = df[df["alpha_reason"].astype(str).str.startswith("seed_issue", na=False)]
    if not bad.empty:
        si_dir = os.path.join("net_features", "Spread_issue")
        os.makedirs(si_dir, exist_ok=True)
        si_csv = os.path.join(si_dir, f"{builder}.csv")
        bad.to_csv(si_csv, index=False)


def main():
    issues = []
    for f in FEATURES_FILES:
        builder = os.path.basename(os.path.dirname(f))
        for r in RETENTION_VALUES:
            global RETENTION
            RETENTION = r
            out_csv = os.path.join(
                "net_features", builder, f"Spread_{builder}_r{int(r*100)}_net_features.csv"
            )
            add_activation_columns(f, out_csv, issues)
            print(f"[DONE] {builder} r={r}: wrote {out_csv}")

    if issues:
        os.makedirs(os.path.dirname(ISSUES_OUT), exist_ok=True)
        pd.DataFrame(issues).to_csv(ISSUES_OUT, index=False)
        print(f"[LOG] Issues written to {ISSUES_OUT}")
    else:
        print("[LOG] No issues detected.")


if __name__ == "__main__":
    main()
