"""
Compute stationary spreading-activation values using SpreadPy.
Reads each *_metrics.csv and writes to:
    metrics/{builder}/Spread_{builder}_metrics.csv
Issues log: metrics/spreading_activation_issues.csv
"""

import os
import sys
import pandas as pd
import re
import networkx as nx
from tqdm import tqdm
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
RETENTION_VALUES = [0.5] #modify if it is necessary to try different retention values
TOL = 1e-9
MAX_STEPS = 20000

METRIC_FILES = [
    "metrics/coocc_WS2/coocc_WS2_metrics.csv",
    "metrics/coocc_WS3/coocc_WS3_metrics.csv",
    "metrics/coocc_WS4/coocc_WS4_metrics.csv",
    "metrics/coocc_p_WS2/old_coocc_p_WS2_metrics.csv",
    "metrics/coocc_p_WS3/coocc_p_WS3_metrics.csv",
    "metrics/coocc_p_WS4/coocc_p_WS4_metrics.csv",
    "metrics/TFMN/TFMN_metrics.csv",
]

ISSUES_OUT = "metrics/spreading_activation_issues.csv"

# ---- prompt lexical alternatives ----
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


# ---- functions ----
def stationary_spreadpy(model, seed_node, tol=TOL, max_steps=MAX_STEPS):
    nodes = list(model.graph.nodes())
    N = float(len(nodes))
    model.status = {n: 0.0 for n in nodes}
    model.status[seed_node] = N

    prev = None
    for _ in range(1, max_steps + 1):
        model.iteration()
        x = model.status
        cur = x[seed_node]
        if prev is not None and abs(cur - prev) < tol:
            break
        prev = cur
    return model.status[seed_node]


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
    model = BaseSpreading(G, retention=RETENTION, decay=0, suppress=0)
    val = stationary_spreadpy(model, seed_token, tol=TOL, max_steps=MAX_STEPS)
    return float(val)


def add_activation_columns(metrics_csv, out_csv, issues):
    df = pd.read_csv(metrics_csv)
    for c in ("alpha_prompt1", "alpha_prompt2", "alpha_prompt3", "alpha_reason"):
        if c not in df.columns:
            df[c] = pd.NA
    # helper cache for per-row N (graph size)
    if "_alpha_N" not in df.columns:
        df["_alpha_N"] = pd.NA

    builder = os.path.basename(metrics_csv).replace("_metrics.csv", "")
    from tqdm import tqdm
    pbar = tqdm(total=len(df), desc=f"{builder}: spreading", unit="row")

    for i, row in df.iterrows():
        spath = source_path_from_row(row)
        toks = parse_prompt(row)

        if not spath or toks is None:
            reason = "missing_source_or_bad_prompt"
            df.at[i, "alpha_reason"] = reason
            issues.append({
                "builder": builder, "metrics_file": metrics_csv,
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
                "builder": builder, "metrics_file": metrics_csv,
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
        for j, s in enumerate (seeds):
            if s is not None:
                try:
                    v = activation_for_seed (G, s)  # returns value only
                    vals[j] = v
                except Exception as e:
                    vals[j] = pd.NA
                    missing.append (f"{toks[j]}(err:{type (e).__name__})")

        df.at[i, "alpha_prompt1"] = vals[0]
        df.at[i, "alpha_prompt2"] = vals[1]
        df.at[i, "alpha_prompt3"] = vals[2]
        df.at[i, "alpha_reason"] = "ok" if not missing else f"seed_issue:{'|'.join(missing)}"
        pbar.update(1)

    pbar.close()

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
        si_dir = os.path.join("../metrics", "Spread_issue")
        os.makedirs(si_dir, exist_ok=True)
        si_csv = os.path.join(si_dir, f"{builder}.csv")
        bad.to_csv(si_csv, index=False)


def main():
    issues = []
    for f in METRIC_FILES:
        builder = os.path.splitext(os.path.basename(f))[0].replace("_metrics", "")
        for r in RETENTION_VALUES:
            global RETENTION
            RETENTION = r
            out_csv = os.path.join(
                "../metrics", builder, f"Spread_{builder}_r{int(r * 100)}_metrics.csv"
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
