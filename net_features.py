"""
Purpose
-------
Compute structural network features from per-story edge-list files.

For each network builder (TFMN, co-occurrence WS2/WS3/WS4, with/without pronouns),
the script iterates over all edge-list CSVs in:
    edge_lists/<builder>/*_edges.csv

For every story network, it computes and writes a feature row including:
n_nodes, n_edges, n_components, lcc_n, lcc_m,
avg_local_clustering, average shortest path length on the largest connected component
average normalized degree (density), PageRank deviation score on the LCC, diameter of the LCC

-----------------
Input :
  - Data.xlsx (story-level table; required columns include story, prompt, rater_mean, rating_*;
    emotion columns are added as NA if missing)
  - Edge lists: edge_lists/<builder>/<builder>_<story_id>_edges.csv

Output:
  - net_features/<builder>/<builder>_features.csv
    (one CSV per builder, with one row per story/network)
"""
import os, re, glob, datetime
import pandas as pd
import networkx as nx
import numpy as np
from tqdm import tqdm

# ------------------------
# Config (paths and folders)
# ------------------------
EDGE_ROOT = "edge_lists"       # input edge lists root
METRICS_ROOT = "net_features"       # output root
DATA = "Data.xlsx"

EMO_COLS = ["anger","trust","surprise","disgust","joy","sadness","fear","anticipation"]

SUBFOLDERS = [
    "coocc_WS2", "coocc_WS3", "coocc_WS4",
    "coocc_p_WS2", "coocc_p_WS3", "coocc_p_WS4",
    "TFMN"
]

# filenames look like: {folder}_{00001}_edges.csv
ID_FN_RE = re.compile(r"_(\d{5})_edges\.csv$", re.IGNORECASE)


# ------------------------
# IO helpers
# ------------------------
def read_edges_df(edge_file: str) -> pd.DataFrame:
    """
    Return a 2-column DataFrame with columns ['u','v'] from edge CSV.
    Accepts files with header ['source','target'] or no header.
    """
    try:
        df = pd.read_csv(edge_file)
        if {"source","target"}.issubset(df.columns):
            return df.rename(columns={"source":"u","target":"v"})[["u","v"]]
        # if it has unnamed columns, try to coerce first two
        first_two = df.columns[:2]
        return df.loc[:, list(first_two)].rename(columns={first_two[0]: "u", first_two[1]: "v"})
    except Exception:
        df = pd.read_csv(edge_file, header=None)
        df = df.iloc[:, :2]
        df.columns = ["u","v"]
        return df


def parse_id_from_path(path: str) -> int | None:
    m = ID_FN_RE.search(os.path.basename(path))
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def load_human_table(xlsx_path: str = DATA) -> pd.DataFrame:
    """
    Load Data.xlsx and create a unique, order-preserving story index sid=1..N.
    Required: story, prompt, rater_mean.
    """
    path = xlsx_path
    if not os.path.isfile(path):
        alt = os.path.join("/mnt/data", "Data.xlsx")
        if os.path.isfile(alt):
            path = alt
    human = pd.read_excel(path)
    human.columns = [c.strip().lower() for c in human.columns]

    for c in EMO_COLS:
        if c not in human.columns:
            human[c] = pd.NA

    needed = {"story", "prompt", "rater_mean", "rating_k",	"rating_j",	"rating_h",	"rating_n"}
    missing = needed - set(human.columns)
    if missing:
        raise ValueError(f"Missing columns in Data.xlsx: {sorted(missing)}")

    # normalize and deduplicate by story text, preserve first occurrence order
    dfu = (human
           .dropna(subset=["story"])
           .assign(story=lambda d: d["story"].astype(str).str.strip()))
    dfu = dfu[dfu["story"] != ""].drop_duplicates(subset=["story"], keep="first").reset_index(drop=True)

    # create canonical story index that matches edge filenames 00001, 00002, ...
    dfu["sid"] = dfu.index + 1
    dfu["sid_str5"] = dfu["sid"].astype (int).astype (str).str.zfill (5)
    # keep only needed columns + sid
    return dfu[["sid", "sid_str5", "story", "prompt", "rater_mean", "rating_k",	"rating_j",	"rating_h",	"rating_n"] + EMO_COLS]


# --------------------------------
# structural-network features
# --------------------------------
def average_local_clustering_coefficient(edge_file: str) -> float:
    edges = read_edges_df(edge_file)
    if edges.empty:
        return 0.0
    nodes = sorted(set(edges["u"]) | set(edges["v"]))
    node_index = {node: idx for idx, node in enumerate(nodes)}
    n = len(nodes)
    if n == 0:
        return 0.0

    # Construct adjacency matrix
    A = np.zeros((n, n), dtype=int)
    for u, v in edges.itertuples(index=False):
        i, j = node_index[u], node_index[v]
        if i == j:
            continue
        A[i, j] = 1
        A[j, i] = 1

    # Compute local CC
    C_local = []
    for i in range(n):
        neighbors = np.where(A[i] == 1)[0]
        k_i = len(neighbors)
        if k_i < 2:
            C_local.append(0.0)
            continue
        # subgraph is the adjacency matrix of the neighbors of node
        subgraph = A[np.ix_(neighbors, neighbors)]
        # each edge counted twice on symmetric matrix
        edges_between_neighbors = np.sum(subgraph) / 2
        C_local.append((2 * edges_between_neighbors) / (k_i * (k_i - 1)))

    # Return mean local CC over all nodes
    return float(np.mean(C_local)) if C_local else 0.0


def average_shortest_path_length(edge_file: str) -> float:
    # Compute ASPL
    edges = read_edges_df(edge_file)
    G = nx.Graph()
    G.add_edges_from(edges.values)
    if G.number_of_edges() == 0:
        return 0.0
    largest_cc_nodes = max(nx.connected_components(G), key=len)
    G_lcc = G.subgraph(largest_cc_nodes).copy()
    if G_lcc.number_of_nodes() < 2:
        return 0.0
    return nx.average_shortest_path_length(G_lcc)


def average_degree_centrality_norm(edge_file: str) -> float:
    # It computes average degree centrality norm. AKA density in undirected graphs.
    edges = read_edges_df(edge_file)
    G = nx.Graph()
    G.add_edges_from(edges.values)
    V = G.number_of_nodes()
    if V <= 1:
        return 0.0
    avg_deg = np.mean([d for _, d in G.degree()])
    return float(avg_deg / (V - 1))


def pagerank_s_over_n_lcc(edge_file: str, alpha: float = 0.85, tol: float = 1e-6) -> float:
    """
    Compute S/N on the LCC.
    S = sum_i |r_i - 1/N| with r = PageRank on LCC.
    Returns 0.0 if LCC < 2 nodes or no edges.
    """
    edges = read_edges_df(edge_file)
    G = nx.Graph()
    G.add_edges_from(edges.values)
    if G.number_of_edges() == 0:
        return 0.0

    lcc_nodes = max(nx.connected_components(G), key=len)
    H = G.subgraph(lcc_nodes).copy()
    if H.number_of_nodes() < 2 or H.number_of_edges() == 0:
        return 0.0

    try:
        r = nx.pagerank(H, alpha=alpha, tol=tol, max_iter=1000)
    except Exception:
        # fallback solver; still unweighted and on LCC
        try:
            r = nx.pagerank_numpy(H, alpha=alpha)
        except Exception:
            return 0.0

    N = H.number_of_nodes()
    u = 1.0 / N
    S = sum(abs(p - u) for p in r.values())
    return float(S / N)


def diameter_lcc(edge_file: str) -> int:
    edges = read_edges_df(edge_file)
    G = nx.Graph()
    G.add_edges_from(edges.values)
    if G.number_of_edges() == 0:
        return 0
    lcc_nodes = max(nx.connected_components(G), key=len)
    H = G.subgraph(lcc_nodes).copy()
    if H.number_of_nodes() < 2:
        return 0
    return nx.diameter(H)


def counts_for_csv(edge_file: str):
    edges = read_edges_df(edge_file)
    G = nx.Graph()
    G.add_edges_from(edges.values)
    n = G.number_of_nodes()
    m = G.number_of_edges()
    n_comp = nx.number_connected_components(G) if n > 0 else 0
    if n == 0 or m == 0:
        lcc_n = lcc_m = 0
    else:
        lcc_nodes = max(nx.connected_components(G), key=len)
        H = G.subgraph(lcc_nodes).copy()
        lcc_n, lcc_m = H.number_of_nodes(), H.number_of_edges()
    return n, m, n_comp, lcc_n, lcc_m


# ------------------------
# Driver
# ------------------------
OUT_COLUMNS = [
    "ID","source_path",
    "rater_mean","rating_k", "rating_j", "rating_h", "rating_n",
    "story","prompt",
    "anger","trust","surprise","disgust","joy","sadness","fear","anticipation",
    "n_nodes","n_edges","n_components","lcc_n","lcc_m",
    "avg_local_clustering","aspl_lcc","density","pagerank_s_over_n_lcc","diameter_lcc"
]


def output_filename_for_folder(folder: str) -> str:
    # Examples: "TFMN_features.csv", "coocc_p_WS2_features.csv"
    if folder == "TFMN":
        return "TFMN_features.csv"
    return f"{folder}_features.csv"


def build_features_one_folder(folder: str,
                             edge_root: str = EDGE_ROOT,
                             out_root: str = METRICS_ROOT,
                             human_df: pd.DataFrame | None = None):
    """
    Compute all graph features for one edge-list subfolder (e.g. 'coocc_WS2'),
    merge them with the corresponding story, prompt, and rater_mean
    from Data.xlsx using a unique sequential story index (sid).
    """
    in_dir = os.path.join(edge_root, folder)
    if not os.path.isdir(in_dir):
        print(f"[SKIP] Missing input folder: {in_dir}")
        return

    out_dir = os.path.join(out_root, folder)
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, output_filename_for_folder(folder))

    files = sorted(glob.glob(os.path.join(in_dir, "*.csv")))
    if not files:
        print(f"[SKIP] No CSV edge files in {in_dir}")
        return

    # human metadata index by sequential sid (unique story index)
    if human_df is None:
        human_df = load_human_table(DATA)
    hidx = human_df.set_index("sid")

    rows = []
    for fp in tqdm(files, desc=f"{folder}: computing features", unit="file"):
        # Parse numeric story index from filename (e.g. ..._00023_edges.csv → 23)
        sid = parse_id_from_path(fp)

        # Default metadata values
        rater_mean = story = prompt = pd.NA
        emo_vals = {c: pd.NA for c in EMO_COLS}
        id_out = sid

        # Retrieve matching human metadata via sid
        if sid is not None and sid in hidx.index:
            rec = hidx.loc[sid]
            rater_mean = rec.get("rater_mean", pd.NA)
            rater_k = rec.get("rating_k", pd.NA)
            rater_j = rec.get ("rating_j", pd.NA)
            rater_h = rec.get ("rating_h", pd.NA)
            rater_n = rec.get ("rating_n", pd.NA)
            story = rec.get("story", pd.NA)
            prompt = rec.get("prompt", pd.NA)
            for c in EMO_COLS:
                emo_vals[c] = rec.get (c, pd.NA)

        # ---- compute features ----
        try:
            n, m, n_comp, lcc_n, lcc_m = counts_for_csv(fp)
            avg_local = average_local_clustering_coefficient(fp)
            aspl = average_shortest_path_length(fp)
            avg_deg = average_degree_centrality_norm(fp)
            pr = pagerank_s_over_n_lcc(fp)
            diam = diameter_lcc(fp)
        except Exception:
            # In case of error, fill zeros to preserve row alignment
            n = m = n_comp = lcc_n = lcc_m = 0
            avg_local = aspl = avg_deg = pr = 0.0
            diam = 0

        row = {
            "ID": id_out,
            "source_path": fp,
            "rater_mean": rater_mean,
            "rating_k": rater_k,
            "rating_j": rater_j,
            "rating_h": rater_h,
            "rating_n": rater_n,
            "story": story,
            "prompt": prompt,
            **emo_vals,
            "n_nodes": n,
            "n_edges": m,
            "n_components": n_comp,
            "lcc_n": lcc_n,
            "lcc_m": lcc_m,
            "avg_local_clustering": avg_local,
            "aspl_lcc": aspl,
            "density": avg_deg,
            "pagerank_s_over_n_lcc": pr,
            "diameter_lcc": diam,
        }
        rows.append(row)

    df_out = pd.DataFrame(rows)[OUT_COLUMNS].sort_values(by="ID", kind="stable")
    ts = datetime.datetime.now().isoformat(timespec="seconds")
    df_out.to_csv(out_csv, index=False)
    print(f"[DONE {ts}] Wrote: {out_csv}  ({len(df_out)} rows)")


def build_all(edge_root: str = EDGE_ROOT, out_root: str = METRICS_ROOT, xlsx_path: str = DATA):
    human = load_human_table(xlsx_path)
    for folder in SUBFOLDERS:
        build_features_one_folder(folder, edge_root=edge_root, out_root=out_root, human_df=human)


if __name__ == "__main__":
    build_all()

