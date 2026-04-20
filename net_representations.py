import os
import math
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# =========================
# CONFIG (Giant Nodes & Preserved Topology)
# =========================
BASE_DIR = os.path.dirname (os.path.abspath (__file__))
EDGE_ROOT = os.path.join (BASE_DIR, "edge_lists")
OUT_ROOT = os.path.join (BASE_DIR, "visualizations/net_representations")

# Layout Logic
USE_SHARED_LAYOUT = True
SEED = 7
LAYOUT = "spring"
SPRING_ITERS = 800  # Increased iterations to let the big nodes settle

# --- Visual Settings ---
# 1. Canvas: Massive 24x24 layout
FIGSIZE = (24, 24)
DPI = 300

# 2. Topology Restoration:
SPRING_K = 0.90
MIN_NODE_DIST = 0.55

# 3. Node/Text Size
TITLE_FONTSIZE = 40
# CHANGE 1: Increase font size so text is physically bigger
LABEL_FONTSIZE = 60

FONT_FAMILY = "DejaVu Sans"

# 4. Node Padding:
# CHANGE 2: Reduce 'pad' from 0.60 to 0.20.
# This removes the empty space, making the text fill the box.
LABEL_BBOX = dict(boxstyle="round,pad=0.20", fc="white", ec="black", lw=1.5, alpha=1.0)

# Edges
EDGE_ALPHA = 0.85
EDGE_WIDTH = 3.0  # Thicker edges to match the big nodes
EDGE_SHRINK = 0  # Set to 0 so edges go all the way to center (hidden behind node)

EDGE_COLOR_MAP = {
    "coocc_p_WS2": "#1E90FF",
    "coocc_p_WS3": "#1E90FF",
    "coocc_p_WS4": "#1E90FF",
    "coocc_WS2": "#2ECC71",
    "coocc_WS3": "#2ECC71",
    "coocc_WS4": "#2ECC71",
    "TFMN": "#FFD400",
}

TITLE_MAP = {
    "coocc_p_WS2": "co-occurrence pronoun kept WS2",
    "coocc_p_WS3": "co-occurrence pronoun kept WS3",
    "coocc_p_WS4": "co-occurrence pronoun kept WS4",
    "coocc_WS2": "co-occurrence pronoun dropped WS2",
    "coocc_WS3": "co-occurrence pronoun dropped WS3",
    "coocc_WS4": "co-occurrence pronoun dropped WS4",
    "TFMN": "TFMN",
}


# =========================
# IO helpers
# =========================
def _edge_path(builder: str, story_id: int) -> str:
    return os.path.join (EDGE_ROOT, builder, f"{builder}_{story_id:05d}_edges.csv")


def load_graph(builder: str, story_id: int) -> nx.Graph:
    path = _edge_path (builder, story_id)
    if not os.path.exists (path):
        raise FileNotFoundError (f"Missing edge list: {path}")

    df = pd.read_csv (path)
    if df.shape[1] < 2:
        raise ValueError (f"Edge list must have >=2 columns. Got: {list (df.columns)}")

    src = df.columns[0]
    dst = df.columns[1]

    G = nx.from_pandas_edgelist (df, source=src, target=dst)
    G.remove_edges_from (nx.selfloop_edges (G))
    return G


# =========================
# Layout helpers
# =========================
def _spread_out_positions(pos: dict, min_dist: float, iterations: int = 100) -> dict:
    # Use global bounds to understand scale
    pos = {n: [float (x), float (y)] for n, (x, y) in pos.items ()}
    nodes = list (pos.keys ())

    for _ in range (iterations):
        moved = False
        for i in range (len (nodes)):
            ni = nodes[i]
            xi, yi = pos[ni]
            for j in range (i + 1, len (nodes)):
                nj = nodes[j]
                xj, yj = pos[nj]
                dx = xj - xi
                dy = yj - yi
                d = math.hypot (dx, dy)

                if d == 0.0:
                    dx, dy = 1e-3, 0.0
                    d = 1e-3

                if d < min_dist:
                    push = 0.5 * (min_dist - d) / d
                    pos[ni][0] -= push * dx
                    pos[ni][1] -= push * dy
                    pos[nj][0] += push * dx
                    pos[nj][1] += push * dy
                    moved = True
        if not moved:
            break

    return {n: (xy[0], xy[1]) for n, xy in pos.items ()}


def _rescale_positions(pos: dict, scale: float = 1.0) -> dict:
    if not pos:
        return {}
    xs = [p[0] for p in pos.values ()]
    ys = [p[1] for p in pos.values ()]
    xmin, xmax = min (xs), max (xs)
    ymin, ymax = min (ys), max (ys)
    xr = xmax - xmin
    yr = ymax - ymin
    if xr == 0: xr = 1.0
    if yr == 0: yr = 1.0

    out = {}
    for n, (x, y) in pos.items ():
        xn = (x - xmin) / xr
        yn = (y - ymin) / yr
        out[n] = ((xn - 0.5) * 2.0 * scale, (yn - 0.5) * 2.0 * scale)
    return out


def compute_layout(G_union: nx.Graph) -> dict:
    if G_union.number_of_nodes () == 0:
        return {}

    if LAYOUT == "kamada_kawai":
        pos = nx.kamada_kawai_layout (G_union)
    else:
        # Standard Spring Layout
        pos = nx.spring_layout (G_union, seed=SEED, k=SPRING_K, iterations=SPRING_ITERS)

    # Force repulsion to clear space for big nodes
    pos = _spread_out_positions (pos, min_dist=MIN_NODE_DIST)
    pos = _rescale_positions (pos, scale=1.0)
    return pos


# =========================
# Drawing
# =========================
def draw_graph(ax, G: nx.Graph, pos: dict, title: str, edge_color: str, fixed_limits=None) -> None:
    ax.set_title (title, fontsize=TITLE_FONTSIZE, pad=20)

    # 1. DRAW EDGES (Z-Order 0)
    # Draw full length (no shrink) so they go behind the box
    for u, v in G.edges ():
        if u not in pos or v not in pos: continue
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        ax.plot ([x1, x2], [y1, y2], color=edge_color, linewidth=EDGE_WIDTH, alpha=EDGE_ALPHA, zorder=0)

    # 2. DRAW NODES (Z-Order 2)
    # Large white box hides the edge tips
    for n, (x, y) in pos.items ():
        ax.text (
            x, y, str (n),
            ha="center", va="center",
            fontsize=LABEL_FONTSIZE,
            fontfamily=FONT_FAMILY,
            bbox=LABEL_BBOX,
            zorder=2,
        )

    # 3. Camera Limits
    if fixed_limits:
        xmin, xmax, ymin, ymax = fixed_limits
    else:
        if pos:
            xs = [p[0] for p in pos.values ()]
            ys = [p[1] for p in pos.values ()]
            xmin, xmax = min (xs), max (xs)
            ymin, ymax = min (ys), max (ys)
        else:
            xmin, xmax, ymin, ymax = -1, 1, -1, 1

    xr = xmax - xmin if (xmax - xmin) > 0 else 1.0
    yr = ymax - ymin if (ymax - ymin) > 0 else 1.0

    # Add substantial margin so nodes on the edge don't get cut off
    margin = 0.20
    ax.set_xlim (xmin - margin * xr, xmax + margin * xr)
    ax.set_ylim (ymin - margin * yr, ymax + margin * yr)
    ax.set_axis_off ()


def save_one(G: nx.Graph, pos: dict, out_path: str, title: str, edge_color: str, fixed_limits=None) -> None:
    fig = plt.figure (figsize=FIGSIZE)
    ax = fig.add_subplot (111)
    draw_graph (ax, G, pos, title, edge_color, fixed_limits)
    plt.subplots_adjust (left=0, right=1, bottom=0, top=0.92)

    os.makedirs (os.path.dirname (out_path), exist_ok=True)
    fig.savefig (out_path, dpi=DPI, facecolor="white", transparent=False)
    plt.close (fig)


# =========================
# MAIN
# =========================
def gen_for_story(story_id: int) -> None:
    builders = [
        "coocc_p_WS2", "coocc_p_WS3", "coocc_p_WS4",
        "coocc_WS2", "coocc_WS3", "coocc_WS4",
        "TFMN",
    ]

    graphs = {}
    for b in builders:
        try:
            graphs[b] = load_graph (b, story_id)
        except Exception as e:
            print (f"Skipping {b}: {e}")
            graphs[b] = nx.Graph ()

    fixed_limits = None
    if USE_SHARED_LAYOUT:
        G_union = nx.Graph ()
        for G in graphs.values ():
            G_union = nx.compose (G_union, G)

        pos_union = compute_layout (G_union)
        pos_by_builder = {b: {n: pos_union[n] for n in graphs[b].nodes () if n in pos_union} for b in builders}

        if pos_union:
            all_xs = [p[0] for p in pos_union.values ()]
            all_ys = [p[1] for p in pos_union.values ()]
            fixed_limits = (min (all_xs), max (all_xs), min (all_ys), max (all_ys))
        else:
            fixed_limits = (-1, 1, -1, 1)
    else:
        pos_by_builder = {b: compute_layout (graphs[b]) for b in builders}

    for b in builders:
        if graphs[b].number_of_nodes () == 0:
            print (f"Skipping plot for {b} (no nodes)")
            continue

        title = TITLE_MAP.get (b, b.replace ("_", " "))
        edge_color = EDGE_COLOR_MAP.get (b, "#4A4A4A")
        out_path = os.path.join (OUT_ROOT, f"{story_id:05d}_{b}.png")

        save_one (graphs[b], pos_by_builder[b], out_path, title, edge_color, fixed_limits=fixed_limits)
        print (f"Saved: {out_path}")


if __name__ == "__main__":
    sid_input = input ("Enter story ID (integer): ").strip ()
    if sid_input.isdigit ():
        gen_for_story (int (sid_input))
    else:
        print ("Invalid ID.")