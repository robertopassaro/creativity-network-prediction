import sys
import os
import networkx as nx
import matplotlib.pyplot as plt
import spacy
from emoatlas import EmoScores
import math


# =========================
# CONFIG
# =========================

SENTENCE = "There is a heavy gloom hanging over me today. The loan sharks are after me because I have a payment that is late. They exist to punish people like me, down own there luck. I might as well face the music and ask the boss for an extension on paying him back even though it will cost me more. I have learned one thing though, never bet on a rubber ducky race and use a bookie."

PRONOUNS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "yourselves",
    "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves"
}

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
STYLE = {
    # Layout
    "layout": "spring",          # "spring", "kamada_kawai", or "circular"
    "circle_scale": 1.4,         # only for circular layout

    # Node / label appearance
    "node_visible": False,       # we will use only label boxes as nodes
    "node_size": 400,            # only used if node_visible=True
    "node_facecolor": "#FFFFFF",
    "node_edgecolor": "#333333",
    "node_edgewidth": 0.7,
    "node_alpha": 1.0,

    # Edges
    "edge_color": "#4A4A4A",
    "edge_width": 1.3,
    "edge_alpha": 0.9,
    "edge_shrink": 1.0,         # fraction trimmed near each endpoint

    # Labels
    "font_size": 19,
    "font_family": ".Keyboard",
    "font_color": "#111111",
    "label_bbox": {
        "boxstyle": "round,pad=0.18",
        "fc": "white",
        "ec": "#333333",
        "lw": 0.7,
        "alpha": 1.0,
    },

    # Layout parameters
    "seed": 42,
    "spring_k": 1.2,             # larger = stronger separation
    "spring_iters": 500,

    # Extra repulsion after layout (in layout units)
    "min_node_dist": 0.80,       # minimum distance between node centers
}

EDGE_COLOR_MAP = {
    "TFMN": "#FFD400",      # bright yellow
    "coocc": "#2ECC71",     # green
    "coocc_p": "#1E90FF",   # blue
}
# =========================
# NLP INIT
# =========================

emo = EmoScores(language="english")

nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
if "sentencizer" not in nlp.pipe_names:
    nlp.add_pipe("sentencizer")


# =========================
# HELPERS
# =========================
def preprocess_spacy(text: str,
                     keep_pronouns: bool = True,
                     verbose: bool = False,
                     label: str = ""):
    """
    spaCy tokenization, lemmatization, stopword removal.
    Optionally keep pronouns even if they are stopwords.

    Returns: list of sentences, each as list of lemmas (strings).

    If verbose=True, print all intermediate steps between the
    input string and the list-of-lemmas representation.
    """
    doc = nlp (text)
    out = []

    if verbose:
        header = f"[spaCy preprocess {label}] keep_pronouns={keep_pronouns}"
        print ("\n" + "=" * len (header))
        print (header)
        print ("=" * len (header))
        print ("\nRaw text:")
        print (text)

    for sent_idx, sent in enumerate (doc.sents, start=1):
        lemmas = []

        if verbose:
            print (f"\nSentence {sent_idx}: {sent.text}")
            print ("  tok\tlemma\tis_alpha\tis_stop\tis_pronoun\tkept?")

        for t in sent:
            tok_text = t.text
            is_alpha = t.is_alpha
            is_stop = t.is_stop
            is_pron = tok_text.lower () in PRONOUNS

            # Default: drop non-alphabetic tokens
            keep = True
            reason = ""

            if not is_alpha:
                keep = False
                reason = "not alpha"
            elif is_stop and not (keep_pronouns and is_pron):
                keep = False
                reason = "stopword"

            if keep:
                lemma = (t.lemma_ or tok_text).lower ()
                lemmas.append (lemma)
                if verbose:
                    print (f"  {tok_text}\t{lemma}\t{is_alpha}\t{is_stop}\t{is_pron}\tKEEP")
            else:
                if verbose:
                    lemma_dbg = (t.lemma_ or tok_text).lower ()
                    print (f"  {tok_text}\t{lemma_dbg}\t{is_alpha}\t{is_stop}\t{is_pron}\tDROP ({reason})")

        if lemmas:
            out.append (lemmas)
            if verbose:
                print (f"  → sentence lemmas kept: {lemmas}")
        elif verbose:
            print ("  → no lemmas kept in this sentence after filtering")

    if verbose:
        print ("\nFinal lemma sentences (this is what goes into the network):")
        print (out)
        print ("-" * 60)

    return out


def build_word_adjacency(lemmas_by_sent, window_size: int) -> nx.Graph:
    """
    Word adjacency (co-occurrence) network with sliding window.
    """
    G = nx.Graph()
    for sent in lemmas_by_sent:
        for w in sent:
            G.add_node(w)
        for i in range(len(sent)):
            for j in range(i + 1, min(i + window_size, len(sent))):
                a, b = sent[i], sent[j]
                if a != b:
                    G.add_edge(a, b)
    return G


def print_graph_summary(name: str, G: nx.Graph):
    print(f"\n=== {name} ===")
    print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    if G.number_of_nodes() == 0:
        print("(empty graph)")
        return

    print("Nodes:")
    print(", ".join(sorted(map(str, G.nodes()))))

    edges = sorted({tuple(sorted(e)) for e in G.edges()})
    print("Edges:")
    for u, v in edges:
        print(f"  {u} -- {v}")


def _spread_out_positions(pos, min_dist=0.4, iterations=50):
    """
    Simple post-processing: push nodes apart so that no pair of
    positions is closer than `min_dist` in Euclidean distance.
    """
    pos = {n: list(p) for n, p in pos.items()}
    nodes = list(pos.keys())

    for _ in range(iterations):
        moved = False
        for i in range(len(nodes)):
            ni = nodes[i]
            xi, yi = pos[ni]
            for j in range(i + 1, len(nodes)):
                nj = nodes[j]
                xj, yj = pos[nj]
                dx = xj - xi
                dy = yj - yi
                d = math.hypot(dx, dy)
                if d == 0:
                    dx, dy = 1e-3, 0.0
                    d = 1e-3
                if d < min_dist:
                    # push each node away from the other
                    push = 0.5 * (min_dist - d) / d
                    pos[ni][0] -= push * dx
                    pos[ni][1] -= push * dy
                    pos[nj][0] += push * dx
                    pos[nj][1] += push * dy
                    moved = True
        if not moved:
            break

    # back to tuples
    return {n: (x, y) for n, (x, y) in pos.items()}


def _get_layout(G: nx.Graph, style: dict):
    """
    Layout helper. Uses spring layout by default, then applies an
    extra repulsion step so nodes do not overlap.
    """
    layout = style.get("layout", "spring")
    seed = style.get("seed", 42)

    if layout == "spring":
        k = style.get("spring_k", 1.2)
        iters = style.get("spring_iters", 500)
        pos = nx.spring_layout(G, k=k, iterations=iters, seed=seed)

    elif layout == "kamada_kawai":
        pos = nx.kamada_kawai_layout(G)

    elif layout == "circular":
        scale = style.get("circle_scale", 1.4)
        pos = nx.circular_layout(G, scale=scale)

    else:
        pos = nx.spring_layout(G, seed=seed)

    min_dist = style.get("min_node_dist", 0.4)
    pos = _spread_out_positions(pos, min_dist=min_dist)
    return pos


def save_graph_png(G: nx.Graph, filename: str, style: dict):
    if G.number_of_nodes() == 0:
        print(f"Graph {filename} is empty; skipping plot.")
        return

    fontsize = style.get("font_size", 12)

    # fixed canvas size for all graphs
    fig = plt.figure(figsize=(3.8, 3.8))
    ax = fig.add_subplot(111)

    pos = _get_layout(G, style)

    # Optional node markers (often not needed if bbox is used)
    if style.get("node_visible", False):
        xs = [pos[n][0] for n in G.nodes()]
        ys = [pos[n][1] for n in G.nodes()]
        ax.scatter(
            xs,
            ys,
            s=style.get("node_size", 400),
            facecolor=style.get("node_facecolor", "#FFFFFF"),
            edgecolor=style.get("node_edgecolor", "#333333"),
            linewidth=style.get("node_edgewidth", 0.7),
            alpha=style.get("node_alpha", 1.0),
            zorder=1,
        )

    # Edges (trimmed) --------------------------------------------
    shrink = style.get("edge_shrink", 0.12)
    color = style.get("edge_color", "#4A4A4A")
    width = style.get("edge_width", 1.3)
    alpha = style.get("edge_alpha", 0.9)

    for u, v in G.edges():
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        dx, dy = x2 - x1, y2 - y1

        sx, sy = x1 + shrink * dx, y1 + shrink * dy
        ex, ey = x2 - shrink * dx, y2 - shrink * dy

        ax.plot([sx, ex], [sy, ey], color=color, linewidth=width, alpha=alpha, zorder=0)

    # Labels as white rounded boxes ------------------------------
    label_bbox = style.get("label_bbox", None)
    for node, (x, y) in pos.items():
        ax.text(
            x,
            y,
            str(node),
            ha="center",
            va="center",
            fontsize=fontsize,
            fontfamily=style.get("font_family", "DejaVu Sans"),
            color=style.get("font_color", "#111111"),
            bbox=label_bbox,
            zorder=2,
        )

    # --- expand axes to avoid clipping of large labels ---
    margin = 0.25  # you can tune this; 0.25–0.40 works well for fontsize ~ 24

    xs = [p[0] for p in pos.values ()]
    ys = [p[1] for p in pos.values ()]

    xrange = max (xs) - min (xs)
    yrange = max (ys) - min (ys)

    ax.set_xlim (min (xs) - margin * xrange, max (xs) + margin * xrange)
    ax.set_ylim (min (ys) - margin * yrange, max (ys) + margin * yrange)

    ax.set_axis_off()

    # use the full 3.8x3.8 inches, no automatic shrinking
    plt.subplots_adjust(left=0, right=1, bottom=0, top=1)

    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(
        path,
        dpi=600,
        transparent=True,
        facecolor="none",
        # IMPORTANT: no bbox_inches / pad_inches here
    )
    plt.close()
    print(f"Saved: {path}")
    ax.set_axis_off()

    # use the full 3.8x3.8 inches, no automatic shrinking
    plt.subplots_adjust(left=0, right=1, bottom=0, top=1)

    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(
        path,
        dpi=600,
        transparent=True,
        facecolor="none",
        # IMPORTANT: no bbox_inches / pad_inches here
    )
    plt.close()
    print(f"Saved: {path}")


# =========================
# MAIN
# =========================
def main():
    print("Hardcoded sentence:\n")
    print(SENTENCE)
    print("\nChoose a window size (WS) for co-occurrence (2, 3, or 4).")

    try:
        ws_str = input("Enter WS (2/3/4): ").strip()
    except KeyboardInterrupt:
        print("\nAborted.")
        sys.exit(1)

    if ws_str not in {"2", "3", "4"}:
        print(f"Invalid WS '{ws_str}', falling back to WS=2.")
        ws = 2
    else:
        ws = int(ws_str)

    print(f"\nUsing WS = {ws}.")

    # 1) Co-occurrence WITHOUT pronouns
    lem_drop = preprocess_spacy(
        SENTENCE,
        keep_pronouns=False,
        verbose=True,
        label="COOCC (NO pronouns)"
    )
    G_coocc = build_word_adjacency(lem_drop, window_size=ws)

    # 2) Co-occurrence WITH pronouns
    lem_keep = preprocess_spacy(
        SENTENCE,
        keep_pronouns=True,
        verbose=True,
        label="COOCC+P (WITH pronouns)"
    )
    G_coocc_p = build_word_adjacency(lem_keep, window_size=ws)

    # 3) EmoAtlas forma mentis network (TFMN)
    fmnt = emo.formamentis_network(SENTENCE)
    G_tfmn = nx.Graph()
    for u, v in fmnt.edges:  # fmnt.edges is a list-like of edge tuples
        if u == v:
            continue
        a, b = sorted((str(u), str(v)))
        G_tfmn.add_edge(a, b)

    # Summaries (for console)
    print_graph_summary(f"COOCC (WS={ws}, NO pronouns)", G_coocc)
    print_graph_summary(f"COOCC+P (WS={ws}, WITH pronouns)", G_coocc_p)
    print_graph_summary("EmoAtlas TFMN", G_tfmn)

    # Save PNGs
    # replace the 3 save calls at the end of main()
    save_graph_png (G_coocc, f"coocc_ws{ws}.png", {**STYLE, "edge_color": EDGE_COLOR_MAP["coocc"]})
    save_graph_png (G_coocc_p, f"coocc_pronouns_ws{ws}.png", {**STYLE, "edge_color": EDGE_COLOR_MAP["coocc_p"]})
    save_graph_png (G_tfmn, "emoatlas.png", {**STYLE, "edge_color": EDGE_COLOR_MAP["TFMN"]})


if __name__ == "__main__":
    main()
