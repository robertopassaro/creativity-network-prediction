"""
Purpose
-------
Construct edge-list representations of lexical networks from story texts.

For each story, the script builds:
- One TFMN (Textual Forma Mentis Network) using EmoAtlas
- Six co-occurrence networks:
    * Window sizes: WS2, WS3, WS4
    * Two variants: pronouns dropped / pronouns retained

Each network is saved as a CSV edge list (source, target), one file per
(story × network type).

Pipeline position
-----------------
Input : Data.xlsx (story-level table with a text column, typically 'Story')
Output: edge_lists/<network_type>/<network_type>_<story_id>_edges.csv
"""

import os, csv
import networkx as nx
import spacy
import pandas as pd
from emoatlas import EmoScores
from tqdm import tqdm

# --------------------
# Config
# --------------------
WINDOW_SIZES = [2, 3, 4]
CANDIDATE_COLS = ["Story"]
PRONOUNS = {
    "i","me","my","myself","we","our","ours","ourselves",
    "you","your","yours","yourself","yourselves",
    "he","him","his","himself","she","her","hers","herself",
    "it","its","itself","they","them","their","theirs","themselves"
}

# --------------------
# NLP init
# --------------------
emo = EmoScores(language="english")
nlp = spacy.load("en_core_web_sm", disable=["ner","parser"])
if "sentencizer" not in nlp.pipe_names:
    nlp.add_pipe("sentencizer")


# --------------------
# Helpers
# --------------------
def preprocess_spacy(text: str, keep_pronouns: bool = True):
    # Convert raw text into sentence-level lists of lemmatized tokens.
    doc = nlp(text)
    out = []
    for sent in doc.sents:
        lemmas = []
        for t in sent:
            if not t.is_alpha:
                continue
            if t.is_stop and not (keep_pronouns and t.text.lower() in PRONOUNS):
                continue
            lemmas.append((t.lemma_ or t.text).lower())
        if lemmas:
            out.append(lemmas)
    return out


def build_word_adjacency(lemmas_by_sent, window_size: int):
    # Build an undirected co-occurrence graph from tokenized sentences.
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


def pick_text_column(df: pd.DataFrame) -> str:
    # Determine which column contains the story text. Robust to column renaming.
    for c in CANDIDATE_COLS:
        if c in df.columns:
            return c
    sample = df.head(min(len(df), 50))
    scores = []
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            continue
        vals = sample[c].astype(str).fillna("")
        score = vals.str.len().mean()
        if score > 0:
            scores.append((score, c))
    if not scores:
        raise ValueError("No text-like column found.")
    scores.sort(reverse=True)
    return scores[0][1]


def load_table(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path, engine="openpyxl")
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1")


# --- replace ensure_dirs and writing block ---
FOLDERS = [f"coocc_WS{i}" for i in (2,3,4)] + [f"coocc_p_WS{i}" for i in (2,3,4)] + ["TFMN"]


def ensure_folders(out_root: str):
    for d in FOLDERS:
        os.makedirs(os.path.join(out_root, d), exist_ok=True)


def folder_name_coocc(ws: int, keep_pronouns: bool) -> str:
    return f"coocc_p_WS{ws}" if keep_pronouns else f"coocc_WS{ws}"


def write_edges_csv(path: str, edges):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source","target"])
        w.writerows(edges)


def process_csv_all_ws(csv_path: str, out_root: str = "edge_lists", first_n: int | None = None):
    # It generates all network edge lists for all stories.
    df = load_table(csv_path)
    if df.empty:
        raise ValueError("Input file has no rows.")
    col = pick_text_column(df)

    if isinstance(first_n, int) and first_n > 0:
        df = df.head(first_n)

    stories = df[col].fillna("").astype(str).str.strip()
    stories = [s for s in stories if s]
    if not stories:
        raise ValueError(f"Column '{col}' is empty.")

    ensure_folders(out_root)

    for idx, story in enumerate(tqdm(stories, desc="Processing stories"), 1):
        sid = f"{idx:05d}"

        # TFMN
        fmnt = emo.formamentis_network(story)
        ea_edges = sorted({tuple(sorted(e)) for e in fmnt.edges})
        tfmn_path = os.path.join(out_root, "TFMN", f"TFMN_{sid}_edges.csv")
        write_edges_csv(tfmn_path, ea_edges)

        # Co-occ with and without pronouns for each WS
        lem_keep = preprocess_spacy(story, keep_pronouns=True)   # pronouns kept -> coocc_p
        lem_drop = preprocess_spacy(story, keep_pronouns=False)  # pronouns dropped -> coocc

        for ws in (2, 3, 4):
            # coocc (pronouns dropped)
            Gd = build_word_adjacency(lem_drop, window_size=ws)
            edges_d = sorted({tuple(sorted(e)) for e in Gd.edges()})
            d_co = folder_name_coocc(ws, keep_pronouns=False)
            p_co = os.path.join(out_root, d_co, f"{d_co}_{sid}_edges.csv")
            write_edges_csv(p_co, edges_d)

            # coocc_p (pronouns kept)
            Gk = build_word_adjacency(lem_keep, window_size=ws)
            edges_k = sorted({tuple(sorted(e)) for e in Gk.edges()})
            d_cp = folder_name_coocc(ws, keep_pronouns=True)
            p_cp = os.path.join(out_root, d_cp, f"{d_cp}_{sid}_edges.csv")
            write_edges_csv(p_cp, edges_k)

    print(f"Done. Root folder: {os.path.abspath(out_root)}")


if __name__ == "__main__":
    CSV_PATH = "Data.xlsx"
    process_csv_all_ws(CSV_PATH, out_root="edge_lists", first_n=None)


