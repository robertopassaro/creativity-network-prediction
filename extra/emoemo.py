import networkx as nx

def build_cooccurrence_ws2(lemmas_by_sent):
    """
    Build an undirected co-occurrence graph with window size WS=2:
    connect each token to the next token within each sentence.
    """
    G = nx.Graph()
    for sent in lemmas_by_sent:
        # nodes
        for w in sent:
            G.add_node(w)

        # edges (WS=2 => only adjacent pairs: i -> i+1)
        for i in range(len(sent)):
            for j in range(i + 1, min(i + 2, len(sent))):
                a, b = sent[i], sent[j]
                if a != b:
                    G.add_edge(a, b)
    return G


def simple_preprocess(text):
    """
    Minimal fallback tokenizer/lemmatizer (no external deps):
    - lowercase
    - keep alphabetic tokens only
    - no real lemmatization (token itself is used as "lemma")
    If you want proper lemmas, use the spaCy version below.
    """
    import re
    sents = re.split(r"[.!?]+", text)
    lemmas_by_sent = []
    for s in sents:
        tokens = re.findall(r"[A-Za-z]+", s.lower())
        if tokens:
            lemmas_by_sent.append(tokens)
    return lemmas_by_sent


def spacy_preprocess(text, model="en_core_web_sm"):
    """
    Proper preprocessing with spaCy:
    - sentence segmentation
    - lemma extraction
    - keep alphabetic, drop stop words
    """
    import spacy
    nlp = spacy.load(model, disable=["ner", "parser"])
    nlp.add_pipe("sentencizer", first=True)

    doc = nlp(text)
    lemmas_by_sent = []
    for sent in doc.sents:
        lemmas = [
            t.lemma_.lower()
            for t in sent
            if t.is_alpha and not t.is_stop
        ]
        if lemmas:
            lemmas_by_sent.append(lemmas)
    return lemmas_by_sent


if __name__ == "__main__":
    text = "I don't think they can detect I was nervous. They probably can."
    # Choose ONE:
    # lemmas_by_sent = simple_preprocess(text)
    lemmas_by_sent = spacy_preprocess(text)  # requires: pip install spacy && python -m spacy download en_core_web_sm

    print("Lemmas by sentence:")
    for i, sent in enumerate(lemmas_by_sent, 1):
        print(f"  S{i}:", sent)

    G = build_cooccurrence_ws2(lemmas_by_sent)

    print("\nNodes:")
    print(sorted(G.nodes()))

    print("\nEdges (u, v):")
    print(sorted(tuple(sorted(e)) for e in G.edges()))

    print("\nBasic stats:")
    print("  n_nodes:", G.number_of_nodes())
    print("  n_edges:", G.number_of_edges())
