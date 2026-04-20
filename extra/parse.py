# 1. Install once (from terminal, not inside Python):
#    pip install spacy
#    python -m spacy download en_core_web_sm

import spacy

# Load English model
nlp = spacy.load("en_core_web_sm")

# Sentence you want to parse
sentence = "She said: 'I don't think they can detect I was nervous.'"

doc = nlp(sentence)

print("\nTOKENS + PARSE INFO")
print("{:>2} {:>10} {:>10} {:>8} {:>10} {:>10}".format(
    "id", "token", "lemma", "POS", "dep", "head"
))
print("-" * 60)

for i, token in enumerate(doc):
    print("{:>2} {:>10} {:>10} {:>8} {:>10} {:>10}".format(
        i,
        token.text,
        token.lemma_,
        token.pos_,
        token.dep_,
        token.head.text
    ))

# If you also want the edges as (head, dependent, relation) triples:
edges = []
for token in doc:
    if token.dep_ != "ROOT":
        edges.append((token.head.i, token.i, token.dep_))

print("\nEDGES (head_id, dep_id, dep_label)")
for h, d, rel in edges:
    print(f"{h:>2} -> {d:>2}  {rel}")
