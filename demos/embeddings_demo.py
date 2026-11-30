"""What is an embedding? A demo you can run and change.

An embedding model turns text into a list of numbers (a vector) that captures its MEANING.
Texts with similar meaning get similar vectors, even when they share no words.

Run:  .venv/bin/python demos/embeddings_demo.py
"""

import math

from fastembed import TextEmbedding

# A small, free, open-source model that runs on the CPU (downloaded once, ~130 MB).
model = TextEmbedding("BAAI/bge-small-en-v1.5")

texts = [
    "mortgage",
    "home loan interest rate",
    "housing finance",
    "savings account fees",
    "suspicious transaction",
    "fraud",
    "banking",
    "borrow",
    "pizza recipe",
]

vectors = list(model.embed(texts))

# 1. What does an embedding look like?
v = vectors[0]
print(f"'{texts[0]}' becomes {len(v)} numbers. The first 8:")
print("  ", [round(float(x), 3) for x in v[:8]], "...\n")


def similarity(a, b) -> float:
    """Cosine similarity: 1.0 = same meaning, around 0 = unrelated."""
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


# 2. How close is each text to 'mortgage'?
print("How close in MEANING to 'mortgage'?")
for text, vec in sorted(zip(texts, vectors), key=lambda p: -similarity(vectors[0], p[1])):
    score = similarity(vectors[0], vec)
    print(f"  {score:.2f}  {'█' * int(score * 30):<30}  {text}")
