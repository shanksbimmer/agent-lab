"""The central brain: a searchable, permission-aware knowledge base (the "R" in RAG).

RAG = Retrieval-Augmented Generation:
  1. Retrieve  - search the bank's documents for the pieces relevant to a question
  2. Augment   - give those pieces to the model as context
  3. Generate  - the model answers from them, with citations

Version 2 uses HYBRID search, two searches merged into one ranking:
  - keyword search (BM25): exact words. Great for names, codes and numbers like "IRD" or "v3.2".
  - vector search (embeddings): meaning. Finds "home loan" when you ask about a "mortgage".
They're merged with Reciprocal Rank Fusion (RRF), the same method Azure AI Search uses.
"""

import math
import re
from pathlib import Path

import numpy as np

KNOWLEDGE = Path(__file__).parent / "knowledge"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # small open-source embedding model, runs on the CPU
MODEL_CACHE = Path.home() / ".cache" / "fastembed"  # download the model once, keep it across reboots

# Who may see what. A user sees a document if their level >= the document's level.
ROLE_LEVEL = {"customer": 0, "staff": 1, "manager": 2}
ACCESS_LEVEL = {"public": 0, "staff": 1, "manager": 2}

# Set by the harness (orchestrator.py) from who is logged in, never by the model.
CURRENT_ROLE = "customer"

STOPWORDS = set("a an the is are was of to for and or in on at by with what how do does i my me "
                "can you your it this that be from as".split())


# ---------- ingestion: run once at startup ----------

def _words(text: str) -> list[str]:
    """Lowercase, split into words, drop filler words, and crudely turn plurals into singulars."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if w.endswith("s") and len(w) > 3 else w for w in words if w not in STOPWORDS]


def _parse(path: Path) -> tuple[dict, str]:
    """Split a document into its metadata header (between the --- lines) and its body."""
    _, header, body = path.read_text().split("---", 2)
    meta = dict(line.split(":", 1) for line in header.strip().splitlines())
    return {k.strip(): v.strip() for k, v in meta.items()}, body


def load() -> list[dict]:
    """Read every document and cut it into chunks, one per '## ' section."""
    chunks = []
    for path in sorted(KNOWLEDGE.glob("*.md")):
        meta, body = _parse(path)
        for section in re.split(r"^## ", body, flags=re.M)[1:]:
            heading, _, text = section.partition("\n")
            full = f"{meta['title']}. {heading.strip()}. {text.strip()}"
            chunks.append({**meta, "file": path.name, "section": heading.strip(), "text": text.strip(),
                           "words": _words(full), "full": full})
    return chunks


def _stamp() -> tuple:
    """Each document's name and last-modified time. If this changes, a document was edited."""
    return tuple(sorted((p.name, p.stat().st_mtime_ns) for p in KNOWLEDGE.glob("*.md")))


CHUNKS = load()
_loaded_stamp = _stamp()
_model = None  # the embedding model, loaded the first time it's needed (takes a second or two)


def _embed_chunks() -> None:
    """Embed every chunk ONCE. Searching later only needs to embed the question."""
    vectors = np.array(list(_model.passage_embed([c["full"] for c in CHUNKS])))
    for chunk, vec in zip(CHUNKS, vectors):
        chunk["vector"] = vec / np.linalg.norm(vec)  # unit length, so a dot product = cosine


def _embedder():
    global _model
    if _model is None:
        from fastembed import TextEmbedding
        _model = TextEmbedding(EMBED_MODEL, cache_dir=str(MODEL_CACHE))
        _embed_chunks()
    return _model


def refresh() -> None:
    """Re-read the documents if any changed since we loaded them. A long-running process
    (like the MCP server inside Cursor) would otherwise keep serving the old versions."""
    global CHUNKS, _loaded_stamp
    stamp = _stamp()
    if stamp != _loaded_stamp:
        CHUNKS, _loaded_stamp = load(), stamp
        if _model is not None:
            _embed_chunks()


# ---------- the two searches ----------

def keyword_rank(query: str, chunks: list[dict]) -> list[dict]:
    """BM25: rare words that appear often in a short chunk score highest. Unmatched chunks are dropped."""
    n = len(chunks)
    avg_len = sum(len(c["words"]) for c in chunks) / n
    scored = []
    for c in chunks:
        score = 0.0
        for term in set(_words(query)):
            df = sum(term in other["words"] for other in chunks)  # how many chunks have the word
            if df == 0:
                continue
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1)  # rare words matter more
            tf = c["words"].count(term)  # how often it appears in this chunk
            score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(c["words"]) / avg_len))
        if score > 0:
            scored.append((score, c))
    return [c for _, c in sorted(scored, key=lambda p: p[0], reverse=True)]


def vector_rank(query: str, chunks: list[dict]) -> list[dict]:
    """Embeddings: rank every chunk by how close its meaning is to the question."""
    q = np.array(next(iter(_embedder().query_embed([query]))))
    q = q / np.linalg.norm(q)
    return sorted(chunks, key=lambda c: float(c["vector"] @ q), reverse=True)


# ---------- hybrid: merge the two rankings ----------

def search(query: str, role: str, k: int = 4, mode: str = "hybrid") -> list[dict]:
    """Return the k best chunks this role may see. mode: 'keyword', 'vector' or 'hybrid'."""
    refresh()  # pick up edited documents first
    # 1. Filter BEFORE searching: the model must never see what the user may not see.
    allowed = [c for c in CHUNKS
               if c["status"] == "current" and ACCESS_LEVEL[c["access"]] <= ROLE_LEVEL[role]]
    if not allowed:
        return []
    if mode == "keyword":
        return keyword_rank(query, allowed)[:k]
    if mode == "vector":
        return vector_rank(query, allowed)[:k]

    # 2. Reciprocal Rank Fusion: each search gives a chunk 1/(60 + its rank) points; add them up.
    #    Uses positions, not raw scores, because BM25 and cosine scores are on different scales.
    points: dict[int, float] = {}
    for ranking in (keyword_rank(query, allowed), vector_rank(query, allowed)):
        for rank, c in enumerate(ranking, start=1):
            points[id(c)] = points.get(id(c), 0.0) + 1 / (60 + rank)
    by_id = {id(c): c for c in allowed}
    best = sorted(points, key=points.get, reverse=True)[:k]
    return [by_id[i] for i in best]


def search_knowledge(query: str) -> str:
    """The tool the docs agent calls. Formats results with a citation for each one."""
    results = search(query, CURRENT_ROLE)
    if not results:
        return "No matching documents found."
    return "\n\n".join(f"[{c['title']} v{c['version']}, section: {c['section']}]\n{c['text']}"
                       for c in results)
