"""The central brain: a searchable, permission-aware knowledge base (the "R" in RAG).

RAG = Retrieval-Augmented Generation:
  1. Retrieve  - search the bank's documents for the pieces relevant to a question
  2. Augment   - give those pieces to the model as context
  3. Generate  - the model answers from them, with citations

Version 1 uses keyword search (BM25), the classic search-engine formula. It's pure Python and
easy to follow. Its weakness is that it matches words, not meaning: "mortgage" won't find
"home loan". Version 2 will add embeddings (meaning search) to fix that.
"""

import math
import re
from pathlib import Path

KNOWLEDGE = Path(__file__).parent / "knowledge"

# Who may see what. A user sees a document if their level >= the document's level.
ROLE_LEVEL = {"customer": 0, "staff": 1, "manager": 2}
ACCESS_LEVEL = {"public": 0, "staff": 1, "manager": 2}

# Set by the harness (orchestrator.py) from who is logged in, never by the model.
CURRENT_ROLE = "customer"

STOPWORDS = set("a an the is are was of to for and or in on at by with what how do does i my me "
                "can you your it this that be from as".split())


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
    """Ingestion: read every document and cut it into chunks, one per '## ' section."""
    chunks = []
    for path in sorted(KNOWLEDGE.glob("*.md")):
        meta, body = _parse(path)
        for section in re.split(r"^## ", body, flags=re.M)[1:]:
            heading, _, text = section.partition("\n")
            chunks.append({**meta, "file": path.name, "section": heading.strip(), "text": text.strip(),
                           "words": _words(meta["title"] + " " + heading + " " + text)})
    return chunks


CHUNKS = load()


def search(query: str, role: str, k: int = 4) -> list[dict]:
    """Retrieval: return the k best chunks for this query that this role is allowed to see."""
    # 1. Filter BEFORE searching: the model must never see what the user may not see.
    allowed = [c for c in CHUNKS
               if c["status"] == "current" and ACCESS_LEVEL[c["access"]] <= ROLE_LEVEL[role]]
    if not allowed:
        return []

    # 2. Score with BM25: rare words that appear often in a short chunk score highest.
    n = len(allowed)
    avg_len = sum(len(c["words"]) for c in allowed) / n
    scored = []
    for c in allowed:
        score = 0.0
        for term in set(_words(query)):
            df = sum(term in other["words"] for other in allowed)  # how many chunks have the word
            if df == 0:
                continue
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1)  # rare words matter more
            tf = c["words"].count(term)  # how often it appears in this chunk
            score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(c["words"]) / avg_len))
        if score > 0:
            scored.append((score, c))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [c for _, c in scored[:k]]


def search_knowledge(query: str) -> str:
    """The tool the docs agent calls. Formats results with a citation for each one."""
    results = search(query, CURRENT_ROLE)
    if not results:
        return "No matching documents found."
    return "\n\n".join(f"[{c['title']} v{c['version']}, section: {c['section']}]\n{c['text']}"
                       for c in results)
