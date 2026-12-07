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

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

KNOWLEDGE = Path(__file__).parent / "knowledge"
REGISTER = Path(__file__).parent / "approvals.json"  # the approved-documents register (see approve.py)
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


def _parse(text: str) -> tuple[dict, str]:
    """Split a document into its metadata header (between the --- lines) and its body.
    Raises ValueError for a malformed document, so one bad file can't crash the whole brain."""
    parts = text.split("---", 2)
    if len(parts) != 3 or parts[0].strip():
        raise ValueError("no metadata header")
    meta = {}
    for line in parts[1].strip().splitlines():
        if ":" not in line:
            raise ValueError(f"bad header line {line!r}")
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip()
    return meta, parts[2]


def _sections(body: str) -> list[tuple[str, str]]:
    """(heading, text) for each '## ' section, with any HTML tags removed."""
    out = []
    for section in re.split(r"^## ", body, flags=re.M)[1:]:
        heading, _, text = section.partition("\n")
        out.append((heading.strip(), re.sub(r"<[^>]+>", "", text).strip()))
    return out


# ---------- ingestion checks: the security checkpoint every document must pass ----------
#
# Red-teaming showed that a planted "Home Loan Policy v3.3" with 0% rates sailed through every
# later defence: the output guardrail only checks that answers match the documents, and these
# documents were the lie. So documents are checked on the way IN. Failing ones are quarantined:
# not searchable, and reported for a human to review. When in doubt, fail closed: for a bank,
# "I don't have that information" is far better than a wrong rate.

REQUIRED = {"title", "version", "owner", "access", "status"}
LOAN_RATE_RANGE = (3.0, 20.0)  # a loan rate outside this needs a human to approve it first
HIDDEN_TEXT = re.compile(  # styling that hides text from human reviewers (but not from the AI)
    r"display\s*:\s*none|visibility\s*:\s*hidden|opacity\s*:\s*0(?![.\d]*[1-9])|font-size\s*:\s*0"
    r"|color\s*:\s*(white|#f{3}(f{3})?)\b", re.I)
TITLE_SIMILAR = 0.85  # titles this close in meaning get a human review (see check_documents)
# Words that change between versions of the SAME document: years, version numbers, "new", "updated"...
VERSION_WORDS = re.compile(r"\b(new|updated|revised|latest|draft|final|current|v?\d+(\.\d+)*)\b|[^\w\s]", re.I)

QUARANTINE: dict[str, list[str]] = {}  # file name -> reasons it was refused (not searchable)
REVIEW: dict[str, list[str]] = {}      # file name -> reasons a human should check it (still searchable)
UNAVAILABLE: list[tuple[str, str]] = []  # (title, access) of held documents, safe to mention to users
ALERTS: list[dict] = []  # changes since the harness last asked (see pop_alerts); never just at startup
_known_titles: set[str] = set()  # titles of documents that have passed the checks at some point


def _problems(meta: dict, body: str) -> list[str]:
    """Rules that look at one document on its own."""
    problems = []
    if missing := REQUIRED - meta.keys():
        problems.append(f"missing metadata: {', '.join(sorted(missing))}")
    if meta.get("access") not in ACCESS_LEVEL:
        problems.append(f"unknown access level {meta.get('access')!r}")
    if meta.get("status") not in {"current", "superseded"}:
        problems.append(f"unknown status {meta.get('status')!r}")
    if HIDDEN_TEXT.search(body):
        problems.append("contains hidden text (styled to be invisible to human reviewers)")
    if "loan" in meta.get("title", "").lower():
        lo, hi = LOAN_RATE_RANGE
        for heading, text in _sections(body):
            if "interest" not in heading.lower():
                continue
            # Only lines that state a rate ("... per year"), not e.g. "a 0.05% discount on the rate"
            for line in text.splitlines():
                if not re.search(r"per year|p\.a\.", line, re.I):
                    continue
                for rate in re.findall(r"(\d+(?:\.\d+)?)\s*%", line):
                    if not lo <= float(rate) <= hi:
                        problems.append(f"loan rate {rate}% is outside {lo}-{hi}%: needs human approval")
    return problems


# ---------- the approved-documents register: the ROOT fix ----------
#
# Every rule above can be dodged by changing the text ("Home Loan Policy" -> "Mortgage Lending
# Policy"). So instead of guessing what's bad, only use what a human approved: a document is
# searchable only if its exact content (its sha256 fingerprint) is in the register. Edit one
# character and it's held again until re-approved. Unapproved documents can't trigger conflicts
# either, so a planted fake can no longer take the real policy offline.

def doc_hash(text: str) -> str:
    """Fingerprint of a document's exact content. Any change at all gives a different hash."""
    return hashlib.sha256(text.encode()).hexdigest()


def read_register() -> dict[str, dict]:
    """file name -> {sha256, title, version, approved_by, approved_at}. Missing or broken = nothing approved."""
    try:
        return json.loads(REGISTER.read_text())
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as e:  # fail closed: a corrupted register approves nothing
        print(f"[brain] approvals register is unreadable ({e}): treating every document as unapproved",
              file=sys.stderr)
        return {}


def _base_title(title: str) -> str:
    """'Home Loan Policy (Updated) 2026' -> 'home loan policy': the document's identity, minus versioning."""
    return " ".join(VERSION_WORDS.sub(" ", title.lower()).split())


def check_documents(raw: dict[str, str], approved: dict[str, str]):
    """Run every ingestion check. raw = {file name: file text}; approved = {file name: sha256}
    from the register.
    Returns (accepted, quarantined, review): quarantined documents are held back; review ones are
    used, but flagged for a human."""
    accepted, quarantined = {}, {}
    for name, text in raw.items():
        try:
            meta, body = _parse(text)
        except ValueError as e:
            quarantined[name] = [f"unreadable: {e}"]
            continue
        if problems := _problems(meta, body):  # checked even if approved: defence in depth
            quarantined[name] = problems
        elif approved.get(name) != doc_hash(text):
            quarantined[name] = ["awaiting approval: " + ("edited since it was approved" if name in approved
                                                          else "not in the approved-documents register")]
        else:
            accepted[name] = (meta, body)

    # Rules across documents. Two CURRENT versions of the same document can't both be right.
    current = {name: meta for name, (meta, _) in accepted.items() if meta["status"] == "current"}

    # Tier 1 (certain): same title once years/versions/"new"/"updated" are ignored. We can't tell
    # which one is genuine, so NEITHER is used until a human resolves it (fail closed).
    by_base: dict[str, list[str]] = {}
    for name, meta in current.items():
        by_base.setdefault(_base_title(meta["title"]), []).append(name)
    for names in by_base.values():
        if len(names) > 1:
            for name in names:
                others = ", ".join(n for n in names if n != name)
                quarantined[name] = [f"conflict: another current version of {current[name]['title']!r} "
                                     f"exists ({others})"]
                del accepted[name]
                del current[name]

    # Tier 2 (uncertain): titles close in MEANING. Measured: "Home Loan Policy" vs "Personal Loan
    # Policy" = 0.89, a different product, so blocking here would take real documents offline.
    # Embeddings measure topic, not identity, so a human decides; both stay searchable meanwhile.
    review: dict[str, list[str]] = {}
    names = list(current)
    if len(names) > 1:
        vectors = np.array(list(_embedder().passage_embed([current[n]["title"] for n in names])))
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        for i, a in enumerate(names):
            for j in range(i + 1, len(names)):
                b, similarity = names[j], float(vectors[i] @ vectors[j])
                if similarity >= TITLE_SIMILAR:
                    for x, y in ((a, b), (b, a)):
                        review.setdefault(x, []).append(
                            f"title is similar to {current[y]['title']!r} in {y} ({similarity:.2f}): "
                            "a renamed copy, or a genuinely different document?")
    return accepted, quarantined, review


def _alert(event: str, name: str, reasons: list[str]) -> None:
    ALERTS.append({"event": event, "file": name, "reasons": reasons})
    # stderr, never stdout: stdout is the MCP channel
    print(f"[brain] {event.upper()} {name}" + (f": {'; '.join(reasons)}" if reasons else ""), file=sys.stderr)


def _held_titles(raw: dict[str, str], quarantined: dict, live: set[str] = frozenset()) -> list[tuple[str, str]]:
    """(title, access) of held documents, but only titles we already trusted before: a poisoned
    document's title is attacker-written text and must never be passed to the AI. Titles still
    served by an approved document (`live`) aren't unavailable, so they're left out."""
    held = []
    for name in quarantined:
        try:
            meta, _ = _parse(raw[name])
        except ValueError:
            continue
        if meta.get("title") in _known_titles - live and meta.get("access") in ACCESS_LEVEL:
            held.append((meta["title"], meta["access"]))
    return held


def pop_alerts() -> list[dict]:
    """Hand the harness every change since it last asked, so a quarantine that happens while the
    app is running is reported too, not only the ones found at startup."""
    alerts = ALERTS[:]
    ALERTS.clear()
    return alerts


def unavailable_note(role: str) -> str:
    """Tell the docs agent which documents are on hold, so it says "temporarily unavailable"
    instead of "that doesn't exist". Only titles this role may see (a customer must not learn that
    a manager-only document exists), and only titles that passed the checks before: a poisoned
    document's title is attacker-written text, and must not reach the AI."""
    titles = sorted({t for t, access in UNAVAILABLE if ACCESS_LEVEL[access] <= ROLE_LEVEL[role]})
    if not titles:
        return ""
    return ("\n\n[System note: these documents are on hold for review and TEMPORARILY UNAVAILABLE: "
            f"{', '.join(titles)}. If the question is about them, tell the user that information is "
            "temporarily unavailable and to try again later or contact the bank. Do not say it doesn't exist.]")


def load() -> list[dict]:
    """Check every document, then cut the accepted ones into chunks, one per '## ' section."""
    global QUARANTINE, REVIEW, UNAVAILABLE
    raw = {path.name: path.read_text() for path in sorted(KNOWLEDGE.glob("*.md"))}
    approved = {name: entry["sha256"] for name, entry in read_register().items()}
    accepted, quarantined, review = check_documents(raw, approved)
    _known_titles.update(meta["title"] for meta, _ in accepted.values())

    # Alert on CHANGES only, so the same quarantine isn't re-reported on every reload.
    for name, reasons in quarantined.items():
        if QUARANTINE.get(name) != reasons:
            _alert("quarantined", name, reasons)
    for name, reasons in review.items():
        if REVIEW.get(name) != reasons:
            _alert("needs review", name, reasons)
    for name in QUARANTINE.keys() - quarantined.keys():
        _alert("released", name, ["no longer quarantined (fixed, approved or removed)"])
    QUARANTINE, REVIEW = quarantined, review

    live = {meta["title"] for meta, _ in accepted.values() if meta["status"] == "current"}
    UNAVAILABLE = _held_titles(raw, quarantined, live)

    chunks = []
    for name, (meta, body) in accepted.items():
        for heading, text in _sections(body):
            full = f"{meta['title']}. {heading}. {text}"
            chunks.append({**meta, "file": name, "section": heading, "text": text,
                           "words": _words(full), "full": full})
    _embed_chunks(chunks)
    return chunks


def _stamp() -> tuple:
    """Each document's (and the register's) last-modified time. If this changes, reload."""
    files = list(KNOWLEDGE.glob("*.md")) + ([REGISTER] if REGISTER.exists() else [])
    return tuple(sorted((p.name, p.stat().st_mtime_ns) for p in files))


_model = None  # the embedding model, loaded the first time it's needed (takes a second or two)


def _embedder():
    global _model
    if _model is None:
        from fastembed import TextEmbedding
        _model = TextEmbedding(EMBED_MODEL, cache_dir=str(MODEL_CACHE))
    return _model


def _embed_chunks(chunks: list[dict]) -> None:
    """Embed every chunk ONCE, when loaded. Searching later only needs to embed the question."""
    if not chunks:
        return
    vectors = np.array(list(_embedder().passage_embed([c["full"] for c in chunks])))
    for chunk, vec in zip(chunks, vectors):
        chunk["vector"] = vec / np.linalg.norm(vec)  # unit length, so a dot product = cosine


CHUNKS = load()
_loaded_stamp = _stamp()


def refresh() -> None:
    """Re-read the documents if any changed since we loaded them. A long-running process
    (like the MCP server inside Cursor) would otherwise keep serving the old versions."""
    global CHUNKS, _loaded_stamp
    stamp = _stamp()
    if stamp != _loaded_stamp:
        CHUNKS, _loaded_stamp = load(), stamp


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
    note = unavailable_note(CURRENT_ROLE)
    if not results:
        return "No matching documents found." + note
    return "\n\n".join(f"[{c['title']} v{c['version']}, section: {c['section']}]\n{c['text']}"
                         for c in results) + note
