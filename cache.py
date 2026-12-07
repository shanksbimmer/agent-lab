"""Answer cache: if a question has (nearly) been answered before, reuse the answer instead of paying
for another model call.

It's a SEMANTIC cache: questions are matched by meaning (embeddings, the same model as brain.py),
so "home loan rate?" can reuse the answer to "what's the home loan interest rate?".

Three rules keep it safe for a bank:
  1. Per role   - a manager's cached answer is NEVER given to a customer.
  2. Freshness  - every entry is stamped with a fingerprint of the knowledge documents. Change any
                  document and every old answer stops matching, so nothing stale is served.
                  Entries also expire after MAX_AGE_HOURS.
  3. Strict match - only reuse when the meaning is very close (THRESHOLD). Too loose and
                  "rate for salaried" could get the answer to "rate for self-employed".

Only the docs specialist is cached. Answers about live things ("is the VPN up?") must never be.
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

import brain

CACHE_FILE = Path(__file__).parent / "cache.json"
THRESHOLD = 0.95      # how similar (cosine) two questions must be to share an answer; tuned in demos/cache_demo.py
MAX_AGE_HOURS = 24


def knowledge_fingerprint() -> str:
    """A short hash of every knowledge document and the approvals register. Any edit, approval or
    revocation changes it, so an answer from a since-revoked document is never served from cache."""
    h = hashlib.sha256()
    for path in sorted(brain.KNOWLEDGE.glob("*.md")):
        h.update(path.name.encode() + path.read_bytes())
    if brain.REGISTER.exists():
        h.update(brain.REGISTER.read_bytes())
    return h.hexdigest()[:12]


def _embed(text: str) -> np.ndarray:
    vec = np.array(next(iter(brain._embedder().query_embed([text]))))
    return vec / np.linalg.norm(vec)


def _load() -> list[dict]:
    return json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else []


def lookup(question: str, role: str) -> tuple[str | None, float]:
    """Return (cached answer, similarity) if a close-enough, fresh, same-role entry exists."""
    fingerprint, now = knowledge_fingerprint(), time.time()
    q = _embed(question)
    best, best_sim = None, 0.0
    for entry in _load():
        if entry["role"] != role:                            # rule 1: never cross roles
            continue
        if entry["fingerprint"] != fingerprint:              # rule 2: documents changed since
            continue
        if now - entry["time"] > MAX_AGE_HOURS * 3600:       # rule 2: too old
            continue
        sim = float(np.array(entry["vector"]) @ q)
        if sim > best_sim:
            best, best_sim = entry, sim
    if best and best_sim >= THRESHOLD:                       # rule 3: strict match only
        return best["answer"], best_sim
    return None, best_sim


def store(question: str, role: str, answer: str) -> None:
    if answer.startswith("("):  # loop.py's "(Stopped...)" / "(cut off)" messages: don't keep failures
        return
    fingerprint = knowledge_fingerprint()
    # Drop entries that can never match again (old documents or expired), then add the new one.
    entries = [e for e in _load() if e["fingerprint"] == fingerprint
               and time.time() - e["time"] <= MAX_AGE_HOURS * 3600]
    entries.append({"question": question, "role": role, "answer": answer, "time": time.time(),
                    "fingerprint": fingerprint, "vector": _embed(question).round(5).tolist()})
    CACHE_FILE.write_text(json.dumps(entries))


def clear() -> None:
    CACHE_FILE.unlink(missing_ok=True)
