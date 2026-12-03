"""See how the answer cache decides, without calling any AI model.

Run:  .venv/bin/python demos/cache_demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import cache  # noqa: E402

# 1. How similar do questions look to the embedding model?
saved = "What is the home loan interest rate?"
print(f'Cached question: "{saved}"   (cache reuses an answer at >= {cache.THRESHOLD})\n')
for q, same_answer in [
    ("what's the home loan interest rate", True),
    ("What is the mortgage interest rate?", True),
    ("home loan rate?", True),
    ("What is the home loan interest rate for salaried customers?", False),
    ("What is the car loan interest rate?", False),
    ("What is the savings account interest rate?", False),
]:
    sim = float(cache._embed(q) @ cache._embed(saved))
    reuse = sim >= cache.THRESHOLD
    verdict = "ok" if reuse == same_answer else ("WRONG ANSWER SERVED" if reuse else "missed saving")
    print(f"  {sim:.3f}  {'REUSE' if reuse else 'ask AI':6}  {verdict:20} {q}")

# 2. The safety rules, using a temporary cache file
cache.CACHE_FILE = Path(__file__).parent / "_demo_cache.json"
cache.clear()
cache.store(saved, "manager", "8.50% salaried, 8.90% self-employed [Home Loan Policy v3.2, Interest rates]")
print("\nStored one answer for role=manager.")
print("  same question, manager  ->", "HIT" if cache.lookup(saved, "manager")[0] else "miss")
print("  same question, customer ->", "HIT" if cache.lookup(saved, "customer")[0] else "miss (rule 1: per role)")
real = cache.knowledge_fingerprint
cache.knowledge_fingerprint = lambda: "docs-edited"  # pretend someone updated a policy document
print("  after a document edit   ->", "HIT" if cache.lookup(saved, "manager")[0] else "miss (rule 2: fresh docs only)")
cache.knowledge_fingerprint = real
cache.clear()
