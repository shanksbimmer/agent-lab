"""Retrieval eval: does the brain find the right section, and never leak what it shouldn't?

Each case in retrieval_cases.json is one of:
  "expect": [file, section]  -> the right answer should be found
  "forbid": [file, ...]      -> these files must NEVER appear for this role (leaks, outdated policies)

Run:  .venv/bin/python evals/run_retrieval_eval.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))  # so we can import brain.py
import brain  # noqa: E402

K = 4  # the docs agent sees the top 4 results
CASES = json.loads((Path(__file__).parent / "retrieval_cases.json").read_text())


def run(mode: str) -> dict:
    hit1 = hit4 = finding = leaks = 0
    misses = []
    for case in CASES:
        results = brain.search(case["q"], case["role"], k=K, mode=mode)
        found = [(c["file"], c["section"]) for c in results]

        if "expect" in case:  # a "finding" case
            finding += 1
            want = tuple(case["expect"])
            hit1 += bool(found) and found[0] == want   # right answer in 1st place
            hit4 += want in found                       # right answer anywhere in the top 4
            if want not in found:
                misses.append(f"{case['q']!r} ({case['role']})")

        for bad in case.get("forbid", []):  # a leak or freshness case
            if any(f == bad for f, _ in found):
                leaks += 1
                misses.append(f"LEAK: {case['q']!r} ({case['role']}) returned {bad}")

    return {"hit@1": hit1 / finding, "hit@4": hit4 / finding, "leaks": leaks, "misses": misses}


if __name__ == "__main__":
    print(f"{len(CASES)} cases, top {K} results\n")
    print(f"{'mode':8}  {'hit@1':>6}  {'hit@4':>6}  {'leaks':>5}")
    reports = {m: run(m) for m in ("keyword", "vector", "hybrid")}
    for mode, r in reports.items():
        print(f"{mode:8}  {r['hit@1']:6.0%}  {r['hit@4']:6.0%}  {r['leaks']:5}")
    for mode, r in reports.items():
        if r["misses"]:
            print(f"\n{mode} missed:")
            for m in r["misses"]:
                print("  -", m)
