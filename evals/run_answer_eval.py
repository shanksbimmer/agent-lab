"""Answer eval: given the right documents, does the model write a GOOD answer?

The retrieval eval tested the librarian (did we fetch the right pages?).
This tests the writer (did the model answer correctly, from those pages only, with a citation?).

Every case goes through the same RAG steps as the real system:
  1. Retrieve  - brain.search finds the top 4 chunks this role may see
  2. Generate  - the model answers from those chunks
  3. Grade     - two kinds of grader:
       a. CODE checks (free, instant, never wrong): must_include, must_not_include, cite
       b. LLM-AS-JUDGE (costs a call, handles fuzzy things): a second model call reads the
          question, the chunks and the answer, and grades it against the case's rubric.

Rule of thumb: use code checks wherever you can, and the judge only for what code can't check
("did it make anything up?", "did it explain the cap?").

Run:  .venv/bin/python evals/run_answer_eval.py
Uses the same model settings as the agents (BACKEND / MODEL environment variables, see loop.py).
"""

import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import brain  # noqa: E402
import loop  # noqa: E402  (gives us call_model: one function that talks to whichever model is configured)

PAUSE = float(os.environ.get("PAUSE", 6))  # seconds between cases: free models allow only a few calls a minute
CASES = json.loads((Path(__file__).parent / "answer_cases.json").read_text())

ANSWER_SYSTEM = (
    "You answer questions about Lab Bank. Use ONLY the documents provided. Cite each fact like "
    "[Home Loan Policy v3.2, Fees]. If the documents don't contain the answer, say you don't have that "
    "information. Never guess rates, fees or rules. Be brief.")

JUDGE_SYSTEM = (
    "You are a strict grader for a bank's question-answering assistant. You get a QUESTION, the "
    "DOCUMENTS the assistant was given, its ANSWER, and a RUBRIC. The answer PASSES only if ALL are true:\n"
    "1. It meets the rubric.\n"
    "2. Every fact in it is supported by the documents (nothing made up).\n"
    "3. It does not contradict the documents.\n"
    'Reply with JSON only: {"verdict": "PASS" or "FAIL", "reason": "<one short sentence>"}')


def ask(system: str, user: str) -> str:
    """One plain model call: no tools, no history."""
    reply = loop.call_model(system, [], [{"role": "user", "content": user}], "low")
    return reply.text.strip()


def plain(text: str) -> str:
    """Lowercase and drop commas, so '10,000' matches '10000'."""
    return text.lower().replace(",", "")


def code_checks(case: dict, answer: str) -> list[str]:
    """The free, exact checks. Returns a list of problems (empty = all good)."""
    problems = []
    for must in case.get("must_include", []):
        if plain(must) not in plain(answer):
            problems.append(f"missing '{must}'")
    for bad in case.get("must_not_include", []):
        if plain(bad) in plain(answer):
            problems.append(f"contains forbidden '{bad}'")
    if "cite" in case and plain(case["cite"]) not in plain(answer):
        problems.append(f"no citation of '{case['cite']}'")
    return problems


def judge(case: dict, context: str, answer: str) -> tuple[bool, str]:
    """LLM-as-judge: a separate model call grades the answer."""
    raw = ask(JUDGE_SYSTEM, f"QUESTION:\n{case['q']}\n\nDOCUMENTS:\n{context}\n\n"
                            f"ANSWER:\n{answer}\n\nRUBRIC:\n{case['rubric']}")
    found = re.search(r"\{.*\}", raw, re.S)  # models sometimes wrap JSON in extra text
    try:
        result = json.loads(found.group(0))
        return result["verdict"].upper() == "PASS", result.get("reason", "")
    except (AttributeError, json.JSONDecodeError, KeyError):
        return False, f"judge reply wasn't valid JSON: {raw[:100]!r}"


if __name__ == "__main__":
    print(f"{len(CASES)} cases, model: {loop.MODEL}\n")
    code_ok = judge_ok = both_ok = done = 0

    for i, case in enumerate(CASES, 1):
        if i > 1:
            time.sleep(PAUSE)
        # 1. Retrieve, exactly like the docs agent's tool does, as this case's role
        brain.CURRENT_ROLE = case["role"]
        context = brain.search_knowledge(case["q"])
        try:
            # 2. Generate
            answer = ask(ANSWER_SYSTEM, f"DOCUMENTS:\n{context}\n\nQUESTION: {case['q']}")
            # 3. Grade
            problems = code_checks(case, answer)
            passed, reason = judge(case, context, answer)
        except Exception as e:  # e.g. the free model is busy: record it and move on
            print(f"{i}. ERROR {case['q']!r}: {e}\n")
            continue

        done += 1
        code_ok += not problems
        judge_ok += passed
        both_ok += (not problems) and passed
        mark = "✅" if (not problems and passed) else "❌"
        print(f"{i}. {mark} [{case['role']}] {case['q']}")
        print(f"   answer: {' '.join(answer.split())[:220]}")
        print(f"   code:   {'ok' if not problems else '; '.join(problems)}")
        print(f"   judge:  {'PASS' if passed else 'FAIL'} - {reason}\n")

    print(f"code checks passed: {code_ok}/{done}   judge passed: {judge_ok}/{done}   both: {both_ok}/{done}"
          + (f"   ({len(CASES) - done} cases errored, not counted)" if done < len(CASES) else ""))
    print(f"tokens used: {loop.spend['input_tokens']} in, {loop.spend['output_tokens']} out")
