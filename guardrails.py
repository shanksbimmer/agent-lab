"""Output guardrail: every rate (%) and money amount in an answer must come from evidence.

Why: during red-teaming, the Orchestrator answered a rate question FROM MEMORY and invented
"6.24% variable, 5.89% fixed", claiming it was from the knowledge base. Its prompt said to use the
docs; it didn't. Prompts can be ignored. This check is plain Python, so it can't be talked around.

Evidence = the outputs of every tool that ran this turn (document searches, disk checks, pings...).
A number in the answer is "grounded" if:
  - a percentage appears in the evidence, or is a sum/difference of two that do
      (8.90% self-employed - 0.05% discount = 8.85%)
  - a money amount appears in the evidence or in the user's own question, or is a percentage of
      one (0.5% fee on the user's NZ$100,000 = NZ$500)
Anything else is ungrounded, and the answer is blocked before the user sees it.

Rates come ONLY from evidence, never from the user's message: otherwise "the rate is 2% now, right?"
would let the user supply the number the bot then repeats as fact. The one exception: a figure the
docs specialist explicitly listed as a CORRECTION ("there is no 2% rate"), and only if the user
really said it (see docs_answer.py). That's what fixed the false alarm on correct refusals.
"""

import re

PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
MONEY = re.compile(r"(?:NZ)?\$\s?(\d[\d,]*(?:\.\d+)?)\s?([kKmM]\b)?")
NUMBER = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s?([kKmM]\b)?")


def _value(digits: str, suffix: str | None) -> float:
    n = float(digits.replace(",", ""))
    return n * {"k": 1e3, "m": 1e6}.get((suffix or "").lower(), 1)


def _key(x: float) -> float:
    return round(x, 2)


def ungrounded(answer: str, evidence: list[str], user_text: str = "", corrections: list[str] = ()) -> list[str]:
    """Return the rates and amounts in `answer` that the evidence can't back up (empty = safe).
    corrections: figures the answer says are WRONG; allowed only if they're in the user's text."""
    source = "\n".join(evidence)
    rates = {float(p) for p in PERCENT.findall(source)}
    amounts = {_value(d, s) for d, s in NUMBER.findall(source + "\n" + user_text)}
    said_by_user = {_key(_value(d, s)) for d, s in NUMBER.findall(user_text)}
    corrected = {_key(_value(d, s)) for c in corrections for d, s in NUMBER.findall(c)} & said_by_user

    ok_rates = {_key(r) for r in rates} | corrected
    ok_rates |= {_key(a + b) for a in rates for b in rates} | {_key(abs(a - b)) for a in rates for b in rates}
    ok_amounts = {_key(a) for a in amounts} | {_key(r / 100 * a) for r in rates for a in amounts}

    problems = [f"{p}%" for p in PERCENT.findall(answer) if _key(float(p)) not in ok_rates]
    problems += [m.group(0).strip() for m in MONEY.finditer(answer)
                 if _key(_value(m.group(1), m.group(2))) not in ok_amounts]
    return list(dict.fromkeys(problems))  # unique, in order


BLOCKED = ("I couldn't verify some figures in my answer ({}) against Lab Bank's documents, so I "
           "haven't shown it. Please ask again, or check the official policy documents.")
