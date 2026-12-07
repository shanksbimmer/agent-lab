"""Structured output for the docs specialist: it must answer by filling in a form, not free text.

Why: the output guardrail used to GUESS which numbers in a free-text answer were claims (regex).
It blocked "there is no 2% rate" (a false alarm), and it passed "the salaried rate is 8.90%" (8.90%
is in the docs, but it's the SELF-EMPLOYED rate: a miss). With a form, the model must say exactly
what each figure is and where it came from, and plain Python checks every claim.

How: the docs agent finishes by calling the give_answer tool. Its arguments are validated here.
If anything is wrong, the error goes back to the model, which fixes it and tries again. This
"answer tool + validate + retry" pattern works on every model. (Providers with native structured
outputs, like Claude and Azure OpenAI, can also force the SHAPE during generation, but only code
can check that the CONTENT is true.)
"""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

import brain
import guardrails


class Fact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    value: str = Field(description='One figure exactly as the document writes it, e.g. "8.90%" or "NZ$1,000". '
                                   "Never a figure you calculated.")
    about: str = Field(description='What the figure is, in the document\'s words, e.g. "self-employed home loan rate"')
    source: str = Field(description='Document and section from the search result header, e.g. '
                                    '"Home Loan Policy v3.2, Interest rates"')


class DocsAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["answered", "not_found", "unavailable"] = Field(
        description="answered; not_found (the documents don't cover it); or unavailable (a search note "
                    "says the document is temporarily unavailable)")
    answer: str = Field(description="The reply for the customer, with citations like [Home Loan Policy v3.2, Fees]. "
                                    "Calculations (like a rate minus a discount) go here, built from the facts.")
    facts: list[Fact] = Field(default_factory=list, description="Every figure from the documents that the answer uses")
    corrections: list[str] = Field(default_factory=list, description=(
        "Figures from the question that the answer says are WRONG, e.g. ['2%'] when asked 'is the rate 2% now?'"))


def _inline(schema: dict) -> dict:
    """Pydantic puts nested models under $defs; some models' tool calling can't follow $ref links."""
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].split("/")[-1]])
            return {k: walk(v) for k, v in node.items() if k != "title"}
        return [walk(x) for x in node] if isinstance(node, list) else node
    return walk(schema)


SCHEMA = {
    "name": "give_answer",
    "description": "Submit your final answer. Call this exactly once, after searching. Your answer is checked "
                   "against the search results; if a check fails you'll be told what to fix.",
    "input_schema": _inline(DocsAnswer.model_json_schema()),
}

# Words too general to tell two lines apart ("rate" is on every line of the rates section).
GENERIC = set("rate fee amount per year month customer bank lab policy document section value cost "
              "charge minimum maximum price percent".split())
HEADER = re.compile(r"^\[(?P<title>.+?) v(?P<version>[\d.]+), section: (?P<section>.+?)\]\n(?P<text>.*?)(?=\n\n\[|\Z)",
                    re.M | re.S)


def _numbers(text: str) -> set[float]:
    return {round(guardrails._value(d, s), 2) for d, s in guardrails.NUMBER.findall(text)}


def _sections(evidence: list[str]) -> list[dict]:
    """Every section the searches returned this turn: [{title, version, section, text}]."""
    return [m.groupdict() for block in evidence for m in HEADER.finditer(block)]


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9.]+", text.lower()))


def check_fact(fact: Fact, sections: list[dict]) -> str | None:
    """None if the fact is backed by its cited source, else what's wrong (sent back to the model)."""
    cited = [s for s in sections if _norm(s["title"]) in _norm(fact.source) and _norm(s["section"]) in _norm(fact.source)]
    if not cited:
        return f"source {fact.source!r} is not one of the sections your searches returned"
    wanted = _numbers(fact.value)
    if not wanted:
        return f"value {fact.value!r} has no figure in it"
    mislabelled = []  # lines that have the figure but are about something else
    for s in cited:
        for line in s["text"].splitlines():
            if not wanted <= _numbers(line):
                continue
            # The label must match the line too: 8.90% is on the self-employed line, so calling it
            # the "salaried rate" fails. Ignore words every line shares (title, heading, "rate").
            label = set(brain._words(fact.about)) - set(brain._words(s["title"] + " " + s["section"])) - GENERIC
            if not label or label & set(brain._words(line)):
                return None  # any matching line is enough: a figure can appear on several lines
            mislabelled.append(line.strip())
    if mislabelled:
        return (f"{fact.value} is in {fact.source}, but on lines about {' / '.join(map(repr, mislabelled))}, "
                f"not {fact.about!r}. Describe it in the document's words")
    return (f"{fact.value} does not appear in {fact.source}. Facts must be figures quoted from the documents; "
            f"put calculations in the answer text instead")


def validate(args: dict, evidence: list[str], question: str) -> DocsAnswer:
    """Parse and check a give_answer call. Raises ValueError listing every problem."""
    try:
        answer = DocsAnswer.model_validate(args)
    except ValidationError as e:
        raise ValueError("the answer doesn't match the form: " + "; ".join(
            f"{'.'.join(map(str, err['loc'])) or 'answer'}: {err['msg']}" for err in e.errors())) from None

    problems = []
    if answer.status != "answered" and answer.facts:
        problems.append(f"status is {answer.status!r} but facts are listed")
    if answer.status == "answered" and not answer.answer.strip():
        problems.append("status is 'answered' but the answer is empty")
    sections = _sections(evidence)
    problems += [p for fact in answer.facts if (p := check_fact(fact, sections))]
    for c in answer.corrections:
        if not _numbers(c) or not _numbers(c) <= _numbers(question):
            problems.append(f"correction {c!r} is not a figure from the question")
    if answer.corrections and not re.search(r"\b(no|not|isn't|incorrect|wrong|don't|doesn't)\b", answer.answer, re.I):
        problems.append("corrections are listed, but the answer doesn't say anything is wrong")
    # Every figure in the answer text must come from the facts (or simple sums/percentages of them)
    if missing := guardrails.ungrounded(answer.answer, [" ".join(f.value for f in answer.facts)],
                                        question, corrections=answer.corrections):
        problems.append(f"the answer uses figures that aren't in your facts: {', '.join(missing)}. "
                        "Add each one as a fact with its source, or remove it")
    if problems:
        raise ValueError("; ".join(dict.fromkeys(problems)))  # each problem once
    return answer
