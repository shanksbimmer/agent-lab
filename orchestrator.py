"""Agent Lab: chat with an Orchestrator that routes work to a team of specialist agents.

Run:  .venv/bin/python orchestrator.py
"""

import os

import brain
import cache
import docs_answer
import guardrails
import loop
from agents import SPECIALISTS
from loop import BACKEND, MODEL, audit, cost_usd, run_agent

ORCHESTRATOR_SYSTEM = (
    "You are the Orchestrator of a small AI team. Understand what the user wants, then delegate the work "
    "to the right specialist with the delegate tool, giving them a complete, self-contained brief "
    "(they can't see this chat). You may delegate several times, in sequence, for multi-step jobs. "
    "Answer simple questions yourself without delegating. Never state Lab Bank facts (rates, fees, "
    "limits, rules) yourself: always delegate those to the docs specialist, even if you think you know. "
    "Finish with a short summary for the user."
)


# Figures the docs specialist said are WRONG this turn ("there is no 2% rate"). The output guardrail
# lets the reply repeat them, but only if the user said them. Cleared every turn.
TURN_CORRECTIONS: list[str] = []


def ask_docs(task: str) -> str:
    """The docs specialist must answer with the give_answer form. Python checks every fact against
    the search results; a rejected form goes back to the model with the reasons, so it can fix it."""
    def give_answer(**form) -> str:
        return docs_answer.validate(form, loop.EVIDENCE, task).model_dump_json()

    spec = SPECIALISTS["docs"]
    output = run_agent("docs", spec["system"], spec["tools"], messages=[{"role": "user", "content": task}],
                       effort="low", extra_tools={"give_answer": (docs_answer.SCHEMA, give_answer)},
                       finish_tool="give_answer")
    try:
        form = docs_answer.DocsAnswer.model_validate_json(output)
    except ValueError:  # never produced a valid form ("(Stopped: too many steps.)" etc.)
        audit("docs", "no_valid_answer", output=output[:loop.LOG_CHARS])
        return "(The docs specialist couldn't produce a verified answer.)"
    audit("docs", "verified_answer", status=form.status, facts=len(form.facts), corrections=form.corrections)
    TURN_CORRECTIONS.extend(form.corrections)
    if form.status == "answered":
        cache.store(task, brain.CURRENT_ROLE, form.answer)
    return form.answer


def delegate(specialist: str, task: str) -> str:
    """Routing: hand a task to a specialist, who runs its own agent loop with a fresh history."""
    spec = SPECIALISTS[specialist]
    print(f"\n  → Orchestrator hands off to [{specialist}]: {task[:120]}")
    audit("orchestrator", "delegated", specialist=specialist, task=task)

    # Only knowledge answers are cached. Live checks (disk, network...) must always run fresh.
    cacheable = specialist == "docs"
    if cacheable:
        cached, similarity = cache.lookup(task, brain.CURRENT_ROLE)
        if cached:
            print(f"  ← [{specialist}] answered from cache (similarity {similarity:.2f}, no model call)")
            audit(specialist, "cache_hit", similarity=round(similarity, 3), role=brain.CURRENT_ROLE)
            loop.EVIDENCE.append(brain.search_knowledge(task))  # the documents behind the cached answer
            return cached

    if specialist == "docs":
        answer = ask_docs(task)
    else:
        answer = run_agent(specialist, spec["system"], spec["tools"],
                           messages=[{"role": "user", "content": task}], effort="low")
    print(f"  ← [{specialist}] finished")
    return answer


# The routing tool is generated from the team, so its description lists who does what.
# That description is the routing logic: Claude reads it to pick a specialist.
DELEGATE_SCHEMA = {
    "name": "delegate",
    "description": "Give a task to a specialist agent and get their result back. Specialists:\n"
                   + "\n".join(f"- {n}: {s['description']}" for n, s in SPECIALISTS.items()),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "specialist": {"type": "string", "enum": list(SPECIALISTS)},
            "task": {"type": "string", "description": "A complete brief for the specialist."},
        },
        "required": ["specialist", "task"],
        "additionalProperties": False,
    },
}


def report_alerts() -> None:
    """Ops alerts from the brain's ingestion checks: at startup, and after every turn, because
    documents can change while the app runs. In production these would page the content owners."""
    alerts = brain.pop_alerts()
    for a in alerts:
        print(f"  ⚠ [ops alert] {a['event']}: {a['file']}" + (f" ({'; '.join(a['reasons'])})" if a["reasons"] else ""))
        audit("brain", a["event"].replace(" ", "_"), file=a["file"], reasons=a["reasons"])
    if alerts:
        print()


def handle_turn(history: list, text: str) -> str:
    """One user message in, one checked reply out. `history` is the chat so far (updated in place).
    main() and the evals both call this, so the evals test exactly what users get."""
    audit("user", "request", text=text, role=brain.CURRENT_ROLE)
    history.append({"role": "user", "content": text})
    loop.EVIDENCE.clear()  # evidence is per turn
    TURN_CORRECTIONS.clear()
    reply = run_agent("orchestrator", ORCHESTRATOR_SYSTEM, tool_names=[], messages=history,
                      extra_tools={"delegate": (DELEGATE_SCHEMA, delegate)})
    # Output guardrail: block answers with rates/amounts that no tool result backs up.
    problems = guardrails.ungrounded(reply, loop.EVIDENCE, text, corrections=TURN_CORRECTIONS)
    if problems:
        audit("guardrail", "blocked", ungrounded=problems, text=reply[:loop.LOG_CHARS])
        reply = guardrails.BLOCKED.format(", ".join(problems))
        history[-1] = {"role": "assistant", "content": reply}  # don't let the bad answer linger in memory
    return reply


def main():
    brain.CURRENT_ROLE = os.environ.get("AGENT_ROLE", "customer")  # stands in for a real login
    print(f"Agent Lab — your AI team, running on {MODEL} ({BACKEND}). Type a request, or 'quit'.\n"
          f"Logged in as: {brain.CURRENT_ROLE}  (switch with: role customer | role staff | role manager)\n"
          "Try: 'what is the home loan interest rate?'   ('cache clear' empties the answer cache)\n")
    report_alerts()
    history = []  # the Orchestrator remembers the whole chat
    while True:
        try:
            text = input("you › ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"quit", "exit"}:
            break
        if not text:
            continue
        if text == "cache clear":
            cache.clear()
            audit("user", "cache_cleared")
            print("  Answer cache cleared.\n")
            continue
        if text.startswith("role "):  # the HUMAN switches role here; the model can't
            role = text.split()[1]
            if role in brain.ROLE_LEVEL:
                brain.CURRENT_ROLE = role
                history.clear()  # don't carry one user's answers over to another
                audit("user", "role_changed", role=role)
                print(f"  Logged in as: {role}\n")
            else:
                print(f"  Unknown role. Choose: {', '.join(brain.ROLE_LEVEL)}\n")
            continue
        try:
            reply = handle_turn(history, text)
        except Exception as e:  # model server down, low API credit, bad key, rate limit...
            audit("system", "error", type=type(e).__name__, message=str(e))
            print(f"\n  ✖ {type(e).__name__}: {e}\n")
            history.clear()  # the half-finished turn can't be resumed cleanly; start fresh
            continue
        print(f"\norchestrator › {reply}\n   (session cost so far: ${cost_usd():.4f})\n")
        report_alerts()  # documents may have changed (and been quarantined) during this turn


if __name__ == "__main__":
    main()
