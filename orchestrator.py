"""Agent Lab: chat with an Orchestrator that routes work to a team of specialist agents.

Run:  .venv/bin/python orchestrator.py
"""

import os

import brain
from agents import SPECIALISTS
from loop import BACKEND, MODEL, audit, cost_usd, run_agent

ORCHESTRATOR_SYSTEM = (
    "You are the Orchestrator of a small AI team. Understand what the user wants, then delegate the work "
    "to the right specialist with the delegate tool, giving them a complete, self-contained brief "
    "(they can't see this chat). You may delegate several times, in sequence, for multi-step jobs. "
    "Answer simple questions yourself without delegating. Finish with a short summary for the user."
)


def delegate(specialist: str, task: str) -> str:
    """Routing: hand a task to a specialist, who runs its own agent loop with a fresh history."""
    spec = SPECIALISTS[specialist]
    print(f"\n  → Orchestrator hands off to [{specialist}]: {task[:120]}")
    audit("orchestrator", "delegated", specialist=specialist, task=task)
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


def main():
    brain.CURRENT_ROLE = os.environ.get("AGENT_ROLE", "customer")  # stands in for a real login
    print(f"Agent Lab — your AI team, running on {MODEL} ({BACKEND}). Type a request, or 'quit'.\n"
          f"Logged in as: {brain.CURRENT_ROLE}  (switch with: role customer | role staff | role manager)\n"
          "Try: 'what is the home loan interest rate?'\n")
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
        audit("user", "request", text=text, role=brain.CURRENT_ROLE)
        history.append({"role": "user", "content": text})
        try:
            reply = run_agent("orchestrator", ORCHESTRATOR_SYSTEM, tool_names=[], messages=history,
                              extra_tools={"delegate": (DELEGATE_SCHEMA, delegate)})
        except Exception as e:  # model server down, low API credit, bad key, rate limit...
            audit("system", "error", type=type(e).__name__, message=str(e))
            print(f"\n  ✖ {type(e).__name__}: {e}\n")
            history.clear()  # the half-finished turn can't be resumed cleanly; start fresh
            continue
        print(f"\norchestrator › {reply}\n   (session cost so far: ${cost_usd():.4f})\n")


if __name__ == "__main__":
    main()
