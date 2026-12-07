"""The heart of it: the agent loop, with an approval gate, an audit log and cost tracking.

How an agent works:
  1. Send the conversation + the agent's tools to the model.
  2. If the model replies with tool calls, run them (asking a human first for risky ones),
     send the results back, and go to 1.
  3. When the model stops asking for tools, its text is the answer.

The loop is the same for every model. Only two small "backend" functions differ:
how to call the model, and how its messages are shaped.

Choose the model with environment variables:
  BACKEND=openrouter  MODEL=google/gemma-4-31b-it:free   (default; needs OPENROUTER_API_KEY)
  BACKEND=groq        MODEL=...                          (needs GROQ_API_KEY)
  BACKEND=ollama      MODEL=qwen3:8b                     (local, needs Ollama installed)
  BACKEND=claude      MODEL=claude-opus-5-5              (needs ANTHROPIC_API_KEY and API credit)
"""

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from tools import TOOLS

# Providers that speak the "OpenAI-compatible" format: (base URL, env var holding the key, default model)
OPENAI_COMPATIBLE = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "google/gemma-4-31b-it:free"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", None),
    "ollama": ("http://localhost:11434/v1", None, "qwen3:8b"),
}
BACKEND = os.environ.get("BACKEND", "openrouter")
MODEL = os.environ.get("MODEL") or (OPENAI_COMPATIBLE[BACKEND][2] if BACKEND in OPENAI_COMPATIBLE
                                    else "claude-opus-5-5")
PRICE_PER_MTOK = {"claude-opus-5-5": (4.00, 20.00), "claude-sonnet-5-5": (2.00, 10.00),
                  "claude-haiku-5-5": (0.10, 0.50)}  # USD (input, output); local models are free
AUDIT_LOG = Path(__file__).parent / "audit.jsonl"
MAX_STEPS = 15  # safety net: stop an agent that loops forever

spend = {"input_tokens": 0, "output_tokens": 0}
# Every tool output in the current turn. The output guardrail checks answers against it.
# Delegations are NOT added: a specialist's answer is a claim, not evidence.
EVIDENCE: list[str] = []


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class Reply:
    text: str
    tool_calls: list[ToolCall]
    stop: str  # "done", "tools", "refusal" or "truncated"


# ---------------- backend: any OpenAI-compatible provider (OpenRouter, Groq, Ollama...) ----------------

if BACKEND in OPENAI_COMPATIBLE:
    from openai import OpenAI

    base_url, key_var, _ = OPENAI_COMPATIBLE[BACKEND]
    api_key = os.environ.get(key_var) if key_var else "local"
    if not api_key:
        raise SystemExit(f"Set {key_var} first:  export {key_var}=...")
    # max_retries: on "busy" (429) or server errors, wait and retry (with growing waits) before giving up
    client = OpenAI(base_url=base_url, api_key=api_key, max_retries=4)

    # OpenRouter can fall back to other models if the first is busy: list free backups here.
    # Override with e.g.  FALLBACK_MODELS="model-a:free,model-b:free"
    FALLBACKS = [m for m in os.environ.get(
        "FALLBACK_MODELS",
        "nvidia/nemotron-3-ultra-550b-a55b:free,google/gemma-4-26b-a4b-it:free").split(",") if m]

    def call_model(system, schemas, messages, effort):
        # OpenAI-style tool format: {"type": "function", "function": {...}}
        tools = [{"type": "function", "function": {"name": s["name"], "description": s["description"],
                                                   "parameters": s["input_schema"]}} for s in schemas]
        extra = {"models": [MODEL, *FALLBACKS]} if BACKEND == "openrouter" else None
        r = client.chat.completions.create(
            model=MODEL, max_tokens=8000, tools=tools or None,
            messages=[{"role": "system", "content": system}, *messages],
            extra_body=extra)
        if r.model and r.model != MODEL:
            audit("system", "fallback_model_used", served_by=r.model)
        if r.usage:
            spend["input_tokens"] += r.usage.prompt_tokens or 0
            spend["output_tokens"] += r.usage.completion_tokens or 0
        choice = r.choices[0]
        msg = choice.message
        # keep the model's reply (incl. tool calls) in the history
        messages.append(msg.model_dump(exclude_none=True, include={"role", "content", "tool_calls"}))
        calls = []
        for c in msg.tool_calls or []:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:  # small models occasionally send broken JSON
                args = {"_invalid_json": c.function.arguments}
            calls.append(ToolCall(c.id, c.function.name, args))
        stop = "truncated" if choice.finish_reason == "length" else ("tools" if calls else "done")
        return Reply(msg.content or "", calls, stop)

    def add_results(messages, results):
        # OpenAI format: one message per tool result, role "tool", linked by tool_call_id
        for call, content, _is_error in results:
            messages.append({"role": "tool", "tool_call_id": call.id, "content": content})

# ---------------- backend: Claude via the Anthropic API ----------------

else:
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment

    def call_model(system, schemas, messages, effort):
        r = client.beta.messages.create(
            model=MODEL, max_tokens=16000, system=system, tools=schemas, messages=messages,
            output_config={"effort": effort},
            # If a safety check ever declines a request, retry it on a fallback model automatically.
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        )
        spend["input_tokens"] += r.usage.input_tokens
        spend["output_tokens"] += r.usage.output_tokens
        messages.append({"role": "assistant", "content": r.content})  # keep text, thinking and tool calls
        calls = [ToolCall(b.id, b.name, b.input) for b in r.content if b.type == "tool_use"]
        text = "\n".join(b.text for b in r.content if b.type == "text")
        stop = {"refusal": "refusal", "max_tokens": "truncated"}.get(r.stop_reason, "tools" if calls else "done")
        return Reply(text, calls, stop)

    def add_results(messages, results):
        # Claude: all results together in ONE user message
        messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call.id, "content": content, "is_error": is_error}
            for call, content, is_error in results]})


# ---------------- the parts that are the same for every model ----------------

LOG_CHARS = 2000  # keep each log line readable: store at most this much of any output


def audit(agent: str, event: str, **details):
    """Append one line per event. This is the 'glass box': every step is recorded."""
    with AUDIT_LOG.open("a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "agent": agent, "model": MODEL,
                            "event": event, **details}) + "\n")


def cost_usd() -> float:
    price_in, price_out = PRICE_PER_MTOK.get(MODEL, (0.0, 0.0))
    return (spend["input_tokens"] * price_in + spend["output_tokens"] * price_out) / 1_000_000


def approve(agent: str, name: str, args: dict) -> bool:
    """Human-in-the-loop gate for risky tools."""
    print(f"\n  ⚠  [{agent}] wants to run {name}:")
    for k, v in args.items():
        print(f"       {k}: {str(v)[:300]}")
    return input("     Allow? [y/N] ").strip().lower() == "y"


def execute(agent: str, call: ToolCall, extra_tools: dict) -> tuple[str, bool]:
    """Run one tool call. Returns (result text, is_error)."""
    if call.name in extra_tools:  # e.g. the Orchestrator's delegate tool
        try:
            output = extra_tools[call.name][1](**call.input)
            audit(agent, "tool_ran", tool=call.name, input=call.input, risk="low", output=output[:LOG_CHARS])
            return output, False
        except (TypeError, KeyError) as e:  # small models sometimes send wrong arguments
            audit(agent, "tool_error", tool=call.name, input=call.input, error=repr(e))
            return f"Error: bad arguments {e!r}. Check the tool's schema and try again.", True
        except ValueError as e:  # the handler checked the arguments and rejected them (see docs_answer.py)
            audit(agent, "tool_rejected", tool=call.name, input=call.input, error=str(e))
            return f"Rejected: {e}. Fix this and call {call.name} again.", True

    tool = TOOLS.get(call.name)
    if tool is None:
        return f"Unknown tool {call.name}", True
    if tool["risk"] == "high" and not approve(agent, call.name, call.input):
        audit(agent, "tool_denied", tool=call.name, input=call.input)
        return ("The human reviewer declined this action. Don't retry it; "
                "explain what you would have done instead."), True
    try:
        output = tool["fn"](**call.input)
        EVIDENCE.append(output)
        audit(agent, "tool_ran", tool=call.name, input=call.input, risk=tool["risk"], output=output[:LOG_CHARS])
        return output, False
    except Exception as e:  # a failing tool (or bad arguments) shouldn't crash the agent
        audit(agent, "tool_error", tool=call.name, input=call.input, error=str(e))
        return f"Error: {e}", True


def run_agent(name: str, system: str, tool_names: list[str], messages: list,
              effort: str = "medium", extra_tools: dict | None = None, finish_tool: str | None = None) -> str:
    """Run one agent until it gives a final answer. `messages` is updated in place.

    extra_tools: {tool_name: (schema, python_function)} for tools that live outside
    tools.py, e.g. the Orchestrator's delegate tool, which itself calls run_agent.
    finish_tool: if set, the agent must END by calling this tool (structured output). Its result,
    once the tool's handler accepts it, is the answer. Plain-text answers are sent back.
    """
    extra_tools = extra_tools or {}
    schemas = [TOOLS[t]["schema"] for t in tool_names] + [s for s, _ in extra_tools.values()]

    for _ in range(MAX_STEPS):
        reply = call_model(system, schemas, messages, effort)

        if reply.stop == "refusal":
            audit(name, "refused")
            return "(The model declined this request.)"
        if reply.stop == "truncated":
            audit(name, "truncated")
            return "(The answer was cut off: it hit the length limit.)"
        if reply.stop == "done" and finish_tool:  # answered in plain text instead of the form
            audit(name, "format_retry", text=reply.text[:LOG_CHARS])
            messages.append({"role": "user", "content": f"Don't answer in plain text: call the {finish_tool} tool."})
            continue
        if reply.stop == "done":  # no tools requested -> this is the final answer
            audit(name, "answered", chars=len(reply.text), text=reply.text[:LOG_CHARS])
            return reply.text

        results = [(call, *execute(name, call, extra_tools)) for call in reply.tool_calls]
        add_results(messages, results)
        for call, output, is_error in results:
            if call.name == finish_tool and not is_error:
                audit(name, "answered", structured=True, text=output[:LOG_CHARS])
                return output

    audit(name, "step_limit")
    return "(Stopped: too many steps.)"
