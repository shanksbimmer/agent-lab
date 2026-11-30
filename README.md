# Agent Lab

A multi-agent AI system built from scratch in plain Python, without an agent framework, to understand
how agents really work: the agent loop, tool use, routing, human approval, knowledge retrieval (RAG)
and audit logging.

It runs on any OpenAI-compatible model provider (OpenRouter, Groq, local Ollama) or on Claude.

## How it works

```
                         YOU (terminal)
                              │
┌─────────────────── orchestrator.py ───────────────────┐
│ Orchestrator agent: understands the request, routes it │
│  Knows who is logged in (customer / staff / manager)   │
└───────────────┬───────────────────────────────────────┘
                │ delegate(specialist, task)
     ┌──────────┼──────────┬──────────┬──────────┐
     ▼          ▼          ▼          ▼          ▼
 researcher   writer      ops        net        docs           agents.py
     │          │          │          │          │
 read_file  write_file  disk_usage ping_host  search_knowledge   tools.py
                                                 │
                                        brain.py + knowledge/    central brain (RAG)

 loop.py: the engine (model calls, agent loop, approvals, audit log)
```

| File | Role |
|---|---|
| `loop.py` | Model backends, the agent loop (`run_agent`), tool execution, approval gate, audit log, cost tracking |
| `agents.py` | The team: each specialist is a system prompt plus a list of allowed tools |
| `tools.py` | Tool functions, their JSON schemas and risk levels |
| `orchestrator.py` | Chat interface; the Orchestrator routes work to specialists through a `delegate` tool |
| `config.py` | Loads machine-specific settings (network addresses) from a local `.env` that is never committed |
| `brain.py` | Permission-aware knowledge search (BM25) with citations |
| `knowledge/` | Sample policy documents for a **fictional** bank, with version, owner, access level and status |

## Safety design

| Protection | Where | What it prevents |
|---|---|---|
| Workspace sandbox | `tools.py` `_safe_path` | File tools reaching outside `./workspace` |
| Risk levels and human approval | `loop.py` `execute`, `approve` | High-risk tools (shell, file writes) running without a human saying yes |
| Input validation, no shell | `tools.py` `ping_host` | Prompt injection turning into shell commands |
| Role set by the human, not the model | `orchestrator.py`, `brain.CURRENT_ROLE` | A model claiming higher access |
| Filter before search | `brain.py` `search` | Restricted documents ever reaching the model |
| Step limit and output caps | `MAX_STEPS`, `LOG_CHARS` | Runaway loops and oversized logs |
| Audit log | `audit.jsonl` | Not knowing what an agent did, saw or answered |

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env                 # then put your own router and VPN addresses in it
export OPENROUTER_API_KEY=...        # free models work
.venv/bin/python orchestrator.py
```

Try:
- `is my internet and VPN working?` (routes to the net agent)
- `what is the home loan interest rate?` (routes to the docs agent, answers with citations)
- `role manager`, then `what are the fraud escalation thresholds?` (restricted to managers)

Other backends: `BACKEND=ollama`, `BACKEND=groq`, or `BACKEND=claude` with `ANTHROPIC_API_KEY`.

## Roadmap

- [x] Agent loop, tools with risk levels, approval gate, audit log
- [x] Orchestrator routing to specialists
- [x] Central brain v1: keyword RAG with permissions, versioning and citations
- [ ] Brain v2: embeddings and hybrid search
- [ ] Evals: automated test questions with scoring
- [ ] Azure: Foundry models, APIM AI gateway, managed identity, AI Search, Container Apps, private endpoints
- [ ] Infrastructure as code (Bicep/Terraform) and Azure Policy

## Learning journal

See [JOURNAL.md](JOURNAL.md).
