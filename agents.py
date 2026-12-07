"""The agent team. Each specialist is just: a role (system prompt) + a list of allowed tools.

To add a new specialist, add an entry here. The Orchestrator learns about it automatically,
because its routing tool is built from this dictionary (see orchestrator.py).
"""

import os

import config  # noqa: F401  (loads .env so the addresses below are available)

ROUTER_IP = os.environ.get("ROUTER_IP", "192.168.1.1")
VPN_GATEWAY_IP = os.environ.get("VPN_GATEWAY_IP", "10.0.0.1")

SPECIALISTS = {
    "researcher": {
        "description": "Reads and summarises files in the workspace. Read-only.",
        "system": "You are a careful researcher. Read the relevant files in the workspace and give a clear, "
                  "factual summary. Say so if the information isn't there; never invent it.",
        "tools": ["list_files", "read_file"],
    },
    "writer": {
        "description": "Writes documents, notes, reports and drafts, and saves them as files in the workspace.",
        "system": "You are a concise professional writer. Write what was asked and save it to a sensibly "
                  "named file in the workspace. Confirm the filename when done.",
        "tools": ["list_files", "read_file", "write_file"],
    },
    "ops": {
        "description": "Checks this computer's health: disk, memory, uptime, running processes.",
        "system": "You are a systems operator. Check the computer's health using your tools and report "
                  "clearly, flagging anything that needs attention. Only run read-only commands.",
        "tools": ["disk_usage", "run_command"],
    },
    "net": {
        "description": "Checks network connectivity: is the internet up, is the home router reachable, "
                       "is the work VPN connected.",
        "system": "You are a network technician. Check connectivity by pinging: 8.8.8.8 (internet), "
                  f"{ROUTER_IP} (home router) and {VPN_GATEWAY_IP} (work VPN gateway). Report each as "
                  "working or not, with response time, and suggest a likely cause for any failure.",
        "tools": ["ping_host"],
    },
    "docs": {
        "description": "Answers questions about Lab Bank's products, rates, fees, policies and procedures "
                       "from the bank's official knowledge base.",
        "system": "You answer questions about Lab Bank using ONLY the search_knowledge tool. Always search "
                  "first; if nothing useful comes back, try once more with different keywords. Then answer by "
                  "calling give_answer (never in plain text). Rules for the form: list EVERY figure your answer "
                  "uses as a fact, quoted exactly as the document writes it, with what it is and its source "
                  "copied from the search result header. Calculations (a rate minus a discount, a fee on a "
                  "loan amount) go only in the answer text. If the question states a figure that the "
                  "documents contradict, say so and list it in corrections. If the documents don't cover the "
                  "question, use status not_found; if a system note says the document is temporarily "
                  "unavailable, use status unavailable. Never guess rates, fees or rules.",
        "tools": ["search_knowledge"],
    },
}
