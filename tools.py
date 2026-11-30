"""Tools the specialist agents can use.

Each tool has three parts:
  1. a JSON schema (what Claude sees: name, description, inputs)
  2. a Python function (what actually runs on this PC)
  3. a risk level ("low" runs automatically, "high" needs a human to approve)

All file tools are locked inside ./workspace so an agent can't touch the rest of the PC.
"""

import shutil
import subprocess
from pathlib import Path
import re

from brain import search_knowledge

WORKSPACE = (Path(__file__).parent / "workspace").resolve()
WORKSPACE.mkdir(exist_ok=True)


def _safe_path(relative: str) -> Path:
    """Resolve a path and refuse anything outside the workspace (e.g. '../../etc/passwd')."""
    p = (WORKSPACE / relative).resolve()
    if not p.is_relative_to(WORKSPACE):
        raise ValueError(f"Path '{relative}' is outside the workspace")
    return p


# ---------- tool functions ----------

def list_files(path: str = ".") -> str:
    d = _safe_path(path)
    items = sorted(d.iterdir()) if d.is_dir() else []
    return "\n".join(f"{'[dir] ' if i.is_dir() else ''}{i.relative_to(WORKSPACE)}" for i in items) or "(empty)"


def read_file(path: str) -> str:
    return _safe_path(path).read_text()[:20_000]  # cap size so one file can't flood the context


def write_file(path: str, content: str) -> str:
    p = _safe_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"Wrote {len(content)} characters to {path}"


def disk_usage() -> str:
    total, used, free = shutil.disk_usage("/")
    gb = 1024 ** 3
    return f"Disk: {used/gb:.0f} GB used of {total/gb:.0f} GB ({free/gb:.0f} GB free)"


def ping_host(host: str) -> str:
    """Ping a host 3 times and return the summary."""
    if not re.fullmatch(r"[A-Za-z0-9.-]+", host):
        raise ValueError("invalid host")

    out = subprocess.run(["ping", "-c", "3", "-W", "2", host],
                         capture_output=True, text=True, timeout=15)

    summary = out.stdout.strip().splitlines()[-2:]
    return "\n".join(summary) or out.stderr.strip()


def run_command(command: str) -> str:
    out = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=60, cwd=WORKSPACE)
    return f"exit code {out.returncode}\n{out.stdout[-5000:]}{out.stderr[-2000:]}"


# ---------- registry: schema + function + risk ----------

def _tool(name, description, properties, required, fn, risk):
    return {
        "schema": {
            "name": name,
            "description": description,
            "strict": True,  # Claude's inputs are guaranteed to match the schema
            "input_schema": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
        "fn": fn,
        "risk": risk,
    }


TOOLS = {
    t["schema"]["name"]: t
    for t in [
        _tool("list_files", "List files in a folder of the workspace. Use '.' for the top level.",
              {"path": {"type": "string"}}, ["path"], list_files, "low"),
        _tool("read_file", "Read a text file from the workspace.",
              {"path": {"type": "string"}}, ["path"], read_file, "low"),
        _tool("write_file", "Create or overwrite a text file in the workspace.",
              {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"], write_file, "high"),
        _tool("disk_usage", "Show how full this computer's main disk is.",
              {}, [], disk_usage, "low"),
        _tool("ping_host", "Check whether a host (IP address or hostname) is reachable over the network, "
              "with packet loss and response times.",
              {"host": {"type": "string"}}, ["host"], ping_host, "low"),
        _tool("search_knowledge", "Search Lab Bank's policy documents. Returns matching sections, each "
              "with a citation. Use short keyword queries, e.g. 'home loan fees'.",
              {"query": {"type": "string"}}, ["query"], search_knowledge, "low"),
        _tool("run_command", "Run a shell command on this computer (inside the workspace folder). "
              "Use for system checks like uptime, free -h, ps. Prefer read-only commands.",
              {"command": {"type": "string"}}, ["command"], run_command, "high"),
    ]
}
