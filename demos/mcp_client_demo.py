"""Act as an MCP client (like Cursor does): start the brain's MCP server, discover its tools, call one.

Run:  .venv/bin/python demos/mcp_client_demo.py
"""

import asyncio
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

SERVER = str(Path(__file__).parent.parent / "mcp_server.py")
QUESTION = "fraud escalation thresholds"


async def connect_as(role: str) -> None:
    # This is exactly what Cursor does with the entry in .cursor/mcp.json: launch the command, talk over stdio.
    params = StdioServerParameters(command=sys.executable, args=[SERVER], env={"AGENT_ROLE": role})
    async with Client(params) as client:
        tools = await client.list_tools()  # 1. discovery: "what can you do?"
        for t in tools.tools:
            print(f"  discovered tool: {t.name}  (read-only: {t.annotations.read_only_hint})")
        result = await client.call_tool("search_knowledge", {"query": QUESTION})  # 2. use it
        text = result.content[0].text
        print(f"  search_knowledge({QUESTION!r}) →\n    " + text[:160].replace("\n", "\n    ") + "...\n")


async def main():
    for role in ("customer", "manager"):
        print(f"--- connected as {role}")
        await connect_as(role)


asyncio.run(main())
