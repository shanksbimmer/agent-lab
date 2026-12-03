"""The bank brain as an MCP server: any MCP-speaking AI app (Cursor, Claude Code, VS Code...) can use it.

MCP (Model Context Protocol) is a standard plug for AI tools. Write a tool once as an MCP server,
and every MCP client can discover it and call it, with no custom code per app.

How it talks: the AI app starts this file as a background process and they exchange JSON messages
over stdin/stdout ("stdio transport"). That's why nothing here may print() to stdout: it would
corrupt the conversation. (The other transport, HTTP, is for servers shared over a network.)

Who is asking? The ROLE comes from the environment the app starts us with (AGENT_ROLE), set by
whoever configures the app, never from a tool argument. If the model could pass role="manager",
any user could ask it to. Same rule as orchestrator.py: identity comes from the harness, not the model.

Run directly to check it starts:  AGENT_ROLE=customer .venv/bin/python mcp_server.py   (Ctrl+C to stop)
"""

import os

from mcp.server.mcpserver import MCPServer
from mcp_types import ToolAnnotations

import brain

brain.CURRENT_ROLE = os.environ.get("AGENT_ROLE", "customer")
if brain.CURRENT_ROLE not in brain.ROLE_LEVEL:
    raise SystemExit(f"AGENT_ROLE must be one of {list(brain.ROLE_LEVEL)}")

server = MCPServer(
    "lab-bank-brain",
    instructions="Lab Bank's official policy documents. Use search_knowledge for any question about "
                 "Lab Bank products, rates, fees or procedures, and cite the sources it returns.",
)


# The docstring and type hints below become the tool's description and input schema automatically,
# the same information we wrote by hand in tools.py.
@server.tool(annotations=ToolAnnotations(read_only_hint=True, destructive_hint=False))
def search_knowledge(query: str) -> str:
    """Search Lab Bank's policy documents (home loans, savings, procedures). Returns the most
    relevant sections, each labelled with its source document, version and section, for citing."""
    return brain.search_knowledge(query)


if __name__ == "__main__":
    server.run()  # stdio by default
