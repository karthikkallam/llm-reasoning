"""Expose the benchmark's analytical tools over MCP stdio."""

from .tools import ANALYTICAL_TOOLS, Observation, Tool, calculate


def _function(name: str, tool: Tool):
    def invoke(arguments: tool.arguments) -> Observation:
        return calculate(name, arguments.model_dump())

    return invoke


def create_server():
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("LLM Reasoning")
    for name, tool in ANALYTICAL_TOOLS.items():
        server.add_tool(_function(name, tool), name=name, description=tool.description)
    return server


def serve_mcp() -> None:
    create_server().run(transport="stdio")
