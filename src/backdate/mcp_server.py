"""The research tools as an MCP server, for any MCP-capable client.

The simulated date is a server-side setting. Clients see an ordinary research server.
"""

from __future__ import annotations

import asyncio

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from .tools import Toolset


def build(toolset: Toolset) -> Server:
    async def list_tools(ctx, request) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[
            types.Tool(name=t.name, description=t.description, input_schema=t.parameters) for t in toolset.tools])

    async def call_tool(ctx, request) -> types.CallToolResult:
        r = await asyncio.to_thread(toolset.call, request.name, request.arguments)
        return types.CallToolResult(content=[types.TextContent(type="text", text=r.text)], is_error=r.is_error)

    return Server("research", version="1.0", on_list_tools=list_tools, on_call_tool=call_tool)


def serve(toolset: Toolset, port: int | None = None) -> None:
    server = build(toolset)
    if port:
        import uvicorn

        uvicorn.run(server.streamable_http_app(), host="127.0.0.1", port=port, log_level="warning")
        return

    async def main() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    asyncio.run(main())
