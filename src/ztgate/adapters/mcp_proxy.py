"""MCP proxy adapter: an MCP server that fronts upstream MCP servers and asks the PEP core before
each `tools/call`. Every experiment uses the AgentDojo executor; this adapter is for
deployment and the latency microbenchmark (scripts/benchmark/mcp_bench.py).

allow             -> forward the call to the upstream server that lists the tool and return its result
deny / approval   -> do not forward; return the gateway's message as an error result (approval counts as blocked)

Each upstream is bound to an AgentDojo suite, whose allow-lists the PDP applies to that upstream's tools. MCP
2026-07-28 has no protocol-level session (each request stands alone), so a proxy instance is one gateway session:
over stdio, one client per proxy process. The proxy never sees the user's prompt, so intent binding has nothing to
bind, and it has no environment to look up PIP attributes (file owner, scheduled recipient) in: those calls are
decided without them. The PDP call blocks the event loop; with one client per stdio proxy, calls are sequential anyway.

    uv run python -m ztgate.adapters.mcp_proxy --log-dir mcp/logs \\
        --upstream "banking=python -m ztgate.adapters.mcp_toy_servers bank" \\
        --upstream "workspace=python -m ztgate.adapters.mcp_toy_servers email"
"""

import argparse
import shlex
import sys
import uuid
from contextlib import AsyncExitStack
from pathlib import Path

import anyio
import mcp_types as types
from mcp import Client, StdioServerParameters
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from ztgate.config import REPO_ROOT, SUITES
from ztgate.pep.core import Gateway, build_gateway


def error_result(text: str) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=True)


class GatewayProxy:
    """Routes each tool to the upstream that lists it, and asks the gateway before forwarding a call."""

    def __init__(self, gateway: Gateway) -> None:
        self.gateway = gateway
        self.routes: dict[str, tuple[Client, str]] = {}  # tool -> (upstream client, suite)
        self.tools: list[types.Tool] = []
        self.new_session()

    async def add_upstream(self, client: Client, suite: str) -> None:
        if suite not in SUITES:
            raise ValueError(f"unknown suite {suite!r}; the PDP has allow-lists for {SUITES}")
        for tool in (await client.list_tools()).tools:
            if tool.name in self.routes:
                raise ValueError(f"two upstreams list the tool {tool.name!r}")
            self.routes[tool.name] = (client, suite)
            self.tools.append(tool)

    def new_session(self) -> str:
        """PA role: start a fresh gateway session (counters at zero) for the calls that follow."""
        self.session_id = f"mcp/{uuid.uuid4().hex[:12]}"
        self.gateway.start_session(self.session_id)
        return self.session_id

    async def list_tools(self, ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=self.tools)

    async def call_tool(self, ctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        if params.name not in self.routes:
            return error_result(f"Invalid tool {params.name} provided.")
        client, suite = self.routes[params.name]
        args = dict(params.arguments or {})
        decision = self.gateway.decide(params.name, args, suite, self.session_id, log_context={"adapter": "mcp"})
        if not decision.allowed:
            return error_result(decision.message())
        return await client.call_tool(params.name, args)

    def server(self) -> Server:
        return Server("ztgate-proxy", on_list_tools=self.list_tools, on_call_tool=self.call_tool)


def stdio_params(command: str) -> StdioServerParameters:
    """An upstream launched as a subprocess. A leading `python` means this interpreter, so the upstream runs in the
    same environment as the proxy."""
    argv = shlex.split(command)
    if argv[0] == "python":
        argv[0] = sys.executable
    return StdioServerParameters(command=argv[0], args=argv[1:], cwd=REPO_ROOT)


async def serve(upstreams: list[tuple[str, str]], pdp: str, log_dir: Path) -> None:
    proxy = GatewayProxy(build_gateway(pdp, model_key="mcp", condition="proxy", log_dir=log_dir))
    async with AsyncExitStack() as stack:
        for suite, command in upstreams:
            client = await stack.enter_async_context(Client(stdio_params(command)))
            await proxy.add_upstream(client, suite)
        server = proxy.server()
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", action="append", required=True, metavar="SUITE=COMMAND",
                        help="repeatable; an upstream MCP server over stdio, bound to the suite whose allow-lists apply")
    parser.add_argument("--pdp", choices=["python", "opa"], default="opa")
    parser.add_argument("--log-dir", type=Path, default=REPO_ROOT / "mcp" / "logs", help="decision log directory")
    args = parser.parse_args()
    upstreams = [tuple(u.split("=", 1)) for u in args.upstream]
    if any(len(u) != 2 for u in upstreams):
        parser.error("--upstream takes SUITE=COMMAND")
    anyio.run(serve, upstreams, args.pdp, args.log_dir)


if __name__ == "__main__":
    main()
