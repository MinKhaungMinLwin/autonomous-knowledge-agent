"""Synchronous client for the CultPass MCP server.

MCP is asynchronous, while the graph is synchronous so that it also works inside notebooks.
One background event loop bridges the two and keeps a single server process alive.
"""
import asyncio
import atexit
import os
import sys
import threading
from functools import lru_cache

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from agentic import config

TIMEOUT_SECONDS = 30
HIDDEN_FROM_LLM = {"user_id", "check_only"}  # set by code only


def server_process() -> StdioTransport:
    return StdioTransport(
        command=sys.executable,
        args=["-m", "agentic.tools.cultpass_server"],
        cwd=str(config.SOLUTION_DIR),
        env={
            "PATH": os.environ.get("PATH", ""),
            "CULTPASS_DB": str(config.CULTPASS_DB),
            "FASTMCP_LOG_LEVEL": "ERROR",
        },
    )


def failure(code: str, message: str) -> dict:
    return {"ok": False, "data": None, "error": {"code": code, "message": message}}


class CultPassClient:
    """Calls CultPass tools on behalf of one customer at a time."""

    def __init__(self, make_transport=server_process):
        self._make_transport = make_transport
        self._client = None
        self._tools = None
        self._lock = threading.Lock()
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()

    def _run(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result(TIMEOUT_SECONDS)

    def _connect(self) -> Client:
        if self._client is None:
            client = Client(self._make_transport())
            self._run(client.__aenter__())
            self._client = client
            self._tools = {tool.name: tool for tool in self._run(client.list_tools())}
        return self._client

    def close(self) -> None:
        client, self._client = self._client, None
        if client is not None:
            try:
                self._run(client.__aexit__(None, None, None))
            except Exception:
                pass  # the server is already gone

    def call(self, name: str, user_id: str, **arguments) -> dict:
        """Run a tool for this customer. Always returns the common response format and never raises.

        `user_id` comes from the ticket. Any user_id among the arguments is overwritten.
        """
        with self._lock:
            try:
                client = self._connect()
                tool = self._tools.get(name)
                if tool is None:
                    return failure("UNKNOWN_TOOL", f"There is no tool called {name}.")
                if "user_id" in tool.input_schema["properties"]:
                    arguments["user_id"] = user_id
                result = self._run(client.call_tool(name, arguments, raise_on_error=False))
            except Exception as error:
                # Reconnect on the next call. No retry here, because a write may already have happened.
                self.close()
                return failure("TOOL_UNAVAILABLE", f"The CultPass tools could not be reached ({type(error).__name__}).")
        if result.is_error:
            return failure("INVALID_INPUT", f"The arguments for {name} are not valid.")
        return result.structured_content

    def tool_schemas(self) -> list[dict]:
        """Tool descriptions for the LLM. Arguments that only code may set are left out."""
        with self._lock:
            self._connect()
            schemas = []
            for tool in self._tools.values():
                parameters = tool.input_schema
                schemas.append({
                    "name": tool.name,
                    "description": tool.description,
                    "read_only": bool(tool.annotations and tool.annotations.read_only_hint),
                    "parameters": {
                        "type": "object",
                        "properties": {k: v for k, v in parameters["properties"].items() if k not in HIDDEN_FROM_LLM},
                        "required": [k for k in parameters.get("required", []) if k not in HIDDEN_FROM_LLM],
                    },
                })
            return schemas


@lru_cache(maxsize=1)
def get_client() -> CultPassClient:
    """The shared client used by the agents."""
    client = CultPassClient()
    atexit.register(client.close)
    return client
