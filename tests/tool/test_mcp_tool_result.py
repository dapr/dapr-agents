#
# Copyright 2026 The Dapr Authors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""AgentTool.from_mcp passes the server's tool result through unchanged."""

from mcp import types
from mcp.server.lowlevel import Server
from mcp.shared.memory import create_connected_server_and_client_session

from dapr_agents.tool import AgentTool


def _weather_server() -> Server:
    """A server whose one tool fails for an unknown city."""
    server = Server("weather")

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [
            types.Tool(
                name="get_weather",
                description="Weather for a city",
                inputSchema={
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            )
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> types.CallToolResult:
        if arguments["city"] == "Atlantis":
            return types.CallToolResult(
                isError=True,
                content=[types.TextContent(type="text", text="Unknown city: Atlantis")],
            )
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="Sunny, 21C")]
        )

    return server


async def _call(city: str) -> types.CallToolResult:
    async with create_connected_server_and_client_session(_weather_server()) as session:
        (tool,) = await AgentTool.from_mcp_session(session)
        return await tool.arun(city=city)


async def test_failed_tool_call_is_reported_as_error():
    result = await _call("Atlantis")
    assert result.isError is True
    assert [c.text for c in result.content] == ["Unknown city: Atlantis"]


async def test_successful_tool_call_keeps_the_tool_text():
    result = await _call("Paris")
    assert result.isError is False
    assert [c.text for c in result.content] == ["Sunny, 21C"]
