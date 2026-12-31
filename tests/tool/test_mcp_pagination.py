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

"""MCPClient loads every page of a paginated tools/list and prompts/list."""

from mcp import types
from mcp.server.lowlevel import Server
from mcp.shared.memory import create_connected_server_and_client_session

from dapr_agents.tool import AgentTool
from dapr_agents.tool.mcp import MCPClient

_PAGES = {None: ("page-2", 0), "page-2": (None, 1)}


def _paginated_server() -> Server:
    """A server that returns its tools and prompts one per page."""
    server = Server("paged")

    @server.list_tools()
    async def list_tools(request: types.ListToolsRequest) -> types.ListToolsResult:
        cursor = request.params.cursor if request.params else None
        next_cursor, i = _PAGES[cursor]
        tool = types.Tool(
            name=f"tool_{i}", description=f"Tool {i}", inputSchema={"type": "object"}
        )
        return types.ListToolsResult(tools=[tool], nextCursor=next_cursor)

    @server.list_prompts()
    async def list_prompts(
        request: types.ListPromptsRequest,
    ) -> types.ListPromptsResult:
        cursor = request.params.cursor if request.params else None
        next_cursor, i = _PAGES[cursor]
        return types.ListPromptsResult(
            prompts=[types.Prompt(name=f"prompt_{i}")], nextCursor=next_cursor
        )

    return server


async def test_loads_tools_from_every_page():
    client = MCPClient()
    async with create_connected_server_and_client_session(
        _paginated_server()
    ) as session:
        tools = await client._load_tools_from_session("srv", session)
    assert sorted(t.name for t in tools) == ["srv_tool_0", "srv_tool_1"]


async def test_from_mcp_session_loads_tools_from_every_page():
    async with create_connected_server_and_client_session(
        _paginated_server()
    ) as session:
        tools = await AgentTool.from_mcp_session(session)
    assert len(tools) == 2


async def test_loads_prompts_from_every_page():
    client = MCPClient()
    async with create_connected_server_and_client_session(
        _paginated_server()
    ) as session:
        prompts = await client._load_prompts_from_session("srv", session)
    assert sorted(prompts) == ["prompt_0", "prompt_1"]
