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

import argparse
import asyncio
import logging
import os
import sys

from dapr_agents import DurableAgent
from dapr_agents.agents.configs import (
    AgentExecutionConfig,
    AgentMemoryConfig,
    AgentPubSubConfig,
    AgentRegistryConfig,
    AgentStateConfig,
)
from dapr_agents.memory import ConversationDaprStateMemory
from dapr_agents.storage.daprstores.stateservice import StateStoreService
from dapr_agents.tool.mcp import MCPClient
from dapr_agents.workflow.runners import AgentRunner
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Defaults match the local server in app.py; override via --url or MCP_SERVER_URL
# to connect to a remote Streamable HTTP MCP server.
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://localhost:8000/mcp/")
MCP_SERVER_NAME = os.getenv("MCP_SERVER_NAME", "local")


async def _load_mcp_tools(server_name: str, url: str) -> list:
    client = MCPClient()
    try:
        await client.connect_streamable_http(
            server_name=server_name,
            url=url,
        )
        return client.get_all_tools()
    finally:
        # Matches app.py teardown handling for anyio cancel-scope exit in MCPClient.close().
        try:
            await client.close()
        except RuntimeError as exc:
            if "Attempted to exit cancel scope" not in str(exc):
                raise


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Connect a Dapr DurableAgent to a local or remote Streamable HTTP MCP server."
    )
    parser.add_argument(
        "--url",
        default=MCP_SERVER_URL,
        help="Streamable HTTP MCP server URL (defaults to MCP_SERVER_URL or http://localhost:8000/mcp/).",
    )
    parser.add_argument(
        "--server-name",
        default=MCP_SERVER_NAME,
        help="Logical name for the MCP server.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8001,
        help="HTTP port for AgentRunner.serve() (must match --app-port when running under dapr run).",
    )
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="List discovered MCP tools and exit without starting DurableAgent.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO)
    args = _parse_args()

    try:
        tools = asyncio.run(_load_mcp_tools(args.server_name, args.url))
    except Exception:
        logger.exception("Failed to load MCP tools from %s", args.url)
        sys.exit(1)

    if args.list_tools:
        print(f"Discovered {len(tools)} tools from {args.url}:")
        for tool in tools:
            name = getattr(tool, "name", str(tool))
            desc = (getattr(tool, "description", "") or "").splitlines()[0:1]
            summary = desc[0] if desc else ""
            print(f"  - {name}: {summary}" if summary else f"  - {name}")
        return

    # asyncio.run closes its loop; create a fresh default for sync wiring.
    asyncio.set_event_loop(asyncio.new_event_loop())

    pubsub = AgentPubSubConfig(
        pubsub_name="messagepubsub",
        agent_topic="mcp.requests",
        broadcast_topic="agents.broadcast",
    )
    state = AgentStateConfig(
        store=StateStoreService(store_name="agentstatestore"),
    )
    registry = AgentRegistryConfig(
        store=StateStoreService(store_name="agentregistrystore"),
        team_name="mcp-team",
    )
    execution = AgentExecutionConfig(max_iterations=4)
    memory = AgentMemoryConfig(
        store=ConversationDaprStateMemory(
            store_name="conversationstore",
        )
    )

    agent = DurableAgent(
        name="RemoteMcpAgent",
        role="Streamable HTTP MCP Assistant",
        goal="Inspect and invoke tools exposed by a configured Streamable HTTP MCP server.",
        instructions=[
            "Answer clearly and concisely.",
            "Use the configured MCP tools when live data improves accuracy.",
        ],
        tools=tools,
        pubsub=pubsub,
        registry=registry,
        execution=execution,
        memory=memory,
        state=state,
    )

    runner = AgentRunner()
    try:
        runner.serve(agent, port=args.port)
    finally:
        runner.shutdown(agent)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
