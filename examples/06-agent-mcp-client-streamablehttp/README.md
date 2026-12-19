<!--
Copyright 2026 The Dapr Authors
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# MCP Agent with Streamable HTTP transport

This example demonstrates how to build a simple agent that uses tools exposed via the [Model Context Protocol (MCP)](https://modelcontextprotocol.io/introduction) over Streamable HTTP transport. You'll learn how to create MCP tools in a standalone server and connect to them using Streamable HTTP communication.

## Prerequisites

- pip package manager
- OpenAI API key
- Dapr CLI and Docker (for Redis/pub-sub components)

## Environment Setup

```bash
uv venv
# Activate the virtual environment
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate
uv sync --active
```

## Configuration

The example ships with component templates under `resources/`. They include:

- `openai.yaml` for LLM access
- Redis-backed state stores (`agentstatestore`, `agentregistrystore`, `conversationstore`, `workflowstatestore`)
- `messagepubsub.yaml` for pub/sub triggers

### Option 1: Using Environment Variables (Recommended)

1. Create a `.env` file and add your OpenAI key:
```env
OPENAI_API_KEY=your_api_key_here
```

2. Render the templates before running Dapr:
```bash
export $(grep -v '^#' ../../.env | xargs)
temp_resources_folder=$(../resolve_env_templates.py ./components)

dapr run \
  --app-id weatherappmcp-http \
  --app-port 8001 \
  --resources-path "$temp_resources_folder" \
  -- python app.py

rm -rf "$temp_resources_folder"
```

### Option 2: Direct Component Configuration

Edit `resources/openai.yaml` and replace the `value` for `name: key` with your API key. Avoid committing secrets back to source control.

### Additional Components

Run `dapr init` so Redis and the sidecar are available. The provided YAML files already set `actorStateStore: "true"` for the workflow state store.

## Examples

### MCP Tool Creation

First, create MCP tools in `tools.py`:

```python
mcp = FastMCP("TestServer")


@mcp.tool()
async def get_weather(location: str) -> str:
    """Get weather information for a specific location."""
    temperature = random.randint(60, 80)
    return f"{location}: {temperature}F."
```

### Streamable HTTP Server Creation

Set up the server for your MCP tools in `server.py`.

### Agent Creation

`app.py` now mirrors the other MCP examples:

1. Connect to the MCP server via streamable HTTP, fetch tools, and close the client.
2. Configure a `DurableAgent` with pub/sub, memory, registry, and workflow state stores.
3. Host the agent with `AgentRunner.serve(agent, port=8001)` so `/agent/run` is exposed automatically.

### Running the Example

1. Start the MCP server in Streamable HTTP mode:

```bash
uv run python server.py --server_type streamable-http --port 8000
```

2. In another terminal, render the components and start the agent:

```bash
temp_resources_folder=$(../resolve_env_templates.py ./components)
dapr run \
  --app-id weatherappmcp-http \
  --app-port 8001 \
  --resources-path "$temp_resources_folder" \
  -- python app.py
rm -rf "$temp_resources_folder"
```

3. Send a test request to the agent:

```bash
curl -X POST http://localhost:8001/agent/run \
  -H "Content-Type: application/json" \
  -d '{"task": "What is the weather in New York?"}'
```

**Expected output:** The agent will initialize the MCP client, connect to the tools module via Streamable HTTP transport, and fetch weather information for New York using the MCP tools. The results will be stored in state files.

## Key Concepts

### MCP Tool Definition
- The `@mcp.tool()` decorator registers functions as MCP tools
- Each tool has a docstring that helps the LLM understand its purpose

### Streamable HTTP Transport
- Streamable HTTP is a modern, robust transport in MCP that uses standard HTTP(S) for both requests and real-time streaming responses.
- Ideal for cloud-native and distributed deployments—agents and tools can communicate across networks, containers, or Kubernetes clusters.
- Enables advanced features like resumable sessions, stateless operation, and efficient streaming of large or incremental results.
- Multiple agents and clients can connect to the same tool server, each with isolated or shared sessions as needed.

### Dapr Integration
- The `DurableAgent` class creates a service that runs inside a Dapr workflow
- Dapr components (pubsub, state stores) manage message routing and state persistence
- The agent's conversation history and tool calls are saved in Dapr state stores

### Execution Flow
1. MCP server starts with tools exposed via Streamable HTTP endpoint
2. Agent connects to the MCP server via Streamable HTTP transport
3. The agent receives a user query via HTTP
4. The LLM determines which MCP tool to use
5. The agent sends the tool call to the MCP server
6. The server executes the tool and returns the result
7. The agent formulates a response based on the tool result
8. State is saved in the configured Dapr state store

## Troubleshooting

1. **OpenAI API Key**: Ensure your key is present in `.env` or baked into `openai.yaml`.
2. **Server Connection**: If the agent can’t load tools, confirm `server.py` is running in streamable HTTP mode on the correct port.
3. **Dapr Setup**: Redis must be running (installed via `dapr init`). If you see `state store ... is not found`, ensure the rendered components were passed to `dapr run`.
4. **gRPC Deadline**: For longer prompts/responses set `DAPR_API_TIMEOUT_SECONDS=300` so the Dapr client waits beyond the 60 s default.
5. **Dependencies**: Run `pip install -r requirements.txt` to install `dapr-agents`, `starlette`, and other requirements.

## Next Steps

After completing this example, you might want to explore:
- Creating more complex MCP tools with actual API integrations
- Deploying your agent as a Dapr microservice in Kubernetes
- Exploring the [MCP specification](https://modelcontextprotocol.io/) for advanced usage

### Connecting to a Remote Streamable HTTP MCP Server

`remote_agent.py` pairs with the local `server.py` by default (`http://localhost:8000/mcp/`), and also lets you pass any remote Streamable HTTP MCP endpoint via `--url` or `MCP_SERVER_URL`. For example, you can test against the public [battle.training](https://battle.training) MCP endpoint (`https://api.battle.training/mcp`), which exposes arena tools (seasons, ladders, rules, matches) without authentication at the time of writing.

> **Security note:** Tool descriptions and tool outputs returned by any third-party remote MCP server are untrusted input to the LLM. Review the tools a remote server exposes before connecting an agent with write permissions or state side effects.

1. Inspect the tools exposed by a remote endpoint without needing `OPENAI_API_KEY` or a local server:

```bash
uv run python remote_agent.py --url https://api.battle.training/mcp --server-name battle_training --list-tools
```

2. Run the `DurableAgent` against a remote MCP server (if you override `--port`, update `--app-port` to match):

```bash
temp_resources_folder=$(../resolve_env_templates.py ./components)
dapr run \
  --app-id remoteappmcp-http \
  --app-port 8001 \
  --resources-path "$temp_resources_folder" \
  -- python remote_agent.py --url https://api.battle.training/mcp --server-name battle_training --port 8001
rm -rf "$temp_resources_folder"
```

3. Send a test request:

```bash
curl -X POST http://localhost:8001/agent/run \
  -H "Content-Type: application/json" \
  -d '{"task": "Show the current battle.training ladder top 5 and summarize the rules."}'
```

