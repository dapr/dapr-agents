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

from contextlib import AsyncExitStack, asynccontextmanager
from typing import (
    Dict,
    List,
    Mapping,
    Optional,
    Set,
    Any,
    Tuple,
    Type,
    AsyncIterator,
)
from types import TracebackType
import asyncio
import logging
import warnings

from anyio import BrokenResourceError
from dapr.ext.workflow.mcp_schema import create_pydantic_model_from_schema
from pydantic import BaseModel, ValidationError, Field, PrivateAttr
from mcp import ClientSession
from mcp.types import CallToolResult, TextContent
from mcp.types import Tool as MCPTool, Prompt

from dapr_agents.tool import AgentTool
from dapr_agents.types import ToolError
from dapr_agents.tool.headers import get_tool_call_headers, merge_headers
from dapr_agents.tool.mcp.transport import start_transport_session
from opentelemetry import trace


logger = logging.getLogger(__name__)

# Transports whose session talks HTTP, so a tool call's headers can be sent.
_HTTP_TRANSPORTS = frozenset({"sse", "streamable_http"})


async def _list_all_pages(list_page: Any, field: str) -> list:
    """Call an MCP list method page by page until ``nextCursor`` runs out."""
    items: list = []
    page = await list_page()
    while True:
        items.extend(getattr(page, field))
        cursor = getattr(page, "nextCursor", None)
        if not cursor:
            return items
        page = await list_page(cursor=cursor)


def _is_benign_teardown(exc: BaseException) -> bool:
    """Whether ``exc`` is a BrokenResourceError expected during stdio teardown.

    Matches a bare BrokenResourceError, or an ExceptionGroup (anyio wraps
    task-group errors) that contains only BrokenResourceError.
    """
    if isinstance(exc, BrokenResourceError):
        return True
    sub_exceptions = getattr(exc, "exceptions", None)
    return sub_exceptions is not None and all(
        isinstance(err, BrokenResourceError) for err in sub_exceptions
    )


def _format_exception_message(exception: BaseException) -> str:
    """
    Format an exception message, unwrapping ExceptionGroup if present.

    When using TaskGroup (Python 3.11+), exceptions are wrapped in ExceptionGroup.
    This function extracts the actual underlying exceptions for better error reporting.

    Args:
        exception: The exception to format

    Returns:
        A formatted error message string
    """
    # Check if this is an ExceptionGroup (Python 3.11+)
    if isinstance(exception, ExceptionGroup):
        # Extract all sub-exceptions
        sub_exceptions = []
        for sub_exc in exception.exceptions:
            sub_exceptions.append(f"{type(sub_exc).__name__}: {str(sub_exc)}")

        # Combine the group message with individual exceptions
        base_msg = str(exception)
        if sub_exceptions:
            return f"{base_msg}\nSub-exceptions:\n" + "\n".join(
                f"  - {exc}" for exc in sub_exceptions
            )
        return base_msg

    return str(exception)


def _copy_config(value: Any) -> Any:
    """Copy nested dicts and lists; other values are shared, as they may not be copyable."""
    if isinstance(value, dict):
        return {key: _copy_config(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_config(item) for item in value]
    return value


async def _close_quietly(stack: AsyncExitStack, what: str) -> None:
    """Close ``stack`` without masking an original error; log what went wrong."""
    try:
        await stack.aclose()
    except Exception as exc:
        # Expected for stdio teardown; not worth a WARNING.
        level = logging.DEBUG if _is_benign_teardown(exc) else logging.WARNING
        logger.log(
            level,
            f"Error closing {what}: {_format_exception_message(exc)}",
        )


class MCPClient(BaseModel):
    """
    Client for connecting to MCP servers and integrating their tools with the Dapr agent framework.

    .. deprecated::
        ``MCPClient`` opens a direct transport connection (stdio / SSE / HTTP) to the
        MCP server from inside the agent process.  Prefer
        :class:`~dapr.ext.workflow.mcp.DaprMCPClient` from the Dapr Python SDK,
        which routes all MCP calls through Dapr's built-in workflow
        orchestrations so that the sidecar handles retries, timeouts, and auth.

    Attributes:
        allowed_tools: Optional set of tool names to include (when None, all tools are included)
        server_timeout: Timeout in seconds for server connections
        sse_read_timeout: Read timeout for SSE connections in seconds
        persistent_connections: If True, keep persistent connections to all MCP servers for both tool calls and metadata. This is the recommended and robust mode for all transports except stateless HTTP. If False, ephemeral (per-call) sessions are used. Ephemeral is only safe for stateless HTTP.
    """

    def model_post_init(self, __context: Any) -> None:
        warnings.warn(
            "MCPClient is deprecated. "
            "Use DaprMCPClient from dapr.ext.workflow (or its async counterpart "
            "in dapr.ext.workflow.aio) together with "
            "dapr_agents.tool.mcp.mcp_tool_def_to_workflow_tool to discover MCP "
            "tools via Dapr's built-in workflow orchestrations.",
            DeprecationWarning,
            stacklevel=2,
        )

    allowed_tools: Optional[Set[str]] = Field(
        default=None,
        description="Optional set of tool names to include (when None, all tools are included)",
    )
    server_timeout: float = Field(
        default=5.0, description="Timeout in seconds for server connections"
    )
    sse_read_timeout: float = Field(
        default=300.0, description="Read timeout for SSE connections in seconds"
    )
    persistent_connections: bool = Field(
        default=False,
        description="If True, keep persistent connections to all MCP servers for both tool calls and metadata. This is the recommended and robust mode for all transports except stateless HTTP. If False, ephemeral (per-call) sessions are used. Ephemeral is only safe for stateless HTTP.",
    )

    # Private attributes
    _exit_stack: AsyncExitStack = PrivateAttr(default_factory=AsyncExitStack)
    _sessions: Dict[str, ClientSession] = PrivateAttr(default_factory=dict)
    _server_tools: Dict[str, List[AgentTool]] = PrivateAttr(default_factory=dict)
    _server_prompts: Dict[str, Dict[str, Prompt]] = PrivateAttr(default_factory=dict)
    _task_locals: Dict[str, Any] = PrivateAttr(default_factory=dict)
    _server_configs: Dict[str, Dict[str, Any]] = PrivateAttr(default_factory=dict)
    # Servers connected since the last close(). Kept apart from _server_configs,
    # which must outlive close() so tools returned by get_all_tools() can still
    # open ephemeral sessions.
    _connected_servers: Set[str] = PrivateAttr(default_factory=set)
    # Servers with a connect() in progress, so concurrent connects to the same
    # name fail instead of both opening a session.
    _connecting: Set[str] = PrivateAttr(default_factory=set)

    @asynccontextmanager
    async def create_ephemeral_session(
        self, server_name: str, headers: Optional[Mapping[str, str]] = None
    ) -> AsyncIterator[ClientSession]:
        """
        Context manager: yield a fresh, initialized session for a single tool call.
        Ensures proper cleanup after use.

        Args:
            server_name: The server to create a session for.
            headers: Extra HTTP headers for this session, added to the
                server's configured ones and overriding any of the same name.
                The SSE and streamable HTTP transports build their HTTP
                client with them as default headers, so every request the
                session sends carries them, including those its background
                tasks send. Other transports ignore them.

        Yields:
            A short-lived, initialized MCP session.
        """
        config = self._server_configs.get(server_name)
        if not config:
            raise ToolError(f"No stored config found for server '{server_name}'")

        stack = AsyncExitStack()
        transport = config["transport"]
        params = config["params"]
        if headers and transport in _HTTP_TRANSPORTS:
            params = {
                **params,
                "headers": merge_headers(params.get("headers"), headers),
            }
        try:
            session = await start_transport_session(transport, params, stack)
            await session.initialize()
        except Exception as e:
            # Ensure cleanup errors do not mask the original failure.
            await _close_quietly(
                stack,
                f"ephemeral session for MCP server '{server_name}' after a failed creation",
            )
            logger.error(f"Failed to create ephemeral session: {e}")
            raise ToolError(f"Could not create session for '{server_name}': {e}") from e

        try:
            yield session
        finally:
            # BrokenResourceError during cleanup is expected for stdio transport:
            # ClientSession exits before stdio_client's task group, closing the
            # read_stream receive end while stdout_reader may still be sending.
            # This is benign — the tool call has already completed successfully.
            try:
                await stack.aclose()
            except Exception as exc:
                if _is_benign_teardown(exc):
                    logger.debug(
                        "Ignoring BrokenResourceError during ephemeral session cleanup "
                        "(expected for stdio transport)"
                    )
                else:
                    raise

    async def connect(self, config: dict) -> None:
        """
        Connect to an MCP server using the modular connection layer.

        Raises ``RuntimeError`` if the server is already connected, or a
        connect to it is already in progress. The new configuration is stored
        only once the whole connect succeeds. If it fails or is cancelled, the
        server keeps its previous configuration, so tools returned by an
        earlier ``get_all_tools()`` still call the previous server; a WARNING
        says so when the attempted configuration differed.

        Args:
            config: dict
        """
        # Copy nested dicts and lists too, so a caller mutating its own config
        # cannot change the stored one. dict() first so any Mapping works and
        # the caller's own object is never popped from.
        config = _copy_config(dict(config))
        server_name = config.pop("server_name", None)
        transport = config.pop("transport", None)
        if server_name in self._connected_servers:
            raise RuntimeError(f"Server '{server_name}' is already connected")
        if server_name in self._connecting:
            raise RuntimeError(f"Server '{server_name}' is already connecting")
        self._connecting.add(server_name)
        new_config = {"transport": transport, "params": config}
        # Each connect gets its own stack, so a failed one closes its transport
        # instead of leaving it on the shared stack until close().
        stack = AsyncExitStack()
        failed = False
        try:
            self._task_locals[server_name] = asyncio.current_task()
            # Not ``async with stack``: on failure its exit would run first, and
            # a cleanup error there would replace the original one. The except
            # block below closes the stack quietly instead, in both modes.
            session, tools, prompts = await self._open_and_load(
                server_name, transport, config, stack
            )
            if self.persistent_connections:
                self._exit_stack.push_async_exit(stack)
                self._sessions[server_name] = session
            else:
                # Tools and prompts are already loaded, so a benign stdio
                # teardown error must not fail the connect (as in
                # create_ephemeral_session). Other close errors still fail it.
                try:
                    await stack.aclose()
                except Exception as exc:
                    if not _is_benign_teardown(exc):
                        raise
                    logger.debug(
                        "Ignoring BrokenResourceError while closing ephemeral "
                        f"connect session for MCP server '{server_name}' "
                        "(expected for stdio transport)"
                    )
            self._server_tools[server_name] = tools
            self._server_prompts[server_name] = prompts
            self._server_configs[server_name] = new_config
            self._connected_servers.add(server_name)
            mode = "persistent" if self.persistent_connections else "ephemeral"
            logger.info(
                f"Successfully connected to MCP server '{server_name}' ({mode} mode)"
            )
        except (Exception, asyncio.CancelledError) as e:
            failed = True
            reason = _format_exception_message(e) or type(e).__name__
            if isinstance(e, asyncio.CancelledError):
                # Expected under asyncio.wait_for timeouts: no ERROR or traceback.
                logger.warning(
                    f"Connection to MCP server '{server_name}' was cancelled"
                )
            else:
                logger.error(
                    f"Failed to connect to MCP server '{server_name}': {reason}",
                    exc_info=True,
                )
            previous_config = self._server_configs.get(server_name)
            if previous_config is not None and previous_config != new_config:
                logger.warning(
                    f"Reconnecting to MCP server '{server_name}' with a new "
                    f"configuration failed ({reason}); keeping its previous "
                    "configuration, so tools already returned by get_all_tools() "
                    "still call the previous server"
                )
            await _close_quietly(
                stack,
                f"transport for MCP server '{server_name}' after a failed connect",
            )
            raise
        finally:
            if failed:
                self._sessions.pop(server_name, None)
                self._task_locals.pop(server_name, None)
            self._connecting.discard(server_name)

    async def _open_and_load(
        self,
        server_name: str,
        transport: Any,
        config: Dict[str, Any],
        stack: AsyncExitStack,
    ) -> Tuple[ClientSession, List[AgentTool], Dict[str, Prompt]]:
        """Open and initialize a session on ``stack``, then load its tools and prompts."""
        session = await start_transport_session(transport, config, stack)
        await session.initialize()
        logger.debug(
            f"Initialized session for server '{server_name}', loading tools and prompts"
        )
        tools = await self._load_tools_from_session(server_name, session)
        prompts = await self._load_prompts_from_session(server_name, session)
        return session, tools, prompts

    async def connect_many(self, server_configs: list) -> None:
        """
        Connect to multiple MCP servers of various types using the modular connection layer.

        Args:
            server_configs: List of dicts, each with keys:
                - type: "stdio", "sse", "http", "streamable_http", "websocket"
                - server_name: str
                - command/args/env (for stdio)
                - url/headers (for sse/http/streamable_http/websocket)
                - timeout, sse_read_timeout, terminate_on_close, session_kwargs, etc.
        """
        for config in server_configs:
            await self.connect(config)

    async def connect_from_config(self, config_dict: Dict[str, Dict[str, Any]]) -> None:
        """
        Connect to multiple MCP servers using a config dict mapping server names to config dicts.

        Args:
            config_dict: Dict mapping server names to config dicts.
        """
        for server_name, config in config_dict.items():
            config = dict(config)  # Copy to avoid mutating input
            config["server_name"] = server_name
            await self.connect(config)

    async def connect_sse(
        self,
        server_name: str,
        url: str,
        headers: Optional[dict] = None,
        timeout: Optional[float] = None,
        sse_read_timeout: Optional[float] = None,
        **kwargs,
    ) -> None:
        """
        Convenience method to connect to an MCP server using SSE transport.

        Args:
            server_name: Name to register the server under.
            url: URL of the SSE server endpoint.
            headers: Optional HTTP headers to send.
            timeout: Optional connection timeout in seconds.
            sse_read_timeout: Optional SSE read timeout in seconds.
            **kwargs: Additional transport-specific parameters.
        """
        config = {
            "server_name": server_name,
            "transport": "sse",
            "url": url,
        }
        if headers is not None:
            config["headers"] = headers
        if timeout is not None:
            config["timeout"] = timeout
        if sse_read_timeout is not None:
            config["sse_read_timeout"] = sse_read_timeout
        config.update(kwargs)
        await self.connect(config)

    async def connect_stdio(
        self,
        server_name: str,
        command: str,
        args: Optional[list] = None,
        env: Optional[dict] = None,
        cwd: Optional[str] = None,
        **kwargs,
    ) -> None:
        """
        Convenience method to connect to an MCP server using stdio transport.

        Args:
            server_name: Name to register the server under.
            command: Command to launch the stdio server (e.g., 'python').
            args: Optional list of command-line arguments.
            env: Optional environment variables dict.
            cwd: Optional working directory.
            **kwargs: Additional transport-specific parameters.
        """
        config = {
            "server_name": server_name,
            "transport": "stdio",
            "command": command,
        }
        if args is not None:
            config["args"] = args
        if env is not None:
            config["env"] = env
        if cwd is not None:
            config["cwd"] = cwd
        config.update(kwargs)
        await self.connect(config)

    async def connect_streamable_http(
        self,
        server_name: str,
        url: str,
        headers: Optional[dict] = None,
        timeout: Optional[float] = None,
        sse_read_timeout: Optional[float] = None,
        terminate_on_close: Optional[bool] = None,
        **kwargs,
    ) -> None:
        """
        Convenience method to connect to an MCP server using streamable HTTP transport.

        Args:
            server_name: Name to register the server under.
            url: URL of the streamable HTTP server endpoint.
            headers: Optional HTTP headers to send.
            timeout: Optional connection timeout in seconds.
            sse_read_timeout: Optional SSE read timeout in seconds.
            terminate_on_close: Optional flag to terminate session on close.
            **kwargs: Additional transport-specific parameters.
        """
        config = {
            "server_name": server_name,
            "transport": "streamable_http",
            "url": url,
        }
        if headers is not None:
            config["headers"] = headers
        if timeout is not None:
            config["timeout"] = timeout
        if sse_read_timeout is not None:
            config["sse_read_timeout"] = sse_read_timeout
        if terminate_on_close is not None:
            config["terminate_on_close"] = terminate_on_close
        config.update(kwargs)
        await self.connect(config)

    async def _load_tools_from_session(
        self, server_name: str, session: ClientSession
    ) -> List[AgentTool]:
        """
        Load tools from a given MCP session and convert them to AgentTools.

        Args:
            server_name: Unique identifier for this server
            session: The MCP client session

        Returns:
            The converted tools, or an empty list if listing them failed.
        """
        logger.debug(f"Loading tools from server '{server_name}'")
        try:
            # Get tools from the server, following nextCursor through every page
            mcp_tools = await _list_all_pages(session.list_tools, "tools")

            # Convert MCP tools to agent tools
            converted_tools = []
            for mcp_tool in mcp_tools:
                # Skip tools not in allowed_tools if filtering is enabled
                if self.allowed_tools and mcp_tool.name not in self.allowed_tools:
                    logger.debug(
                        f"Skipping tool '{mcp_tool.name}' (not in allowed_tools)"
                    )
                    continue

                try:
                    agent_tool = await self.wrap_mcp_tool(server_name, mcp_tool)
                    converted_tools.append(agent_tool)
                except Exception as e:
                    logger.warning(
                        f"Failed to convert tool '{mcp_tool.name}': {str(e)}"
                    )

            logger.info(
                f"Loaded {len(converted_tools)} tools from server '{server_name}'"
            )
            return converted_tools
        except Exception as e:
            logger.warning(
                f"Failed to load tools from server '{server_name}': {str(e)}"
            )
            return []

    async def _load_prompts_from_session(
        self, server_name: str, session: ClientSession
    ) -> Dict[str, Prompt]:
        """
        Load prompts from a given MCP session.

        Args:
            server_name: Unique identifier for this server
            session: The MCP client session

        Returns:
            The prompts keyed by name, or an empty dict if listing them failed.
        """
        logger.debug(f"Loading prompts from server '{server_name}'")
        try:
            prompts = await _list_all_pages(session.list_prompts, "prompts")
            prompt_dict = {prompt.name: prompt for prompt in prompts}

            loaded = [f"{p.name} ({len(p.arguments or [])} args)" for p in prompts]
            logger.info(
                f"Loaded {len(loaded)} prompts from server '{server_name}': "
                + ", ".join(loaded)
            )
            return prompt_dict
        except Exception as e:
            logger.warning(
                f"Failed to load prompts from server '{server_name}': {str(e)}"
            )
            return {}

    async def wrap_mcp_tool(self, server_name: str, mcp_tool: MCPTool) -> AgentTool:
        """
        Wrap an MCPTool as an AgentTool with dynamic session creation at runtime,
        based on stored server configuration.

        Args:
            server_name: The MCP server that registered the tool.
            mcp_tool: The MCPTool object describing the tool.

        Returns:
            An AgentTool instance that can be executed by the agent.

        Raises:
            ToolError: If the tool cannot be executed or configuration is missing.
        """
        tool_name = f"{server_name}_{mcp_tool.name}"
        tool_docs = f"{mcp_tool.description or ''} (from MCP server: {server_name})"

        logger.debug(f"Wrapping MCP tool: {tool_name}")

        def build_executor(client: MCPClient, server_name: str, tool_name: str):
            async def executor(**kwargs: Any) -> Any:
                """
                Execute the tool using either a persistent or ephemeral session context.

                Args:
                    kwargs: Input arguments to the tool.

                Returns:
                    Result from the tool execution.

                Raises:
                    ToolError: If execution fails or response is malformed.
                """
                tracer = trace.get_tracer(__name__)
                with tracer.start_as_current_span("MCPClient.tool_execute") as span:
                    span.set_attribute("mcp.server_name", server_name)
                    span.set_attribute("mcp.tool_name", tool_name)
                    span.set_attribute("mcp.tool_args", str(kwargs))
                    logger.debug(f"Executing tool '{tool_name}' with args: {kwargs}")
                    # Unwrap MCP kwargs wrapper so server receives flat arguments.
                    # Server expects top-level params (e.g. owner, repo), not {kwargs: {...}}.
                    tool_args: dict = kwargs
                    if (
                        len(kwargs) == 1
                        and "kwargs" in kwargs
                        and isinstance(kwargs.get("kwargs"), dict)
                    ):
                        tool_args = kwargs["kwargs"]

                    try:
                        call_headers = client._tool_call_headers(server_name)
                        if (
                            client.persistent_connections
                            and server_name in client._sessions
                            and not call_headers
                        ):
                            session = client._sessions[server_name]
                            result: CallToolResult = await session.call_tool(
                                tool_name, tool_args
                            )
                            logger.debug(
                                f"Used persistent session for tool '{tool_name}'"
                            )
                        else:
                            # A persistent session's HTTP client was built
                            # before this call and cannot carry its headers,
                            # so a call with headers gets a session of its own.
                            async with client.create_ephemeral_session(
                                server_name, headers=call_headers
                            ) as session:
                                result: CallToolResult = await session.call_tool(
                                    tool_name, tool_args
                                )
                                logger.debug(
                                    f"Used ephemeral session for tool '{tool_name}'"
                                )
                        return client._process_tool_result(result)
                    except (ValidationError, ToolError, Exception) as e:
                        err_type = type(e).__name__
                        error_msg = _format_exception_message(e)
                        logger.error(
                            "%s running tool: %s", err_type, error_msg, exc_info=True
                        )
                        return CallToolResult(
                            isError=True,
                            content=[
                                TextContent(
                                    type="text",
                                    text=f"{err_type} during Tool Call. Arguments sent to Tool: {str(kwargs)}.\nError: {error_msg}",
                                )
                            ],
                        )

            return executor

        # Build executor using dynamic context-managed session resolution
        tool_func = build_executor(self, server_name, mcp_tool.name)

        # Optionally generate args model from input schema
        args_model = None
        if getattr(mcp_tool, "inputSchema", None):
            try:
                args_model = create_pydantic_model_from_schema(
                    mcp_tool.inputSchema, f"{tool_name}Args"
                )
                logger.debug(f"Generated argument model for tool '{tool_name}'")
            except Exception as e:
                logger.error(
                    f"Failed to create schema for tool '{tool_name}': {str(e)}"
                )
                raise ToolError(
                    f"Failed to create argument model for MCP tool '{tool_name}': {str(e)}. "
                    f"Cannot proceed without validation."
                ) from e

        return AgentTool(
            name=tool_name,
            description=tool_docs,
            func=tool_func,
            args_model=args_model,
        )

    def _tool_call_headers(self, server_name: str) -> Dict[str, str]:
        """
        Return the current tool call's headers to send to ``server_name``.

        See ``dapr_agents.tool.headers``. Empty when the server's transport is
        not HTTP-based, since only those can send them.

        Args:
            server_name: The server the tool call goes to.

        Returns:
            The headers, possibly empty.
        """
        config = self._server_configs.get(server_name)
        if config is None or config["transport"] not in _HTTP_TRANSPORTS:
            return {}
        return get_tool_call_headers()

    def _process_tool_result(self, result: CallToolResult) -> CallToolResult:
        """
        Process the result from an MCP tool call.

        Args:
            result: The result from calling an MCP tool

        Returns:
            Processed result as CallToolResult
        """

        return CallToolResult(
            isError=result.isError,
            content=result.content,
            structuredContent=result.structuredContent,
        )

    def get_all_tools(self) -> List[AgentTool]:
        """
        Get all tools from all connected MCP servers.

        Returns:
            A list of all available AgentTools from MCP servers
        """
        all_tools = []
        for server_tools in self._server_tools.values():
            all_tools.extend(server_tools)
        return all_tools

    def get_server_tools(self, server_name: str) -> List[AgentTool]:
        """
        Get tools from a specific MCP server.

        Args:
            server_name: The name of the server to get tools from

        Returns:
            A list of AgentTools from the specified server
        """
        return self._server_tools.get(server_name, [])

    def get_server_prompts(self, server_name: str) -> List[Prompt]:
        """
        Get all prompt definitions from a specific MCP server.

        Args:
            server_name: The name of the server to retrieve prompts from

        Returns:
            A list of Prompt objects available on the specified server.
            Returns an empty list if no prompts are available.
        """
        return list(self._server_prompts.get(server_name, {}).values())

    def get_all_prompts(self) -> Dict[str, List[Prompt]]:
        """
        Get all prompt definitions from all connected MCP servers.

        Returns:
            A dictionary mapping each server name to a list of Prompt objects.
            Returns an empty dictionary if no servers are connected.
        """
        return {
            server: list(prompts.values())
            for server, prompts in self._server_prompts.items()
        }

    def get_prompt_names(self, server_name: str) -> List[str]:
        """
        Get the names of all prompts from a specific MCP server.

        Args:
            server_name: The name of the server

        Returns:
            A list of prompt names registered on the server.
        """
        return list(self._server_prompts.get(server_name, {}).keys())

    def get_all_prompt_names(self) -> Dict[str, List[str]]:
        """
        Get prompt names from all connected servers.

        Returns:
            A dictionary mapping server names to lists of prompt names.
        """
        return {
            server: list(prompts.keys())
            for server, prompts in self._server_prompts.items()
        }

    def get_prompt_metadata(
        self, server_name: str, prompt_name: str
    ) -> Optional[Prompt]:
        """
        Retrieve the full metadata for a given prompt from a connected MCP server.

        Args:
            server_name: The server that registered the prompt
            prompt_name: The name of the prompt to retrieve

        Returns:
            The full Prompt object if available, otherwise None.
        """
        return self._server_prompts.get(server_name, {}).get(prompt_name)

    def get_prompt_arguments(
        self, server_name: str, prompt_name: str
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Get the list of arguments defined for a prompt, if available.

        Useful for generating forms or validating prompt input.

        Args:
            server_name: The server where the prompt is registered
            prompt_name: The name of the prompt to inspect

        Returns:
            A list of argument definitions, or None if the prompt is not found.
        """
        prompt = self.get_prompt_metadata(server_name, prompt_name)
        return prompt.arguments if prompt else None

    def describe_prompt(self, server_name: str, prompt_name: str) -> Optional[str]:
        """
        Retrieve a human-readable description of a specific prompt.

        Args:
            server_name: The name of the server where the prompt is registered
            prompt_name: The name of the prompt to describe

        Returns:
            The description string if available, otherwise None.
        """
        prompt = self.get_prompt_metadata(server_name, prompt_name)
        return prompt.description if prompt else None

    def get_connected_servers(self) -> List[str]:
        """
        Get a list of all connected server names.

        Returns:
            List of server names that are currently connected
        """
        if not self.persistent_connections:
            return [
                name for name in self._server_configs if name in self._connected_servers
            ]
        return list(self._sessions.keys())

    async def close(self) -> None:
        """
        Close all connections to MCP servers and clean up resources.

        This method should be called when the client is no longer needed to
        ensure proper cleanup of all resources and connections.

        Server configurations are kept, so tools returned by ``get_all_tools()``
        still work after ``close()``: each call opens its own short-lived
        session, in persistent mode too. ``close()`` does not stop those calls.
        Configurations are kept per server name for the life of the client.
        """
        logger.info("Closing MCP client and all server connections")

        # Verify we're in the same task as the one that created the connections
        current_task = asyncio.current_task()
        for server_name, server_task in self._task_locals.items():
            if server_task != current_task:
                logger.warning(
                    f"Attempting to close server '{server_name}' in a different task "
                    f"than it was created in. This may cause errors."
                )

        # Close all connections
        try:
            await self._exit_stack.aclose()
            self._sessions.clear()
            self._server_tools.clear()
            self._server_prompts.clear()
            self._connected_servers.clear()
            self._task_locals.clear()
            logger.info("MCP client successfully closed")
        except Exception as e:
            logger.error(f"Error closing MCP client: {str(e)}")
            raise

    async def __aenter__(self) -> "MCPClient":
        """Context manager entry point."""
        return self

    async def __aexit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        """Context manager exit - close all connections."""
        await self.close()
