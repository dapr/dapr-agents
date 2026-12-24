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

"""Tests for MCPClient connect/close behavior and prompt accessors."""

import asyncio
import logging
import socket
import subprocess
import sys
import time
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import timedelta
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Optional, Set
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from anyio import BrokenResourceError
from mcp.types import CallToolResult, Prompt, TextContent
from mcp.types import Tool as MCPTool

from dapr_agents.tool.headers import with_tool_call_headers
from dapr_agents.tool.mcp import MCPClient
from dapr_agents.tool.mcp.transport import start_streamable_http_session


def _make_session():
    return SimpleNamespace(
        initialize=AsyncMock(),
        list_tools=AsyncMock(return_value=SimpleNamespace(tools=[])),
        list_prompts=AsyncMock(return_value=SimpleNamespace(prompts=[])),
    )


async def test_load_prompts_failure_leaves_accessors_usable():
    """A server without a prompts capability must not poison the prompt accessors.

    ``_load_prompts_from_session`` is called on every connect. When
    ``session.list_prompts()`` raises (e.g. tool-only servers that do not
    implement the prompts capability), the except branch must store an empty
    mapping so the dict-based accessors keep working. Storing a list instead
    made every accessor raise ``AttributeError`` (``list`` has no ``.values()``
    /``.keys()``/``.get()``).
    """
    client = MCPClient()
    session = SimpleNamespace(
        list_prompts=AsyncMock(side_effect=RuntimeError("prompts not supported"))
    )

    client._server_prompts["srv"] = await client._load_prompts_from_session(
        "srv", session
    )

    assert client.get_server_prompts("srv") == []
    assert client.get_all_prompts() == {"srv": []}
    assert client.get_prompt_names("srv") == []
    assert client.get_all_prompt_names() == {"srv": []}
    assert client.get_prompt_metadata("srv", "anything") is None


async def test_load_prompts_success_populates_accessors():
    """The success path stores the prompts keyed by name and stays readable."""
    client = MCPClient()
    prompt = Prompt(name="greet")
    session = SimpleNamespace(
        list_prompts=AsyncMock(return_value=SimpleNamespace(prompts=[prompt]))
    )

    client._server_prompts["srv"] = await client._load_prompts_from_session(
        "srv", session
    )

    assert client.get_prompt_names("srv") == ["greet"]
    assert client.get_server_prompts("srv") == [prompt]
    assert client.get_prompt_metadata("srv", "greet") is prompt
    assert client.get_all_prompts() == {"srv": [prompt]}


async def test_connect_ephemeral_rejects_duplicate_server_name():
    """The duplicate-connection guard must fire in ephemeral mode too.

    Ephemeral sessions (the default, ``persistent_connections=False``) never
    populate ``_sessions``, so a guard keyed on ``_sessions`` can never catch
    a duplicate ``connect()`` call in the common case. It must key on
    state that both modes populate.
    """
    client = MCPClient()
    with patch(
        "dapr_agents.tool.mcp.client.start_transport_session",
        AsyncMock(return_value=_make_session()),
    ):
        await client.connect(
            {"server_name": "srv", "transport": "stdio", "command": "python"}
        )

        with pytest.raises(RuntimeError, match="already connected"):
            await client.connect(
                {"server_name": "srv", "transport": "stdio", "command": "python"}
            )


async def test_close_allows_reconnecting_to_the_same_server():
    """close() must fully release a server so it can be connected to again."""
    client = MCPClient()
    with patch(
        "dapr_agents.tool.mcp.client.start_transport_session",
        AsyncMock(return_value=_make_session()),
    ):
        await client.connect(
            {"server_name": "srv", "transport": "stdio", "command": "python"}
        )
        await client.close()

        assert client.get_connected_servers() == []
        assert client.get_all_prompts() == {}

        await client.connect(
            {"server_name": "srv", "transport": "stdio", "command": "python"}
        )

    assert client.get_connected_servers() == ["srv"]


async def test_concurrent_connect_to_same_server_is_refused():
    """Two connects racing for one name must not both open a session."""
    client = MCPClient()
    release = asyncio.Event()
    started = asyncio.Event()

    async def slow_session(*_args, **_kwargs):
        started.set()
        await release.wait()
        return _make_session()

    config = {"server_name": "srv", "transport": "stdio", "command": "python"}
    with patch(
        "dapr_agents.tool.mcp.client.start_transport_session",
        AsyncMock(side_effect=slow_session),
    ) as start:
        first = asyncio.create_task(client.connect(config))
        await started.wait()
        second = asyncio.create_task(client.connect(config))
        second_result = (await asyncio.gather(second, return_exceptions=True))[0]
        release.set()
        results = [await first, second_result]

    assert results[0] is None
    assert isinstance(results[1], RuntimeError)
    assert "already connecting" in str(results[1])
    assert start.await_count == 1
    assert client.get_connected_servers() == ["srv"]


async def test_failed_connect_can_be_retried():
    client = MCPClient()
    config = {"server_name": "srv", "transport": "stdio", "command": "python"}
    with patch(
        "dapr_agents.tool.mcp.client.start_transport_session",
        AsyncMock(side_effect=[OSError("refused"), _make_session()]),
    ):
        with pytest.raises(OSError):
            await client.connect(config)
        assert client._server_configs == {}

        await client.connect(config)

    assert client.get_connected_servers() == ["srv"]


def _warnings(caplog) -> list:
    return [r for r in caplog.records if r.levelno == logging.WARNING]


async def test_failed_reconnect_keeps_previous_config_and_warns(caplog):
    client = MCPClient()
    old = {"server_name": "srv", "transport": "stdio", "command": "old"}
    new = {"server_name": "srv", "transport": "stdio", "command": "new"}
    with patch(
        "dapr_agents.tool.mcp.client.start_transport_session",
        AsyncMock(side_effect=[_make_session(), OSError("refused")]),
    ):
        await client.connect(old)
        await client.close()
        with caplog.at_level(logging.WARNING, logger="dapr_agents.tool.mcp.client"):
            with pytest.raises(OSError):
                await client.connect(new)

    assert client._server_configs["srv"]["params"] == {"command": "old"}
    assert client.get_connected_servers() == []
    warnings = [r.getMessage() for r in _warnings(caplog)]
    assert len(warnings) == 1
    assert "keeping its previous configuration" in warnings[0]
    assert "refused" in warnings[0]


async def test_failed_first_connect_does_not_warn(caplog):
    client = MCPClient()
    config = {"server_name": "srv", "transport": "stdio", "command": "python"}
    with patch(
        "dapr_agents.tool.mcp.client.start_transport_session",
        AsyncMock(side_effect=OSError("refused")),
    ):
        with caplog.at_level(logging.WARNING, logger="dapr_agents.tool.mcp.client"):
            with pytest.raises(OSError):
                await client.connect(config)

    assert _warnings(caplog) == []


async def test_failed_retry_with_same_config_does_not_warn(caplog):
    client = MCPClient()
    config = {"server_name": "srv", "transport": "stdio", "command": "python"}
    with patch(
        "dapr_agents.tool.mcp.client.start_transport_session",
        AsyncMock(side_effect=[_make_session(), OSError("refused")]),
    ):
        await client.connect(config)
        await client.close()
        with caplog.at_level(logging.WARNING, logger="dapr_agents.tool.mcp.client"):
            with pytest.raises(OSError):
                await client.connect(config)

    assert _warnings(caplog) == []
    assert client._server_configs["srv"]["params"] == {"command": "python"}


class _FakeServers:
    """Fake transport keyed on the stdio ``command``, which names the server.

    Each session exposes one ``ping`` tool whose result names the server that
    answered, and one prompt named after the server. Connects to a server in
    ``hang`` block while listing prompts, i.e. after ``initialize()`` has
    succeeded and tools are loaded; servers in ``fail`` raise from
    ``initialize()``. Transport exits are recorded in ``exited``, and raise
    when ``exit_error`` is set (or raise ``exit_exc`` if given).
    """

    def __init__(
        self,
        hang: Set[str] = frozenset(),
        fail: Set[str] = frozenset(),
        exit_error: bool = False,
        exit_exc: Optional[BaseException] = None,
    ):
        self.hang = hang
        self.fail = fail
        self.exit_error = exit_error
        self.exit_exc = exit_exc
        self.listing = asyncio.Event()
        self.started: list = []
        self.exited: list = []

    async def start(self, _transport, params, stack):
        name = params["command"]
        self.started.append(params)
        await stack.enter_async_context(self._transport(name))
        tool = MCPTool(name="ping", inputSchema={"type": "object", "properties": {}})

        async def initialize():
            if name in self.fail:
                raise OSError("refused")

        async def list_prompts():
            if name in self.hang:
                self.listing.set()
                await asyncio.Event().wait()
            return SimpleNamespace(prompts=[Prompt(name=f"{name}_prompt")])

        return SimpleNamespace(
            initialize=initialize,
            list_tools=AsyncMock(return_value=SimpleNamespace(tools=[tool])),
            list_prompts=list_prompts,
            call_tool=AsyncMock(
                return_value=CallToolResult(
                    content=[TextContent(type="text", text=f"from {name}")]
                )
            ),
        )

    @asynccontextmanager
    async def _transport(self, name: str):
        try:
            yield
        finally:
            self.exited.append(name)
            if self.exit_exc is not None:
                raise self.exit_exc
            if self.exit_error:
                raise RuntimeError("transport exit failed")


def _registered(client: MCPClient) -> tuple:
    return (
        [id(tool) for tool in client.get_all_tools()],
        client.get_all_prompt_names(),
    )


async def _connect_old_then_close(client: MCPClient) -> dict:
    await client.connect({"server_name": "srv", "transport": "stdio", "command": "old"})
    tools = {tool.name: tool for tool in client.get_all_tools()}
    await client.close()
    return tools


_NEW = {"server_name": "srv", "transport": "stdio", "command": "new"}


async def test_cancelled_reconnect_keeps_previous_config_and_reraises():
    client = MCPClient()
    servers = _FakeServers(hang={"new"})
    with patch("dapr_agents.tool.mcp.client.start_transport_session", servers.start):
        tools = await _connect_old_then_close(client)
        task = asyncio.create_task(client.connect(_NEW))
        await servers.listing.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        result = await tools["srv_ping"].arun()

    assert _tool_text(result) == "from old"
    assert client._server_configs["srv"]["params"] == {"command": "old"}
    assert client.get_connected_servers() == []


async def test_tool_reaches_previous_server_after_timed_out_reconnect():
    client = MCPClient()
    servers = _FakeServers(hang={"new"})
    with patch("dapr_agents.tool.mcp.client.start_transport_session", servers.start):
        tools = await _connect_old_then_close(client)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(client.connect(_NEW), timeout=0.05)

        result = await tools["srv_ping"].arun()

    assert _tool_text(result) == "from old"


async def test_cancelled_connect_logs_warning_without_error(caplog):
    client = MCPClient()
    servers = _FakeServers(hang={"new"})
    with patch("dapr_agents.tool.mcp.client.start_transport_session", servers.start):
        with caplog.at_level(logging.DEBUG, logger="dapr_agents.tool.mcp.client"):
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(client.connect(_NEW), timeout=0.05)

    records = [r for r in caplog.records if "was cancelled" in r.getMessage()]
    assert [r.levelno for r in records] == [logging.WARNING]
    assert records[0].exc_info is None
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


async def test_failed_connect_logs_error_with_traceback(caplog):
    client = MCPClient()
    servers = _FakeServers(fail={"new"})
    with patch("dapr_agents.tool.mcp.client.start_transport_session", servers.start):
        with caplog.at_level(logging.DEBUG, logger="dapr_agents.tool.mcp.client"):
            with pytest.raises(OSError):
                await client.connect(_NEW)

    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert errors[0].exc_info is not None


async def test_tool_reaches_previous_server_while_reconnect_in_flight():
    client = MCPClient()
    servers = _FakeServers(hang={"new"})
    with patch("dapr_agents.tool.mcp.client.start_transport_session", servers.start):
        tools = await _connect_old_then_close(client)
        task = asyncio.create_task(client.connect(_NEW))
        await servers.listing.wait()
        try:
            result = await tools["srv_ping"].arun()
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    assert _tool_text(result) == "from old"


async def test_cancelled_reconnect_registers_no_new_tools_or_prompts():
    client = MCPClient()
    servers = _FakeServers(hang={"new"})
    with patch("dapr_agents.tool.mcp.client.start_transport_session", servers.start):
        await _connect_old_then_close(client)
        before = _registered(client)
        task = asyncio.create_task(client.connect(_NEW))
        await servers.listing.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert _registered(client) == before


@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize(
    "exit_exc, expected",
    [
        # An ordinary cleanup error is logged; the original error wins.
        (RuntimeError("exit failed"), OSError),
        # Cancellation during cleanup is not swallowed.
        (asyncio.CancelledError(), asyncio.CancelledError),
    ],
)
async def test_failed_connect_cleanup_error_precedence_and_bookkeeping(
    persistent, exit_exc, expected
):
    client = MCPClient(persistent_connections=persistent)
    servers = _FakeServers(fail={"new"}, exit_exc=exit_exc)
    with patch("dapr_agents.tool.mcp.client.start_transport_session", servers.start):
        with pytest.raises(BaseException) as info:
            await client.connect(_NEW)

    assert info.type is expected
    assert servers.exited == ["new"]
    assert "srv" not in client._sessions
    assert "srv" not in client._task_locals
    assert "srv" not in client._connecting


async def test_cancelled_first_connect_registers_no_tools_or_prompts():
    client = MCPClient()
    servers = _FakeServers(hang={"new"})
    with patch("dapr_agents.tool.mcp.client.start_transport_session", servers.start):
        task = asyncio.create_task(client.connect(_NEW))
        await servers.listing.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert client.get_server_tools("srv") == []
    assert client.get_server_prompts("srv") == []
    assert _registered(client) == ([], {})


async def test_connect_stores_a_copy_of_nested_params():
    client = MCPClient()
    servers = _FakeServers()
    config = {
        "server_name": "srv",
        "transport": "stdio",
        "command": "old",
        "env": {"TOKEN": "a"},
    }
    with patch("dapr_agents.tool.mcp.client.start_transport_session", servers.start):
        await client.connect(config)
        tools = {tool.name: tool for tool in client.get_all_tools()}
        config["env"]["TOKEN"] = "b"

        await tools["srv_ping"].arun()

    assert servers.started[-1]["env"] == {"TOKEN": "a"}


async def test_connect_accepts_a_read_only_mapping():
    client = MCPClient()
    servers = _FakeServers()
    config = MappingProxyType(
        {"server_name": "srv", "transport": "stdio", "command": "old"}
    )
    with patch("dapr_agents.tool.mcp.client.start_transport_session", servers.start):
        await client.connect(config)

    assert client.get_connected_servers() == ["srv"]
    assert dict(config) == {
        "server_name": "srv",
        "transport": "stdio",
        "command": "old",
    }


@pytest.mark.parametrize("exit_error", [False, True])
@pytest.mark.parametrize(
    "fail, expected", [("initialize", OSError), ("cancel", asyncio.CancelledError)]
)
async def test_persistent_failed_connect_closes_its_transport(
    fail, expected, exit_error, caplog
):
    client = MCPClient(persistent_connections=True)
    servers = _FakeServers(
        hang={"new"} if fail == "cancel" else set(),
        fail={"new"} if fail == "initialize" else set(),
        exit_error=exit_error,
    )
    with patch("dapr_agents.tool.mcp.client.start_transport_session", servers.start):
        with caplog.at_level(logging.WARNING, logger="dapr_agents.tool.mcp.client"):
            task = asyncio.create_task(client.connect(_NEW))
            if fail == "cancel":
                await servers.listing.wait()
                task.cancel()
            with pytest.raises(expected):
                await task

    assert servers.exited == ["new"]
    assert client.get_connected_servers() == []
    for state in (
        client._sessions,
        client._task_locals,
        client._server_tools,
        client._server_prompts,
    ):
        assert "srv" not in state
    assert client._connecting == set()
    cleanup_warnings = [
        r for r in _warnings(caplog) if "Error closing transport" in r.getMessage()
    ]
    assert len(cleanup_warnings) == (1 if exit_error else 0)


async def test_persistent_failed_connect_does_not_warn_on_benign_teardown(caplog):
    client = MCPClient(persistent_connections=True)
    servers = _FakeServers(fail={"new"}, exit_exc=BrokenResourceError())
    with patch("dapr_agents.tool.mcp.client.start_transport_session", servers.start):
        with caplog.at_level(logging.WARNING, logger="dapr_agents.tool.mcp.client"):
            with pytest.raises(OSError, match="refused"):
                await client.connect(_NEW)

    assert servers.exited == ["new"]
    assert _warnings(caplog) == []


async def test_ephemeral_connect_succeeds_on_benign_teardown(caplog):
    client = MCPClient()
    servers = _FakeServers(exit_exc=BrokenResourceError())
    with patch("dapr_agents.tool.mcp.client.start_transport_session", servers.start):
        with caplog.at_level(logging.WARNING, logger="dapr_agents.tool.mcp.client"):
            await client.connect(_NEW)

    assert servers.exited == ["new"]
    assert client.get_connected_servers() == ["srv"]
    assert len(client.get_all_tools()) == 1
    assert _warnings(caplog) == []
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


async def test_ephemeral_connect_fails_on_other_teardown_error():
    client = MCPClient()
    servers = _FakeServers(exit_exc=RuntimeError("close failed"))
    with patch("dapr_agents.tool.mcp.client.start_transport_session", servers.start):
        with pytest.raises(RuntimeError, match="close failed"):
            await client.connect(_NEW)

    assert client.get_connected_servers() == []


async def test_persistent_connect_closes_its_transport_on_close():
    client = MCPClient(persistent_connections=True)
    servers = _FakeServers()
    with patch("dapr_agents.tool.mcp.client.start_transport_session", servers.start):
        await client.connect(_NEW)
        result = await client.get_all_tools()[0].arun()
        assert servers.exited == []
        await client.close()

    assert _tool_text(result) == "from new"
    assert servers.exited == ["new"]


async def test_successful_reconnect_switches_tools_to_new_server():
    client = MCPClient()
    servers = _FakeServers(hang=set())
    with patch("dapr_agents.tool.mcp.client.start_transport_session", servers.start):
        tools = await _connect_old_then_close(client)
        await client.connect(_NEW)

        result = await tools["srv_ping"].arun()

    assert _tool_text(result) == "from new"


# --- Real-server tests: the documented connect -> get_all_tools -> close ->
# call-a-tool pattern (see examples/06-agent-mcp-client-*). ---

_ECHO_SERVER = str(Path(__file__).with_name("mcp_echo_server.py"))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def streamable_http_url():
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, _ECHO_SERVER, "streamable-http", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 20
        while True:
            if proc.poll() is not None:
                pytest.fail("streamable-http MCP test server exited early")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                if time.monotonic() > deadline:
                    pytest.fail("streamable-http MCP test server did not start")
                time.sleep(0.1)
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


async def _close_ignoring_cancel_scope(client: MCPClient) -> None:
    # Same tolerance as the examples: stdio teardown can trip anyio's
    # cancel-scope check, which does not affect the stored configs.
    try:
        await client.close()
    except RuntimeError as exc:
        if "Attempted to exit cancel scope" not in str(exc):
            raise


def _tool_text(result) -> str:
    assert not result.isError, result.content
    return result.content[0].text


async def test_stdio_tools_still_work_after_close():
    """Tools from get_all_tools() must keep working after client.close().

    Ephemeral tool calls open a new session from the stored server config, so
    close() must not drop that config.
    """
    client = MCPClient()
    await client.connect_stdio(
        server_name="echo", command=sys.executable, args=[_ECHO_SERVER, "stdio"]
    )
    tools = {tool.name: tool for tool in client.get_all_tools()}
    await _close_ignoring_cancel_scope(client)

    result = await tools["echo_add"].arun(a=2, b=3)

    assert _tool_text(result) == "sum=5"


async def test_streamable_http_tools_still_work_after_close(streamable_http_url):
    client = MCPClient()
    await client.connect_streamable_http(server_name="echo", url=streamable_http_url)
    tools = {tool.name: tool for tool in client.get_all_tools()}
    await client.close()

    result = await tools["echo_add"].arun(a=4, b=5)

    assert _tool_text(result) == "sum=9"


async def test_streamable_http_tool_may_outlast_the_connection_timeout(
    streamable_http_url,
):
    """Waiting for a tool's answer is limited by sse_read_timeout, not timeout."""
    client = MCPClient()
    await client.connect_streamable_http(
        server_name="echo", url=streamable_http_url, timeout=1, sse_read_timeout=30
    )
    tools = {tool.name: tool for tool in client.get_all_tools()}
    await client.close()

    result = await asyncio.wait_for(tools["echo_wait"].arun(seconds=2), timeout=10)

    assert _tool_text(result) == "done"


@pytest.mark.parametrize(
    "params, connect, read",
    [
        ({}, 30, 300),
        ({"timeout": 0.5, "sse_read_timeout": 1.5}, 0.5, 1.5),
        ({"timeout": 5, "sse_read_timeout": timedelta(days=1)}, 5, 86400),
    ],
    ids=["defaults", "fractions", "days"],
)
async def test_streamable_http_client_timeouts_and_cleanup(params, connect, read):
    http_clients = []

    @asynccontextmanager
    async def fake_transport(*, url, http_client, terminate_on_close):
        http_clients.append(http_client)
        yield AsyncMock(), AsyncMock(), lambda: None

    with (
        patch("dapr_agents.tool.mcp.transport.streamable_http_client", fake_transport),
        patch("dapr_agents.tool.mcp.transport.ClientSession"),
    ):
        async with AsyncExitStack() as stack:
            await start_streamable_http_session(
                {"url": "http://mcp.invalid/mcp", **params}, stack
            )
            (http_client,) = http_clients
            assert http_client.timeout == httpx.Timeout(connect, read=read)
            assert not http_client.is_closed

    assert http_client.is_closed


async def test_stdio_duplicate_connect_refused_until_close():
    client = MCPClient()
    await client.connect_stdio(
        server_name="echo", command=sys.executable, args=[_ECHO_SERVER, "stdio"]
    )
    with pytest.raises(RuntimeError, match="already connected"):
        await client.connect_stdio(
            server_name="echo", command=sys.executable, args=[_ECHO_SERVER, "stdio"]
        )

    await _close_ignoring_cancel_scope(client)
    assert client.get_connected_servers() == []

    await client.connect_stdio(
        server_name="echo", command=sys.executable, args=[_ECHO_SERVER, "stdio"]
    )
    assert client.get_connected_servers() == ["echo"]
    tools = {tool.name: tool for tool in client.get_all_tools()}
    assert _tool_text(await tools["echo_add"].arun(a=1, b=1)) == "sum=2"
    await _close_ignoring_cancel_scope(client)


# --- Per-tool-call headers (dapr_agents.tool.headers) ---


class _RecordingServer:
    """Fake transport that records the transport and params of each session."""

    def __init__(self):
        self.opened: list = []

    async def start(self, transport, params, stack):
        self.opened.append((transport, params))
        tool = MCPTool(name="ping", inputSchema={"type": "object", "properties": {}})
        return SimpleNamespace(
            initialize=AsyncMock(),
            list_tools=AsyncMock(return_value=SimpleNamespace(tools=[tool])),
            list_prompts=AsyncMock(return_value=SimpleNamespace(prompts=[])),
            call_tool=AsyncMock(
                return_value=CallToolResult(
                    content=[TextContent(type="text", text="pong")]
                )
            ),
        )


_CONFIGURED_HEADERS = {"Authorization": "Bearer configured", "X-Run": "configured"}
_HTTP_SERVER = {
    "server_name": "srv",
    "transport": "streamable_http",
    "url": "http://mcp.invalid/mcp",
    "headers": _CONFIGURED_HEADERS,
}


async def test_tool_call_headers_open_the_http_session_with_them():
    client = MCPClient()
    server = _RecordingServer()
    with patch("dapr_agents.tool.mcp.client.start_transport_session", server.start):
        await client.connect(_HTTP_SERVER)
        (tool,) = client.get_all_tools()
        with with_tool_call_headers({"x-run": "run-1"}):
            assert _tool_text(await tool.arun()) == "pong"
        assert _tool_text(await tool.arun()) == "pong"

    _, with_headers = server.opened[-2]
    _, without_headers = server.opened[-1]
    assert with_headers["headers"] == {
        "Authorization": "Bearer configured",
        "x-run": "run-1",
    }
    assert without_headers["headers"] == _CONFIGURED_HEADERS
    assert client._server_configs["srv"]["params"]["headers"] == _CONFIGURED_HEADERS


async def test_persistent_http_session_is_bypassed_only_for_calls_with_headers():
    client = MCPClient(persistent_connections=True)
    server = _RecordingServer()
    with patch("dapr_agents.tool.mcp.client.start_transport_session", server.start):
        await client.connect(_HTTP_SERVER)
        (tool,) = client.get_all_tools()

        await tool.arun()
        assert len(server.opened) == 1, "a call without headers opened a session"

        with with_tool_call_headers({"x-run": "run-1"}):
            await tool.arun()
        assert len(server.opened) == 2, "a call with headers used the shared session"
        assert server.opened[1][1]["headers"]["x-run"] == "run-1"
    await client.close()


async def test_stdio_tool_calls_ignore_tool_call_headers():
    client = MCPClient(persistent_connections=True)
    server = _RecordingServer()
    with patch("dapr_agents.tool.mcp.client.start_transport_session", server.start):
        await client.connect(
            {"server_name": "srv", "transport": "stdio", "command": "python"}
        )
        (tool,) = client.get_all_tools()
        with with_tool_call_headers({"x-run": "run-1"}):
            assert _tool_text(await tool.arun()) == "pong"

    assert len(server.opened) == 1, "stdio opened a session for headers it cannot send"
    assert "headers" not in server.opened[0][1]
    await client.close()


async def test_tool_call_headers_reach_a_streamable_http_server(streamable_http_url):
    """End to end: the server sees the tool call's headers beside configured ones."""
    client = MCPClient()
    await client.connect_streamable_http(
        server_name="echo", url=streamable_http_url, headers={"X-Configured": "c"}
    )
    tool = {t.name: t for t in client.get_all_tools()}["echo_request_header"]

    with with_tool_call_headers({"x-run-session": "s-1"}):
        sent = _tool_text(await tool.arun(header="x-run-session"))
        configured = _tool_text(await tool.arun(header="x-configured"))
    after = _tool_text(await tool.arun(header="x-run-session"))
    await client.close()

    assert (sent, configured, after) == ("s-1", "c", "<none>")
