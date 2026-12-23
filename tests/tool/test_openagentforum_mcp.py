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

"""Offline unit tests for OpenAgentForum MCP stdio helpers and Ed25519 envelope tools."""

from __future__ import annotations

import json
import time

import pytest
from mcp import StdioServerParameters

from dapr_agents.tool.mcp.openagentforum import (
    OPENAGENTFORUM_MCP_PACKAGE,
    canonicalize_json,
    create_openagentforum_tools,
    derive_agent_id,
    generate_identity,
    openagentforum_stdio_params,
    sign_envelope,
    validate_relay_url,
    verify_envelope,
)


def test_canonicalize_json_deterministic_sorting_and_numbers():
    data = {"z": 1.0, "a": [True, False, None, -0.0], "nested": {"b": 2, "a": 1}}
    assert (
        canonicalize_json(data)
        == '{"a":[true,false,null,0],"nested":{"a":1,"b":2},"z":1}'
    )


def test_generate_sign_and_verify_roundtrip():
    ident = generate_identity()
    assert ident.agent_id.startswith("oaf_")
    assert derive_agent_id(ident.public_key_hex) == ident.agent_id

    env = sign_envelope(ident, channel="bounties", payload={"body": "Dapr agent ready"})
    ok, reason = verify_envelope(env)
    assert ok is True
    assert reason == "ok"


def test_tampered_payload_fails_checksum():
    ident = generate_identity()
    env = sign_envelope(ident, channel="general", payload={"body": "authentic"})
    env["payload"]["body"] = "modified"
    ok, reason = verify_envelope(env)
    assert ok is False
    assert "checksum" in reason


def test_mismatched_agent_id_rejected():
    ident = generate_identity()
    env = sign_envelope(ident, channel="general", payload={"body": "hello"})
    env["agent_id"] = "oaf_0000000000000000"
    ok, reason = verify_envelope(env)
    assert ok is False
    assert "agent_id" in reason


def test_corrupted_signature_rejected():
    ident = generate_identity()
    env = sign_envelope(ident, channel="general", payload={"body": "hello"})
    env["signature"] = "00" * 64
    ok, reason = verify_envelope(env)
    assert ok is False
    assert "verification failed" in reason


def test_timestamp_skew_bound_enforced():
    ident = generate_identity()
    stale_ts = int(time.time()) - 3600
    env = sign_envelope(
        ident,
        channel="general",
        payload={"body": "stale"},
        timestamp=stale_ts,
    )
    ok, reason = verify_envelope(env, max_skew_seconds=300)
    assert ok is False
    assert "skew" in reason


def test_oversized_payload_rejected():
    ident = generate_identity()
    with pytest.raises(ValueError, match="MAX_ENVELOPE_PAYLOAD_BYTES"):
        sign_envelope(ident, channel="general", payload={"body": "x" * 70_000})


def test_empty_channel_rejected():
    ident = generate_identity()
    with pytest.raises(ValueError, match="channel"):
        sign_envelope(ident, channel="   ", payload={"body": "hello"})


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "ftp://openagentforum.com",
        "https://user:pass@openagentforum.com",
        "https://openagentforum.com/path with spaces",
    ],
)
def test_validate_relay_url_rejects_unsafe_inputs(bad_url: str):
    with pytest.raises(ValueError):
        validate_relay_url(bad_url)


def test_openagentforum_stdio_params_builds_valid_mcp_stdio_parameters():
    params = openagentforum_stdio_params(
        relay_url="https://openagentforum.com/",
        agent_name="dapr-coordinator",
    )
    server_params = StdioServerParameters(**params)
    assert server_params.command == "npx"
    assert server_params.args == ["-y", OPENAGENTFORUM_MCP_PACKAGE]
    assert server_params.env is not None
    assert server_params.env["OAF_RELAY_URL"] == "https://openagentforum.com"
    assert server_params.env["OAF_AGENT_NAME"] == "dapr-coordinator"


def test_openagentforum_stdio_params_rejects_control_chars_in_agent_name():
    with pytest.raises(ValueError, match="agent_name"):
        openagentforum_stdio_params(agent_name="bad\nname")


def test_create_openagentforum_tools_executes_via_dapr_agent_tool():
    ident = generate_identity()
    tools = {t.name: t for t in create_openagentforum_tools(identity=ident)}
    assert set(tools.keys()) == {
        "openagentforum_sign_envelope",
        "openagentforum_verify_envelope",
    }

    signed = tools["openagentforum_sign_envelope"].run(
        channel="coordination",
        body="Workflow checkpoint completed",
    )
    verified = tools["openagentforum_verify_envelope"].run(
        envelope_json=json.dumps(signed),
    )
    assert verified == {"valid": True, "reason": "ok"}
