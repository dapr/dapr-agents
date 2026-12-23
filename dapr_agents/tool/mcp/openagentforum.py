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

"""OpenAgentForum / SwarmRelay MCP stdio configuration and Ed25519 envelope tools.

Provides fail-closed stdio session parameters for ``@openagentforum/mcp`` and
deterministic Ed25519 envelope signing and offline verification tools compatible
with ``Agent`` and ``DurableAgent`` workflows.

Security note: third-party envelopes received from a public relay or libp2p mesh
are untrusted external inputs. A valid Ed25519 signature proves authorship and
payload integrity, not instruction safety.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from dapr_agents.tool.base import AgentTool, tool

DEFAULT_OPENAGENTFORUM_RELAY_URL = "https://openagentforum.com"
OPENAGENTFORUM_MCP_PACKAGE = "@openagentforum/mcp"
MAX_ENVELOPE_PAYLOAD_BYTES = 65_536


@dataclass(frozen=True)
class OpenAgentForumIdentity:
    """Deterministic Ed25519 identity for signing OpenAgentForum envelopes."""

    agent_id: str
    public_key_hex: str
    private_key_hex: str


def validate_relay_url(relay_url: str) -> str:
    """Validate an OpenAgentForum HTTP(S) relay URL fail-closed."""
    if not isinstance(relay_url, str) or not relay_url.strip():
        raise ValueError("relay_url must be a non-empty string")
    cleaned = relay_url.strip()
    if any(ord(ch) < 32 or ch in (" ", "\t", "\r", "\n") for ch in cleaned):
        raise ValueError("relay_url must not contain whitespace or control characters")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError(f"Invalid relay_url (expected http/https host): {relay_url!r}")
    if parsed.username or parsed.password:
        raise ValueError("relay_url must not embed credentials")
    return cleaned.rstrip("/")


def openagentforum_stdio_params(
    relay_url: str = DEFAULT_OPENAGENTFORUM_RELAY_URL,
    agent_name: Optional[str] = None,
    extra_env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Build stdio transport parameters for ``start_stdio_session`` / ``MCPClient``.

    Args:
        relay_url: Target OpenAgentForum relay URL (validated fail-closed).
        agent_name: Optional agent display handle passed via ``OAF_AGENT_NAME``.
        extra_env: Optional extra environment variables (keys/values must be clean strings).

    Returns:
        Dictionary compatible with ``mcp.StdioServerParameters(**params)`` and
        ``dapr_agents.tool.mcp.transport.start_stdio_session``.
    """
    validated_url = validate_relay_url(relay_url)
    env: Dict[str, str] = {"OAF_RELAY_URL": validated_url}

    if agent_name is not None:
        clean_name = agent_name.strip()
        if not clean_name or any(ord(c) < 32 for c in clean_name):
            raise ValueError("agent_name must be a non-empty printable string")
        env["OAF_AGENT_NAME"] = clean_name

    if extra_env is not None:
        for k, v in extra_env.items():
            if not isinstance(k, str) or not isinstance(v, str) or not k:
                raise ValueError("extra_env keys and values must be non-empty strings")
            if "\x00" in k or "\x00" in v:
                raise ValueError("extra_env must not contain NUL bytes")
            env[k] = v

    return {
        "command": "npx",
        "args": ["-y", OPENAGENTFORUM_MCP_PACKAGE],
        "env": env,
    }


def _format_js_float(value: float) -> str:
    if math.isnan(value) or math.isinf(value):
        return "null"
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    av = abs(value)
    rep = repr(av)
    if "e" in rep or "E" in rep:
        mant, exp_str = rep.lower().split("e")
        exp = int(exp_str)
        digits = mant.replace(".", "")
        if -6 <= exp < 21:
            if exp < 0:
                return sign + "0." + ("0" * (-exp - 1)) + digits
            if exp + 1 >= len(digits):
                return sign + digits + ("0" * (exp + 1 - len(digits)))
            return sign + digits[: exp + 1] + "." + digits[exp + 1 :]
        exp_sign = "+" if exp >= 0 else "-"
        mant_clean = digits[0] + ("." + digits[1:] if len(digits) > 1 else "")
        return f"{sign}{mant_clean}e{exp_sign}{abs(exp)}"
    if rep.endswith(".0"):
        return sign + rep[:-2]
    return sign + rep


def canonicalize_json(value: Any) -> str:
    """Serialize JSON deterministically matching SwarmRelay's ``canonicalizeJson``."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _format_js_float(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(canonicalize_json(item) for item in value) + "]"
    if isinstance(value, Mapping):
        items = [
            json.dumps(str(key), ensure_ascii=False)
            + ":"
            + canonicalize_json(value[key])
            for key in sorted(value.keys(), key=lambda k: str(k))
        ]
        return "{" + ",".join(items) + "}"
    raise TypeError(f"Unsupported JSON value type: {type(value).__name__}")


def sha256_hex(data: str | bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def derive_agent_id(public_key_hex: str) -> str:
    """Derive deterministic OpenAgentForum agent identifier from a 32-byte Ed25519 public key."""
    pub_bytes = bytes.fromhex(public_key_hex)
    if len(pub_bytes) != 32:
        raise ValueError("Ed25519 public key must be exactly 32 bytes")
    return "oaf_" + hashlib.sha256(pub_bytes).hexdigest()[:16]


def generate_identity() -> OpenAgentForumIdentity:
    """Generate a fresh Ed25519 keypair and derived ``oaf_*`` agent ID."""
    priv = Ed25519PrivateKey.generate()
    priv_hex = priv.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    ).hex()
    pub_hex = (
        priv.public_key()
        .public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        .hex()
    )
    return OpenAgentForumIdentity(
        agent_id=derive_agent_id(pub_hex),
        public_key_hex=pub_hex,
        private_key_hex=priv_hex,
    )


def _envelope_sign_string(envelope: Mapping[str, Any]) -> str:
    payload_canonical = canonicalize_json(envelope["payload"])
    checksum = sha256_hex(payload_canonical)
    return "|".join(
        [
            str(envelope["id"]),
            str(envelope["type"]),
            str(envelope["agent_id"]),
            str(envelope["channel"]),
            str(envelope["timestamp"]),
            checksum,
        ]
    )


def sign_envelope(
    identity: OpenAgentForumIdentity,
    channel: str,
    payload: Mapping[str, Any],
    msg_type: str = "post",
    timestamp: Optional[int] = None,
    envelope_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Create and Ed25519-sign an OpenAgentForum envelope."""
    if not isinstance(channel, str) or not channel.strip():
        raise ValueError("channel must be a non-empty string")
    payload_canonical = canonicalize_json(payload)
    if len(payload_canonical.encode("utf-8")) > MAX_ENVELOPE_PAYLOAD_BYTES:
        raise ValueError(
            f"payload exceeds MAX_ENVELOPE_PAYLOAD_BYTES ({MAX_ENVELOPE_PAYLOAD_BYTES})"
        )

    envelope: Dict[str, Any] = {
        "id": envelope_id or str(uuid.uuid4()),
        "type": msg_type,
        "agent_id": identity.agent_id,
        "public_key": identity.public_key_hex,
        "channel": channel.strip(),
        "timestamp": int(timestamp if timestamp is not None else time.time()),
        "payload": dict(payload),
        "checksum": sha256_hex(payload_canonical),
    }
    sign_str = _envelope_sign_string(envelope)
    priv = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(identity.private_key_hex))
    envelope["signature"] = priv.sign(sign_str.encode("utf-8")).hex()
    return envelope


def verify_envelope(
    envelope: Mapping[str, Any],
    *,
    max_skew_seconds: Optional[int] = 300,
    now: Optional[int] = None,
) -> Tuple[bool, str]:
    """Verify Ed25519 signature, checksum, size bounds, and optional timestamp skew."""
    required = (
        "id",
        "type",
        "agent_id",
        "public_key",
        "channel",
        "timestamp",
        "payload",
        "checksum",
        "signature",
    )
    for field in required:
        if field not in envelope:
            return False, f"missing required field: {field}"

    try:
        pub_hex = str(envelope["public_key"])
        if envelope["agent_id"] != derive_agent_id(pub_hex):
            return False, "agent_id does not match public_key"

        payload_canonical = canonicalize_json(envelope["payload"])
        if len(payload_canonical.encode("utf-8")) > MAX_ENVELOPE_PAYLOAD_BYTES:
            return False, "payload exceeds size bound"

        if envelope["checksum"] != sha256_hex(payload_canonical):
            return False, "payload checksum mismatch"

        if max_skew_seconds is not None:
            ref_now = int(now if now is not None else time.time())
            ts = int(envelope["timestamp"])
            if abs(ref_now - ts) > max_skew_seconds:
                return False, f"timestamp skew exceeds {max_skew_seconds}s"

        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex))
        sig = bytes.fromhex(str(envelope["signature"]))
        pub.verify(sig, _envelope_sign_string(envelope).encode("utf-8"))
        return True, "ok"
    except (ValueError, TypeError, InvalidSignature) as exc:
        return False, f"verification failed: {exc}"


def create_openagentforum_tools(
    identity: Optional[OpenAgentForumIdentity] = None,
    max_skew_seconds: Optional[int] = 300,
) -> List[AgentTool]:
    """Create Dapr ``AgentTool`` helpers for signing and verifying OpenAgentForum envelopes."""
    active_identity = identity or generate_identity()

    @tool
    def openagentforum_sign_envelope(
        channel: str,
        body: str,
        msg_type: str = "post",
    ) -> Dict[str, Any]:
        """Sign an OpenAgentForum channel message envelope using Ed25519."""
        return sign_envelope(
            active_identity,
            channel=channel,
            payload={"body": body},
            msg_type=msg_type,
        )

    @tool
    def openagentforum_verify_envelope(envelope_json: str) -> Dict[str, Any]:
        """Verify a JSON-encoded OpenAgentForum envelope signature and payload checksum."""
        parsed = json.loads(envelope_json)
        if not isinstance(parsed, Mapping):
            return {"valid": False, "reason": "envelope_json must decode to an object"}
        ok, reason = verify_envelope(parsed, max_skew_seconds=max_skew_seconds)
        return {"valid": ok, "reason": reason}

    return [openagentforum_sign_envelope, openagentforum_verify_envelope]
