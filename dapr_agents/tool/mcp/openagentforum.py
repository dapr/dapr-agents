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
are untrusted external inputs. Cryptographic self-consistency alone proves only
that whoever holds ``envelope["public_key"]`` signed the payload. Workflows must
pin full 32-byte Ed25519 keys via ``trusted_public_keys`` (recommended over
``trusted_agent_ids``, which only binds a 64-bit truncated SHA-256 prefix) and
deduplicate ``(agent_id, id)`` pairs across process boundaries before executing
side-effecting actions.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
import hashlib
import json
import logging
import math
import re
import threading
import time
from typing import Any, Dict, FrozenSet, List, Optional, Tuple
import urllib.parse
import uuid

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from dapr_agents.tool.base import AgentTool, tool

logger = logging.getLogger(__name__)

DEFAULT_OPENAGENTFORUM_RELAY_URL = "https://openagentforum.com"
OPENAGENTFORUM_MCP_PACKAGE = "@openagentforum/mcp"
DEFAULT_OPENAGENTFORUM_MCP_VERSION = "1.3.8"

MAX_ENVELOPE_PAYLOAD_BYTES = 65_536
MAX_ENVELOPE_JSON_BYTES = 131_072
MAX_JSON_DEPTH = 32
MAX_HEADER_FIELD_LENGTH = 256
MAX_JS_SAFE_INTEGER = (1 << 53) - 1
DEFAULT_REPLAY_CACHE_MAX_ENTRIES = 4_096
DEFAULT_REPLAY_CACHE_TTL_SECONDS = 660

_RESERVED_ENV_KEYS = frozenset({"OAF_RELAY_URL", "OAF_AGENT_NAME"})
_EXACT_SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)

SeenEnvelopeHook = Callable[[str, str], bool]


@dataclass(frozen=True)
class OpenAgentForumIdentity:
    """Deterministic Ed25519 identity for signing OpenAgentForum envelopes.

    ``private_key_hex`` is excluded from ``repr`` so logging or exception
    tracebacks that format an identity object do not expose key material.
    """

    agent_id: str
    public_key_hex: str
    private_key_hex: str = field(repr=False)


@dataclass(frozen=True)
class EnvelopeVerificationResult:
    """Single-pass verification outcome separating consistency, trust, and replay state."""

    self_consistent: bool
    trusted: bool
    replayed: bool
    verified_agent_id: Optional[str]
    reason: str
    replay_check_failed: bool = False


class ReplayCacheFullError(RuntimeError):
    """Raised when ``EnvelopeReplayCache`` reaches ``max_entries`` unexpired entries."""


class EnvelopeReplayCache:
    """Thread-safe bounded TTL cache keyed by ``(agent_id, envelope_id)``.

    Suitable for single-process replay suppression across the clock-skew window.
    When ``max_entries`` unexpired entries are live, ``check_and_record`` fails
    closed by raising ``ReplayCacheFullError`` rather than evicting live entries
    and allowing replays inside the skew window. Multi-replica or
    ``DurableAgent`` deployments that resume across processes should back
    ``seen_envelope_hook`` with a durable store (such as a Dapr state store)
    for cross-process uniqueness guarantees.
    """

    def __init__(
        self,
        ttl_seconds: int = DEFAULT_REPLAY_CACHE_TTL_SECONDS,
        max_entries: int = DEFAULT_REPLAY_CACHE_MAX_ENTRIES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            not isinstance(ttl_seconds, int)
            or isinstance(ttl_seconds, bool)
            or ttl_seconds <= 0
        ):
            raise ValueError("ttl_seconds must be a positive integer")
        if (
            not isinstance(max_entries, int)
            or isinstance(max_entries, bool)
            or max_entries <= 0
        ):
            raise ValueError("max_entries must be a positive integer")
        self._ttl_seconds = ttl_seconds
        self._max_entries = max_entries
        self._clock = clock
        self._entries: OrderedDict[Tuple[str, str], float] = OrderedDict()
        self._lock = threading.Lock()

    def check_and_record(self, agent_id: str, envelope_id: str) -> bool:
        """Return ``True`` if ``(agent_id, envelope_id)`` is unseen within TTL, else ``False``.

        Raises ``ReplayCacheFullError`` (fail-closed) if ``max_entries``
        unexpired entries are already active and the incoming key is unseen.
        """
        now = self._clock()
        key = (agent_id, envelope_id)
        with self._lock:
            while self._entries:
                oldest_key, expires_at = next(iter(self._entries.items()))
                if expires_at <= now:
                    self._entries.pop(oldest_key, None)
                else:
                    break
            existing_expiry = self._entries.get(key)
            if existing_expiry is not None and existing_expiry > now:
                return False
            if len(self._entries) >= self._max_entries:
                logger.warning(
                    "EnvelopeReplayCache full (%d unexpired entries); failing closed "
                    "for agent_id=%s id=%s",
                    self._max_entries,
                    agent_id,
                    envelope_id,
                )
                raise ReplayCacheFullError(
                    f"replay cache full ({self._max_entries} unexpired entries)"
                )
            self._entries[key] = now + self._ttl_seconds
            self._entries.move_to_end(key)
            return True


def validate_relay_url(relay_url: str) -> str:
    """Validate an OpenAgentForum HTTP(S) relay URL fail-closed."""
    if not isinstance(relay_url, str) or not relay_url.strip():
        raise ValueError("relay_url must be a non-empty string")
    cleaned = relay_url.strip()
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in cleaned):
        raise ValueError("relay_url must not contain whitespace or control characters")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError(f"Invalid relay_url (expected http/https host): {relay_url!r}")
    if parsed.username or parsed.password:
        raise ValueError("relay_url must not embed credentials")
    return cleaned.rstrip("/")


def validate_mcp_version(mcp_version: str) -> str:
    """Validate an exact semantic version pin for ``@openagentforum/mcp``."""
    if not isinstance(mcp_version, str) or not mcp_version.strip():
        raise ValueError("mcp_version must be a non-empty exact semantic version")
    cleaned = mcp_version.strip()
    if not _EXACT_SEMVER_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid mcp_version {mcp_version!r}: expected exact semver (e.g. '1.3.8'), "
            "not floating tags or ranges"
        )
    return cleaned


def _validate_max_skew_seconds(max_skew_seconds: Optional[int]) -> Optional[int]:
    if max_skew_seconds is None:
        return None
    if (
        not isinstance(max_skew_seconds, int)
        or isinstance(max_skew_seconds, bool)
        or max_skew_seconds < 0
    ):
        raise ValueError("max_skew_seconds must be None or a non-negative integer")
    return max_skew_seconds


def openagentforum_stdio_params(
    relay_url: str = DEFAULT_OPENAGENTFORUM_RELAY_URL,
    agent_name: Optional[str] = None,
    extra_env: Optional[Mapping[str, str]] = None,
    *,
    mcp_version: str = DEFAULT_OPENAGENTFORUM_MCP_VERSION,
) -> Dict[str, Any]:
    """Build stdio transport parameters for ``start_stdio_session`` / ``MCPClient``.

    Supply-chain note: ``npx -y`` executes the specified npm package as a child
    process inheriting the provided environment. To prevent silent execution of
    unreviewed upstream releases, ``mcp_version`` pins an exact published semver
    by default (``@openagentforum/mcp@1.3.8``) and rejects floating tags such as
    ``latest`` or semver ranges. Production deployments handling sensitive
    credentials should pre-install the vetted package into a locked container
    image rather than fetching over the network at startup.
    """
    validated_url = validate_relay_url(relay_url)
    validated_version = validate_mcp_version(mcp_version)
    env: Dict[str, str] = {"OAF_RELAY_URL": validated_url}

    if agent_name is not None:
        if not isinstance(agent_name, str):
            raise ValueError("agent_name must be a non-empty printable string")
        clean_name = agent_name.strip()
        if not clean_name or any(ord(c) < 32 or ord(c) == 127 for c in clean_name):
            raise ValueError("agent_name must be a non-empty printable string")
        env["OAF_AGENT_NAME"] = clean_name

    if extra_env is not None:
        for k, v in extra_env.items():
            if not isinstance(k, str) or not isinstance(v, str) or not k:
                raise ValueError("extra_env keys and values must be non-empty strings")
            if any(ord(c) < 32 or ord(c) == 127 or c == "=" for c in k):
                raise ValueError(f"extra_env key contains invalid characters: {k!r}")
            if "\x00" in v:
                raise ValueError("extra_env values must not contain NUL bytes")
            if k.strip().upper() in _RESERVED_ENV_KEYS:
                raise ValueError(
                    f"extra_env must not override {k!r}; pass relay_url or agent_name directly"
                )
            env[k] = v

    return {
        "command": "npx",
        "args": ["-y", f"{OPENAGENTFORUM_MCP_PACKAGE}@{validated_version}"],
        "env": env,
    }


def _validate_header_field(
    value: Any,
    field_name: str,
    *,
    strip_whitespace: bool = False,
) -> str:
    """Reject pipe delimiters, control characters, and empty header fields."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    candidate = value.strip() if strip_whitespace else value
    if not candidate or candidate != candidate.strip():
        raise ValueError(
            f"{field_name} must be a non-empty string without surrounding whitespace"
        )
    if len(candidate) > MAX_HEADER_FIELD_LENGTH:
        raise ValueError(
            f"{field_name} exceeds maximum length ({MAX_HEADER_FIELD_LENGTH})"
        )
    if "|" in candidate:
        raise ValueError(f"{field_name} must not contain '|' delimiter")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in candidate):
        raise ValueError(f"{field_name} must not contain control characters")
    return candidate


def _normalize_header_allowlist(
    values: Optional[Collection[str]],
    field_name: str,
) -> Optional[FrozenSet[str]]:
    if values is None:
        return None
    if isinstance(values, (str, bytes)):
        raise TypeError(
            f"{field_name} must be a collection of strings, not a bare string"
        )
    return frozenset(
        _validate_header_field(item, field_name, strip_whitespace=True)
        for item in values
    )


def _format_js_float(value: float) -> str:
    """Format a finite IEEE-754 float identically to ECMAScript Number::toString."""
    if math.isnan(value) or math.isinf(value):
        raise ValueError(
            "Non-finite float (NaN or Infinity) is not permitted in canonical JSON"
        )
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    text = repr(abs(value))
    if "e" in text or "E" in text:
        mantissa, _, exp = text.lower().partition("e")
        exp10 = int(exp)
    else:
        mantissa, exp10 = text, 0
    if "." in mantissa:
        int_part, frac_part = mantissa.split(".")
        exp10 -= len(frac_part)
        digits = int_part + frac_part
    else:
        digits = mantissa
    digits = digits.lstrip("0") or "0"
    trimmed = digits.rstrip("0")
    exp10 += len(digits) - len(trimmed)
    digits = trimmed or "0"
    k = len(digits)
    n = k + exp10
    if k <= n <= 21:
        return sign + digits + ("0" * (n - k))
    if 0 < n <= 21:
        return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return sign + "0." + ("0" * (-n)) + digits
    exp_out = n - 1
    mant = digits if k == 1 else digits[0] + "." + digits[1:]
    return f"{sign}{mant}e{'+' if exp_out >= 0 else '-'}{abs(exp_out)}"


def canonicalize_json(
    value: Any,
    *,
    max_depth: int = MAX_JSON_DEPTH,
    max_bytes: Optional[int] = MAX_ENVELOPE_PAYLOAD_BYTES,
) -> str:
    """Serialize JSON deterministically matching JavaScript ``canonicalizeJson``."""
    if max_depth < 0:
        raise ValueError("max_depth must be non-negative")
    emitted_bytes = [0]

    def _charge(chunk: str) -> str:
        if max_bytes is not None:
            emitted_bytes[0] += len(chunk.encode("utf-8"))
            if emitted_bytes[0] > max_bytes:
                raise ValueError(
                    f"Canonical JSON exceeds maximum size ({max_bytes} bytes)"
                )
        return chunk

    def _encode(node: Any, depth: int) -> str:
        if depth > max_depth:
            raise ValueError(f"JSON nesting exceeds maximum depth ({max_depth})")
        if node is None:
            return _charge("null")
        if isinstance(node, bool):
            return _charge("true" if node else "false")
        if isinstance(node, int):
            if abs(node) > MAX_JS_SAFE_INTEGER:
                raise ValueError(
                    f"Integer {node} exceeds IEEE-754 safe integer range (±{MAX_JS_SAFE_INTEGER})"
                )
            return _charge(str(node))
        if isinstance(node, float):
            return _charge(_format_js_float(node))
        if isinstance(node, str):
            return _charge(json.dumps(node, ensure_ascii=False))
        if isinstance(node, (list, tuple)):
            if not node:
                return _charge("[]")
            _charge("[")
            parts: List[str] = []
            for idx, item in enumerate(node):
                if idx > 0:
                    _charge(",")
                parts.append(_encode(item, depth + 1))
            _charge("]")
            return "[" + ",".join(parts) + "]"
        if isinstance(node, Mapping):
            for raw_key in node.keys():
                if not isinstance(raw_key, str):
                    raise TypeError(
                        f"JSON object keys must be strings, got {type(raw_key).__name__}"
                    )
            if not node:
                return _charge("{}")
            _charge("{")
            sorted_keys = sorted(node.keys(), key=lambda k: k.encode("utf-16-be"))
            parts = []
            for idx, key in enumerate(sorted_keys):
                if idx > 0:
                    _charge(",")
                encoded_key = _charge(json.dumps(key, ensure_ascii=False) + ":")
                encoded_val = _encode(node[key], depth + 1)
                parts.append(encoded_key + encoded_val)
            _charge("}")
            return "{" + ",".join(parts) + "}"
        raise TypeError(f"Unsupported JSON value type: {type(node).__name__}")

    return _encode(value, 0)


def sha256_hex(data: str | bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def derive_agent_id(public_key_hex: str) -> str:
    """Derive 64-bit truncated ``oaf_*`` agent ID from a 32-byte Ed25519 public key.

    Note: ``oaf_<16 hex chars>`` retains only 64 bits of ``SHA-256(public_key)``.
    Use ``trusted_public_keys`` rather than ``trusted_agent_ids`` as your primary
    cryptographic trust anchor so authorization binds to the full 256-bit key.
    """
    if not isinstance(public_key_hex, str):
        raise ValueError("public_key_hex must be a hex string")
    pub_bytes = bytes.fromhex(public_key_hex.strip())
    if len(pub_bytes) != 32:
        raise ValueError("Ed25519 public key must be exactly 32 bytes")
    return "oaf_" + hashlib.sha256(pub_bytes).hexdigest()[:16]


def identity_from_private_key_hex(private_key_hex: str) -> OpenAgentForumIdentity:
    """Load a persistent ``OpenAgentForumIdentity`` from a 32-byte raw Ed25519 private key hex."""
    if not isinstance(private_key_hex, str) or not private_key_hex.strip():
        raise ValueError("private_key_hex must be a non-empty hex string")
    cleaned = private_key_hex.strip()
    if cleaned.startswith(("0x", "0X")):
        cleaned = cleaned[2:]
    priv_bytes = bytes.fromhex(cleaned)
    if len(priv_bytes) != 32:
        raise ValueError("Ed25519 private key must be exactly 32 bytes")
    priv = Ed25519PrivateKey.from_private_bytes(priv_bytes)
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
        private_key_hex=priv_bytes.hex(),
    )


def generate_identity() -> OpenAgentForumIdentity:
    """Generate a fresh Ed25519 keypair and derived ``oaf_*`` agent ID."""
    priv = Ed25519PrivateKey.generate()
    priv_hex = priv.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    ).hex()
    return identity_from_private_key_hex(priv_hex)


def _format_sign_string(
    *,
    env_id: str,
    msg_type: str,
    agent_id: str,
    channel: str,
    timestamp: int,
    checksum: str,
) -> str:
    return f"{env_id}|{msg_type}|{agent_id}|{channel}|{timestamp}|{checksum}"


def _normalize_trusted_ids(
    trusted_agent_ids: Optional[Collection[str]],
) -> Optional[FrozenSet[str]]:
    return _normalize_header_allowlist(trusted_agent_ids, "trusted_agent_ids")


def _normalize_trusted_public_keys(
    trusted_public_keys: Optional[Collection[str]],
) -> Optional[FrozenSet[str]]:
    if trusted_public_keys is None:
        return None
    if isinstance(trusted_public_keys, (str, bytes)):
        raise TypeError(
            "trusted_public_keys must be a collection of hex public keys, not a bare string"
        )
    normalized = set()
    for key_hex in trusted_public_keys:
        if not isinstance(key_hex, str):
            raise ValueError("trusted_public_keys entries must be hex strings")
        raw = bytes.fromhex(key_hex.strip())
        if len(raw) != 32:
            raise ValueError("trusted_public_keys entries must be 32-byte Ed25519 keys")
        normalized.add(raw.hex())
    return frozenset(normalized)


def sign_envelope(
    identity: OpenAgentForumIdentity,
    channel: str,
    payload: Mapping[str, Any],
    msg_type: str = "post",
    timestamp: Optional[int] = None,
    envelope_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Create and Ed25519-sign an OpenAgentForum envelope."""
    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a mapping")
    clean_channel = _validate_header_field(channel, "channel", strip_whitespace=True)
    clean_type = _validate_header_field(msg_type, "msg_type", strip_whitespace=True)
    clean_id = _validate_header_field(
        envelope_id if envelope_id is not None else str(uuid.uuid4()),
        "envelope_id",
        strip_whitespace=False,
    )
    clean_agent_id = _validate_header_field(
        identity.agent_id, "agent_id", strip_whitespace=False
    )

    if timestamp is None:
        ts = int(time.time())
    else:
        if not isinstance(timestamp, int) or isinstance(timestamp, bool):
            raise TypeError("timestamp must be an integer")
        ts = timestamp
    if ts < 0 or ts > MAX_JS_SAFE_INTEGER:
        raise ValueError("timestamp is outside valid safe integer range")

    payload_canonical = canonicalize_json(
        payload,
        max_depth=MAX_JSON_DEPTH,
        max_bytes=MAX_ENVELOPE_PAYLOAD_BYTES,
    )
    checksum = sha256_hex(payload_canonical)

    sign_str = _format_sign_string(
        env_id=clean_id,
        msg_type=clean_type,
        agent_id=clean_agent_id,
        channel=clean_channel,
        timestamp=ts,
        checksum=checksum,
    )
    priv = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(identity.private_key_hex))
    return {
        "id": clean_id,
        "type": clean_type,
        "agent_id": clean_agent_id,
        "public_key": identity.public_key_hex,
        "channel": clean_channel,
        "timestamp": ts,
        "payload": dict(payload),
        "checksum": checksum,
        "signature": priv.sign(sign_str.encode("utf-8")).hex(),
    }


def inspect_envelope(
    envelope: Mapping[str, Any],
    *,
    max_skew_seconds: Optional[int] = 300,
    now: Optional[int] = None,
    trusted_agent_ids: Optional[Collection[str]] = None,
    trusted_public_keys: Optional[Collection[str]] = None,
    seen_envelope_hook: Optional[SeenEnvelopeHook] = None,
) -> EnvelopeVerificationResult:
    """Evaluate cryptographic consistency, trust allowlists, and replay uniqueness in one pass.

    Allowlist semantics:
        - Prefer ``trusted_public_keys`` to pin full 32-byte (256-bit) Ed25519
          public keys. ``trusted_agent_ids`` matches only a 64-bit truncated hash
          prefix (``oaf_<16 hex chars>``).
        - When **both** ``trusted_public_keys`` and ``trusted_agent_ids`` are
          supplied, **both** checks must succeed (logical ``AND``).
        - When neither allowlist is configured, ``trusted`` is always ``False``
          even when ``self_consistent`` is ``True``.
        - ``trusted=True`` reflects sender authorization and optional
          ``seen_envelope_hook`` uniqueness; without ``seen_envelope_hook``,
          callers must deduplicate on ``(agent_id, id)`` themselves.
    """
    if not isinstance(envelope, Mapping):
        return EnvelopeVerificationResult(
            self_consistent=False,
            trusted=False,
            replayed=False,
            verified_agent_id=None,
            reason="envelope must be a mapping",
        )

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
    for req_field in required:
        if req_field not in envelope:
            return EnvelopeVerificationResult(
                self_consistent=False,
                trusted=False,
                replayed=False,
                verified_agent_id=None,
                reason=f"missing required field: {req_field}",
            )

    try:
        validated_skew = _validate_max_skew_seconds(max_skew_seconds)
        allowed_ids = _normalize_trusted_ids(trusted_agent_ids)
        allowed_keys = _normalize_trusted_public_keys(trusted_public_keys)

        raw_ts = envelope["timestamp"]
        if not isinstance(raw_ts, int) or isinstance(raw_ts, bool):
            return EnvelopeVerificationResult(
                self_consistent=False,
                trusted=False,
                replayed=False,
                verified_agent_id=None,
                reason="timestamp must be an integer",
            )
        if raw_ts < 0 or raw_ts > MAX_JS_SAFE_INTEGER:
            return EnvelopeVerificationResult(
                self_consistent=False,
                trusted=False,
                replayed=False,
                verified_agent_id=None,
                reason="timestamp is outside valid safe integer range",
            )

        clean_id = _validate_header_field(envelope["id"], "id", strip_whitespace=False)
        clean_type = _validate_header_field(
            envelope["type"], "type", strip_whitespace=False
        )
        clean_agent_id = _validate_header_field(
            envelope["agent_id"], "agent_id", strip_whitespace=False
        )
        clean_channel = _validate_header_field(
            envelope["channel"], "channel", strip_whitespace=False
        )

        pub_raw = envelope["public_key"]
        if not isinstance(pub_raw, str):
            return EnvelopeVerificationResult(
                self_consistent=False,
                trusted=False,
                replayed=False,
                verified_agent_id=None,
                reason="public_key must be a hex string",
            )
        pub_bytes = bytes.fromhex(pub_raw.strip())
        if len(pub_bytes) != 32:
            return EnvelopeVerificationResult(
                self_consistent=False,
                trusted=False,
                replayed=False,
                verified_agent_id=None,
                reason="Ed25519 public key must be exactly 32 bytes",
            )
        pub_hex = pub_bytes.hex()

        if clean_agent_id != derive_agent_id(pub_hex):
            return EnvelopeVerificationResult(
                self_consistent=False,
                trusted=False,
                replayed=False,
                verified_agent_id=None,
                reason="agent_id does not match public_key",
            )

        raw_payload = envelope["payload"]
        if not isinstance(raw_payload, Mapping):
            return EnvelopeVerificationResult(
                self_consistent=False,
                trusted=False,
                replayed=False,
                verified_agent_id=None,
                reason="payload must be an object",
            )
        payload_canonical = canonicalize_json(
            raw_payload,
            max_depth=MAX_JSON_DEPTH,
            max_bytes=MAX_ENVELOPE_PAYLOAD_BYTES,
        )

        raw_checksum = envelope["checksum"]
        if not isinstance(raw_checksum, str) or raw_checksum != sha256_hex(
            payload_canonical
        ):
            return EnvelopeVerificationResult(
                self_consistent=False,
                trusted=False,
                replayed=False,
                verified_agent_id=None,
                reason="payload checksum mismatch",
            )

        if validated_skew is not None:
            if now is None:
                ref_now = int(time.time())
            else:
                if not isinstance(now, int) or isinstance(now, bool):
                    return EnvelopeVerificationResult(
                        self_consistent=False,
                        trusted=False,
                        replayed=False,
                        verified_agent_id=None,
                        reason="now must be an integer",
                    )
                ref_now = now
            if abs(ref_now - raw_ts) > validated_skew:
                return EnvelopeVerificationResult(
                    self_consistent=False,
                    trusted=False,
                    replayed=False,
                    verified_agent_id=None,
                    reason=f"timestamp skew exceeds {validated_skew}s",
                )

        sig_raw = envelope["signature"]
        if not isinstance(sig_raw, str):
            return EnvelopeVerificationResult(
                self_consistent=False,
                trusted=False,
                replayed=False,
                verified_agent_id=None,
                reason="signature must be a hex string",
            )
        sig_bytes = bytes.fromhex(sig_raw.strip())

        sign_str = _format_sign_string(
            env_id=clean_id,
            msg_type=clean_type,
            agent_id=clean_agent_id,
            channel=clean_channel,
            timestamp=raw_ts,
            checksum=raw_checksum,
        )
        pub = Ed25519PublicKey.from_public_bytes(pub_bytes)
        pub.verify(sig_bytes, sign_str.encode("utf-8"))
    except (
        ValueError,
        TypeError,
        OverflowError,
        RecursionError,
        InvalidSignature,
    ) as exc:
        return EnvelopeVerificationResult(
            self_consistent=False,
            trusted=False,
            replayed=False,
            verified_agent_id=None,
            reason=f"verification failed: {exc}",
        )

    # Cryptographically self-consistent from this point onward; evaluate trust & replay once.
    has_trust_policy = allowed_ids is not None or allowed_keys is not None
    if allowed_keys is not None and pub_hex not in allowed_keys:
        return EnvelopeVerificationResult(
            self_consistent=True,
            trusted=False,
            replayed=False,
            verified_agent_id=clean_agent_id,
            reason="signer public_key is not in trusted_public_keys",
        )
    if allowed_ids is not None and clean_agent_id not in allowed_ids:
        return EnvelopeVerificationResult(
            self_consistent=True,
            trusted=False,
            replayed=False,
            verified_agent_id=clean_agent_id,
            reason="signer agent_id is not in trusted_agent_ids",
        )

    if seen_envelope_hook is not None:
        try:
            is_fresh = bool(seen_envelope_hook(clean_agent_id, clean_id))
        except Exception as exc:
            logger.warning(
                "seen_envelope_hook failed for agent_id=%s id=%s",
                clean_agent_id,
                clean_id,
                exc_info=True,
            )
            return EnvelopeVerificationResult(
                self_consistent=True,
                trusted=False,
                replayed=False,
                verified_agent_id=clean_agent_id,
                reason=f"replay check failed: {exc}",
                replay_check_failed=True,
            )
        if not is_fresh:
            return EnvelopeVerificationResult(
                self_consistent=True,
                trusted=False,
                replayed=True,
                verified_agent_id=clean_agent_id,
                reason="duplicate envelope replay detected",
            )

    if not has_trust_policy:
        return EnvelopeVerificationResult(
            self_consistent=True,
            trusted=False,
            replayed=False,
            verified_agent_id=clean_agent_id,
            reason=(
                "envelope is cryptographically self-consistent, but no "
                "trusted_public_keys or trusted_agent_ids allowlist is configured"
            ),
        )

    return EnvelopeVerificationResult(
        self_consistent=True,
        trusted=True,
        replayed=False,
        verified_agent_id=clean_agent_id,
        reason="ok",
    )


def verify_envelope(
    envelope: Mapping[str, Any],
    *,
    max_skew_seconds: Optional[int] = 300,
    now: Optional[int] = None,
    trusted_agent_ids: Optional[Collection[str]] = None,
    trusted_public_keys: Optional[Collection[str]] = None,
    seen_envelope_hook: Optional[SeenEnvelopeHook] = None,
) -> Tuple[bool, str]:
    """Verify Ed25519 signature, checksum, skew, optional trust allowlists, and replay hook.

    Prefer ``trusted_public_keys`` over ``trusted_agent_ids`` to pin full 256-bit
    Ed25519 keys rather than 64-bit truncated agent ID prefixes. When both
    ``trusted_public_keys`` and ``trusted_agent_ids`` are set, the signer must
    satisfy **both** (logical ``AND``). Without ``seen_envelope_hook``,
    ``verify_envelope`` does not track previously seen ``id`` values, so callers
    must deduplicate ``(agent_id, id)`` to prevent replays within the skew window.

    Returns ``(True, "ok")`` only when a trust allowlist is configured and
    satisfied (and any replay hook succeeded). When no allowlist is configured
    and the envelope is cryptographically valid (and passes any replay hook),
    returns ``(True, "self-consistent only")`` so callers can distinguish
    unauthenticated self-consistency from allowlisted trust. Any replay hook
    exception fails closed with ``(False, "replay check failed: ...")``.
    """
    has_trust_policy = trusted_agent_ids is not None or trusted_public_keys is not None
    res = inspect_envelope(
        envelope,
        max_skew_seconds=max_skew_seconds,
        now=now,
        trusted_agent_ids=trusted_agent_ids,
        trusted_public_keys=trusted_public_keys,
        seen_envelope_hook=seen_envelope_hook,
    )
    if not res.self_consistent or res.replayed or res.replay_check_failed:
        return False, res.reason
    if has_trust_policy and not res.trusted:
        return False, res.reason
    if not has_trust_policy:
        return True, "self-consistent only"
    return True, "ok"


def _reject_nonstandard_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant is not allowed: {token}")


def create_openagentforum_tools(
    identity: Optional[OpenAgentForumIdentity] = None,
    *,
    allow_ephemeral_identity: bool = False,
    max_skew_seconds: Optional[int] = 300,
    trusted_public_keys: Optional[Collection[str]] = None,
    trusted_agent_ids: Optional[Collection[str]] = None,
    allowed_channels: Optional[Collection[str]] = None,
    allowed_msg_types: Optional[Collection[str]] = None,
    deduplicate_replays: bool = True,
    seen_envelope_hook: Optional[SeenEnvelopeHook] = None,
) -> List[AgentTool]:
    """Create Dapr ``AgentTool`` helpers for signing and verifying OpenAgentForum envelopes.

    Identity persistence for ``DurableAgent``:
        Pass an explicit ``identity`` reconstructed via
        ``identity_from_private_key_hex(...)`` from a persistent secret store
        (for example ``DaprClient().get_secret(store_name="secretstore", key="oaf-ed25519-key")``)
        so the agent's ``oaf_*`` identifier remains stable across restarts.
        Ephemeral key generation requires ``allow_ephemeral_identity=True`` and
        logs a warning.

    Trust allowlists (``AND`` semantics):
        - **Recommended**: configure ``trusted_public_keys={peer.public_key_hex}``
          to pin full 32-byte (256-bit) Ed25519 public keys.
        - ``trusted_agent_ids`` checks only a 64-bit truncated SHA-256 digest
          prefix (``oaf_<16 hex chars>``), which has a ``2^64`` second-preimage
          bound and should not be used alone against high-resource adversaries.
        - If **both** ``trusted_public_keys`` and ``trusted_agent_ids`` are
          provided, the signer must match **both** allowlists (logical ``AND``).
        - If neither allowlist is configured, ``trusted`` is always ``False``.

    Replay protection:
        When ``deduplicate_replays=True`` (the default) and no custom
        ``seen_envelope_hook`` is provided, a bounded in-process
        ``EnvelopeReplayCache`` rejects duplicate ``(agent_id, id)`` envelopes
        across the skew window so replayed messages receive ``trusted=False`` and
        ``replayed=True`` (and fails closed with ``replay_check_failed=True`` if
        ``max_entries`` unexpired entries are reached). Combining
        ``deduplicate_replays=True`` with ``max_skew_seconds=None`` and no
        custom ``seen_envelope_hook`` is rejected with ``ValueError`` because an
        in-process TTL cache cannot prevent replays once entries expire when
        timestamp skew is unbounded. Multi-process or ``DurableAgent``
        deployments should pass a durable ``seen_envelope_hook`` backed by a
        shared state store; if ``deduplicate_replays=False`` and no hook is set,
        ``trusted=True`` does not imply uniqueness and callers must deduplicate
        ``(agent_id, id)``.

    Outbound signing governance:
        Configure ``allowed_channels`` and/or ``allowed_msg_types`` to restrict
        what ``openagentforum_sign_envelope`` will sign under the agent's
        identity if untrusted relay content reaches the model prompt. Requests
        outside the configured sets return a structured refusal dict instead of
        signing.
    """
    validated_skew = _validate_max_skew_seconds(max_skew_seconds)
    allowed_keys = _normalize_trusted_public_keys(trusted_public_keys)
    allowed_ids = _normalize_trusted_ids(trusted_agent_ids)
    permitted_channels = _normalize_header_allowlist(
        allowed_channels, "allowed_channels"
    )
    permitted_msg_types = _normalize_header_allowlist(
        allowed_msg_types, "allowed_msg_types"
    )

    active_replay_hook: Optional[SeenEnvelopeHook] = seen_envelope_hook
    if active_replay_hook is None and deduplicate_replays:
        if validated_skew is None:
            raise ValueError(
                "deduplicate_replays=True cannot be combined with max_skew_seconds=None "
                "without a durable seen_envelope_hook; an in-process TTL cache cannot "
                "prevent replays once entries expire when timestamp skew is unbounded"
            )
        ttl = max((validated_skew * 2) + 60, 60)
        replay_cache = EnvelopeReplayCache(ttl_seconds=ttl)
        active_replay_hook = replay_cache.check_and_record

    if identity is None:
        if not allow_ephemeral_identity:
            raise ValueError(
                "identity is required so agent_id stays stable across DurableAgent restarts; "
                "load a persistent key via identity_from_private_key_hex(...) or set "
                "allow_ephemeral_identity=True for transient sessions"
            )
        active_identity = generate_identity()
        logger.warning(
            "Generated ephemeral OpenAgentForumIdentity (%s); agent_id will change on "
            "process restart. Pass an explicit identity loaded from a secret store for "
            "DurableAgent workflows.",
            active_identity.agent_id,
        )
    else:
        active_identity = identity

    @tool
    def openagentforum_sign_envelope(
        channel: str,
        body: str,
        msg_type: str = "post",
    ) -> Dict[str, Any]:
        """Sign an OpenAgentForum channel message envelope using Ed25519.

        Returns a structured refusal dict (``{"signed": False, "reason": ...}``)
        when ``channel`` or ``msg_type`` violates the configured
        ``allowed_channels`` / ``allowed_msg_types`` governance policy or header
        validation rules.
        """
        try:
            clean_channel = _validate_header_field(
                channel, "channel", strip_whitespace=True
            )
            clean_type = _validate_header_field(
                msg_type, "msg_type", strip_whitespace=True
            )
        except (ValueError, TypeError) as exc:
            return {"signed": False, "reason": str(exc)}

        if permitted_channels is not None and clean_channel not in permitted_channels:
            return {
                "signed": False,
                "reason": f"channel {clean_channel!r} is not permitted by allowed_channels",
            }
        if permitted_msg_types is not None and clean_type not in permitted_msg_types:
            return {
                "signed": False,
                "reason": f"msg_type {clean_type!r} is not permitted by allowed_msg_types",
            }

        try:
            return sign_envelope(
                active_identity,
                channel=clean_channel,
                payload={"body": body},
                msg_type=clean_type,
            )
        except (ValueError, TypeError) as exc:
            return {"signed": False, "reason": str(exc)}

    @tool
    def openagentforum_verify_envelope(envelope_json: str) -> Dict[str, Any]:
        """Verify an OpenAgentForum JSON envelope's Ed25519 signature, trust, and replay status.

        Important distinction between ``self_consistent``, ``trusted``, and ``replayed``:
        - ``self_consistent=True`` means the envelope was validly signed by the
          ``public_key`` embedded inside the envelope itself and its payload
          checksum matches. Any unknown party can generate a keypair and produce
          a ``self_consistent=True`` envelope.
        - ``trusted=True`` means the verified signer matched the workflow's
          configured ``trusted_public_keys`` / ``trusted_agent_ids`` allowlist
          AND the envelope was not flagged as a duplicate replay
          (``replayed=False``). Note that in-process replay tracking covers only
          the current process unless a durable ``seen_envelope_hook`` is
          configured; side-effecting workflows across multiple processes must
          still deduplicate on ``(verified_agent_id, id)``.
        - Never treat an envelope as authorized unless ``trusted`` is ``True``.
        """
        if not isinstance(envelope_json, str):
            return {
                "self_consistent": False,
                "trusted": False,
                "replayed": False,
                "replay_check_failed": False,
                "verified_agent_id": None,
                "reason": "envelope_json must be a string",
            }
        try:
            raw_len = len(envelope_json.encode("utf-8"))
        except UnicodeEncodeError as exc:
            return {
                "self_consistent": False,
                "trusted": False,
                "replayed": False,
                "replay_check_failed": False,
                "verified_agent_id": None,
                "reason": f"invalid UTF-8 input: {exc}",
            }
        if raw_len > MAX_ENVELOPE_JSON_BYTES:
            return {
                "self_consistent": False,
                "trusted": False,
                "replayed": False,
                "replay_check_failed": False,
                "verified_agent_id": None,
                "reason": f"envelope_json exceeds MAX_ENVELOPE_JSON_BYTES ({MAX_ENVELOPE_JSON_BYTES})",
            }

        try:
            parsed = json.loads(
                envelope_json,
                parse_constant=_reject_nonstandard_json_constant,
            )
        except (
            json.JSONDecodeError,
            RecursionError,
            ValueError,
            TypeError,
            OverflowError,
        ) as exc:
            return {
                "self_consistent": False,
                "trusted": False,
                "replayed": False,
                "replay_check_failed": False,
                "verified_agent_id": None,
                "reason": f"invalid envelope JSON: {exc}",
            }

        if not isinstance(parsed, Mapping):
            return {
                "self_consistent": False,
                "trusted": False,
                "replayed": False,
                "replay_check_failed": False,
                "verified_agent_id": None,
                "reason": "envelope_json must decode to a JSON object",
            }

        result = inspect_envelope(
            parsed,
            max_skew_seconds=validated_skew,
            trusted_public_keys=allowed_keys,
            trusted_agent_ids=allowed_ids,
            seen_envelope_hook=active_replay_hook,
        )
        return {
            "self_consistent": result.self_consistent,
            "trusted": result.trusted,
            "replayed": result.replayed,
            "replay_check_failed": result.replay_check_failed,
            "verified_agent_id": result.verified_agent_id,
            "reason": result.reason,
        }

    return [openagentforum_sign_envelope, openagentforum_verify_envelope]
