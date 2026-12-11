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

"""Tests for DaprChatClient token-usage propagation.

The Alpha2 Conversation API reports per-output token usage. These tests pin
the contract that real usage survives both conversion layers — the gRPC
dataclass→dict flattening in ``DaprInferenceClient.chat_completion_alpha2``
and the OpenAI-style envelope built by ``DaprChatClient.translate_response``
— as ints, and that no hardcoded sentinel (the old ``{"total_tokens": "-1"}``)
can come back when the runtime reports nothing.
"""

from __future__ import annotations

import copy
import pickle
from types import SimpleNamespace
from typing import Any, Dict, Optional
from unittest.mock import MagicMock, patch

import pytest


def _raw_response(usage: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build the dict shape ``chat_completion_alpha2`` hands to ``translate_response``."""
    output: Dict[str, Any] = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop",
            }
        ]
    }
    if usage is not None:
        output["usage"] = usage
    return {"context_id": None, "outputs": [output]}


def _make_client():
    """Construct a minimally-wired DaprChatClient that bypasses Dapr runtime calls."""
    # Importing lazily keeps the test isolated from Dapr side effects during collection.
    from dapr_agents.llm.dapr.chat import DaprChatClient

    fake_dapr = MagicMock()
    fake_dapr.get_metadata.return_value = MagicMock(
        registered_components=[], application_id="a"
    )

    with patch(
        "dapr_agents.llm.dapr.client.DaprInferenceClientBase.get_client",
        return_value=fake_dapr,
    ):
        client = DaprChatClient(component_name="conversation")
    return client, fake_dapr


@pytest.fixture
def dapr_chat_client():
    client, _ = _make_client()
    return client


class TestTranslateResponseUsage:
    def test_translate_response_propagates_usage_as_ints(
        self, dapr_chat_client
    ) -> None:
        usage = {
            "prompt_tokens": 12,
            "completion_tokens": 34,
            "total_tokens": 46,
            "prompt_tokens_details": {"audio_tokens": 0, "cached_tokens": 8},
        }
        envelope = dapr_chat_client.translate_response(
            _raw_response(usage=usage), "echo"
        )
        assert envelope["usage"] == usage
        # A copy rides in the envelope — the raw response dict is not aliased.
        assert envelope["usage"] is not usage
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            assert isinstance(envelope["usage"][field], int)

    def test_translate_response_coerces_stray_string_counters(
        self, dapr_chat_client
    ) -> None:
        # Defense in depth: even if a conversion layer regresses to string
        # values, the envelope still carries ints.
        usage = {"prompt_tokens": "12", "completion_tokens": "34", "total_tokens": "46"}
        envelope = dapr_chat_client.translate_response(
            _raw_response(usage=usage), "echo"
        )
        assert envelope["usage"] == {
            "prompt_tokens": 12,
            "completion_tokens": 34,
            "total_tokens": 46,
        }

    def test_translate_response_omits_usage_when_unreported(
        self, dapr_chat_client
    ) -> None:
        # Anti-sentinel regression: the old code emitted {"total_tokens": "-1"}
        # unconditionally; without runtime-reported usage the key must be absent.
        envelope = dapr_chat_client.translate_response(_raw_response(), "echo")
        assert "usage" not in envelope

    def test_translate_response_sums_usage_across_outputs(
        self, dapr_chat_client
    ) -> None:
        raw = {
            "context_id": None,
            "outputs": [
                {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "a"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 2,
                        "total_tokens": 3,
                    },
                },
                {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "b"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 2,
                        "completion_tokens": 5,
                        "total_tokens": 7,
                    },
                },
            ],
        }
        envelope = dapr_chat_client.translate_response(raw, "echo")
        assert envelope["usage"] == {
            "prompt_tokens": 3,
            "completion_tokens": 7,
            "total_tokens": 10,
        }


class TestChatCompletionAlpha2Usage:
    """The gRPC-layer conversion must not drop per-output usage or model."""

    def _client_with_response(self, response: Any):
        from dapr_agents.llm.dapr.client import DaprInferenceClient

        grpc_client = MagicMock()
        grpc_client.__enter__.return_value = grpc_client
        grpc_client.__exit__.return_value = False
        grpc_client.converse_alpha2.return_value = response
        return DaprInferenceClient(client_factory=lambda: grpc_client)

    def test_chat_completion_alpha2_emits_usage_and_model(self) -> None:
        output = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="hello", tool_calls=None),
                    finish_reason="stop",
                )
            ],
            model="gpt-4o-mini-2024-07-18",
            usage=SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                completion_tokens_details=None,
                prompt_tokens_details=SimpleNamespace(audio_tokens=0, cached_tokens=3),
            ),
        )
        client = self._client_with_response(
            SimpleNamespace(context_id="ctx-1", outputs=[output])
        )

        result = client.chat_completion_alpha2(llm="echo", inputs=[])

        assert result["context_id"] == "ctx-1"
        assert result["outputs"][0]["model"] == "gpt-4o-mini-2024-07-18"
        assert result["outputs"][0]["usage"] == {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "prompt_tokens_details": {"audio_tokens": 0, "cached_tokens": 3},
        }
        # Absent detail breakdowns stay absent rather than riding along as None.
        assert "completion_tokens_details" not in result["outputs"][0]["usage"]

    def test_chat_completion_alpha2_degrades_without_usage(self) -> None:
        # Older runtimes report no usage/model; the envelope must omit the keys
        # instead of inventing sentinels.
        output = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="hello", tool_calls=None),
                    finish_reason="stop",
                )
            ],
            model=None,
            usage=None,
        )
        client = self._client_with_response(
            SimpleNamespace(context_id=None, outputs=[output])
        )

        result = client.chat_completion_alpha2(llm="echo", inputs=[])

        assert "usage" not in result["outputs"][0]
        assert "model" not in result["outputs"][0]


@pytest.fixture
def client_and_dapr(monkeypatch):
    from dapr_agents.llm.dapr.chat import DaprChatClient

    client, fake_dapr = _make_client()
    monkeypatch.setattr(
        "dapr_agents.llm.dapr.chat.RequestHandler.normalize_chat_messages",
        lambda messages: messages,
    )
    monkeypatch.setattr(
        "dapr_agents.llm.dapr.chat.RequestHandler.process_params",
        lambda params, **_: params,
    )
    monkeypatch.setattr(
        "dapr_agents.llm.dapr.chat._check_dapr_runtime_support",
        lambda *_: None,
    )
    monkeypatch.setattr(
        DaprChatClient,
        "convert_to_conversation_inputs",
        lambda self, inputs: inputs,
    )
    return client, fake_dapr


def test_generate_returns_usage_in_metadata(client_and_dapr) -> None:
    """End to end: runtime-reported usage lands in ``LLMChatResponse.metadata``."""
    client, fake_dapr = client_and_dapr
    usage = {"prompt_tokens": 12, "completion_tokens": 34, "total_tokens": 46}
    fake_dapr.chat_completion_alpha2.return_value = _raw_response(usage=usage)

    resp = client.generate(messages=[{"role": "user", "content": "hi"}])

    assert resp.metadata["usage"] == usage
    assert isinstance(resp.metadata["usage"]["total_tokens"], int)


def _make_fake_grpc_client(
    metadata: Any = None,
    content: str = "hello",
) -> MagicMock:
    """Build a context-manager mock mimicking a sync ``DaprClient``."""
    grpc_client = MagicMock()
    grpc_client.__enter__.return_value = grpc_client
    grpc_client.__exit__.return_value = False
    grpc_client.get_metadata.return_value = (
        metadata
        if metadata is not None
        else SimpleNamespace(
            registered_components=[],
            extended_metadata={"daprRuntimeVersion": "1.16.0"},
        )
    )
    grpc_client.converse_alpha2.return_value = SimpleNamespace(
        context_id=None,
        outputs=[
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=content, tool_calls=None),
                        finish_reason="stop",
                    )
                ],
                model=None,
                usage=None,
            )
        ],
    )
    return grpc_client


class TestDaprClientCachingAndFactorySync:
    """Regression tests for ``DaprInferenceClientBase.client`` reuse and cache invalidation."""

    def test_generate_reuses_client_and_caches_metadata(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dapr_agents.llm.dapr.chat import DaprChatClient

        grpc_client = _make_fake_grpc_client()
        chat = DaprChatClient(
            component_name="conversation",
            client_factory=lambda: grpc_client,
        )
        monkeypatch.setattr(
            DaprChatClient,
            "convert_to_conversation_inputs",
            lambda self, inputs: inputs,
        )

        assert chat.client is chat.client

        chat.generate(messages=[{"role": "user", "content": "first"}])
        chat.generate(messages=[{"role": "user", "content": "second"}])

        assert grpc_client.converse_alpha2.call_count == 2
        assert grpc_client.get_metadata.call_count == 1

    def test_metadata_cache_refreshes_after_ttl(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dapr_agents.llm.dapr.chat import DaprChatClient
        from dapr_agents.llm.dapr.client import DEFAULT_METADATA_CACHE_TTL_SECONDS

        meta_v1 = SimpleNamespace(
            registered_components=[], extended_metadata={"v": "1"}
        )
        meta_v2 = SimpleNamespace(
            registered_components=[], extended_metadata={"v": "2"}
        )
        grpc_client = _make_fake_grpc_client()
        grpc_client.get_metadata.side_effect = [meta_v1, meta_v2]

        now = [100.0]
        monkeypatch.setattr(
            "dapr_agents.llm.dapr.client.time.monotonic", lambda: now[0]
        )

        chat = DaprChatClient(
            component_name="conversation",
            client_factory=lambda: grpc_client,
        )

        assert chat.client.get_metadata() is meta_v1
        now[0] += DEFAULT_METADATA_CACHE_TTL_SECONDS - 1.0
        assert chat.client.get_metadata() is meta_v1
        assert grpc_client.get_metadata.call_count == 1

        now[0] += 1.0
        assert chat.client.get_metadata() is meta_v2
        assert grpc_client.get_metadata.call_count == 2

    def test_mutating_client_factory_syncs_and_invalidates_metadata_cache(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dapr_agents.llm.dapr.chat import DaprChatClient

        meta_a = SimpleNamespace(
            registered_components=[], extended_metadata={"src": "a"}
        )
        meta_b = SimpleNamespace(
            registered_components=[], extended_metadata={"src": "b"}
        )
        meta_default = SimpleNamespace(
            registered_components=[], extended_metadata={"src": "default"}
        )

        grpc_a = _make_fake_grpc_client(metadata=meta_a, content="from-a")
        grpc_b = _make_fake_grpc_client(metadata=meta_b, content="from-b")
        grpc_default = _make_fake_grpc_client(metadata=meta_default)

        monkeypatch.setattr(
            "dapr_agents.llm.dapr.client.default_dapr_client_factory",
            lambda: grpc_default,
        )

        chat = DaprChatClient(
            component_name="conversation",
            client_factory=lambda: grpc_a,
        )
        inner = chat.client

        assert chat.client.get_metadata() is meta_a
        assert grpc_a.get_metadata.call_count == 1

        # Mutate client_factory post-init (mirroring AgentBase wiring).
        def factory_b():
            return grpc_b

        chat.client_factory = factory_b

        # Inner wrapper is preserved rather than recreated, uses the new factory,
        # and drops metadata cached from the previous factory.
        assert chat.client is inner
        assert chat.client.get_metadata() is meta_b
        assert chat.client.get_metadata() is meta_b
        assert grpc_b.get_metadata.call_count == 1

        result = chat.client.chat_completion_alpha2(llm="conversation", inputs=[])
        assert result["outputs"][0]["choices"][0]["message"]["content"] == "from-b"
        assert grpc_b.converse_alpha2.call_count == 1
        assert grpc_a.converse_alpha2.call_count == 0

        # Resetting back to None falls through to default_dapr_client_factory.
        chat.client_factory = None
        assert chat.client.get_metadata() is meta_default
        assert grpc_default.get_metadata.call_count == 1

    def test_copies_isolate_inner_client_and_metadata_cache(self) -> None:
        from dapr_agents.llm.dapr.chat import DaprChatClient

        meta_a = SimpleNamespace(
            registered_components=[], extended_metadata={"src": "a"}
        )
        meta_b = SimpleNamespace(
            registered_components=[], extended_metadata={"src": "b"}
        )
        meta_c = SimpleNamespace(
            registered_components=[], extended_metadata={"src": "c"}
        )
        grpc_a = _make_fake_grpc_client(metadata=meta_a, content="from-a")
        grpc_b = _make_fake_grpc_client(metadata=meta_b, content="from-b")
        grpc_c = _make_fake_grpc_client(metadata=meta_c, content="from-c")

        def factory_a():
            return grpc_a

        def factory_b():
            return grpc_b

        def factory_c():
            return grpc_c

        original = DaprChatClient(
            component_name="conversation",
            client_factory=factory_a,
        )
        assert original.client.get_metadata() is meta_a
        assert grpc_a.get_metadata.call_count == 1

        # model_copy() with post-copy mutation must not touch the original wrapper/cache.
        shallow = original.model_copy()
        assert shallow.client is not original.client
        shallow.client_factory = factory_b
        assert shallow.client.get_metadata() is meta_b
        assert original.client.get_metadata() is meta_a
        assert grpc_a.get_metadata.call_count == 1
        assert grpc_b.get_metadata.call_count == 1

        # model_copy(update=...) wires the updated factory into a fresh wrapper.
        updated = original.model_copy(update={"client_factory": factory_c})
        assert updated.client is not original.client
        assert updated.client.get_metadata() is meta_c
        assert original.client.get_metadata() is meta_a
        assert grpc_a.get_metadata.call_count == 1
        assert grpc_c.get_metadata.call_count == 1

        # copy.copy(), copy.deepcopy(), and model_copy(deep=True) all rebuild _client
        # independently without choking on the internal threading.Lock.
        for cloned, expected_initial in (
            (copy.copy(original), meta_a),
            (copy.deepcopy(original), meta_a),
            (original.model_copy(deep=True), meta_a),
            (
                original.model_copy(update={"client_factory": factory_b}, deep=True),
                meta_b,
            ),
        ):
            assert cloned.client is not original.client
            assert cloned.client.get_metadata() is expected_initial
            cloned.client_factory = factory_c
            assert cloned.client.get_metadata() is meta_c

        # Original still serves its cached metadata from factory_a with no extra fetch.
        assert original.client.get_metadata() is meta_a
        assert grpc_a.get_metadata.call_count == 4

        # Direct copy/deepcopy of DaprInferenceClient also produces an independent wrapper.
        direct_calls_before = grpc_a.get_metadata.call_count
        for cloned_inf in (copy.copy(original.client), copy.deepcopy(original.client)):
            assert cloned_inf is not original.client
            cloned_inf.client_factory = factory_b
            assert cloned_inf.get_metadata() is meta_b
        assert original.client.get_metadata() is meta_a
        assert grpc_a.get_metadata.call_count == direct_calls_before

    def test_direct_inference_client_factory_mutation_invalidates_cache(self) -> None:
        from dapr_agents.llm.dapr.client import DaprInferenceClient

        meta_a = SimpleNamespace(
            registered_components=[], extended_metadata={"src": "a"}
        )
        meta_b = SimpleNamespace(
            registered_components=[], extended_metadata={"src": "b"}
        )
        grpc_a = _make_fake_grpc_client(metadata=meta_a)
        grpc_b = _make_fake_grpc_client(metadata=meta_b)

        def factory_b():
            return grpc_b

        inf = DaprInferenceClient(client_factory=lambda: grpc_a)
        assert inf.get_metadata() is meta_a

        inf.client_factory = factory_b
        assert inf.get_metadata() is meta_b
        assert grpc_b.get_metadata.call_count == 1

        # Re-assigning the exact same factory leaves the cache intact.
        inf.client_factory = factory_b
        assert inf.get_metadata() is meta_b
        assert grpc_b.get_metadata.call_count == 1

    def test_inflight_get_metadata_does_not_poison_cache_after_factory_change(
        self,
    ) -> None:
        from dapr_agents.llm.dapr.client import DaprInferenceClient

        meta_a = SimpleNamespace(
            registered_components=[], extended_metadata={"src": "a"}
        )
        meta_b = SimpleNamespace(
            registered_components=[], extended_metadata={"src": "b"}
        )
        grpc_a = _make_fake_grpc_client(metadata=meta_a)
        grpc_b = _make_fake_grpc_client(metadata=meta_b)

        inf = DaprInferenceClient(client_factory=lambda: grpc_a)

        def _swap_mid_flight():
            inf.client_factory = lambda: grpc_b
            return meta_a

        grpc_a.get_metadata.side_effect = _swap_mid_flight

        assert inf.get_metadata() is meta_a
        assert inf.get_metadata() is meta_b
        assert grpc_b.get_metadata.call_count == 1

    def test_refresh_client_recreates_wrapper_and_clears_metadata_cache(self) -> None:
        from dapr_agents.llm.dapr.chat import DaprChatClient

        meta_1 = SimpleNamespace(registered_components=[], extended_metadata={"n": "1"})
        meta_2 = SimpleNamespace(registered_components=[], extended_metadata={"n": "2"})
        grpc_client = _make_fake_grpc_client()
        grpc_client.get_metadata.side_effect = [meta_1, meta_2]

        chat = DaprChatClient(
            component_name="conversation",
            client_factory=lambda: grpc_client,
        )
        old_inner = chat.client
        assert chat.client.get_metadata() is meta_1
        assert chat.client.get_metadata() is meta_1
        assert grpc_client.get_metadata.call_count == 1

        chat.refresh_client()
        assert chat.client is not old_inner
        assert chat.client.get_metadata() is meta_2
        assert chat.client.get_metadata() is meta_2
        assert grpc_client.get_metadata.call_count == 2

    def test_non_positive_ttl_disables_metadata_caching(self) -> None:
        from dapr_agents.llm.dapr.client import DaprInferenceClient

        meta_1 = SimpleNamespace(registered_components=[], extended_metadata={"n": "1"})
        meta_2 = SimpleNamespace(registered_components=[], extended_metadata={"n": "2"})
        meta_3 = SimpleNamespace(registered_components=[], extended_metadata={"n": "3"})
        grpc_client = _make_fake_grpc_client()
        grpc_client.get_metadata.side_effect = [meta_1, meta_2, meta_3]

        inf = DaprInferenceClient(
            client_factory=lambda: grpc_client,
            metadata_cache_ttl=0.0,
        )
        assert inf.get_metadata() is meta_1
        assert inf.get_metadata() is meta_2
        assert inf.get_metadata() is meta_3
        assert grpc_client.get_metadata.call_count == 3

    def test_failed_get_metadata_is_not_cached(self) -> None:
        from dapr_agents.llm.dapr.chat import DaprChatClient

        meta_ok = SimpleNamespace(
            registered_components=[], extended_metadata={"ok": "1"}
        )
        grpc_client = _make_fake_grpc_client()
        grpc_client.get_metadata.side_effect = [RuntimeError("transient"), meta_ok]

        chat = DaprChatClient(
            component_name="conversation",
            client_factory=lambda: grpc_client,
        )

        with pytest.raises(RuntimeError, match="transient"):
            chat.client.get_metadata()

        assert chat.client.get_metadata() is meta_ok
        assert chat.client.get_metadata() is meta_ok
        assert grpc_client.get_metadata.call_count == 2

    def test_pickle_roundtrip_recreates_lock_and_drops_cache(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dapr_agents.llm.dapr.chat import DaprChatClient

        meta_1 = SimpleNamespace(registered_components=[], extended_metadata={"n": "1"})
        meta_2 = SimpleNamespace(registered_components=[], extended_metadata={"n": "2"})
        grpc_client = _make_fake_grpc_client()
        grpc_client.get_metadata.side_effect = [meta_1, meta_2]

        monkeypatch.setattr(
            "dapr_agents.llm.dapr.client.default_dapr_client_factory",
            lambda: grpc_client,
        )

        chat = DaprChatClient(component_name="conversation")
        assert chat.client.get_metadata() is meta_1
        assert grpc_client.get_metadata.call_count == 1

        restored = pickle.loads(pickle.dumps(chat))
        assert restored.component_name == "conversation"
        assert restored.client is not chat.client
        # Cache is dropped on pickle and lock is recreated, so the restored
        # instance fetches fresh metadata and caches it on subsequent calls.
        assert restored.client.get_metadata() is meta_2
        assert restored.client.get_metadata() is meta_2
        assert grpc_client.get_metadata.call_count == 2
