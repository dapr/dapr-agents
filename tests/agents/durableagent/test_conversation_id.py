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

"""Tests for caller-supplied ``conversation_id`` continuation across DurableAgent runs."""

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dapr_agents.agents.configs import (
    AgentMemoryConfig,
    AgentStateConfig,
)
from dapr_agents.agents.durable import DurableAgent
from dapr_agents.agents.schemas import TriggerAction
from dapr_agents.llm import OpenAIChatClient
from dapr_agents.memory import MemoryBase
from dapr_agents.memory.daprstatestore import ConversationDaprStateMemory
from dapr_agents.storage.daprstores.stateservice import StateStoreService
from dapr_agents.types import (
    AssistantMessage,
    LLMChatCandidate,
    LLMChatResponse,
)
from dapr_agents.workflow.runners.agent import (
    AgentRunner,
    ConversationConflictError,
)
from tests.agents.durableagent.test_durable_executor import (  # noqa: F401
    patch_dapr_check,
    setup_env,
)


class _KeyedInMemoryStore(MemoryBase):
    """Per-key in-memory store simulating a Dapr state store keyed by conversation."""

    def __init__(self) -> None:
        super().__init__()
        self._buckets: dict[str, list[dict[str, Any]]] = {}

    def add_message(self, message: Any, workflow_instance_id: str) -> None:
        self._buckets.setdefault(workflow_instance_id, []).append(
            dict(self._convert_to_dict(message))
        )

    def add_messages(self, messages: list[Any], workflow_instance_id: str) -> None:
        for msg in messages:
            self.add_message(msg, workflow_instance_id)

    def add_interaction(
        self, user_message: Any, assistant_message: Any, workflow_instance_id: str
    ) -> None:
        self.add_messages([user_message, assistant_message], workflow_instance_id)

    def get_messages(self, workflow_instance_id: str) -> list[dict[str, Any]]:
        return list(self._buckets.get(workflow_instance_id, []))

    def reset_memory(self, workflow_instance_id: str) -> None:
        self._buckets.pop(workflow_instance_id, None)


def _make_agent(
    *,
    name: str = "ConvAgent",
    memory_cfg: AgentMemoryConfig | None = None,
) -> DurableAgent:
    llm = Mock(spec=OpenAIChatClient)
    llm.provider = "openai"
    llm.api = "chat"
    llm.model = "gpt-4o"
    llm.prompt_template = None
    llm.generate = Mock(
        return_value=LLMChatResponse(
            results=[
                LLMChatCandidate(
                    message=AssistantMessage(role="assistant", content="Paris reply")
                )
            ]
        )
    )
    custom_store = memory_cfg.store if memory_cfg else _KeyedInMemoryStore()
    mem_cfg = memory_cfg or AgentMemoryConfig(
        store=custom_store,
        summarize_on_completion=False,
    )
    agent = DurableAgent(
        name=name,
        role="Assistant",
        goal="Help users",
        instructions=["Be concise"],
        llm=llm,
        memory=mem_cfg,
        state=AgentStateConfig(store=StateStoreService(store_name="statestore")),
    )
    if isinstance(custom_store, _KeyedInMemoryStore):
        agent.memory = custom_store
    return agent


def _drive_workflow(
    agent: DurableAgent,
    message: dict[str, Any],
    *,
    instance_id: str,
    patched_conv_id: bool = True,
    legacy: bool = False,
) -> dict[str, Any]:
    """Synchronously step ``agent_workflow`` (or legacy) through its activities."""
    ctx = Mock()
    ctx.instance_id = instance_id
    ctx.current_utc_datetime = datetime(2026, 12, 17, 1, 0, 0, tzinfo=UTC)
    ctx.is_patched = Mock(
        side_effect=lambda name: (
            True if name == "history-conversation" else patched_conv_id
        )
    )

    act_ctx = Mock()
    act_ctx.workflow_id = instance_id
    act_ctx.task_id = 1

    activities = {agent._activity_name(fn): fn for fn in agent._standard_activities()}

    def _call_activity(name: str, input: Any = None, **_kwargs: Any):
        return SimpleNamespace(_name=name, _input=input)

    ctx.call_activity.side_effect = _call_activity

    gen = (
        agent._agent_workflow_legacy(ctx, message)
        if legacy
        else agent.agent_workflow(ctx, message)
    )
    result = None
    try:
        yielded = next(gen)
        while True:
            fn = activities[yielded._name]
            res = fn(act_ctx, yielded._input)
            yielded = gen.send(res)
    except StopIteration as stop:
        result = stop.value
    return result


class TestTriggerActionSchema:
    def test_conversation_id_optional_on_trigger_action(self):
        default_action = TriggerAction(task="hi")
        assert default_action.conversation_id is None

        with_conv = TriggerAction(task="hi", conversation_id="conv-1")
        assert with_conv.conversation_id == "conv-1"
        assert with_conv.model_dump()["conversation_id"] == "conv-1"


class TestCrossRunConversation:
    def test_second_run_with_same_conversation_id_receives_first_turn_history(self):
        agent = _make_agent()
        agent.llm.generate.side_effect = [
            LLMChatResponse(
                results=[
                    LLMChatCandidate(
                        message=AssistantMessage(
                            role="assistant",
                            content="Air France has flights to Paris.",
                        )
                    )
                ]
            ),
            LLMChatResponse(
                results=[
                    LLMChatCandidate(
                        message=AssistantMessage(
                            role="assistant",
                            content="Try the Pullman Paris Roissy CDG.",
                        )
                    )
                ]
            ),
        ]

        out1 = _drive_workflow(
            agent,
            {"task": "Find me flights to Paris", "conversation_id": "trip-1"},
            instance_id="wf-1",
        )
        assert out1["content"] == "Air France has flights to Paris."

        out2 = _drive_workflow(
            agent,
            {"task": "And hotels near the airport?", "conversation_id": "trip-1"},
            instance_id="wf-2",
        )
        assert out2["content"] == "Try the Pullman Paris Roissy CDG."

        second_call_messages = agent.llm.generate.call_args_list[1].kwargs["messages"]
        contents = [m.get("content") for m in second_call_messages]
        assert "Find me flights to Paris" in contents
        assert "Air France has flights to Paris." in contents
        assert contents[-1] == "And hotels near the airport?"

    def test_different_conversation_id_and_omitted_id_are_isolated(self):
        agent = _make_agent()
        _drive_workflow(
            agent,
            {"task": "Secret from trip 1", "conversation_id": "trip-1"},
            instance_id="wf-1",
        )
        _drive_workflow(
            agent,
            {"task": "Question in trip 2", "conversation_id": "trip-2"},
            instance_id="wf-2",
        )
        _drive_workflow(
            agent,
            {"task": "Stateless question"},
            instance_id="wf-3",
        )

        for call in agent.llm.generate.call_args_list[1:]:
            contents = [m.get("content") for m in call.kwargs["messages"]]
            assert "Secret from trip 1" not in contents

    def test_pre_patch_replay_skips_conversation_activities(self):
        agent = _make_agent()
        _drive_workflow(
            agent,
            {"task": "Replay", "conversation_id": "trip-1"},
            instance_id="wf-old",
            patched_conv_id=False,
        )
        stored = agent.memory.get_messages(agent._conversation_memory_key("trip-1"))
        assert stored == []

    def test_max_conversation_history_chars_trims_at_load_without_mutating_store(self):
        store = _KeyedInMemoryStore()
        agent = _make_agent(
            memory_cfg=AgentMemoryConfig(
                store=store,
                summarize_on_completion=False,
                max_conversation_history_chars=20,
            )
        )
        _drive_workflow(
            agent,
            {"task": "First very old question", "conversation_id": "c-trim"},
            instance_id="wf-1",
        )
        _drive_workflow(
            agent,
            {"task": "Recent Q", "conversation_id": "c-trim"},
            instance_id="wf-2",
        )
        _drive_workflow(
            agent,
            {"task": "Now?", "conversation_id": "c-trim"},
            instance_id="wf-3",
        )

        # Stored turns remain intact; only the prompt loaded for wf-3 is trimmed.
        stored = store.get_messages(agent._conversation_memory_key("c-trim"))
        assert len(stored) == 6

        third_call_contents = [
            m.get("content")
            for m in agent.llm.generate.call_args_list[2].kwargs["messages"]
        ]
        assert "First very old question" not in third_call_contents
        assert third_call_contents[-1] == "Now?"

    def test_conversation_ttl_seconds_forwarded_to_dapr_state_store(self):
        with patch(
            "dapr_agents.memory.daprstatestore.DaprStateStore"
        ) as mock_store_cls:
            mock_store = mock_store_cls.return_value
            mock_store.get_state.return_value = SimpleNamespace(data=None, etag=None)
            mem = ConversationDaprStateMemory(store_name="statestore", agent_name="A")
            agent = _make_agent(
                name="A",
                memory_cfg=AgentMemoryConfig(
                    store=mem,
                    summarize_on_completion=False,
                    conversation_ttl_seconds=3600,
                ),
            )
            agent.save_conversation(
                Mock(),
                {
                    "conversation_id": "ttl-conv",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
            mock_store.save_state.assert_called_once()
            _, kwargs = mock_store.save_state.call_args
            assert kwargs["state_metadata"]["ttlInSeconds"] == "3600"


class TestConcurrentConversationGuard:
    @pytest.mark.asyncio
    async def test_concurrent_wait_runs_for_same_conversation_id_rejects_second(self):
        agent = _make_agent()
        runner = AgentRunner(wf_client=Mock())
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_run_workflow(*_args: Any, **_kwargs: Any) -> str:
            started.set()
            await release.wait()
            return '{"content": "ok"}'

        with (
            patch.object(runner, "_attach_agent"),
            patch.object(runner, "discover_entry", return_value=agent.agent_workflow),
            patch.object(runner, "run_workflow_async", side_effect=slow_run_workflow),
        ):
            first = asyncio.create_task(
                runner.run(agent, {"task": "one", "conversation_id": "conv-x"})
            )
            await started.wait()

            with pytest.raises(ConversationConflictError):
                await runner.run(agent, {"task": "two", "conversation_id": "conv-x"})

            release.set()
            assert await first == '{"content": "ok"}'

            # Once completed, a follow-up run on the same conversation_id succeeds.
            res = await runner.run(
                agent, {"task": "three", "conversation_id": "conv-x"}
            )
            assert res == '{"content": "ok"}'

    def test_http_post_run_returns_409_while_detached_conversation_is_running(self):
        agent = _make_agent()
        wf_client = Mock()
        wf_client.get_workflow_state.return_value = SimpleNamespace(
            runtime_status=SimpleNamespace(name="RUNNING")
        )
        runner = AgentRunner(wf_client=wf_client)
        app = FastAPI()

        with (
            patch.object(runner, "_attach_agent"),
            patch.object(runner, "_wire_http_routes"),
            patch.object(runner, "discover_entry", return_value=agent.agent_workflow),
            patch.object(runner, "run_workflow_async", return_value="wf-101"),
        ):
            runner.serve(agent, app=app)
            client = TestClient(app)

            resp1 = client.post(
                "/agent/run",
                json={"task": "first", "conversation_id": "http-conv"},
            )
            assert resp1.status_code == 200
            assert resp1.json()["instance_id"] == "wf-101"

            resp2 = client.post(
                "/agent/run",
                json={"task": "second", "conversation_id": "http-conv"},
            )
            assert resp2.status_code == 409

            wf_client.get_workflow_state.return_value = SimpleNamespace(
                runtime_status=SimpleNamespace(name="COMPLETED")
            )
            resp3 = client.post(
                "/agent/run",
                json={"task": "third", "conversation_id": "http-conv"},
            )
            assert resp3.status_code == 200

    @pytest.mark.asyncio
    async def test_run_stream_rejects_concurrent_run_and_releases_slot_on_exit(self):
        agent = _make_agent()
        runner = AgentRunner()
        started = asyncio.Event()
        release = asyncio.Event()

        class _FakeConsumer:
            def __init__(self):
                self._yielded = False

            async def astart(self):
                started.set()

            async def aclose(self):
                return None

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self._yielded:
                    raise StopAsyncIteration
                await release.wait()
                self._yielded = True
                return "chunk-1"

        with (
            patch.object(runner, "_attach_agent"),
            patch.object(runner, "discover_entry", return_value=agent.agent_workflow),
            patch.object(
                runner, "_resolve_default_listener", return_value={"type": "in_process"}
            ),
            patch.object(
                runner,
                "_build_stream_consumer",
                side_effect=lambda **_kw: _FakeConsumer(),
            ),
            patch.object(runner, "run_workflow_async", return_value="wf-stream-1"),
        ):

            async def consume():
                chunks = []
                async for item in runner.run_stream(
                    agent, {"task": "one", "conversation_id": "stream-conv"}
                ):
                    chunks.append(item)
                return chunks

            task1 = asyncio.create_task(consume())
            await started.wait()

            with pytest.raises(ConversationConflictError):
                async for _ in runner.run_stream(
                    agent, {"task": "two", "conversation_id": "stream-conv"}
                ):
                    pass

            release.set()
            assert await task1 == ["chunk-1"]

            # Slot is released after the stream finishes, so a new run succeeds.
            chunks_after = await consume()
            assert chunks_after == ["chunk-1"]

    @pytest.mark.asyncio
    async def test_suspended_detached_workflow_blocks_concurrent_run(self):
        agent = _make_agent()
        wf_client = Mock()
        wf_client.get_workflow_state.return_value = SimpleNamespace(
            runtime_status=SimpleNamespace(name="SUSPENDED")
        )
        runner = AgentRunner(wf_client=wf_client)

        with (
            patch.object(runner, "_attach_agent"),
            patch.object(runner, "discover_entry", return_value=agent.agent_workflow),
            patch.object(runner, "run_workflow_async", return_value="wf-susp-1"),
        ):
            await runner.run(
                agent, {"task": "first", "conversation_id": "susp-conv"}, wait=False
            )
            with pytest.raises(ConversationConflictError):
                await runner.run(
                    agent, {"task": "second", "conversation_id": "susp-conv"}
                )

    @pytest.mark.asyncio
    async def test_workflow_state_lookup_error_fails_closed(self, caplog):
        agent = _make_agent()
        wf_client = Mock()
        wf_client.get_workflow_state.side_effect = RuntimeError("sidecar unavailable")
        runner = AgentRunner(wf_client=wf_client)

        with (
            patch.object(runner, "_attach_agent"),
            patch.object(runner, "discover_entry", return_value=agent.agent_workflow),
            patch.object(runner, "run_workflow_async", return_value="wf-err-1"),
        ):
            await runner.run(
                agent, {"task": "first", "conversation_id": "err-conv"}, wait=False
            )
            with (
                caplog.at_level("WARNING"),
                pytest.raises(ConversationConflictError),
            ):
                await runner.run(
                    agent, {"task": "second", "conversation_id": "err-conv"}
                )
            assert any("err-conv" in rec.message for rec in caplog.records)


class TestValidationAndLegacyBehavior:
    def test_trigger_action_conversation_id_validation(self):
        from pydantic import ValidationError

        ok = TriggerAction(task="hi", conversation_id="conv_123-abc.xyz")
        assert ok.conversation_id == "conv_123-abc.xyz"

        for bad in ("", "a" * 129, "bad/id", "has space", "conv:1"):
            with pytest.raises(ValidationError):
                TriggerAction(task="hi", conversation_id=bad)

    def test_legacy_workflow_completes_without_conversation_id_error(self):
        agent = _make_agent()
        result = _drive_workflow(
            agent, {"task": "hello"}, instance_id="wf-legacy", legacy=True
        )
        assert result["content"] == "Paris reply"

    def test_conversation_id_warns_when_ignored_on_orchestrator(self, caplog):
        agent = _make_agent()
        agent._orchestration_strategy = Mock()
        ctx = Mock()
        ctx.instance_id = "wf-orch"
        ctx.current_utc_datetime = datetime(2026, 12, 17, 1, 0, 0, tzinfo=UTC)
        ctx.is_patched.return_value = True
        ctx.is_replaying = False
        gen = agent.agent_workflow(
            ctx, {"task": "hello", "conversation_id": "ignored-conv"}
        )

        with caplog.at_level("WARNING"):
            # Advance to the first yield to trigger the pre-try warning check.
            try:
                next(gen)
            except StopIteration:
                pass
        assert any("ignored-conv" in rec.message for rec in caplog.records)

        # Replay should not re-emit the warning.
        caplog.clear()
        ctx.is_replaying = True
        gen_replay = agent.agent_workflow(
            ctx, {"task": "hello", "conversation_id": "ignored-conv"}
        )
        with caplog.at_level("WARNING"):
            try:
                next(gen_replay)
            except StopIteration:
                pass
        assert not any("ignored-conv" in rec.message for rec in caplog.records)

    def test_trim_conversation_history_drops_leading_orphaned_assistant_turn(self):
        msgs = [
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
        ]
        # Budget fits [a1, u2, a2] (6 chars) but not u1; leading a1 should be dropped.
        trimmed = DurableAgent._trim_conversation_history(msgs, max_chars=6)
        assert trimmed == [
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
        ]

    def test_http_post_run_rejects_invalid_conversation_id_with_422(self):
        agent = _make_agent()
        runner = AgentRunner()
        app = FastAPI()

        with (
            patch.object(runner, "_attach_agent"),
            patch.object(runner, "_wire_http_routes"),
            patch.object(runner, "discover_entry", return_value=agent.agent_workflow),
        ):
            runner.serve(agent, app=app)
            client = TestClient(app)

            for bad in ("", "bad/id", "conv:1", "a" * 129):
                resp = client.post(
                    "/agent/run",
                    json={"task": "hello", "conversation_id": bad},
                )
                assert resp.status_code == 422

    @pytest.mark.asyncio
    async def test_direct_run_rejects_invalid_conversation_id(self):
        agent = _make_agent()
        runner = AgentRunner()
        with (
            patch.object(runner, "_attach_agent"),
            patch.object(runner, "discover_entry", return_value=agent.agent_workflow),
            pytest.raises(ValueError, match="Invalid conversation_id"),
        ):
            await runner.run(agent, {"task": "hi", "conversation_id": "bad/id"})

    @pytest.mark.asyncio
    async def test_detached_run_without_wf_client_fails_closed(self):
        agent = _make_agent()
        runner = AgentRunner(wf_client=None)
        with (
            patch.object(runner, "_attach_agent"),
            patch.object(runner, "discover_entry", return_value=agent.agent_workflow),
            patch.object(runner, "run_workflow_async", return_value="wf-no-client"),
        ):
            await runner.run(
                agent,
                {"task": "first", "conversation_id": "no-client-conv"},
                wait=False,
            )
            with pytest.raises(ConversationConflictError):
                await runner.run(
                    agent, {"task": "second", "conversation_id": "no-client-conv"}
                )

    def test_active_conversations_is_bounded_and_releases_on_terminal_status(self):
        agent = _make_agent()
        wf_client = Mock()
        wf_client.get_workflow_state.return_value = SimpleNamespace(
            runtime_status=SimpleNamespace(name="COMPLETED"),
            to_json=lambda: {"instance_id": "wf-term"},
        )
        runner = AgentRunner(wf_client=wf_client)
        app = FastAPI()

        with (
            patch.object(runner, "_attach_agent"),
            patch.object(runner, "_wire_http_routes"),
            patch.object(runner, "discover_entry", return_value=agent.agent_workflow),
            patch.object(runner, "run_workflow_async", return_value="wf-term"),
            patch.object(runner, "_MAX_ACTIVE_CONVERSATIONS", 2),
        ):
            runner.serve(agent, app=app)
            client = TestClient(app)

            client.post("/agent/run", json={"task": "1", "conversation_id": "c1"})
            client.post("/agent/run", json={"task": "2", "conversation_id": "c2"})
            client.post("/agent/run", json={"task": "3", "conversation_id": "c3"})
            assert len(runner._active_conversations) == 2
            assert (agent.name, "c1") not in runner._active_conversations

            # Observing terminal status via status endpoint releases matching entries.
            c3_instance_id = runner._active_conversations[(agent.name, "c3")]
            resp = client.get(f"/agent/instances/{c3_instance_id}")
            assert resp.status_code == 200
            assert (agent.name, "c3") not in runner._active_conversations

    def test_save_conversation_is_idempotent_on_retry(self):
        store = _KeyedInMemoryStore()
        agent = _make_agent(memory_cfg=AgentMemoryConfig(store=store))
        act_ctx = Mock()
        act_ctx.workflow_id = "wf-retry-1"

        payload = {
            "conversation_id": "retry-conv",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ],
        }
        agent.save_conversation(act_ctx, payload)
        agent.save_conversation(act_ctx, payload)

        loaded = agent.load_conversation(act_ctx, {"conversation_id": "retry-conv"})
        assert loaded == [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]

    def test_dapr_state_memory_save_turn_idempotent_single_write(self):
        state_data = {}

        def _get_state(key, **_kw):
            if key not in state_data:
                return SimpleNamespace(data=None, etag=None)
            return SimpleNamespace(
                data=state_data[key].encode("utf-8"),
                etag="etag-1",
            )

        def _save_state(key, value, state_metadata=None, etag=None):
            state_data[key] = value

        with patch(
            "dapr_agents.memory.daprstatestore.DaprStateStore"
        ) as mock_store_cls:
            dapr_store = mock_store_cls.return_value
            dapr_store.get_state.side_effect = _get_state
            dapr_store.save_state.side_effect = _save_state

            mem = ConversationDaprStateMemory(
                store_name="statestore", agent_name="ConvAgent"
            )

            msgs = [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ]
            mem.save_turn_idempotent(
                msgs, "conv:idemp", turn_instance_id="wf-1", ttl_in_seconds=60
            )
            assert dapr_store.save_state.call_count == 1

            # Retry with the same turn_instance_id skips without writing again.
            mem.save_turn_idempotent(
                msgs, "conv:idemp", turn_instance_id="wf-1", ttl_in_seconds=60
            )
            assert dapr_store.save_state.call_count == 1
