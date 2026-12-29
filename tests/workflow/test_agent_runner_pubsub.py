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

"""Regression tests for AgentRunner pub/sub re-wiring (issue #707).

A later call to `_wire_pubsub_routes` with a broader pubsub config (e.g. a
broadcast topic added after the first wiring) must register the new specs
instead of being skipped entirely by the instance-wide `_wired_pubsub` guard.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from pydantic import BaseModel

from dapr_agents.agents.configs import AgentPubSubConfig
from dapr_agents.workflow.decorators.decorators import message_router
from dapr_agents.workflow.runners.agent import AgentRunner

_WIRE_KWARGS = dict(
    delivery_mode="sync",
    queue_maxsize=10,
    await_result=False,
    await_timeout=None,
    fetch_payloads=True,
    log_outcome=False,
)


class _Message(BaseModel):
    text: str


class _FakeAgent:
    """Minimal stand-in for a DurableAgent with pub/sub handlers."""

    name = "fake-agent"

    @message_router(message_model=_Message)
    def handle_direct(self, message: _Message) -> None: ...

    @message_router(message_model=_Message, broadcast=True)
    def handle_broadcast(self, message: _Message) -> None: ...


def _make_runner() -> AgentRunner:
    with patch(
        "dapr_agents.workflow.runners.base.DaprWorkflowClient",
        return_value=MagicMock(),
    ):
        return AgentRunner(
            name="test-runner",
            wf_client=MagicMock(),
            client_factory=lambda: MagicMock(),
        )


def test_second_wire_call_registers_newly_added_broadcast_topic():
    agent = _FakeAgent()
    agent.pubsub = AgentPubSubConfig(pubsub_name="pubsub", agent_topic="direct-topic")
    runner = _make_runner()

    with patch(
        "dapr_agents.workflow.runners.agent.register_message_routes",
        return_value=[],
    ) as mock_register:
        runner._wire_pubsub_routes(agent=agent, **_WIRE_KWARGS)
        assert mock_register.call_count == 1
        first_topics = {s.topic for s in mock_register.call_args.kwargs["routes"]}
        assert first_topics == {"direct-topic"}

        # Broadcast topic configured after the agent was already wired once.
        agent.pubsub = AgentPubSubConfig(
            pubsub_name="pubsub",
            agent_topic="direct-topic",
            broadcast_topic="broadcast-topic",
        )
        runner._wire_pubsub_routes(agent=agent, **_WIRE_KWARGS)

    assert mock_register.call_count == 2
    second_topics = {s.topic for s in mock_register.call_args.kwargs["routes"]}
    assert second_topics == {"broadcast-topic"}


def test_second_wire_call_with_no_new_topics_is_a_noop():
    agent = _FakeAgent()
    agent.pubsub = AgentPubSubConfig(pubsub_name="pubsub", agent_topic="direct-topic")
    runner = _make_runner()

    with patch(
        "dapr_agents.workflow.runners.agent.register_message_routes",
        return_value=[],
    ) as mock_register:
        runner._wire_pubsub_routes(agent=agent, **_WIRE_KWARGS)
        runner._wire_pubsub_routes(agent=agent, **_WIRE_KWARGS)

    assert mock_register.call_count == 1


def test_unwire_pubsub_clears_wired_topics():
    agent = _FakeAgent()
    agent.pubsub = AgentPubSubConfig(pubsub_name="pubsub", agent_topic="direct-topic")
    runner = _make_runner()

    with patch(
        "dapr_agents.workflow.runners.agent.register_message_routes",
        return_value=[],
    ) as mock_register:
        runner._wire_pubsub_routes(agent=agent, **_WIRE_KWARGS)
        runner.unwire_pubsub()
        runner._wire_pubsub_routes(agent=agent, **_WIRE_KWARGS)

    assert mock_register.call_count == 2


def test_build_pubsub_specs_preserves_router_meta_and_union_schemas():
    from typing import Union

    from dapr_agents.workflow.utils.registration import _collect_message_bindings

    class _OtherMessage(BaseModel):
        count: int

    def _payload_filter(payload, ctx):
        return True

    def _model_filter(model, ctx):
        return True

    def _mapper(model, ctx):
        return model

    class _WrappedAgent:
        name = "wrapped-agent"
        agent_workflow_name = "custom_agent_wf"
        broadcast_workflow_name = "custom_broadcast_wf"

        @message_router(
            message_model=Union[_Message, _OtherMessage],
            dead_letter_topic="direct-dlq",
            payload_filter=_payload_filter,
            model_filter=_model_filter,
            mapper=_mapper,
        )
        def handle_direct(self, message) -> None: ...

        @message_router(
            message_model=_Message,
            broadcast=True,
            dead_letter_topic="bcast-dlq",
            payload_filter=_payload_filter,
            model_filter=_model_filter,
            mapper=_mapper,
        )
        def handle_broadcast(self, message: _Message) -> None: ...

    agent = _WrappedAgent()
    original_meta = dict(agent.handle_direct._message_router_data)
    config = AgentPubSubConfig(
        pubsub_name="pubsub",
        agent_topic="direct-topic",
        broadcast_topic="broadcast-topic",
    )
    runner = _make_runner()

    specs = runner._build_pubsub_specs(agent, config)
    by_topic = {s.topic: s for s in specs}

    direct = by_topic["direct-topic"]
    assert direct.handler_fn.__name__ == "custom_agent_wf"
    assert direct.message_model is None
    assert direct.dead_letter_topic == "direct-dlq"
    assert direct.payload_filter is _payload_filter
    assert direct.model_filter is _model_filter
    assert direct.mapper is _mapper
    assert (
        direct.handler_fn._message_router_data
        is not agent.handle_direct._message_router_data
    )

    bcast = by_topic["broadcast-topic"]
    assert bcast.handler_fn.__name__ == "custom_broadcast_wf"
    assert bcast.message_model is _Message
    assert bcast.dead_letter_topic == "bcast-dlq"
    assert bcast.payload_filter is _payload_filter
    assert bcast.model_filter is _model_filter
    assert bcast.mapper is _mapper

    bindings = _collect_message_bindings(targets=[], routes=specs)
    bindings_by_topic = {b.topic: b for b in bindings}
    assert bindings_by_topic["direct-topic"].schemas == [_Message, _OtherMessage]
    assert bindings_by_topic["direct-topic"].dead_letter_topic == "direct-dlq"
    assert bindings_by_topic["direct-topic"].payload_filter is _payload_filter
    assert bindings_by_topic["direct-topic"].model_filter is _model_filter
    assert bindings_by_topic["direct-topic"].mapper is _mapper

    assert bindings_by_topic["broadcast-topic"].schemas == [_Message]
    assert bindings_by_topic["broadcast-topic"].dead_letter_topic == "bcast-dlq"
    # Original decorator metadata must not be mutated.
    assert agent.handle_direct._message_router_data == original_meta


def test_build_pubsub_specs_unwrapped_union_parity():
    from typing import Union

    from dapr_agents.workflow.utils.registration import _collect_message_bindings

    class _OtherMessage(BaseModel):
        count: int

    class _UnwrappedAgent:
        name = "unwrapped-agent"

        @message_router(
            message_model=Union[_Message, _OtherMessage],
            dead_letter_topic="dlq",
        )
        def handle_direct(self, message) -> None: ...

    config = AgentPubSubConfig(pubsub_name="pubsub", agent_topic="direct-topic")
    runner = _make_runner()

    specs = runner._build_pubsub_specs(_UnwrappedAgent(), config)
    assert len(specs) == 1
    assert specs[0].message_model is None
    assert specs[0].dead_letter_topic == "dlq"
    bindings = _collect_message_bindings(targets=[], routes=specs)
    assert bindings[0].schemas == [_Message, _OtherMessage]
    assert bindings[0].dead_letter_topic == "dlq"


def test_build_pubsub_specs_drops_derived_dlq_from_ignored_decorator_topic():
    class _TopicAgent:
        name = "topic-agent"
        agent_workflow_name = "topic_wf"

        @message_router(topic="x", message_model=_Message)
        def handle_x(self, message: _Message) -> None: ...

        @message_router(topic="y", message_model=_Message)
        def handle_y(self, message: _Message) -> None: ...

    config = AgentPubSubConfig(pubsub_name="pubsub", agent_topic="real-topic")
    runner = _make_runner()

    specs = runner._build_pubsub_specs(_TopicAgent(), config)
    assert len(specs) == 2
    assert all(s.topic == "real-topic" for s in specs)
    assert all(s.dead_letter_topic is None for s in specs)
