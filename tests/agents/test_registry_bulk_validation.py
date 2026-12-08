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

"""Registry discovery retains valid agents when stored metadata is non-object JSON."""

import json
from unittest.mock import MagicMock

import pytest

from dapr_agents.agents.components import DaprInfra
from dapr_agents.agents.configs import AgentRegistryConfig
from dapr_agents.storage.daprstores.stateservice import (
    StateStoreError,
    StateStoreService,
)


_MISSING = object()


def _metadata(name, orchestrator=False):
    return {"agent": {"name": name, "orchestrator": orchestrator}}


def _registry(documents, *, as_bytes=False):
    store = MagicMock()
    index = MagicMock()
    index.data = b"index"
    index.json.return_value = {"agents": list(documents)}
    store.get_state.return_value = index
    prefix = "shared:"

    def get_bulk_state(keys, **kwargs):
        items = []
        for key in keys:
            name = key.removeprefix(prefix + "agents:blue:")
            payload = documents[name]
            if payload is _MISSING:
                continue
            item = MagicMock()
            item.key = key
            item.error = ""
            data = json.dumps(payload)
            item.data = data.encode("utf-8") if as_bytes else data
            items.append(item)
        return items

    store.get_bulk_state.side_effect = get_bulk_state
    service = StateStoreService(
        store_name="registry",
        key_prefix=prefix,
        store_factory=lambda: store,
        retry_attempts=2,
        retry_initial_backoff=0,
    )
    infra = DaprInfra(
        name="reader", registry=AgentRegistryConfig(store=service, team_name="blue")
    )
    return infra, store


@pytest.mark.parametrize("bad", [[], 42, "hello", False, None])
@pytest.mark.parametrize("as_bytes", [False, True])
def test_registry_retains_valid_agents_around_non_object_metadata(
    bad, as_bytes, caplog
):
    documents = {
        "good-a": _metadata("good-a"),
        "bad": bad,
        "missing": _MISSING,
        "bad-shape": {},
        "good-b": _metadata("good-b"),
    }
    infra, store = _registry(documents, as_bytes=as_bytes)

    assert infra.get_agents_metadata() == {
        "good-a": documents["good-a"],
        "good-b": documents["good-b"],
    }
    assert "agents:blue:bad" in caplog.text
    # One failed bulk read, then isolated reads to identify invalid entries.
    assert store.get_bulk_state.call_count == 1 + len(documents)
    partition_meta = infra._registry_partition_key("blue")
    for call in store.get_bulk_state.call_args_list:
        assert call.kwargs["states_metadata"] == partition_meta


def test_registry_returns_empty_when_all_metadata_is_non_object():
    infra, store = _registry({"a": [], "b": None, "c": False})

    assert infra.get_agents_metadata() == {}
    assert store.get_bulk_state.call_count == 4


def test_healthy_registry_uses_one_bulk_read_and_preserves_filters():
    documents = {
        "reader": _metadata("reader"),
        "worker": _metadata("worker"),
        "orchestrator": _metadata("orchestrator", orchestrator=True),
        "missing": _MISSING,
        "bad-shape": {},
    }
    infra, store = _registry(documents)

    assert infra.get_agents_metadata(exclude_orchestrator=True) == {
        "worker": documents["worker"]
    }
    assert store.get_bulk_state.call_count == 1


@pytest.mark.parametrize("failure_phase", ["bulk", "fallback"])
def test_registry_backend_failures_propagate_during_bulk_or_fallback(failure_phase):
    infra, store = _registry({"good": _metadata("good"), "bad": []})
    original = store.get_bulk_state.side_effect

    def get_bulk_state(keys, **kwargs):
        if failure_phase == "bulk" or keys == ["shared:agents:blue:bad"]:
            raise RuntimeError("backend unavailable")
        return original(keys, **kwargs)

    store.get_bulk_state.side_effect = get_bulk_state

    with pytest.raises(RuntimeError, match="backend unavailable") as excinfo:
        infra.get_agents_metadata()

    assert isinstance(excinfo.value.__cause__, StateStoreError)
    assert store.get_bulk_state.call_count == (2 if failure_phase == "bulk" else 4)


def test_registry_does_not_treat_invalid_json_as_a_non_object_entry():
    infra, store = _registry({"bad": []})
    item = MagicMock(key="shared:agents:blue:bad", data=b"not-json", error="")
    store.get_bulk_state.side_effect = None
    store.get_bulk_state.return_value = [item]

    with pytest.raises(RuntimeError, match="not valid JSON"):
        infra.get_agents_metadata()

    assert store.get_bulk_state.call_count == 1
