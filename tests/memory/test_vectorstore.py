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

"""Unit tests for ConversationVectorMemory."""

from typing import Any, Dict, Iterable, List, Optional
from unittest.mock import MagicMock

from pydantic import PrivateAttr

from dapr_agents.document.embedder.base import EmbedderBase
from dapr_agents.memory.vectorstore import ConversationVectorMemory
from dapr_agents.storage.vectorstores import VectorStoreBase
from dapr_agents.storage.vectorstores.chroma import ChromaVectorStore


class _FakeListVectorStore(VectorStoreBase):
    """In-memory VectorStoreBase matching Postgres/Redis get(ids=None) -> List[Dict]."""

    _records: List[Dict[str, Any]] = PrivateAttr(default_factory=list)

    def __init__(self) -> None:
        super().__init__(embedding_function=MagicMock(spec=EmbedderBase))

    def add(
        self,
        documents: Iterable[str],
        embeddings: Optional[List[List[float]]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
    ) -> List[str]:
        docs = list(documents)
        metas = metadatas or [{} for _ in docs]
        assigned_ids = ids or [f"id-{len(self._records) + i}" for i in range(len(docs))]
        for doc_id, doc, meta in zip(assigned_ids, docs, metas):
            self._records.append({"id": doc_id, "document": doc, "metadata": meta})
        return assigned_ids

    def delete(self, ids: Optional[List[int]] = None) -> Optional[bool]:
        return True

    def get(self, ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if ids is None:
            return list(self._records)
        return [record for record in self._records if record["id"] in ids]

    def reset(self) -> None:
        self._records.clear()

    def search_similar(
        self,
        query_texts: Optional[Any] = None,
        query_embeddings: Optional[List[List[float]]] = None,
        k: int = 4,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        return []

    def count(self) -> int:
        return len(self._records)

    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        return [[0.1, 0.2] for _ in documents]


def test_get_messages_does_not_pass_chroma_include_kwarg():
    """get_messages must work with VectorStoreBase.get(ids=None) backends (Postgres/Redis)."""
    store = _FakeListVectorStore()
    memory = ConversationVectorMemory(vector_store=store)
    memory.add_message({"role": "user", "content": "hello"}, "wf-1")

    messages = memory.get_messages("wf-1")

    assert messages == [{"role": "user", "content": "hello"}]


def test_get_messages_returns_single_messages_and_isolates_workflows():
    """Messages added via add_message/add_messages must be returned only for their workflow."""
    store = _FakeListVectorStore()
    memory = ConversationVectorMemory(vector_store=store)

    memory.add_message({"role": "user", "content": "wf1-user"}, "wf-1")
    memory.add_messages(
        [
            {"role": "assistant", "content": "wf1-assistant"},
            {"role": "tool", "content": "wf1-tool"},
        ],
        "wf-1",
    )
    memory.add_message({"role": "user", "content": "wf2-user"}, "wf-2")
    memory.add_message({"role": "user", "content": "broadcast-msg"}, "broadcast")

    assert memory.get_messages("wf-1") == [
        {"role": "user", "content": "wf1-user"},
        {"role": "assistant", "content": "wf1-assistant"},
        {"role": "tool", "content": "wf1-tool"},
    ]
    assert memory.get_messages("wf-2") == [{"role": "user", "content": "wf2-user"}]
    assert memory.get_messages("broadcast") == [
        {"role": "user", "content": "broadcast-msg"}
    ]


def test_get_messages_returns_interaction_pairs_for_workflow_only():
    """add_interaction pairs must be isolated by workflow_instance_id."""
    store = _FakeListVectorStore()
    memory = ConversationVectorMemory(vector_store=store)

    memory.add_interaction(
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        "wf-1",
    )
    memory.add_interaction(
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
        "wf-2",
    )

    assert memory.get_messages("wf-1") == [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
    ]


def test_get_similar_conversation_supports_chroma_dict_and_missing_timestamps():
    """Chroma nested dict search results work with workflow filtering and missing timestamps."""
    store = MagicMock(spec=VectorStoreBase)
    store.search_similar.return_value = {
        "ids": [["1", "2", "3"]],
        "distances": [[0.1, 0.2, 0.9]],
        "metadatas": [
            [
                {
                    "role": "user",
                    "user_message": "wf1-match",
                    "workflow_instance_id": "wf-1",
                },
                {
                    "role": "user",
                    "user_message": "wf2-other",
                    "workflow_instance_id": "wf-2",
                    "timestamp": "2026-01-01T00:00:00+00:00",
                },
                {
                    "role": "user",
                    "user_message": "wf1-too-far",
                    "workflow_instance_id": "wf-1",
                },
            ]
        ],
    }
    memory = ConversationVectorMemory(vector_store=store)

    messages = memory.get_messages("wf-1", query_embeddings=[[0.1, 0.2]])

    assert messages == [
        {"role": "user", "content": "wf1-match", "timestamp": None},
    ]


def test_get_similar_conversation_supports_list_of_dict_backends():
    """Postgres (similarity) and Redis (vector_distance) list-of-dict results work."""
    store = MagicMock(spec=VectorStoreBase)
    store.search_similar.return_value = [
        {
            "id": "pg-1",
            "document": "User: hi\nAssistant: hey",
            "similarity": 0.9,  # distance = 0.1 <= 0.75
            "metadata": {
                "user_message": "hi",
                "assistant_message": "hey",
                "timestamp": "2026-01-01T00:00:02+00:00",
                "workflow_instance_id": "wf-1",
            },
        },
        {
            "id": "redis-1",
            "document": "hello",
            "vector_distance": 0.2,
            "metadata": {
                "role": "user",
                "user_message": "first",
                "timestamp": "2026-01-01T00:00:01+00:00",
                "workflow_instance_id": "wf-1",
            },
        },
        {
            "id": "generic-distance-1",
            "document": "middle",
            "distance": 0.3,
            "metadata": {
                "role": "assistant",
                "assistant_message": "second",
                "timestamp": "2026-01-01T00:00:01.500000+00:00",
                "workflow_instance_id": "wf-1",
            },
        },
        {
            "id": "pg-far",
            "document": "distant",
            "similarity": 0.1,  # distance = 0.9 > 0.75
            "metadata": {
                "role": "user",
                "user_message": "ignored",
                "timestamp": "2026-01-01T00:00:03+00:00",
                "workflow_instance_id": "wf-1",
            },
        },
    ]
    memory = ConversationVectorMemory(vector_store=store)

    messages = memory.get_similar_conversation(
        query_embeddings=[[0.1, 0.2]], workflow_instance_id="wf-1"
    )

    assert messages == [
        {
            "role": "user",
            "content": "first",
            "timestamp": "2026-01-01T00:00:01+00:00",
        },
        {
            "role": "assistant",
            "content": "second",
            "timestamp": "2026-01-01T00:00:01.500000+00:00",
        },
        {
            "role": "user",
            "content": "hi",
            "timestamp": "2026-01-01T00:00:02+00:00",
        },
        {
            "role": "assistant",
            "content": "hey",
            "timestamp": "2026-01-01T00:00:02+00:00",
        },
    ]


def test_real_chroma_vector_store_get_and_filtered_query():
    """Verify compatibility with real ChromaVectorStore.get() and query_with_filters()."""

    class _StubCollection:
        def __init__(self) -> None:
            self.last_query_kwargs: Dict[str, Any] = {}

        def get(self, ids=None, include=None):
            return {
                "ids": ["1", "2"],
                "metadatas": [
                    {
                        "role": "user",
                        "user_message": "wf1-msg",
                        "workflow_instance_id": "wf-1",
                        "timestamp": "2026-01-01T00:00:01+00:00",
                    },
                    {
                        "role": "user",
                        "user_message": "wf2-msg",
                        "workflow_instance_id": "wf-2",
                        "timestamp": "2026-01-01T00:00:02+00:00",
                    },
                ],
                "documents": ["wf1-msg", "wf2-msg"],
            }

        def query(self, **kwargs):
            self.last_query_kwargs = kwargs
            return {
                "ids": [["1"]],
                "distances": [[0.15]],
                "metadatas": [
                    [
                        {
                            "role": "user",
                            "user_message": "wf1-msg",
                            "workflow_instance_id": "wf-1",
                            "timestamp": "2026-01-01T00:00:01+00:00",
                        }
                    ]
                ],
                "documents": [["wf1-msg"]],
            }

    collection = _StubCollection()
    chroma_store = object.__new__(ChromaVectorStore)
    object.__setattr__(chroma_store, "collection", collection)
    memory = ConversationVectorMemory(vector_store=chroma_store)

    assert memory.get_messages("wf-1") == [{"role": "user", "content": "wf1-msg"}]

    similar = memory.get_messages("wf-1", query_embeddings=[[0.1, 0.2]], k=3)
    assert collection.last_query_kwargs["where"] == {"workflow_instance_id": "wf-1"}
    assert collection.last_query_kwargs["n_results"] == 3
    assert similar == [
        {
            "role": "user",
            "content": "wf1-msg",
            "timestamp": "2026-01-01T00:00:01+00:00",
        }
    ]


def test_postgres_style_metadata_filter_and_distance_metric_forwarding():
    """Stores exposing metadata_filter & distance_metric receive them directly."""

    class _PostgresStyleStore(_FakeListVectorStore):
        _calls: List[Dict[str, Any]] = PrivateAttr(default_factory=list)

        def search_similar(
            self,
            query_texts: Optional[Any] = None,
            query_embeddings: Optional[List[List[float]]] = None,
            k: int = 4,
            distance_metric: str = "cosine",
            metadata_filter: Optional[Dict[str, Any]] = None,
        ) -> List[Dict[str, Any]]:
            self._calls.append(
                {
                    "k": k,
                    "distance_metric": distance_metric,
                    "metadata_filter": metadata_filter,
                }
            )
            # Simulate PostgresVectorStore SQL: similarity = 1 - (embedding <#> q) = 1 + dot
            return [
                {
                    "id": "1",
                    "document": "wf1-relevant",
                    "similarity": 1.95,  # dot = 0.95 -> distance = 0.05 <= 0.5 (keep)
                    "metadata": {
                        "role": "user",
                        "user_message": "wf1",
                        "workflow_instance_id": "wf-1",
                        "timestamp": "2026-01-01T00:00:00+00:00",
                    },
                },
                {
                    "id": "2",
                    "document": "wf1-orthogonal",
                    "similarity": 1.0,  # dot = 0.0 -> distance = 1.0 > 0.5 (filter out)
                    "metadata": {
                        "role": "user",
                        "user_message": "wf1-orthogonal",
                        "workflow_instance_id": "wf-1",
                        "timestamp": "2026-01-01T00:00:01+00:00",
                    },
                },
                {
                    "id": "3",
                    "document": "wf1-anticorrelated",
                    "similarity": 0.95,  # dot = -0.05 -> distance = 1.05 > 0.5 (filter out)
                    "metadata": {
                        "role": "user",
                        "user_message": "wf1-anticorrelated",
                        "workflow_instance_id": "wf-1",
                        "timestamp": "2026-01-01T00:00:02+00:00",
                    },
                },
            ]

    store = _PostgresStyleStore()
    memory = ConversationVectorMemory(vector_store=store)

    messages = memory.get_similar_conversation(
        query_embeddings=[[0.1, 0.2]],
        k=3,
        distance_metric="ip",
        workflow_instance_id="wf-1",
    )

    assert store._calls == [
        {
            "k": 3,
            "distance_metric": "inner_product",
            "metadata_filter": {"workflow_instance_id": "wf-1"},
        }
    ]
    assert messages == [
        {
            "role": "user",
            "content": "wf1",
            "timestamp": "2026-01-01T00:00:00+00:00",
        }
    ]


def test_overfetch_and_trim_when_backend_lacks_metadata_filter():
    """Backends without metadata_filter over-fetch and trim back to k workflow hits."""
    store = MagicMock(spec=VectorStoreBase)
    store.search_similar.return_value = [
        {
            "id": "other-1",
            "vector_distance": 0.05,
            "metadata": {
                "role": "user",
                "user_message": "o1",
                "workflow_instance_id": "wf-2",
            },
        },
        {
            "id": "other-2",
            "vector_distance": 0.06,
            "metadata": {
                "role": "user",
                "user_message": "o2",
                "workflow_instance_id": "wf-2",
            },
        },
        {
            "id": "hit-1",
            "vector_distance": 0.10,
            "metadata": {
                "role": "user",
                "user_message": "m1",
                "workflow_instance_id": "wf-1",
                "timestamp": "2026-01-01T00:00:02+00:00",
            },
        },
        {
            "id": "hit-2",
            "vector_distance": 0.20,
            "metadata": {
                "role": "assistant",
                "assistant_message": "m2",
                "workflow_instance_id": "wf-1",
                "timestamp": "2026-01-01T00:00:01+00:00",
            },
        },
        {
            "id": "hit-3",
            "vector_distance": 0.30,
            "metadata": {
                "role": "user",
                "user_message": "m3-trimmed",
                "workflow_instance_id": "wf-1",
                "timestamp": "2026-01-01T00:00:03+00:00",
            },
        },
    ]
    memory = ConversationVectorMemory(vector_store=store)

    messages = memory.get_similar_conversation(
        query_embeddings=[[0.1, 0.2]], k=2, workflow_instance_id="wf-1"
    )

    assert store.search_similar.call_args.kwargs["k"] == 10
    assert messages == [
        {
            "role": "assistant",
            "content": "m2",
            "timestamp": "2026-01-01T00:00:01+00:00",
        },
        {
            "role": "user",
            "content": "m1",
            "timestamp": "2026-01-01T00:00:02+00:00",
        },
    ]


def test_missing_distance_or_similarity_is_skipped_with_warning(caplog):
    """Unscored records in list or Chroma responses must be skipped, not treated as 0.0."""
    store = MagicMock(spec=VectorStoreBase)
    store.search_similar.return_value = [
        {
            "id": "unscored-list",
            "metadata": {
                "role": "user",
                "user_message": "skip-me",
                "workflow_instance_id": "wf-1",
            },
        },
        {
            "id": "scored-list",
            "distance": 0.2,
            "metadata": {
                "role": "user",
                "user_message": "keep-me",
                "workflow_instance_id": "wf-1",
            },
        },
    ]
    memory = ConversationVectorMemory(vector_store=store)

    with caplog.at_level("WARNING"):
        list_messages = memory.get_similar_conversation(
            query_embeddings=[[0.1, 0.2]], workflow_instance_id="wf-1"
        )

    assert list_messages == [{"role": "user", "content": "keep-me", "timestamp": None}]
    assert "unscored-list" in caplog.text

    caplog.clear()
    store.search_similar.return_value = {
        "ids": [["c-none", "c-missing"]],
        "distances": [[None]],
        "metadatas": [
            [
                {
                    "role": "user",
                    "user_message": "skip-none",
                    "workflow_instance_id": "wf-1",
                },
                {
                    "role": "user",
                    "user_message": "skip-missing",
                    "workflow_instance_id": "wf-1",
                },
            ]
        ],
    }

    with caplog.at_level("WARNING"):
        chroma_messages = memory.get_similar_conversation(
            query_embeddings=[[0.1, 0.2]], workflow_instance_id="wf-1"
        )

    assert chroma_messages == []
    assert "c-none" in caplog.text
    assert "c-missing" in caplog.text
