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

import sys
from types import ModuleType
from typing import Any, List
from unittest.mock import MagicMock

import pytest

from dapr_agents.document.embedder.base import EmbedderBase


class _NoopEmbedder(EmbedderBase):
    def embed(self, query, **kwargs) -> List[Any]:
        return []


@pytest.fixture
def pg_modules(monkeypatch):
    """Install fake psycopg/psycopg_pool/pgvector packages so
    PostgresVectorStore can be constructed without the real drivers
    installed, and hand back the mock cursor for assertions."""
    cursor = MagicMock()
    cursor.__enter__ = MagicMock(return_value=cursor)
    cursor.__exit__ = MagicMock(return_value=False)
    cursor.description = [("id",), ("document",), ("metadata",), ("similarity",)]
    cursor.fetchall.return_value = []
    cursor.fetchone.return_value = [0]

    conn = MagicMock()
    conn.cursor.return_value = cursor
    conn.__enter__ = MagicMock(return_value=conn)
    conn.__exit__ = MagicMock(return_value=False)

    pool = MagicMock()
    pool.connection.return_value = conn

    fake_pool_module = ModuleType("psycopg_pool")
    fake_pool_module.ConnectionPool = MagicMock(return_value=pool)
    monkeypatch.setitem(sys.modules, "psycopg_pool", fake_pool_module)

    fake_pgvector_psycopg = ModuleType("pgvector.psycopg")
    fake_pgvector_psycopg.register_vector = MagicMock()
    fake_pgvector = ModuleType("pgvector")
    fake_pgvector.psycopg = fake_pgvector_psycopg
    monkeypatch.setitem(sys.modules, "pgvector", fake_pgvector)
    monkeypatch.setitem(sys.modules, "pgvector.psycopg", fake_pgvector_psycopg)

    class _FakeJsonb:
        def __init__(self, obj):
            self.obj = obj

        def __eq__(self, other):
            return isinstance(other, _FakeJsonb) and self.obj == other.obj

        def __repr__(self):
            return f"Jsonb({self.obj!r})"

    fake_psycopg_json = ModuleType("psycopg.types.json")
    fake_psycopg_json.Jsonb = _FakeJsonb
    fake_psycopg_types = ModuleType("psycopg.types")
    fake_psycopg_types.json = fake_psycopg_json
    fake_psycopg = ModuleType("psycopg")
    fake_psycopg.types = fake_psycopg_types
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)
    monkeypatch.setitem(sys.modules, "psycopg.types", fake_psycopg_types)
    monkeypatch.setitem(sys.modules, "psycopg.types.json", fake_psycopg_json)

    return cursor


@pytest.fixture
def store(pg_modules):
    from dapr_agents.storage.vectorstores.postgres import PostgresVectorStore

    return PostgresVectorStore(
        connection_string="postgresql://localhost/test",
        embedding_function=_NoopEmbedder(),
    )


class TestSearchSimilarDistanceMetricValidation:
    def test_rejects_unknown_distance_metric(self, store, pg_modules):
        with pytest.raises(ValueError, match="distance_metric"):
            store.search_similar(query_embeddings=[0.1, 0.2], distance_metric="dot")

    @pytest.mark.parametrize("metric", ["cosine", "l2", "inner_product"])
    def test_accepts_known_distance_metrics(self, store, pg_modules, metric):
        store.search_similar(query_embeddings=[0.1, 0.2], distance_metric=metric)
        query = pg_modules.execute.call_args[0][0]
        expected_operator = {"cosine": "<=>", "l2": "<->", "inner_product": "<#>"}[
            metric
        ]
        assert expected_operator in query


class TestSearchSimilarMetadataFilterBinding:
    def test_metadata_filter_uses_jsonb_containment_preserving_types(
        self, store, pg_modules
    ):
        from psycopg.types.json import Jsonb

        store.search_similar(
            query_embeddings=[0.1, 0.2], metadata_filter={"page": 3, "verified": True}
        )
        query, params = pg_modules.execute.call_args[0]
        assert "metadata @> %s AND metadata @> %s" in query
        assert Jsonb({"page": 3}) in params
        assert Jsonb({"verified": True}) in params

    def test_embedding_is_bound_as_parameter_not_interpolated(self, store, pg_modules):
        store.search_similar(query_embeddings=[0.1, 0.2])
        query, params = pg_modules.execute.call_args[0]
        assert "ARRAY" not in query
        assert [0.1, 0.2] in params

    def test_limit_param_is_not_shadowed_by_metadata_filter_keys(
        self, store, pg_modules
    ):
        """The k (LIMIT) parameter must survive even when metadata_filter
        is non-empty, since the filter and limit both append to params."""
        store.search_similar(
            query_embeddings=[0.1, 0.2], k=7, metadata_filter={"page": 3}
        )
        params = pg_modules.execute.call_args[0][1]
        assert params[-1] == 7


class TestUpdateFalsyValues:
    def test_empty_metadata_dict_is_still_written(self, store, pg_modules):
        store.update(ids=["a"], metadatas=[{}])
        assert pg_modules.execute.called
        query = pg_modules.execute.call_args[0][0]
        assert "metadata = %s" in query

    def test_empty_document_string_is_still_written(self, store, pg_modules):
        store.update(ids=["a"], documents=[""])
        assert pg_modules.execute.called
        query = pg_modules.execute.call_args[0][0]
        assert "document = %s" in query

    def test_none_values_are_skipped(self, store, pg_modules):
        store.update(ids=["a"], documents=[None], metadatas=[{"k": "v"}])
        query = pg_modules.execute.call_args[0][0]
        assert "document = %s" not in query
        assert "metadata = %s" in query


class _RecordingEmbedder(EmbedderBase):
    seen_inputs: List[Any] = []

    def embed(self, query, **kwargs) -> List[Any]:
        self.seen_inputs.append(query)
        return [[0.1, 0.2] for _ in query]

    def __call__(self, query, **kwargs) -> List[Any]:
        return self.embed(query, **kwargs)


class TestAddIterableDocuments:
    def test_generator_documents_without_embeddings_or_ids(self, pg_modules):
        from dapr_agents.storage.vectorstores.postgres import PostgresVectorStore

        embedder = _RecordingEmbedder(seen_inputs=[])
        pg_store = PostgresVectorStore(
            connection_string="postgresql://localhost/test",
            embedding_function=embedder,
            embedding_dim=2,
        )
        pg_modules.execute.reset_mock()

        ids = pg_store.add(doc for doc in ("alpha", "beta"))

        assert len(ids) == 2
        assert embedder.seen_inputs == [["alpha", "beta"]]
        executed_params = [call.args[1] for call in pg_modules.execute.call_args_list]
        assert len(executed_params) == 2
        assert [row[1] for row in executed_params] == ["alpha", "beta"]
        assert [row[0] for row in executed_params] == ids

    def test_generator_documents_with_explicit_embeddings_and_ids(self, pg_modules):
        from dapr_agents.storage.vectorstores.postgres import PostgresVectorStore

        pg_store = PostgresVectorStore(
            connection_string="postgresql://localhost/test",
            embedding_function=_NoopEmbedder(),
            embedding_dim=2,
        )
        pg_modules.execute.reset_mock()

        ids = pg_store.add(
            iter(["first", "second"]),
            embeddings=[[0.1, 0.2], [0.3, 0.4]],
            ids=["id-1", "id-2"],
        )

        assert ids == ["id-1", "id-2"]
        executed_params = [call.args[1] for call in pg_modules.execute.call_args_list]
        assert [(row[0], row[1]) for row in executed_params] == [
            ("id-1", "first"),
            ("id-2", "second"),
        ]


class TestGetMetadataFilter:
    def test_get_without_ids_or_filter_executes_unfiltered(self, store, pg_modules):
        pg_modules.execute.reset_mock()
        pg_modules.description = [("id",), ("document",), ("metadata",)]
        pg_modules.fetchall.return_value = [("1", "doc1", {"wf": "a"})]

        rows = store.get()

        assert rows == [{"id": "1", "document": "doc1", "metadata": {"wf": "a"}}]
        assert len(pg_modules.execute.call_args[0]) == 1
        assert "WHERE" not in pg_modules.execute.call_args[0][0]

    def test_get_with_metadata_filter_only(self, store, pg_modules):
        from psycopg.types.json import Jsonb

        pg_modules.execute.reset_mock()
        pg_modules.description = [("id",), ("document",), ("metadata",)]
        pg_modules.fetchall.return_value = []

        store.get(metadata_filter={"workflow_instance_id": "wf-1", "round": 2})

        query, params = pg_modules.execute.call_args[0]
        assert "WHERE metadata @> %s AND metadata @> %s" in query
        assert params == (
            Jsonb({"workflow_instance_id": "wf-1"}),
            Jsonb({"round": 2}),
        )

    def test_get_combines_ids_and_metadata_filter(self, store, pg_modules):
        from psycopg.types.json import Jsonb

        pg_modules.execute.reset_mock()
        pg_modules.description = [
            ("id",),
            ("document",),
            ("metadata",),
            ("embedding",),
        ]
        pg_modules.fetchall.return_value = []

        store.get(
            ids=["1", "2"],
            with_embedding=True,
            metadata_filter={"active": True},
        )

        query, params = pg_modules.execute.call_args[0]
        assert "SELECT id, document, metadata, embedding" in query
        assert "WHERE id = ANY(%s) AND metadata @> %s" in query
        assert params == (["1", "2"], Jsonb({"active": True}))
        assert params[1].obj["active"] is True

    def test_get_requires_metadata_filter_to_be_keyword_only(self, store):
        with pytest.raises(TypeError):
            store.get(None, False, {"active": True})
