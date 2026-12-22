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

"""PostgresVectorStore against a real pgvector database.

test_postgres.py mocks psycopg, so it cannot catch SQL that Postgres
rejects. These tests skip unless the drivers are installed and a database
is reachable at PGVECTOR_TEST_DSN, e.g.:

    docker run -d -p 5432:5432 -e POSTGRES_PASSWORD=postgres pgvector/pgvector:pg16
"""

import os
import uuid
from typing import Any, List

import pytest

psycopg = pytest.importorskip("psycopg")
pytest.importorskip("psycopg_pool")
pytest.importorskip("pgvector")

from dapr_agents.document.embedder.base import EmbedderBase  # noqa: E402
from dapr_agents.storage.vectorstores.postgres import PostgresVectorStore  # noqa: E402

DSN = os.environ.get(
    "PGVECTOR_TEST_DSN", "postgresql://postgres:postgres@localhost:5432/postgres"
)


class _ListEmbedder(EmbedderBase):
    """Returns plain Python lists, as SentenceTransformerEmbedder does."""

    def embed(self, query, **kwargs) -> List[Any]:
        return [[1.0, 0.0] for _ in query]

    def __call__(self, query, **kwargs) -> List[Any]:
        return self.embed(query, **kwargs)


@pytest.fixture
def make_store():
    try:
        psycopg.connect(DSN, connect_timeout=2).close()
    except psycopg.OperationalError as e:
        pytest.skip(f"Postgres not available: {e}")

    table = f"test_pgvector_{uuid.uuid4().hex[:8]}"
    stores = []

    def make(**kwargs):
        store = PostgresVectorStore(
            connection_string=DSN,
            table_name=table,
            embedding_function=_ListEmbedder(),
            **kwargs,
        )
        stores.append(store)
        return store

    yield make

    for store in stores:
        store.pool.close()
    with psycopg.connect(DSN) as conn:
        conn.execute(f"DROP TABLE IF EXISTS {table}")


@pytest.mark.parametrize("metric", ["cosine", "l2", "inner_product"])
def test_search_similar_returns_nearest_document(make_store, metric):
    store = make_store()
    store.add(["x", "y"], embeddings=[[1.0, 0.0], [0.0, 1.0]])

    results = store.search_similar(
        query_embeddings=[0.9, 0.1], k=1, distance_metric=metric
    )

    assert [r["document"] for r in results] == ["x"]


def test_search_similar_with_query_texts(make_store):
    store = make_store()
    store.add(["x", "y"], embeddings=[[1.0, 0.0], [0.0, 1.0]])

    results = store.search_similar(query_texts="anything", k=1)

    assert [r["document"] for r in results] == ["x"]


@pytest.mark.parametrize(
    "index_type, expect_index", [("ivfflat", True), ("hnsw", True), ("flat", False)]
)
def test_fixed_dimension_store_with_default_index_params(
    make_store, index_type, expect_index
):
    store = make_store(embedding_dim=2, index_type=index_type)
    store.add(["x", "y"], embeddings=[[1.0, 0.0], [0.0, 1.0]])

    with store.pool.connection() as conn:
        index_names = [
            row[0]
            for row in conn.execute(
                "SELECT indexname FROM pg_indexes WHERE tablename = %s",
                (store.table_name,),
            )
        ]
    assert (f"{store.table_name}_embedding_idx" in index_names) == expect_index
    assert store.search_similar(query_embeddings=[0.9, 0.1], k=1)[0]["document"] == "x"


def test_index_params_for_wrong_index_type_still_raise(make_store):
    with pytest.raises(psycopg.errors.InvalidParameterValue):
        make_store(embedding_dim=2, index_type="hnsw", index_params={"lists": 10})
