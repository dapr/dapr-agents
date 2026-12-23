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

"""PostgresVectorStore's connection pool against a real pgvector database.

Skips unless the drivers are installed and a database is reachable at
PGVECTOR_TEST_DSN, e.g.:

    docker run -d -p 5432:5432 -e POSTGRES_PASSWORD=postgres pgvector/pgvector:pg16
"""

import os
import uuid
from typing import Any, List

import numpy as np
import pytest

psycopg = pytest.importorskip("psycopg")
pytest.importorskip("psycopg_pool")
pytest.importorskip("pgvector")

from dapr_agents.document.embedder.base import EmbedderBase  # noqa: E402
from dapr_agents.storage.vectorstores.postgres import PostgresVectorStore  # noqa: E402

DSN = os.environ.get(
    "PGVECTOR_TEST_DSN", "postgresql://postgres:postgres@localhost:5432/postgres"
)


class _NoopEmbedder(EmbedderBase):
    def embed(self, query, **kwargs) -> List[Any]:
        return []


@pytest.fixture
def store():
    try:
        psycopg.connect(DSN, connect_timeout=2).close()
    except psycopg.OperationalError as e:
        pytest.skip(f"Postgres not available: {e}")

    store = PostgresVectorStore(
        connection_string=DSN,
        table_name=f"test_pgvector_pool_{uuid.uuid4().hex[:8]}",
        embedding_function=_NoopEmbedder(),
        pool_config={"min_size": 2, "max_size": 2},
    )
    yield store

    with store.pool.connection() as conn:
        conn.execute(f"DROP TABLE IF EXISTS {store.table_name}")
    store.pool.close()


def test_every_pooled_connection_adapts_vectors(store):
    # Hold both connections at once so the pool can't hand out the same one twice.
    with store.pool.connection() as first, store.pool.connection() as second:
        for conn in (first, second):
            value = conn.execute(
                "SELECT %s::vector", (np.array([1.0, 2.0]),)
            ).fetchone()[0]
            # Without register_vector a connection can't send an ndarray,
            # and returns vector columns as plain text.
            assert not isinstance(value, str)
