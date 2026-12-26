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

from typing import Any, Dict, List, Optional

from dapr_agents.storage.vectorstores.base import VectorStoreBase
from dapr_agents.types.document import Document


class RecordingVectorStore(VectorStoreBase):
    """Minimal VectorStoreBase implementation that records what add() receives."""

    last_metadatas: Optional[List[Optional[Dict[str, Any]]]] = None

    def add(self, documents, embeddings=None, metadatas=None, **kwargs: Any):
        self.last_metadatas = metadatas
        return [str(i) for i in range(len(list(documents)))]

    def delete(self, ids):
        return True

    def get(self, ids=None):
        return []

    def reset(self):
        pass

    def search_similar(self, query_texts=None, k: int = 4, **kwargs: Any):
        return []


class TestVectorStoreBaseAddDocuments:
    """Test cases for VectorStoreBase.add_documents metadata handling."""

    def test_forwards_metadata_when_only_a_later_document_has_it(self):
        store = RecordingVectorStore()
        documents = [
            Document(text="a", metadata=None),
            Document(text="b", metadata={"source": "file2"}),
        ]

        store.add_documents(documents)

        assert store.last_metadatas == [{}, {"source": "file2"}]

    def test_passes_none_when_no_document_has_metadata(self):
        store = RecordingVectorStore()
        documents = [Document(text="a"), Document(text="b")]

        store.add_documents(documents)

        assert store.last_metadatas is None

    def test_forwards_metadata_when_only_the_first_document_has_it(self):
        store = RecordingVectorStore()
        documents = [
            Document(text="a", metadata={"source": "file1"}),
            Document(text="b", metadata=None),
        ]

        store.add_documents(documents)

        assert store.last_metadatas == [{"source": "file1"}, {}]


class TestVectorStoreBaseGetWithMetadataFilter:
    """Test cases for VectorStoreBase.get_with_metadata_filter() and fallback path."""

    def test_forwards_metadata_filter_when_subclass_accepts_it(self):
        class FilterAwareStore(RecordingVectorStore):
            last_filter: Optional[Dict[str, Any]] = None

            def get(self, ids=None, *, metadata_filter=None):
                self.last_filter = metadata_filter
                return [{"id": "1", "metadata": {"wf": "a"}, "document": "doc"}]

        store = FilterAwareStore()
        rows = store.get_with_metadata_filter(ids=["1"], metadata_filter={"wf": "a"})

        assert store.last_filter == {"wf": "a"}
        assert rows == [{"id": "1", "metadata": {"wf": "a"}, "document": "doc"}]

    def test_forwards_metadata_filter_when_subclass_accepts_var_kwargs(self):
        class KwargsStore(RecordingVectorStore):
            last_kwargs: Optional[Dict[str, Any]] = None

            def get(self, ids=None, **kwargs: Any):
                self.last_kwargs = {"ids": ids, **kwargs}
                return []

        store = KwargsStore()
        store.get_with_metadata_filter(metadata_filter={"wf": "b"})

        assert store.last_kwargs == {"ids": None, "metadata_filter": {"wf": "b"}}

    def test_falls_back_to_client_side_filtering_for_legacy_subclass(self):
        class LegacyStore(RecordingVectorStore):
            def get(self, ids=None):
                return [
                    {
                        "id": "1",
                        "metadata": {"wf": "a", "active": True, "flag": None},
                        "document": "match",
                    },
                    {
                        "id": "2",
                        "metadata": {"wf": "a", "active": 1, "flag": None},
                        "document": "int-not-bool",
                    },
                    {
                        "id": "3",
                        "metadata": {"wf": "a", "active": True},
                        "document": "missing-flag-key",
                    },
                    {
                        "id": "4",
                        "metadata": {"wf": "b", "active": True, "flag": None},
                        "document": "wrong-wf",
                    },
                ]

        store = LegacyStore()
        rows = store.get_with_metadata_filter(
            metadata_filter={"wf": "a", "active": True, "flag": None}
        )

        assert rows == [
            {
                "id": "1",
                "metadata": {"wf": "a", "active": True, "flag": None},
                "document": "match",
            }
        ]
