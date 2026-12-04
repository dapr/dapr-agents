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

from typing import List, Dict, Optional, Iterable, Any, Union
from dapr_agents.document.embedder.base import EmbedderBase
from pydantic import BaseModel, Field
from dapr_agents.types.document import Document
from abc import ABC, abstractmethod
import inspect
import uuid
import logging

logger = logging.getLogger(__name__)


class VectorStoreBase(BaseModel, ABC):
    """Base interface for a vector store."""

    client: Any = Field(
        default=None,
        init=False,
        description="The client to interact with the vector store.",
    )
    embedding_function: EmbedderBase = Field(
        default=None,
        init=False,
        description="Embedding function to use to embed documents.",
    )

    @abstractmethod
    def add(
        self,
        documents: Iterable[str],
        embeddings: Optional[List[List[float]]] = None,
        metadatas: Optional[List[dict]] = None,
        **kwargs: Any,
    ) -> List[int]:
        """Add documents to the vector store.

        Args:
            documents (Iterable[str]): Strings to add to the vector store.
            embeddings (Optional[List[List[float]]]): The embeddings of the documents to add to vector store.
            metadatas Optional[List[dict]]: List of metadatas associated with the texts.
            kwargs: vector store specific parameters

        Returns:
            List of ids from adding the texts into the vector store.
        """
        pass

    @abstractmethod
    def delete(self, ids: List[int]) -> Optional[bool]:
        """Delete by vector ID or other criteria.

        Args:
            ids: List of ids to delete.
            kwargs: Other keyword arguments that subclasses might use.

        Returns:
            Optional[bool]: True if deletion is successful,
            False otherwise, None if not implemented.
        """
        pass

    @abstractmethod
    def get(
        self,
        ids: Optional[List[str]] = None,
        *,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict]:
        """
        Retrieves items from vector store by IDs and optional metadata filters.
        If neither IDs nor filters are provided, retrieves all items.

        Args:
            ids (Optional[List[str]]): The IDs of the items to retrieve. If None, retrieves matching items regardless of ID.
            metadata_filter (Optional[Dict[str, Any]]): Keyword-only optional key-value metadata filter
                to restrict retrieved items.

        Returns:
            List[Dict]: A list of dictionaries containing the metadata and documents of the retrieved items.
        """
        pass

    @staticmethod
    def matches_metadata_filter(
        metadata: Any, metadata_filter: Optional[Dict[str, Any]]
    ) -> bool:
        """Check whether a metadata dict satisfies all key-value filter pairs."""
        if not metadata_filter:
            return True
        if not isinstance(metadata, dict):
            return False
        for key, expected in metadata_filter.items():
            if key not in metadata:
                return False
            actual = metadata[key]
            # Avoid Python's bool/int equivalence (True == 1, False == 0) so
            # client-side filtering matches JSON-typed backends.
            if isinstance(expected, bool) or isinstance(actual, bool):
                if type(actual) is not type(expected) or actual != expected:
                    return False
            elif actual != expected:
                return False
        return True

    def get_with_metadata_filter(
        self,
        ids: Optional[List[str]] = None,
        *,
        metadata_filter: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Dict]:
        """Retrieve items with metadata filtering, falling back to client-side filtering.

        Backends that accept ``metadata_filter`` (or ``**kwargs``) on ``get()``
        receive it directly; legacy subclasses that only define ``get(ids=None)``
        are called without ``metadata_filter`` and filtered client-side.
        """
        sig = inspect.signature(self.get)
        accepts_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in sig.parameters.values()
        )
        accepts_metadata_filter = accepts_var_kw or "metadata_filter" in sig.parameters
        call_kwargs: Dict[str, Any] = (
            dict(kwargs)
            if accepts_var_kw
            else {k: v for k, v in kwargs.items() if k in sig.parameters}
        )
        if ids is not None or "ids" in sig.parameters or accepts_var_kw:
            call_kwargs.setdefault("ids", ids)

        if accepts_metadata_filter:
            return self.get(metadata_filter=metadata_filter, **call_kwargs)

        items = self.get(**call_kwargs)
        if not metadata_filter:
            return items
        return [
            item
            for item in items
            if isinstance(item, dict)
            and self.matches_metadata_filter(item.get("metadata"), metadata_filter)
        ]

    @abstractmethod
    def reset(self):
        """
        Resets the vector store.
        """
        pass

    @abstractmethod
    def search_similar(
        self,
        query_texts: Optional[Union[List[str], str]] = None,
        k: int = 4,
        **kwargs: Any,
    ) -> List[Dict]:
        """Search for similar documents and Return metadata of documents most similar to query.

        Args:
            query_texts: Text to look up documents similar to.
            k: Number of Documents to return. Defaults to 4.

        Returns:
            List of metadata of Documents most similar to the query.
        """
        pass

    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Adds `Document` objects to the Chroma collection, extracting text and metadata.

        Args:
            documents (List[Document]): List of `Document` objects to add.

        Returns:
            List[str]: List of IDs for the added documents.
        """
        texts = [doc.text for doc in documents]
        metadatas = (
            metas
            if any(metas := [doc.metadata if doc.metadata else {} for doc in documents])
            else None
        )
        ids = [str(uuid.uuid4()) for _ in documents]
        result = self.add(
            documents=texts, embeddings=None, metadatas=metadatas, ids=ids
        )
        return result if result is not None else ids
