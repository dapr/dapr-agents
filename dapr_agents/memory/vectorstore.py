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

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from pydantic import Field

from dapr_agents.memory import MemoryBase
from dapr_agents.storage.vectorstores import VectorStoreBase
from dapr_agents.types import AssistantMessage, MessageContent, UserMessage

logger = logging.getLogger(__name__)


def _extract_messages_from_metadata(
    metadata: Optional[Dict[str, Any]],
    workflow_instance_id: Optional[str] = None,
    include_timestamp: bool = False,
) -> List[Dict[str, Any]]:
    """Extract normalized message dicts from a vector store metadata record."""
    if not metadata:
        return []
    if (
        workflow_instance_id is not None
        and metadata.get("workflow_instance_id") != workflow_instance_id
    ):
        return []

    def _entry(role: str, content: Any) -> Dict[str, Any]:
        msg: Dict[str, Any] = {"role": role, "content": content}
        if include_timestamp:
            msg["timestamp"] = metadata.get("timestamp")
        return msg

    if "user_message" in metadata and "assistant_message" in metadata:
        return [
            _entry("user", metadata["user_message"]),
            _entry("assistant", metadata["assistant_message"]),
        ]

    role = metadata.get("role")
    if role:
        role_key = f"{role}_message"
        if role_key in metadata:
            return [_entry(role, metadata[role_key])]
        if "content" in metadata:
            return [_entry(role, metadata["content"])]

    if "user_message" in metadata:
        return [_entry("user", metadata["user_message"])]
    if "assistant_message" in metadata:
        return [_entry("assistant", metadata["assistant_message"])]
    return []


def _iter_search_matches(results: Any) -> Iterator[Tuple[float, Dict[str, Any]]]:
    """Yield (distance, metadata) pairs across Chroma dict and list-of-dict backends."""
    if isinstance(results, list):
        for item in results:
            if not isinstance(item, dict):
                continue
            if "vector_distance" in item and item["vector_distance"] is not None:
                distance = float(item["vector_distance"])
            elif "distance" in item and item["distance"] is not None:
                distance = float(item["distance"])
            elif "similarity" in item and item["similarity"] is not None:
                distance = 1.0 - float(item["similarity"])
            else:
                distance = 0.0
            yield distance, item.get("metadata") or {}
        return

    if isinstance(results, dict) and results.get("ids") and results["ids"][0]:
        distances = (results.get("distances") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        for idx, metadata in enumerate(metadatas):
            raw_distance = distances[idx] if idx < len(distances) else None
            distance = float(raw_distance) if raw_distance is not None else 0.0
            yield distance, metadata or {}


class ConversationVectorMemory(MemoryBase):
    """
    Memory storage using a vector store, managing data storage and retrieval in a vector store for conversation sessions.
    """

    vector_store: VectorStoreBase = Field(
        ..., description="The vector store instance used for message storage."
    )

    def add_message(
        self,
        message: Union[Dict[str, Any], MessageContent],
        workflow_instance_id: str,
    ) -> None:
        """
        Adds a single message to the vector store.

        Args:
            message: The message to add to the vector store.
            workflow_instance_id: Workflow instance id for this message.
        """
        message_dict = self._convert_to_dict(message)
        metadata = {
            "role": message_dict.get("role"),
            f"{message_dict.get('role')}_message": message_dict.get("content"),
            "message_id": str(uuid.uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "workflow_instance_id": workflow_instance_id,
        }
        self.vector_store.add(
            documents=[message_dict.get("content")], metadatas=[metadata]
        )

    def add_messages(
        self,
        messages: List[Union[Dict[str, Any], MessageContent]],
        workflow_instance_id: str,
    ) -> None:
        """
        Adds multiple messages to the vector store.

        Args:
            messages: A list of messages to add to the vector store.
            workflow_instance_id: Workflow instance id for these messages.
        """
        contents: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        for msg in messages:
            msg_dict = self._convert_to_dict(msg)
            contents.append(msg_dict.get("content"))
            metadatas.append(
                {
                    "role": msg_dict.get("role"),
                    f"{msg_dict.get('role')}_message": msg_dict.get("content"),
                    "message_id": str(uuid.uuid4()),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "workflow_instance_id": workflow_instance_id,
                }
            )
        self.vector_store.add(documents=contents, metadatas=metadatas)

    def add_interaction(
        self,
        user_message: Union[Dict[str, Any], UserMessage],
        assistant_message: Union[Dict[str, Any], AssistantMessage],
        workflow_instance_id: str,
    ) -> None:
        """
        Adds a user-assistant interaction to the vector store as a single document.

        Args:
            user_message: The user message.
            assistant_message: The assistant message.
            workflow_instance_id: Workflow instance id for this interaction.
        """
        user_msg_dict = self._convert_to_dict(user_message)
        assistant_msg_dict = self._convert_to_dict(assistant_message)
        conversation_id = str(uuid.uuid4())
        conversation_text = f"User: {user_msg_dict.get('content')}\nAssistant: {assistant_msg_dict.get('content')}"
        conversation_embeddings = self.vector_store.embed_documents([conversation_text])
        metadata = {
            "user_message": user_msg_dict.get("content"),
            "assistant_message": assistant_msg_dict.get("content"),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "workflow_instance_id": workflow_instance_id,
        }
        self.vector_store.add(
            documents=[conversation_text],
            embeddings=conversation_embeddings,
            metadatas=[metadata],
            ids=[conversation_id],
        )

    def get_messages(
        self,
        workflow_instance_id: str,
        query_embeddings: Optional[List[List[float]]] = None,
        k: int = 4,
        distance_metric: str = "cosine",
    ) -> List[Dict[str, Any]]:
        """
        Retrieves messages from the vector store. If a query is provided, it performs a similarity search.

        Args:
            workflow_instance_id: Workflow instance id to retrieve messages for.
            query_embeddings: The query embeddings for similarity search. Defaults to None.
            k: The number of similar results to retrieve. Defaults to 4.
            distance_metric: The distance metric to use ("l2", "ip", "cosine"). Defaults to "cosine".

        Returns:
            A list of all stored or similar messages as dictionaries with 'role' and 'content'.
        """
        if query_embeddings:
            logger.info("Getting conversations related to user's query...")
            return self.get_similar_conversation(
                query_embeddings=query_embeddings,
                k=k,
                distance_metric=distance_metric,
                workflow_instance_id=workflow_instance_id,
            )

        logger.info("Getting all conversations.")
        items = self.vector_store.get()
        extracted: List[Tuple[str, Dict[str, Any]]] = []
        for item in items:
            metadata = item.get("metadata")
            timestamp = (metadata or {}).get("timestamp") or ""
            for msg in _extract_messages_from_metadata(
                metadata,
                workflow_instance_id=workflow_instance_id,
                include_timestamp=False,
            ):
                extracted.append((timestamp, msg))

        extracted.sort(key=lambda pair: pair[0])
        return [msg for _, msg in extracted]

    def purge_memory(self, workflow_instance_id: str) -> None:
        """
        Permanently remove stored messages for the given workflow instance.

        WARNING: The current vector store backend does not support per-instance
        scoped deletion.  Calling this method will reset the ENTIRE vector store,
        removing conversation data for ALL workflow instances.  Use with caution.
        This behaviour is tracked as a known limitation to be addressed in a
        future release.

        Args:
            workflow_instance_id: Workflow instance id to purge (currently ignored).
        """
        logger.warning(
            "purge_memory() on ConversationVectorMemory resets the entire vector "
            "store (all workflow instances), not just instance_id=%s.  "
            "This is a known limitation.",
            workflow_instance_id,
        )
        self.reset_memory(workflow_instance_id)

    def reset_memory(self, workflow_instance_id: str) -> None:
        """
        Clears all messages from the vector store for the given workflow instance.

        Args:
            workflow_instance_id: Workflow instance id to reset.
        """
        self.vector_store.reset()

    def get_similar_conversation(
        self,
        query_embeddings: Optional[List[List[float]]] = None,
        k: int = 4,
        distance_metric: str = "cosine",
        workflow_instance_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Performs a similarity search in the vector store and retrieves the conversation pairs.

        Args:
            query_embeddings (Optional[List[List[float]]], optional): The query embeddings. Defaults to None.
            k (int, optional): The number of results to return. Defaults to 4.
            distance_metric (str, optional): The distance metric to use ("l2", "ip", "cosine"). Defaults to "cosine".
            workflow_instance_id (Optional[str], optional): If provided, restrict results to this workflow instance.

        Returns:
            List[Dict[str, Any]]: A list of user and assistant messages in chronological order, each as a dictionary with 'role', 'content', and 'timestamp'.
        """
        distance_thresholds = {"l2": 1.0, "ip": 0.5, "cosine": 0.75}
        distance_threshold = distance_thresholds.get(distance_metric, 0.75)
        results = self.vector_store.search_similar(
            query_embeddings=query_embeddings, k=k
        )
        messages: List[Dict[str, Any]] = []

        for distance, metadata in _iter_search_matches(results):
            if distance <= distance_threshold:
                messages.extend(
                    _extract_messages_from_metadata(
                        metadata,
                        workflow_instance_id=workflow_instance_id,
                        include_timestamp=True,
                    )
                )

        messages.sort(key=lambda x: x.get("timestamp") or "")
        return messages
