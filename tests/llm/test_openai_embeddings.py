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

import json
import logging
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from openai import OpenAI

from dapr_agents.llm.openai.embeddings import OpenAIEmbeddingClient


def _client_with_captured_kwargs(
    **client_kwargs: Any,
) -> tuple[OpenAIEmbeddingClient, dict[str, Any]]:
    client = OpenAIEmbeddingClient(api_key="fake", **client_kwargs)
    captured: dict[str, Any] = {}

    def fake_create(**kwargs: Any) -> MagicMock:
        captured.update(kwargs)
        return MagicMock()

    client.client.embeddings.create = fake_create  # type: ignore[method-assign]
    return client, captured


def test_create_embedding_omits_unset_optional_parameters() -> None:
    client, captured = _client_with_captured_kwargs()
    client.create_embedding("hello")

    assert captured == {
        "model": "text-embedding-ada-002",
        "input": "hello",
        "encoding_format": "float",
    }
    assert "dimensions" not in captured
    assert "user" not in captured


def test_create_embedding_omits_encoding_format_when_explicitly_none() -> None:
    client, captured = _client_with_captured_kwargs(encoding_format=None)
    client.create_embedding("hello")

    assert captured == {
        "model": "text-embedding-ada-002",
        "input": "hello",
    }


def test_create_embedding_forwards_configured_optional_parameters() -> None:
    client, captured = _client_with_captured_kwargs(
        model="text-embedding-3-small",
        encoding_format="base64",
        dimensions=256,
        user="user-123",
    )
    client.create_embedding(["hello", "world"])

    assert captured == {
        "model": "text-embedding-3-small",
        "input": ["hello", "world"],
        "encoding_format": "base64",
        "dimensions": 256,
        "user": "user-123",
    }


def test_create_embedding_wire_payload_omits_null_optional_fields() -> None:
    wire_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        wire_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}],
                "model": "text-embedding-ada-002",
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    client = OpenAIEmbeddingClient(api_key="fake")
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client._client = OpenAI(
            api_key="fake",
            http_client=http_client,
        )
        response = client.create_embedding("hello")

        assert response.model == "text-embedding-ada-002"
        assert wire_bodies == [
            {
                "model": "text-embedding-ada-002",
                "input": "hello",
                "encoding_format": "float",
            }
        ]


def test_create_embedding_model_override_updates_request_and_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client, captured = _client_with_captured_kwargs(model="text-embedding-ada-002")

    with caplog.at_level(logging.INFO, logger="dapr_agents.llm.openai.embeddings"):
        client.create_embedding("hello", model="text-embedding-3-large")

    assert captured["model"] == "text-embedding-3-large"
    assert "text-embedding-3-large" in caplog.text
    assert "text-embedding-ada-002" not in caplog.text


def test_model_falls_back_to_default_when_azure_deployment_is_none_or_empty() -> None:
    payload: dict[str, Any] = {"api_key": "fake", "azure_deployment": None}
    client_none = OpenAIEmbeddingClient.model_validate(payload)
    assert client_none.model == "text-embedding-ada-002"
    assert "model" not in payload

    client_empty_model = OpenAIEmbeddingClient(
        api_key="fake", model="", azure_deployment=""
    )
    assert client_empty_model.model == "text-embedding-ada-002"


def test_model_uses_azure_deployment_when_model_is_unset() -> None:
    client = OpenAIEmbeddingClient(
        api_key="fake",
        azure_endpoint="https://example.openai.azure.com",
        azure_deployment="embed-deployment",
        api_version="2024-10-21",
    )
    assert client.model == "embed-deployment"
