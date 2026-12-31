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
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pytest
from pydantic import BaseModel

from dapr_agents.workflow.utils.pubsub import broadcast_message, publish_event_message


class OrderPlaced(BaseModel):
    order_id: UUID
    placed_at: datetime


MESSAGE = OrderPlaced(
    order_id=UUID("76dd39bc-a9ae-4380-a376-b1ba964f349c"),
    placed_at=datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
)


@pytest.fixture
def client() -> MagicMock:
    client = MagicMock()
    client.publish_event = AsyncMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


def _published(client: MagicMock) -> dict:
    client.publish_event.assert_awaited_once()
    return json.loads(client.publish_event.await_args.kwargs["data"])


@pytest.mark.asyncio
async def test_publish_event_message_serializes_uuid_and_datetime_fields(client):
    await publish_event_message(
        topic_name="orders",
        pubsub_name="messagepubsub",
        source="shop",
        message=MESSAGE,
        client_factory=lambda: client,
    )

    payload = _published(client)
    assert payload == {
        "order_id": "76dd39bc-a9ae-4380-a376-b1ba964f349c",
        "placed_at": "2026-01-02T03:04:05Z",
    }
    assert OrderPlaced.model_validate(payload) == MESSAGE


@pytest.mark.asyncio
async def test_broadcast_message_serializes_uuid_and_datetime_fields(client):
    await broadcast_message(
        message=MESSAGE,
        broadcast_topic="team",
        message_bus="messagepubsub",
        source="shop",
        agents_metadata={"agent": {}},
        client_factory=lambda: client,
    )

    assert OrderPlaced.model_validate(_published(client)) == MESSAGE
