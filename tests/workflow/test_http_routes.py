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
from __future__ import annotations

from dataclasses import dataclass

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from dapr_agents.workflow.decorators import http_router
from dapr_agents.workflow.utils.registration import register_http_routes


class StartRequest(BaseModel):
    topic: str


class StartResponse(BaseModel):
    instance_id: str


@dataclass
class StartResult:
    instance_id: str


def _client_for(handler) -> TestClient:
    app = FastAPI()
    register_http_routes(app=app, targets=[handler])
    return TestClient(app)


def test_http_handler_can_return_pydantic_model():
    @http_router(path="/start", response_model=StartResponse)
    def start(request: StartRequest) -> StartResponse:
        return StartResponse(instance_id=f"wf-{request.topic}")

    response = _client_for(start).post("/start", json={"topic": "a"})

    assert response.status_code == 200
    assert response.json() == {"instance_id": "wf-a"}


def test_http_handler_can_return_dataclass():
    @http_router(path="/start")
    def start(request: StartRequest):
        return StartResult(instance_id=f"wf-{request.topic}")

    response = _client_for(start).post("/start", json={"topic": "a"})

    assert response.status_code == 200
    assert response.json() == {"instance_id": "wf-a"}


def test_http_handler_returning_dict_still_works():
    @http_router(path="/start")
    def start(request: StartRequest):
        return {"instance_id": f"wf-{request.topic}"}

    response = _client_for(start).post("/start", json={"topic": "a"})

    assert response.status_code == 200
    assert response.json() == {"instance_id": "wf-a"}
