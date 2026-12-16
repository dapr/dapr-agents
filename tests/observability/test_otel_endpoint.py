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

import pytest

from dapr_agents.agents.telemetry.otel import DaprAgentsOtel


@pytest.fixture
def otel() -> DaprAgentsOtel:
    return DaprAgentsOtel(service_name="svc")


@pytest.mark.parametrize(
    "endpoint, expected",
    [
        ("http://localhost:4318", "http://localhost:4318/v1/traces"),
        ("localhost:4318", "http://localhost:4318/v1/traces"),
        ("http://localhost:4318/v1/traces", "http://localhost:4318/v1/traces"),
        # A trailing slash must not produce "//v1/traces".
        ("http://localhost:4318/", "http://localhost:4318/v1/traces"),
        ("localhost:4318/", "http://localhost:4318/v1/traces"),
        ("http://localhost:4318/v1/traces/", "http://localhost:4318/v1/traces"),
        # The scheme is case-insensitive.
        ("HTTP://localhost:4318", "HTTP://localhost:4318/v1/traces"),
    ],
)
def test_endpoint_validator_builds_signal_url(otel, endpoint, expected):
    assert otel._endpoint_validator(endpoint, "traces") == expected


def test_endpoint_validator_rejects_https_in_any_case(otel):
    with pytest.raises(NotImplementedError):
        otel._endpoint_validator("https://collector:4318", "traces")
    with pytest.raises(NotImplementedError):
        otel._endpoint_validator("HTTPS://collector:4318", "traces")
    with pytest.raises(NotImplementedError):
        otel._endpoint_validator("https://", "traces")


@pytest.mark.parametrize("endpoint", ["", "/", "//", "http://", "HTTP:///"])
def test_endpoint_validator_requires_an_endpoint(otel, endpoint):
    with pytest.raises(ValueError):
        otel._endpoint_validator(endpoint, "traces")
