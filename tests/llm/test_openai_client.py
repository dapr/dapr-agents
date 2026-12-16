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

"""The OpenAI clients build their SDK client with the timeout type the installed SDK accepts.

From openai 3 on, the SDK's HTTP client is HTTPX2, and it rejects an ``httpx.Timeout`` with a
``TypeError``. ``openai.Timeout`` is the timeout type of whichever SDK version is installed.
"""

from typing import Any, Union

import openai
import pytest

from dapr_agents.llm.openai.client.azure import AzureOpenAIClient
from dapr_agents.llm.openai.client.openai import OpenAIClient
from dapr_agents.llm.utils import HTTPHelper

TIMEOUTS = [
    (30, openai.Timeout(30)),
    (12.5, openai.Timeout(12.5)),
    ({"timeout": 60, "connect": 5}, openai.Timeout(60, connect=5)),
]


@pytest.mark.parametrize(("timeout", "expected"), TIMEOUTS)
def test_configure_timeout_builds_the_sdk_timeout(
    timeout: Union[int, float, dict[str, Any]], expected: openai.Timeout
) -> None:
    configured = HTTPHelper.configure_timeout(timeout)
    assert isinstance(configured, openai.Timeout)
    assert configured == expected


@pytest.mark.parametrize(("timeout", "expected"), TIMEOUTS)
def test_openai_client_builds_with_the_configured_timeout(
    timeout: Union[int, float, dict[str, Any]], expected: openai.Timeout
) -> None:
    client = OpenAIClient(api_key="test-key", timeout=timeout).get_client()
    assert client.timeout == expected


@pytest.mark.parametrize(("timeout", "expected"), TIMEOUTS)
def test_azure_openai_client_builds_with_the_configured_timeout(
    timeout: Union[int, float, dict[str, Any]], expected: openai.Timeout
) -> None:
    client = AzureOpenAIClient(
        api_key="test-key",
        azure_endpoint="https://example.openai.azure.com",
        azure_deployment="gpt-deployment",
        api_version="2024-10-21",
        timeout=timeout,
    ).get_client()
    assert client.timeout == expected
