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

from dapr_agents.types.llm import AIAPINetworkClientConfig
from dapr_agents.llm.base import LLMClientBase
from typing import Any, Optional
from pydantic import Field
from openai import OpenAI
import os
import logging

logger = logging.getLogger(__name__)


class AIAPINetworkClientBase(LLMClientBase):
    """
    Base class for managing AI API clients.

    AI API (aiapi.network) exposes an OpenAI-compatible chat-completions endpoint, so the
    OpenAI SDK is reused for transport, mirroring the other OpenAI-compatible
    providers (e.g. NVIDIA, iFlytek). Handles client initialization, configuration,
    and shared logic specific to AI API.
    """

    api_key: Optional[str] = Field(
        default=None,
        description=(
            "API key (from https://aiapi.network/keys) for authenticating "
            "with AI API. If not provided, it will be sourced from the "
            "'AIAPI_NETWORK_API_KEY' environment variable."
        ),
    )
    base_url: Optional[str] = Field(
        default="https://api.aiapi.network/v1",
        description="Base URL for the AI API (aiapi.network) endpoints.",
    )

    def model_post_init(self, __context: Any) -> None:
        """
        Initializes private attributes and performs any post-validation setup.

        This includes setting up provider-specific attributes such as configuration
        and client instances.

        Args:
            __context (Any): Additional context for post-initialization (not used here).
        """
        self._provider = "aiapi_network"

        # Use environment variable if `api_key` is not explicitly provided
        if self.api_key is None:
            self.api_key = os.environ.get("AIAPI_NETWORK_API_KEY")

        if self.api_key is None:
            raise ValueError(
                "API key is required. Set it explicitly or in the 'AIAPI_NETWORK_API_KEY' environment variable."
            )

        # Set up the private config and client attributes
        self._config: AIAPINetworkClientConfig = self.get_config()
        self._client: OpenAI = self.get_client()
        return super().model_post_init(__context)

    def get_config(self) -> AIAPINetworkClientConfig:
        """
        Returns the configuration object for the AI API client.

        Returns:
            AIAPINetworkClientConfig: Configuration object containing API credentials and endpoint details.
        """
        return AIAPINetworkClientConfig(api_key=self.api_key, base_url=self.base_url)

    def get_client(self) -> OpenAI:
        """
        Initializes and returns the AI API client.

        Returns:
            OpenAI: The initialized AI API client instance.
        """
        config = self.config

        logger.info("Initializing AI API client...")
        client = OpenAI(api_key=config.api_key, base_url=config.base_url)
        # The SDK reads these from OPENAI_ORG_ID, OPENAI_PROJECT_ID and
        # OPENAI_CUSTOM_HEADERS. They belong to an OpenAI account.
        client.organization = None
        client.project = None
        client._custom_headers = {}
        return client

    @property
    def config(self) -> AIAPINetworkClientConfig:
        """
        Provides access to the AI API client configuration.

        Returns:
            AIAPINetworkClientConfig: Configuration object for the AI API client.
        """
        return self._config

    @property
    def client(self) -> OpenAI:
        """
        Provides access to the AI API client instance.

        Returns:
            OpenAI: The AI API client instance.
        """
        return self._client
