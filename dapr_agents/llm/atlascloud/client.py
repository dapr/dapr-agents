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

from dapr_agents.types.llm import AtlasCloudClientConfig
from dapr_agents.llm.base import LLMClientBase
from typing import Any, Optional
from pydantic import Field
from openai import OpenAI
import os
import logging

logger = logging.getLogger(__name__)


class AtlasCloudClientBase(LLMClientBase):
    """
    Base class for managing Atlas Cloud LLM clients.

    Atlas Cloud exposes an OpenAI-compatible chat-completions endpoint, so the
    OpenAI SDK is reused for transport, mirroring the other OpenAI-compatible
    providers (e.g. NVIDIA, iFlytek). Handles client initialization, configuration,
    and shared logic specific to the Atlas Cloud API.
    """

    api_key: Optional[str] = Field(
        default=None,
        description=(
            "API key (from https://console.atlascloud.ai/api-keys?utm_source=github&utm_medium=link&utm_campaign=dapr-agents) for authenticating "
            "with the Atlas Cloud API. If not provided, it will be sourced from the "
            "'ATLASCLOUD_API_KEY' environment variable."
        ),
    )
    base_url: Optional[str] = Field(
        default="https://api.atlascloud.ai/v1",
        description="Base URL for the Atlas Cloud OpenAI-compatible API endpoints.",
    )

    def model_post_init(self, __context: Any) -> None:
        """
        Initializes private attributes and performs any post-validation setup.

        This includes setting up provider-specific attributes such as configuration
        and client instances.

        Args:
            __context (Any): Additional context for post-initialization (not used here).
        """
        self._provider = "atlascloud"

        # Use environment variable if `api_key` is not explicitly provided
        if self.api_key is None:
            self.api_key = os.environ.get("ATLASCLOUD_API_KEY")

        if self.api_key is None:
            raise ValueError(
                "API key is required. Set it explicitly or in the 'ATLASCLOUD_API_KEY' environment variable."
            )

        # Set up the private config and client attributes
        self._config: AtlasCloudClientConfig = self.get_config()
        self._client: OpenAI = self.get_client()
        return super().model_post_init(__context)

    def get_config(self) -> AtlasCloudClientConfig:
        """
        Returns the configuration object for the Atlas Cloud LLM API client.

        Returns:
            AtlasCloudClientConfig: Configuration object containing API credentials and endpoint details.
        """
        return AtlasCloudClientConfig(api_key=self.api_key, base_url=self.base_url)

    def get_client(self) -> OpenAI:
        """
        Initializes and returns the Atlas Cloud LLM API client.

        Returns:
            OpenAI: The initialized Atlas Cloud API client instance.
        """
        config = self.config

        logger.info("Initializing Atlas Cloud API client...")
        return OpenAI(api_key=config.api_key, base_url=config.base_url)

    @property
    def config(self) -> AtlasCloudClientConfig:
        """
        Provides access to the Atlas Cloud API client configuration.

        Returns:
            AtlasCloudClientConfig: Configuration object for the Atlas Cloud API client.
        """
        return self._config

    @property
    def client(self) -> OpenAI:
        """
        Provides access to the Atlas Cloud API client instance.

        Returns:
            OpenAI: The Atlas Cloud API client instance.
        """
        return self._client
