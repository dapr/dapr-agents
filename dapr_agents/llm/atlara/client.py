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

from dapr_agents.types.llm import AtlaraClientConfig
from dapr_agents.llm.base import LLMClientBase
from typing import Any, Optional
from pydantic import Field
from openai import OpenAI
import os
import logging

logger = logging.getLogger(__name__)


class AtlaraClientBase(LLMClientBase):
    """
    Base class for managing Atlara LLM clients.

    Atlara exposes an OpenAI-compatible chat-completions endpoint, so the
    OpenAI SDK is reused for transport, mirroring the other OpenAI-compatible
    providers (e.g. NVIDIA, iFlytek). Handles client initialization, configuration,
    and shared logic specific to the Atlara API.
    """

    api_key: Optional[str] = Field(
        default=None,
        description=(
            "API key (from https://cloud.atlara.ai) for authenticating "
            "with the Atlara API. If not provided, it will be sourced from the "
            "'ATLARA_API_KEY' environment variable."
        ),
    )
    base_url: Optional[str] = Field(
        default="https://api.atlara.ai/v1",
        description="Base URL for the Atlara OpenAI-compatible API endpoints.",
    )

    def model_post_init(self, __context: Any) -> None:
        """
        Initializes private attributes and performs any post-validation setup.

        This includes setting up provider-specific attributes such as configuration
        and client instances.

        Args:
            __context (Any): Additional context for post-initialization (not used here).
        """
        self._provider = "atlara"

        # Use environment variable if `api_key` is not explicitly provided
        if self.api_key is None:
            self.api_key = os.environ.get("ATLARA_API_KEY")

        if self.api_key is None:
            raise ValueError(
                "API key is required. Set it explicitly or in the 'ATLARA_API_KEY' environment variable."
            )

        # Set up the private config and client attributes
        self._config: AtlaraClientConfig = self.get_config()
        self._client: OpenAI = self.get_client()
        return super().model_post_init(__context)

    def get_config(self) -> AtlaraClientConfig:
        """
        Returns the configuration object for the Atlara LLM API client.

        Returns:
            AtlaraClientConfig: Configuration object containing API credentials and endpoint details.
        """
        return AtlaraClientConfig(api_key=self.api_key, base_url=self.base_url)

    def get_client(self) -> OpenAI:
        """
        Initializes and returns the Atlara LLM API client.

        Returns:
            OpenAI: The initialized Atlara API client instance.
        """
        config = self.config

        logger.info("Initializing Atlara API client...")
        return OpenAI(api_key=config.api_key, base_url=config.base_url)

    @property
    def config(self) -> AtlaraClientConfig:
        """
        Provides access to the Atlara API client configuration.

        Returns:
            AtlaraClientConfig: Configuration object for the Atlara API client.
        """
        return self._config

    @property
    def client(self) -> OpenAI:
        """
        Provides access to the Atlara API client instance.

        Returns:
            OpenAI: The Atlara API client instance.
        """
        return self._client
