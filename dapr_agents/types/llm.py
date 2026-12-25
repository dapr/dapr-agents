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

from typing import List, Union, Optional, Dict, Any, Literal, IO, Tuple, cast
from pydantic import BaseModel, Field, model_validator, field_validator, ConfigDict
from pathlib import Path
from io import BytesIO, BufferedReader


class ElevenLabsClientConfig(BaseModel):
    base_url: Literal["https://api.elevenlabs.io", "https://api.us.elevenlabs.io"] = (
        Field(
            default="https://api.elevenlabs.io",
            description="Base URL for the ElevenLabs API. Defaults to the production environment.",
        )
    )
    api_key: Optional[str] = Field(
        None, description="API key to authenticate with the ElevenLabs API."
    )


class NVIDIAClientConfig(BaseModel):
    base_url: Optional[str] = Field(
        "https://integrate.api.nvidia.com/v1", description="Base URL for the NVIDIA API"
    )
    api_key: Optional[str] = Field(
        None, description="API key to authenticate the NVIDIA API"
    )


class IFlytekClientConfig(BaseModel):
    base_url: Optional[str] = Field(
        "https://spark-api-open.xf-yun.com/v1",
        description="Base URL for the iFlytek Spark OpenAI-compatible API",
    )
    api_key: Optional[str] = Field(
        None, description="API key to authenticate the iFlytek Spark API"
    )


class AtlasCloudClientConfig(BaseModel):
    base_url: Optional[str] = Field(
        "https://api.atlascloud.ai/v1",
        description="Base URL for the Atlas Cloud OpenAI-compatible API",
    )
    api_key: Optional[str] = Field(
        None, description="API key to authenticate the Atlas Cloud API"
    )


class AtlaraClientConfig(BaseModel):
    base_url: Optional[str] = Field(
        "https://api.atlara.ai/v1",
        description="Base URL for the Atlara OpenAI-compatible API",
    )
    api_key: Optional[str] = Field(
        None, description="API key to authenticate the Atlara API"
    )


class TrustedRouterClientConfig(BaseModel):
    base_url: Optional[str] = Field(
        "https://api.trustedrouter.com/v1",
        description="Base URL for the TrustedRouter OpenAI-compatible API",
    )
    api_key: Optional[str] = Field(
        None, description="API key to authenticate the TrustedRouter API"
    )


class MistralClientConfig(BaseModel):
    endpoint: Optional[str] = Field(None, description="Base URL for the Mistral API")
    api_key: Optional[str] = Field(
        None, description="API key to authenticate the Mistral API"
    )


class LiteLLMClientConfig(BaseModel):
    api_key: Optional[str] = Field(
        None, description="API key for LiteLLM proxy or the underlying provider."
    )
    api_base: Optional[str] = Field(
        None, description="Base URL for a LiteLLM proxy or compatible endpoint."
    )


class AnthropicClientConfig(BaseModel):
    base_url: Optional[str] = Field(
        None, description="Base URL override for the Anthropic API."
    )
    api_key: Optional[str] = Field(
        None, description="API key to authenticate the Anthropic API."
    )


class AnthropicModelConfig(AnthropicClientConfig):
    type: Literal["anthropic"] = Field(
        "anthropic", description="Type of the model, must always be 'anthropic'"
    )
    name: str = Field(default="", description="Name of the Anthropic model")


class AnthropicChatCompletionParams(BaseModel):
    """
    Static parameters declarable in a Prompty file for the Anthropic Messages API.
    """

    model: Optional[str] = Field(None, description="ID of the model to use")
    max_tokens: Optional[int] = Field(
        None, description="Maximum number of tokens to generate (required by Anthropic)"
    )
    temperature: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Sampling temperature"
    )
    top_p: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Nucleus sampling probability mass"
    )
    top_k: Optional[int] = Field(None, description="Top-k sampling")
    stop_sequences: Optional[List[str]] = Field(
        None, description="Custom stop sequences"
    )
    tools: Optional[List[Dict[str, Any]]] = Field(
        None, description="List of tools the model may call (Anthropic schema)"
    )
    tool_choice: Optional[Union[str, Dict[str, Any]]] = Field(
        None, description="Controls which tool is called"
    )


class MistralModelConfig(MistralClientConfig):
    type: Literal["mistral"] = Field(
        "mistral", description="Type of the model, must always be 'mistral'"
    )
    name: str = Field(default="", description="Name of the Mistral model")


class MistralChatCompletionParams(BaseModel):
    """
    Specific settings for the Mistral Chat Completion endpoint.
    """

    model: Optional[str] = Field(None, description="ID of the model to use")
    temperature: Optional[float] = Field(
        0.7, ge=0.0, le=1.0, description="Sampling temperature"
    )
    max_tokens: Optional[int] = Field(
        None, description="Maximum number of tokens to generate"
    )
    top_p: Optional[float] = Field(
        1.0, ge=0.0, le=1.0, description="Nucleus sampling probability mass"
    )
    random_seed: Optional[int] = Field(
        None, description="Seed for deterministic sampling"
    )
    safe_prompt: Optional[bool] = Field(
        False, description="Whether to inject a safety prompt"
    )
    tools: Optional[List[Dict[str, Any]]] = Field(
        None, description="List of tools the model may call"
    )
    tool_choice: Optional[Union[str, Literal["auto", "any", "none"]]] = Field(
        None, description="Controls which tool is called"
    )


class DaprInferenceClientConfig:
    pass


class HFInferenceClientConfig(BaseModel):
    model: Optional[str] = Field(
        None,
        description="Model ID on Hugging Face Hub or a URL to a deployed endpoint. If not set, a recommended model may be chosen by your wrapper.",
    )
    hf_provider: Optional[str] = Field(
        "auto",
        description="Inference provider to use. Defaults to automatic selection based on available providers. Ignored if a custom endpoint URL is provided.",
    )
    token: Optional[Union[str, bool]] = Field(
        None,
        description="Hugging Face access token for authentication. If None, uses the locally saved token. Set to False to skip sending a token. Mutually exclusive with api_key.",
    )
    api_key: Optional[Union[str, bool]] = Field(
        None, description="Alias for token. Use only one of token or api_key."
    )
    base_url: Optional[str] = Field(
        None,
        description="Custom endpoint URL for inference. Used for private deployments or TGI endpoints. Cannot be set if 'model' is a Hub ID.",
    )
    timeout: Optional[float] = Field(
        None,
        description="Maximum seconds to wait for a response. If None, waits indefinitely. Useful for slow model loading.",
    )
    headers: Optional[Dict[str, str]] = Field(
        default_factory=dict,
        description="Extra HTTP headers to send with requests. Overrides defaults like authorization and user-agent.",
    )
    cookies: Optional[Dict[str, str]] = Field(
        default_factory=dict, description="Extra cookies to send with requests."
    )
    proxies: Optional[Any] = Field(
        None,
        description="Proxy settings for HTTP requests. Use standard requests format.",
    )
    bill_to: Optional[str] = Field(
        None,
        description="Billing account for requests. Only used for enterprise/organization billing.",
    )


class OpenAIClientConfig(BaseModel):
    base_url: Optional[str] = Field(None, description="Base URL for the OpenAI API")
    api_key: Optional[str] = Field(
        None, description="API key to authenticate the OpenAI API"
    )
    organization: Optional[str] = Field(
        None, description="Organization name for OpenAI"
    )
    project: Optional[str] = Field(None, description="OpenAI project name.")


class AzureOpenAIClientConfig(BaseModel):
    api_key: Optional[str] = Field(
        None, description="API key to authenticate the Azure OpenAI API"
    )
    azure_ad_token: Optional[str] = Field(
        None, description="Azure Active Directory token for authentication"
    )
    organization: Optional[str] = Field(
        None, description="Azure organization associated with the OpenAI resource"
    )
    project: Optional[str] = Field(
        None, description="Azure project associated with the OpenAI resource"
    )
    api_version: Optional[str] = Field(
        "2024-07-01-preview", description="API version for Azure OpenAI models"
    )
    azure_endpoint: Optional[str] = Field(
        None, description="Azure endpoint for Azure OpenAI models"
    )
    azure_deployment: Optional[str] = Field(
        default=None, description="Azure deployment for Azure OpenAI models"
    )
    azure_client_id: Optional[str] = Field(
        default=None, description="Client ID for Managed Identity authentication."
    )


class OpenAIModelConfig(OpenAIClientConfig):
    type: Literal["openai"] = Field(
        "openai", description="Type of the model, must always be 'openai'"
    )
    name: str = Field(default="", description="Name of the OpenAI model")


class AzureOpenAIModelConfig(AzureOpenAIClientConfig):
    type: Literal["azure_openai"] = Field(
        "azure_openai", description="Type of the model, must always be 'azure_openai'"
    )


class HFHubModelConfig(HFInferenceClientConfig):
    type: Literal["huggingface"] = Field(
        "huggingface", description="Type of the model, must always be 'huggingface'"
    )
    name: str = Field(
        default="", description="Name of the model available through Hugging Face"
    )


class NVIDIAModelConfig(NVIDIAClientConfig):
    type: Literal["nvidia"] = Field(
        "nvidia", description="Type of the model, must always be 'nvidia'"
    )
    name: str = Field(
        default="", description="Name of the model available through NVIDIA"
    )


class IFlytekModelConfig(IFlytekClientConfig):
    type: Literal["iflytek"] = Field(
        "iflytek", description="Type of the model, must always be 'iflytek'"
    )
    name: str = Field(
        default="", description="Name of the model available through iFlytek Spark"
    )


class AtlasCloudModelConfig(AtlasCloudClientConfig):
    type: Literal["atlascloud"] = Field(
        "atlascloud", description="Type of the model, must always be 'atlascloud'"
    )
    name: str = Field(
        default="", description="Name of the model available through Atlas Cloud"
    )


class AtlaraModelConfig(AtlaraClientConfig):
    type: Literal["atlara"] = Field(
        "atlara", description="Type of the model, must always be 'atlara'"
    )
    name: str = Field(
        default="", description="Name of the model available through Atlara"
    )


class TrustedRouterModelConfig(TrustedRouterClientConfig):
    type: Literal["trustedrouter"] = Field(
        "trustedrouter", description="Type of the model, must always be 'trustedrouter'"
    )
    name: str = Field(
        default="", description="Name of the model available through TrustedRouter"
    )


class OpenAIParamsBase(BaseModel):
    """
    Common request settings for OpenAI services.
    """

    model: Optional[str] = Field(None, description="ID of the model to use")
    temperature: Optional[float] = Field(
        0, ge=0.0, le=2.0, description="Sampling temperature"
    )
    max_tokens: Optional[int] = Field(
        None,
        description="Maximum number of tokens to generate. Can be None or a positive integer.",
    )
    top_p: Optional[float] = Field(
        1.0, ge=0.0, le=1.0, description="Nucleus sampling probability mass"
    )
    frequency_penalty: Optional[float] = Field(
        0.0, ge=-2.0, le=2.0, description="Frequency penalty"
    )
    presence_penalty: Optional[float] = Field(
        0.0, ge=-2.0, le=2.0, description="Presence penalty"
    )
    stop: Optional[Union[str, List[str]]] = Field(None, description="Stop sequences")
    stream: Optional[bool] = Field(False, description="Whether to stream responses")


class OpenAITextCompletionParams(OpenAIParamsBase):
    """
    Specific configs for the text completions endpoint.
    """

    best_of: Optional[int] = Field(
        None, ge=1, description="Number of best completions to generate"
    )
    echo: Optional[bool] = Field(False, description="Whether to echo the prompt")
    logprobs: Optional[int] = Field(
        None, ge=0, le=5, description="Include log probabilities"
    )
    suffix: Optional[str] = Field(None, description="Suffix to append to the prompt")


class OpenAIChatCompletionParams(OpenAIParamsBase):
    """
    Specific settings for the Chat Completion endpoint.
    """

    logit_bias: Optional[Dict[Union[str, int], float]] = Field(
        None, description="Modify likelihood of specified tokens"
    )
    logprobs: Optional[bool] = Field(
        False, description="Whether to return log probabilities"
    )
    top_logprobs: Optional[int] = Field(
        None, ge=0, le=20, description="Number of top log probabilities to return"
    )
    n: Optional[int] = Field(
        1, ge=1, le=128, description="Number of chat completion choices to generate"
    )
    response_format: Optional[Dict[Literal["type"], Literal["text", "json_object"]]] = (
        Field(None, description="Format of the response")
    )
    tools: Optional[List[Dict[str, Any]]] = Field(
        None, max_length=64, description="List of tools the model may call"
    )
    tool_choice: Optional[Union[str, Dict[str, Any]]] = Field(
        None, description="Controls which tool is called"
    )
    function_call: Optional[Union[str, Dict[str, Any]]] = Field(
        None, description="Controls which function is called"
    )
    seed: Optional[int] = Field(None, description="Seed for deterministic sampling")
    user: Optional[str] = Field(
        None, description="Unique identifier representing the end-user"
    )


class HFHubChatCompletionParams(BaseModel):
    """
    Specific settings for Hugging Face Hub Chat Completion endpoint.
    """

    model: Optional[str] = Field(
        None,
        description="The model to use for chat-completion. Can be a model ID or a URL to a deployed Inference Endpoint.",
    )
    frequency_penalty: Optional[float] = Field(
        0.0,
        description="Penalizes new tokens based on their existing frequency in the text so far.",
    )
    logit_bias: Optional[Dict[Union[str, int], float]] = Field(
        None,
        description="Modify the likelihood of specified tokens appearing in the completion.",
    )
    logprobs: Optional[bool] = Field(
        False,
        description="Whether to return log probabilities of the output tokens or not.",
    )
    max_tokens: Optional[int] = Field(
        100, ge=1, description="Maximum number of tokens allowed in the response."
    )
    n: Optional[int] = Field(None, description="UNUSED. Included for compatibility.")
    presence_penalty: Optional[float] = Field(
        0.0,
        description="Penalizes new tokens based on their presence in the text so far.",
    )
    response_format: Optional[Union[Dict[str, Any], str]] = Field(
        None, description="Grammar constraints. Can be either a JSONSchema or a regex."
    )
    seed: Optional[int] = Field(None, description="Seed for reproducible control flow.")
    stop: Optional[Union[str, List[str]]] = Field(
        None, description="Up to four strings which trigger the end of the response."
    )
    stream: Optional[bool] = Field(
        False, description="Enable realtime streaming of responses."
    )
    stream_options: Optional[Dict[str, Any]] = Field(
        None, description="Options for streaming completions."
    )
    temperature: Optional[float] = Field(
        1.0, description="Controls randomness of the generations."
    )
    top_logprobs: Optional[int] = Field(
        None, description="Number of most likely tokens to return at each position."
    )
    top_p: Optional[float] = Field(
        None, description="Fraction of the most likely next words to sample from."
    )
    tool_choice: Optional[Union[str, Dict[str, Any]]] = Field(
        None, description="The tool to use for the completion. Defaults to 'auto'."
    )
    tool_prompt: Optional[str] = Field(
        None, description="A prompt to be appended before the tools."
    )
    tools: Optional[List[Dict[str, Any]]] = Field(
        None, description="A list of tools the model may call."
    )


class NVIDIAChatCompletionParams(OpenAIParamsBase):
    """
    Specific settings for the Chat Completion endpoint.
    """

    logit_bias: Optional[Dict[Union[str, int], float]] = Field(
        None, description="Modify likelihood of specified tokens"
    )
    logprobs: Optional[bool] = Field(
        False, description="Whether to return log probabilities"
    )
    top_logprobs: Optional[int] = Field(
        None, ge=0, le=20, description="Number of top log probabilities to return"
    )
    n: Optional[int] = Field(
        1, ge=1, le=128, description="Number of chat completion choices to generate"
    )
    tools: Optional[List[Dict[str, Any]]] = Field(
        None, max_length=64, description="List of tools the model may call"
    )
    tool_choice: Optional[Union[str, Dict[str, Any]]] = Field(
        None, description="Controls which tool is called"
    )


class IFlytekChatCompletionParams(OpenAIParamsBase):
    """
    Specific settings for the iFlytek Spark Chat Completion endpoint.

    iFlytek Spark exposes an OpenAI-compatible Chat Completion API, so these
    parameters mirror the OpenAI-style request settings.
    """

    n: Optional[int] = Field(
        1, ge=1, description="Number of chat completion choices to generate"
    )
    tools: Optional[List[Dict[str, Any]]] = Field(
        None, max_length=64, description="List of tools the model may call"
    )
    tool_choice: Optional[Union[str, Dict[str, Any]]] = Field(
        None, description="Controls which tool is called"
    )


class AtlasCloudChatCompletionParams(OpenAIParamsBase):
    """
    Specific settings for the Atlas Cloud Chat Completion endpoint.

    Atlas Cloud exposes an OpenAI-compatible Chat Completion API, so these
    parameters mirror the OpenAI-style request settings.
    """

    n: Optional[int] = Field(
        1, ge=1, description="Number of chat completion choices to generate"
    )
    tools: Optional[List[Dict[str, Any]]] = Field(
        None, max_length=64, description="List of tools the model may call"
    )
    tool_choice: Optional[Union[str, Dict[str, Any]]] = Field(
        None, description="Controls which tool is called"
    )


class AtlaraChatCompletionParams(OpenAIParamsBase):
    """
    Specific settings for the Atlara Chat Completion endpoint.

    Atlara exposes an OpenAI-compatible Chat Completion API, so these
    parameters mirror the OpenAI-style request settings.
    """

    n: Optional[int] = Field(
        1, ge=1, description="Number of chat completion choices to generate"
    )
    tools: Optional[List[Dict[str, Any]]] = Field(
        None, max_length=64, description="List of tools the model may call"
    )
    tool_choice: Optional[Union[str, Dict[str, Any]]] = Field(
        None, description="Controls which tool is called"
    )


class TrustedRouterChatCompletionParams(OpenAIParamsBase):
    """
    Specific settings for the TrustedRouter Chat Completion endpoint.

    TrustedRouter exposes an OpenAI-compatible Chat Completion API, so these
    parameters mirror the OpenAI-style request settings.
    """

    n: Optional[int] = Field(
        1, ge=1, description="Number of chat completion choices to generate"
    )
    tools: Optional[List[Dict[str, Any]]] = Field(
        None, max_length=64, description="List of tools the model may call"
    )
    tool_choice: Optional[Union[str, Dict[str, Any]]] = Field(
        None, description="Controls which tool is called"
    )


class PromptyModelConfig(BaseModel):
    api: Literal["chat", "completion"] = Field(
        "chat", description="The API to use, either 'chat' or 'completion'"
    )
    configuration: Union[
        OpenAIModelConfig,
        AzureOpenAIModelConfig,
        HFHubModelConfig,
        NVIDIAModelConfig,
        IFlytekModelConfig,
        AtlasCloudModelConfig,
        AtlaraModelConfig,
        TrustedRouterModelConfig,
        MistralModelConfig,
        AnthropicModelConfig,
    ] = Field(..., description="Model configuration settings")
    parameters: Union[
        OpenAITextCompletionParams,
        OpenAIChatCompletionParams,
        HFHubChatCompletionParams,
        NVIDIAChatCompletionParams,
        IFlytekChatCompletionParams,
        AtlasCloudChatCompletionParams,
        AtlaraChatCompletionParams,
        TrustedRouterChatCompletionParams,
        MistralChatCompletionParams,
        AnthropicChatCompletionParams,
    ] = Field(..., description="Parameters for the model request")
    response: Literal["first", "full"] = Field(
        "first",
        description="Determines if full response or just the first one is returned",
    )

    @model_validator(mode="before")
    def sync_model_name(cls, values: dict):
        """
        Ensure that the parameters model name matches the configuration model name.
        """
        configuration = values.get("configuration")
        parameters = values.get("parameters")

        # Ensure the 'configuration' is properly validated as a model, not a dict
        if isinstance(configuration, dict):
            if configuration.get("type") == "openai":
                configuration = OpenAIModelConfig(**configuration)
            elif configuration.get("type") == "azure_openai":
                configuration = AzureOpenAIModelConfig(**configuration)
            elif configuration.get("type") == "huggingface":
                configuration = HFHubModelConfig(**configuration)
            elif configuration.get("type") == "nvidia":
                configuration = NVIDIAModelConfig(**configuration)
            elif configuration.get("type") == "iflytek":
                configuration = IFlytekModelConfig(**configuration)
            elif configuration.get("type") == "atlascloud":
                configuration = AtlasCloudModelConfig(**configuration)
            elif configuration.get("type") == "atlara":
                configuration = AtlaraModelConfig(**configuration)
            elif configuration.get("type") == "trustedrouter":
                configuration = TrustedRouterModelConfig(**configuration)
            elif configuration.get("type") == "mistral":
                configuration = MistralModelConfig(**configuration)
            elif configuration.get("type") == "anthropic":
                configuration = AnthropicModelConfig(**configuration)

        configuration = cast(
            OpenAIModelConfig
            | AzureOpenAIModelConfig
            | HFHubModelConfig
            | NVIDIAModelConfig
            | IFlytekModelConfig
            | AtlasCloudModelConfig
            | AtlaraModelConfig
            | TrustedRouterModelConfig
            | MistralModelConfig
            | AnthropicModelConfig,
            configuration,
        )

        # Ensure 'parameters' is properly validated as a model, not a dict
        if isinstance(parameters, dict):
            if configuration and isinstance(configuration, OpenAIModelConfig):
                parameters = OpenAIChatCompletionParams(**parameters)
            elif configuration and isinstance(configuration, AzureOpenAIModelConfig):
                parameters = OpenAIChatCompletionParams(**parameters)
            elif configuration and isinstance(configuration, HFHubModelConfig):
                parameters = HFHubChatCompletionParams(**parameters)
            elif configuration and isinstance(configuration, NVIDIAModelConfig):
                parameters = NVIDIAChatCompletionParams(**parameters)
            elif configuration and isinstance(configuration, IFlytekModelConfig):
                parameters = IFlytekChatCompletionParams(**parameters)
            elif configuration and isinstance(configuration, AtlasCloudModelConfig):
                parameters = AtlasCloudChatCompletionParams(**parameters)
            elif configuration and isinstance(configuration, AtlaraModelConfig):
                parameters = AtlaraChatCompletionParams(**parameters)
            elif configuration and isinstance(configuration, TrustedRouterModelConfig):
                parameters = TrustedRouterChatCompletionParams(**parameters)
            elif configuration and isinstance(configuration, MistralModelConfig):
                parameters = MistralChatCompletionParams(**parameters)
            elif configuration and isinstance(configuration, AnthropicModelConfig):
                parameters = AnthropicChatCompletionParams(**parameters)

        parameters = cast(
            OpenAIChatCompletionParams
            | HFHubChatCompletionParams
            | NVIDIAChatCompletionParams
            | IFlytekChatCompletionParams
            | AtlasCloudChatCompletionParams
            | AtlaraChatCompletionParams
            | TrustedRouterChatCompletionParams
            | MistralChatCompletionParams
            | AnthropicChatCompletionParams,
            parameters,
        )

        if configuration and parameters:
            # Check if 'name' or 'azure_deployment' is explicitly set
            if "name" in configuration.model_fields_set:
                parameters.model = (
                    configuration.name
                    if not isinstance(configuration, AzureOpenAIModelConfig)
                    else None
                )
            elif "azure_deployment" in configuration.model_fields_set:
                parameters.model = (
                    configuration.azure_deployment
                    if isinstance(configuration, AzureOpenAIModelConfig)
                    else None
                )

        values["configuration"] = configuration
        values["parameters"] = parameters
        return values


class PromptyDefinition(BaseModel):
    """Schema for a Prompty definition."""

    name: Optional[str] = Field("", description="Name of the Prompty file.")
    description: Optional[str] = Field(
        "", description="Description of the Prompty file."
    )
    version: Optional[str] = Field("1.0", description="Version of the Prompty.")
    authors: Optional[List[str]] = Field(
        [], description="List of authors for the Prompty."
    )
    tags: Optional[List[str]] = Field([], description="Tags to categorize the Prompty.")
    model: PromptyModelConfig = Field(
        ..., description="Model configuration. Can be either OpenAI or Azure OpenAI."
    )
    inputs: Dict[str, Any] = Field(
        {},
        description="Input parameters for the Prompty. These define the expected inputs.",
    )
    sample: Optional[Union[Dict[str, Any], str]] = Field(
        None,
        description="Sample input or the path to a sample file for testing the Prompty.",
    )
    outputs: Optional[Dict[str, Any]] = Field(
        {},
        description="Optional outputs for the Prompty. Defines expected output format.",
    )
    content: str = Field(
        ..., description="The prompt messages defined in the Prompty file."
    )


class AudioSpeechRequest(BaseModel):
    model: Optional[Literal["tts-1", "tts-1-hd"]] = Field(
        "tts-1", description="TTS model to use. Defaults to 'tts-1'."
    )
    input: str = Field(
        ...,
        description="Text to generate audio for. If the input exceeds 4096 characters, it will be split into chunks.",
    )
    voice: Optional[Literal["alloy", "echo", "fable", "onyx", "nova", "shimmer"]] = (
        Field("alloy", description="Voice to use.")
    )
    response_format: Optional[Literal["mp3", "opus", "aac", "flac", "wav", "pcm"]] = (
        Field("mp3", description="Audio format.")
    )
    speed: Optional[float] = Field(
        1.0, ge=0.25, le=4.0, description="Speed of the audio."
    )


class AudioTranscriptionRequest(BaseModel):
    model: Optional[Literal["whisper-1"]] = Field(
        "whisper-1", description="Model to use. Defaults to 'whisper-1'."
    )
    file: Union[
        bytes,
        BytesIO,
        IO[bytes],
        BufferedReader,
        str,
        Path,
        Tuple[Optional[str], bytes],
        Tuple[Optional[str], bytes, Optional[str]],
    ] = Field(..., description="Audio file content.")
    language: Optional[str] = Field(
        None, description="Language of the audio in ISO-639-1 format."
    )
    prompt: Optional[str] = Field(
        None, description="Optional prompt for the transcription."
    )
    response_format: Optional[Literal["json", "text", "srt", "verbose_json", "vtt"]] = (
        Field("json", description="Response format.")
    )
    temperature: Optional[float] = Field(
        0.0, ge=0.0, le=1.0, description="Sampling temperature."
    )
    timestamp_granularities: Optional[List[Literal["word", "segment"]]] = Field(
        None, description="Granularity of timestamps."
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("file", mode="before")
    @classmethod
    def validate_file(
        cls, value: Union[bytes, IO, str, Path, Tuple]
    ) -> Union[IO[bytes], Tuple[str, bytes]]:
        """
        Ensure the file field is valid and prepare it for OpenAI API.
        """
        if isinstance(value, (str, Path)):
            # Convert file path to a readable file-like object
            try:
                return open(value, "rb")
            except Exception as e:
                raise ValueError(f"Invalid file path: {value}. Error: {e}")
        elif isinstance(value, bytes):
            # Wrap raw bytes with a default filename
            return "file.mp3", value
        elif isinstance(value, BufferedReader) or (
            hasattr(value, "read") and callable(value.read)
        ):
            # Allow BufferedReader or other file-like objects as-is
            return value
        elif isinstance(value, BufferedReader) or (
            hasattr(value, "read") and callable(value.read)
        ):
            if hasattr(value, "closed") and value.closed:
                raise ValueError("File-like object must remain open during request.")
            return value
        elif isinstance(value, tuple):
            # Handle tuples with (filename, bytes or file-like object)
            if len(value) == 2:
                filename, file_obj = value
                if isinstance(file_obj, bytes):
                    return filename, file_obj
                elif hasattr(file_obj, "read") and callable(file_obj.read):
                    return filename, file_obj.read()
            raise ValueError(
                "File tuple must be of the form (filename, bytes) or (filename, file-like object)."
            )
        else:
            raise ValueError(f"Unsupported file type: {type(value)}.")


class AudioTranslationRequest(BaseModel):
    model: Optional[Literal["whisper-1"]] = Field(
        "whisper-1", description="Model to use. Defaults to 'whisper-1'."
    )
    file: Union[
        bytes,
        BytesIO,
        IO[bytes],
        BufferedReader,
        str,
        Path,
        Tuple[Optional[str], bytes],
        Tuple[Optional[str], bytes, Optional[str]],
    ] = Field(..., description="Audio file content.")
    prompt: Optional[str] = Field(
        None, description="Optional prompt for the translation."
    )
    response_format: Optional[Literal["json", "text", "srt", "verbose_json", "vtt"]] = (
        Field("json", description="Response format.")
    )
    temperature: Optional[float] = Field(
        0.0, ge=0.0, le=1.0, description="Sampling temperature."
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("file", mode="before")
    @classmethod
    def validate_file(
        cls, value: Union[bytes, IO, str, Path, Tuple]
    ) -> Union[IO[bytes], Tuple[str, bytes]]:
        """
        Ensure the file field is valid and prepare it for OpenAI API.
        """
        if isinstance(value, (str, Path)):
            # Convert file path to a readable file-like object
            try:
                return open(value, "rb")
            except Exception as e:
                raise ValueError(f"Invalid file path: {value}. Error: {e}")
        elif isinstance(value, bytes):
            # Wrap raw bytes with a default filename
            return "file.mp3", value
        elif isinstance(value, BufferedReader) or (
            hasattr(value, "read") and callable(value.read)
        ):
            if hasattr(value, "closed") and value.closed:  # Reopen if closed
                raise ValueError("File-like object must remain open during request.")
            return value
        elif isinstance(value, tuple):
            # Handle tuples with (filename, bytes or file-like object)
            if len(value) == 2:
                filename, file_obj = value
                if isinstance(file_obj, bytes):
                    return filename, file_obj
                elif hasattr(file_obj, "read") and callable(file_obj.read):
                    return filename, file_obj.read()
            raise ValueError(
                "File tuple must be of the form (filename, bytes) or (filename, file-like object)."
            )
        else:
            raise ValueError(f"Unsupported file type: {type(value)}.")


class AudioTranscriptionResponse(BaseModel):
    text: str
    language: Optional[str]
    duration: Optional[float]
    segments: Optional[List[Dict[str, Union[str, float, List[int]]]]]


class AudioTranslationResponse(BaseModel):
    text: str
