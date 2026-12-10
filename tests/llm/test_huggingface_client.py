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

import httpx
import pytest

from dapr_agents.llm.huggingface import HFHubChatClient
from dapr_agents.types.llm import HFInferenceClientConfig


def test_token_alias_accepted_without_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)

    client = HFHubChatClient(model="meta-llama/Llama-3-8B", token="hf_explicit_token")

    assert client.api_key == "hf_explicit_token"
    assert client.token is None
    assert client.client.token == "hf_explicit_token"


def test_token_alias_takes_precedence_over_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HUGGINGFACE_API_KEY", "hf_from_env")

    client = HFHubChatClient(model="meta-llama/Llama-3-8B", token="hf_explicit_token")

    assert client.api_key == "hf_explicit_token"
    assert client.client.token == "hf_explicit_token"


def test_api_key_falls_back_to_env_var_or_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HUGGINGFACE_API_KEY", "hf_env_fallback")
    client = HFHubChatClient(model="meta-llama/Llama-3-8B")
    assert client.api_key == "hf_env_fallback"

    monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key is required"):
        HFHubChatClient(model="meta-llama/Llama-3-8B")


def test_token_and_api_key_are_mutually_exclusive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Provide only one of 'api_key' or 'token'"):
        HFHubChatClient(
            model="meta-llama/Llama-3-8B",
            api_key="hf_a",
            token="hf_b",
        )


def test_base_url_initializes_client_and_generates_against_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)
    base_url = "https://endpoint.example.com/models/my-custom-model"

    client = HFHubChatClient(base_url=base_url, api_key="hf_test_key")

    assert client.base_url == base_url
    assert client.model == "my-custom-model"
    assert client.config.base_url == base_url
    assert client.config.model is None

    captured: dict = {}

    def fake_send(
        self: httpx.Client, request: httpx.Request, *args, **kwargs
    ) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["json"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "chatcmpl-1",
                "model": "my-custom-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "hello back"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    monkeypatch.setattr(httpx.Client, "send", fake_send)

    response = client.generate("hello")

    assert captured["url"] == f"{base_url}/v1/chat/completions"
    assert captured["auth"] == "Bearer hf_test_key"
    assert captured["json"]["model"] == "my-custom-model"
    assert response.get_message().content == "hello back"


def test_model_and_base_url_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="Cannot provide both 'model' and 'base_url'"):
        HFHubChatClient(
            model="meta-llama/Llama-3-8B",
            base_url="https://endpoint.example.com/v1",
            api_key="hf_test_key",
        )

    with pytest.raises(ValueError, match="needs either `model` or `base_url`"):
        HFHubChatClient(api_key="hf_test_key")


def test_bill_to_forwarded_to_config_and_inference_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)

    client = HFHubChatClient(
        model="meta-llama/Llama-3-8B",
        api_key="hf_test_key",
        bill_to="acme-org",
    )

    assert client.config.bill_to == "acme-org"
    assert client.client.headers.get("X-HF-Bill-To") == "acme-org"


def test_from_config_round_trip_for_base_url_bill_to_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)
    base_url = "https://endpoint.example.com/models/gpt2"

    original = HFHubChatClient(
        base_url=base_url,
        token="hf_tok",
        bill_to="acme-org",
        timeout=45.0,
    )

    rebuilt = HFHubChatClient.from_config(original.config)
    assert rebuilt.base_url == base_url
    assert rebuilt.model == "gpt2"
    assert rebuilt.api_key == "hf_tok"
    assert rebuilt.bill_to == "acme-org"
    assert rebuilt.timeout == 45.0
    assert rebuilt.client.headers.get("X-HF-Bill-To") == "acme-org"

    overridden = HFHubChatClient.from_config(original.config, timeout=12.0)
    assert overridden.timeout == 12.0

    default_timeout_cfg = HFInferenceClientConfig(
        model="meta-llama/Llama-3-8B",
        token="hf_cfg_token",
        bill_to="billing-team",
    )
    from_default = HFHubChatClient.from_config(default_timeout_cfg)
    assert from_default.api_key == "hf_cfg_token"
    assert from_default.bill_to == "billing-team"
    assert from_default.timeout == 1500.0


def test_from_prompty_supports_base_url_token_bill_to_and_hf_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)

    prompty_base_url = """---
name: hf-endpoint-test
model:
  api: chat
  configuration:
    type: huggingface
    base_url: https://endpoint.example.com/models/custom-llama
    token: hf_prompty_token
    hf_provider: together
    bill_to: prompty-org
  parameters:
    temperature: 0.2
---
user:
Hello
"""
    client = HFHubChatClient.from_prompty(prompty_base_url)

    assert client.base_url == "https://endpoint.example.com/models/custom-llama"
    assert client.model == "custom-llama"
    assert client.api_key == "hf_prompty_token"
    assert client.hf_provider == "together"
    assert client.bill_to == "prompty-org"
    assert client.client.headers.get("X-HF-Bill-To") == "prompty-org"

    prompty_default_provider = """---
name: hf-default-provider
model:
  api: chat
  configuration:
    type: huggingface
    name: meta-llama/Llama-3-8B
    api_key: hf_prompty_key
  parameters:
    temperature: 0.2
---
user:
Hello
"""
    default_client = HFHubChatClient.from_prompty(prompty_default_provider)
    assert default_client.model == "meta-llama/Llama-3-8B"
    assert default_client.hf_provider == "hf-inference"


def test_from_prompty_rejects_non_huggingface_configuration() -> None:
    openai_prompty = """---
name: openai-test
model:
  api: chat
  configuration:
    type: openai
    name: gpt-4o
    api_key: sk-test
  parameters:
    temperature: 0.2
---
user:
Hello
"""
    with pytest.raises(
        ValueError,
        match="Expected Prompty model configuration type to be 'huggingface'",
    ):
        HFHubChatClient.from_prompty(openai_prompty)


def test_model_validate_does_not_mutate_input_dict_and_accepts_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)
    raw = {"model": "meta-llama/Llama-3-8B", "token": "hf_keep_raw"}

    client = HFHubChatClient.model_validate(raw)

    assert raw == {"model": "meta-llama/Llama-3-8B", "token": "hf_keep_raw"}
    assert HFHubChatClient.model_validate(client) is client
