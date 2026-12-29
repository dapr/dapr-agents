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

"""OpenAIAudioClient passes any model name on to the OpenAI SDK."""

from unittest.mock import MagicMock

import pytest

from dapr_agents.llm.openai import OpenAIAudioClient

AUDIO = b"audio"


@pytest.fixture
def sdk_client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    sdk_client = MagicMock()
    monkeypatch.setattr(OpenAIAudioClient, "get_client", lambda self: sdk_client)
    return sdk_client


def test_speech_model_and_voice_are_sent(sdk_client: MagicMock) -> None:
    OpenAIAudioClient().create_speech(
        {"input": "Hello", "model": "my-speech-model", "voice": "my-voice"}
    )

    request = sdk_client.with_streaming_response.audio.speech.create.call_args.kwargs
    assert request["model"] == "my-speech-model"
    assert request["voice"] == "my-voice"


def test_transcription_model_is_sent(sdk_client: MagicMock) -> None:
    OpenAIAudioClient().create_transcription({"file": AUDIO, "model": "gpt-transcribe"})

    request = sdk_client.audio.transcriptions.create.call_args.kwargs
    assert request["model"] == "gpt-transcribe"


def test_translation_model_is_sent(sdk_client: MagicMock) -> None:
    OpenAIAudioClient().create_translation(
        {"file": AUDIO, "model": "my-translation-model"}
    )

    request = sdk_client.audio.translations.create.call_args.kwargs
    assert request["model"] == "my-translation-model"
