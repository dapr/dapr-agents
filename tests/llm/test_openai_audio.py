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

"""OpenAIAudioClient uses the audio endpoints, and Chat Completions where OpenAI has none."""

import base64
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dapr_agents.llm.openai import OpenAIAudioClient

AUDIO = b"audio"


@pytest.fixture
def sdk_client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    sdk_client = MagicMock()
    monkeypatch.setattr(OpenAIAudioClient, "get_client", lambda self: sdk_client)
    return sdk_client


def answer_in_chat(
    sdk_client: MagicMock,
    content: str = "",
    transcript: str = "",
    refusal: str | None = None,
    finish_reason: str = "stop",
) -> None:
    audio = SimpleNamespace(
        data=base64.b64encode(AUDIO).decode(), transcript=transcript
    )
    message = SimpleNamespace(content=content, audio=audio, refusal=refusal)
    sdk_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)]
    )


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


def test_default_speech_model_reads_the_text_in_chat(sdk_client: MagicMock) -> None:
    answer_in_chat(sdk_client, transcript="Hello")

    speech = OpenAIAudioClient().create_speech({"input": "Hello"})

    request = sdk_client.chat.completions.create.call_args.kwargs
    assert speech == AUDIO
    assert request["model"] == "gpt-audio-1.5"
    assert request["audio"] == {"voice": "alloy", "format": "mp3"}
    assert "<text>Hello</text>" in request["messages"][-1]["content"]


def test_chat_speech_is_saved_to_a_file(sdk_client: MagicMock, tmp_path: Path) -> None:
    answer_in_chat(sdk_client, transcript="Hello")
    speech_file = tmp_path / "speech.mp3"

    OpenAIAudioClient().create_speech({"input": "Hello"}, file_name=str(speech_file))

    assert speech_file.read_bytes() == AUDIO


def test_chat_speech_names_the_pcm_format_pcm16(sdk_client: MagicMock) -> None:
    answer_in_chat(sdk_client)

    OpenAIAudioClient().create_speech({"input": "Hello", "response_format": "pcm"})

    request = sdk_client.chat.completions.create.call_args.kwargs
    assert request["audio"]["format"] == "pcm16"


def test_chat_speech_rejects_a_speed(sdk_client: MagicMock) -> None:
    with pytest.raises(ValueError, match="no speed setting"):
        OpenAIAudioClient().create_speech({"input": "Hello", "speed": 1.5})


def test_chat_speech_that_differs_from_the_text_is_logged(
    sdk_client: MagicMock, caplog: pytest.LogCaptureFixture
) -> None:
    answer_in_chat(sdk_client, transcript="Hi, how can I help?")

    with caplog.at_level(logging.WARNING):
        OpenAIAudioClient().create_speech({"input": "Hello"})

    assert "may differ from the text" in caplog.text


def test_chat_speech_that_is_cut_off_raises(sdk_client: MagicMock) -> None:
    answer_in_chat(sdk_client, transcript="Hel", finish_reason="length")

    with pytest.raises(ValueError, match="length"):
        OpenAIAudioClient().create_speech({"input": "Hello"})


def test_chat_speech_without_audio_raises(sdk_client: MagicMock) -> None:
    answer_in_chat(sdk_client, content="Hello")
    message = sdk_client.chat.completions.create.return_value.choices[0].message
    message.audio = None

    with pytest.raises(ValueError, match="gave no full answer"):
        OpenAIAudioClient().create_speech({"input": "Hello"})


def test_long_text_is_read_in_parts(sdk_client: MagicMock) -> None:
    answer_in_chat(sdk_client)

    speech = OpenAIAudioClient().create_speech({"input": "a" * 2 * 4096 + " "})

    assert speech == AUDIO * 2


def test_blank_text_is_not_sent_to_the_chat_model(sdk_client: MagicMock) -> None:
    assert OpenAIAudioClient().create_speech({"input": " "}) == b""
    sdk_client.chat.completions.create.assert_not_called()


def test_default_transcription_model(sdk_client: MagicMock) -> None:
    OpenAIAudioClient().create_transcription({"file": AUDIO})

    request = sdk_client.audio.transcriptions.create.call_args.kwargs
    assert request["model"] == "gpt-transcribe"


def test_default_translation_model_transcribes_first(sdk_client: MagicMock) -> None:
    sdk_client.audio.transcriptions.create.return_value.text = "Hola"
    answer_in_chat(sdk_client, content="Hello")

    translation = OpenAIAudioClient().create_translation(
        {"file": AUDIO, "prompt": "It is a greeting."}
    )

    transcription_request = sdk_client.audio.transcriptions.create.call_args.kwargs
    instructions, text = sdk_client.chat.completions.create.call_args.kwargs["messages"]
    assert translation.text == "Hello"
    assert transcription_request["model"] == "gpt-transcribe"
    assert "It is a greeting." in instructions["content"]
    assert text["content"] == "<text>Hola</text>"


def test_translation_model_can_be_changed(sdk_client: MagicMock) -> None:
    sdk_client.audio.transcriptions.create.return_value.text = "Hola"
    answer_in_chat(sdk_client, content="Hello")

    OpenAIAudioClient(translation_model="my-model").create_translation({"file": AUDIO})

    request = sdk_client.chat.completions.create.call_args.kwargs
    assert request["model"] == "my-model"


def test_two_step_translation_returns_plain_text(sdk_client: MagicMock) -> None:
    sdk_client.audio.transcriptions.create.return_value.text = "Hola"
    answer_in_chat(sdk_client, content="Hello")

    translation = OpenAIAudioClient().create_translation(
        {"file": AUDIO, "response_format": "text"}
    )

    assert translation == "Hello"


def test_silent_audio_has_an_empty_translation(sdk_client: MagicMock) -> None:
    sdk_client.audio.transcriptions.create.return_value.text = ""

    translation = OpenAIAudioClient().create_translation({"file": AUDIO})

    assert translation.text == ""
    sdk_client.chat.completions.create.assert_not_called()


def test_refused_translation_raises(sdk_client: MagicMock) -> None:
    sdk_client.audio.transcriptions.create.return_value.text = "Hola"
    answer_in_chat(sdk_client, content="", refusal="I can't help with that.")

    with pytest.raises(ValueError, match="can't help"):
        OpenAIAudioClient().create_translation({"file": AUDIO})


def test_two_step_translation_rejects_subtitles(sdk_client: MagicMock) -> None:
    with pytest.raises(ValueError, match="srt"):
        OpenAIAudioClient().create_translation(
            {"file": AUDIO, "response_format": "srt"}
        )


def test_azure_deployment_keeps_the_audio_endpoints(sdk_client: MagicMock) -> None:
    client = OpenAIAudioClient(azure_deployment="my-deployment")

    client.create_speech({"input": "Hello"})
    client.create_translation({"file": AUDIO})

    sdk_client.with_streaming_response.audio.speech.create.assert_called_once()
    sdk_client.audio.translations.create.assert_called_once()
