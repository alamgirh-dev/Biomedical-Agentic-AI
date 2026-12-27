"""Tests for the local Ollama HTTP client."""

import json
from unittest.mock import MagicMock, patch

from clinical_text_ehr_agent.ollama_client import OllamaClient


def configure_successful_response(urlopen_mock: MagicMock) -> None:
    """Configure a successful mocked Ollama HTTP response."""

    response_body = {
        "done": True,
        "response": "Generated clinical summary.",
    }

    (urlopen_mock.return_value.__enter__.return_value.read.return_value) = json.dumps(
        response_body
    ).encode("utf-8")


@patch("clinical_text_ehr_agent.ollama_client.urlopen")
def test_generate_includes_explicit_options_in_request(
    urlopen_mock: MagicMock,
) -> None:
    """Forward generation options to the Ollama API request."""

    configure_successful_response(urlopen_mock)

    client = OllamaClient()

    options = {
        "temperature": 0.0,
        "seed": 42,
    }

    result = client.generate(
        model="qwen2.5:3b",
        prompt="Summarize the extracted clinical facts.",
        system="Preserve all documented clinical facts.",
        options=options,
    )

    request = urlopen_mock.call_args.args[0]

    payload = json.loads(request.data.decode("utf-8"))

    assert result == "Generated clinical summary."
    assert payload["model"] == "qwen2.5:3b"
    assert payload["stream"] is False
    assert payload["system"] == ("Preserve all documented clinical facts.")
    assert payload["options"] == options


@patch("clinical_text_ehr_agent.ollama_client.urlopen")
def test_generate_omits_options_when_not_provided(
    urlopen_mock: MagicMock,
) -> None:
    """Preserve existing behavior when generation options are omitted."""

    configure_successful_response(urlopen_mock)

    client = OllamaClient()

    result = client.generate(
        model="qwen2.5:3b",
        prompt="Extract source facts.",
    )

    request = urlopen_mock.call_args.args[0]

    payload = json.loads(request.data.decode("utf-8"))

    assert result == "Generated clinical summary."
    assert payload["model"] == "qwen2.5:3b"
    assert payload["stream"] is False
    assert "options" not in payload
    assert "system" not in payload
