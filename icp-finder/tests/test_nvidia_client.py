"""Unit tests for NVIDIA Build API client with mocked responses."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
import requests
from pydantic import BaseModel

from services.nvidia_client import (
    DEFAULT_MODEL,
    NVIDIAAuthError,
    NVIDIAClientError,
    NVIDIAConfigurationError,
    NVIDIAModelNotFoundError,
    NVIDIARateLimitError,
    NVIDIAServerError,
    NVIDIATimeoutError,
    NVIDIAValidationError,
    extract_json_from_text,
    generate_response,
    generate_structured,
    get_configured_credentials,
    list_available_models,
    sanitize_message,
    validate_model_availability,
)


class DummySchema(BaseModel):
    name: str
    score: int


def test_sanitize_message_redacts_keys():
    secret = "nvapi-1234567890abcdef"
    msg = f"Failed to connect using key {secret} and Bearer {secret}"
    sanitized = sanitize_message(msg, secret)
    assert secret not in sanitized
    assert "[redacted]" in sanitized


def test_get_configured_credentials_defaults(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("NVIDIA_MODEL", raising=False)
    monkeypatch.delenv("NVIDIA_BASE_URL", raising=False)

    api_key, model, base_url = get_configured_credentials()
    assert api_key == ""
    assert model == DEFAULT_MODEL
    assert base_url == "https://integrate.api.nvidia.com/v1"


def test_missing_api_key_raises_error(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "")
    with pytest.raises(NVIDIAConfigurationError, match="NVIDIA_API_KEY is missing"):
        generate_response([{"role": "user", "content": "hi"}])


def test_auth_error_401_no_retry(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-testkey")
    mock_resp = MagicMock()
    mock_resp.status_code = 401
    mock_resp.text = '{"error": "Unauthorized"}'

    with patch("requests.post", return_value=mock_resp) as mock_post:
        with pytest.raises(NVIDIAAuthError, match="authentication failed"):
            generate_response([{"role": "user", "content": "hi"}], max_retries=3)
        assert mock_post.call_count == 1


def test_auth_error_403_no_retry(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-testkey")
    mock_resp = MagicMock()
    mock_resp.status_code = 403
    mock_resp.text = '{"error": "Forbidden"}'

    with patch("requests.post", return_value=mock_resp) as mock_post:
        with pytest.raises(NVIDIAAuthError, match="authentication failed"):
            generate_response([{"role": "user", "content": "hi"}], max_retries=3)
        assert mock_post.call_count == 1


def test_model_not_found_404_no_retry(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-testkey")
    mock_resp = MagicMock()
    mock_resp.status_code = 404
    mock_resp.text = '{"error": "Model not found"}'

    with patch("requests.post", return_value=mock_resp) as mock_post:
        with pytest.raises(NVIDIAModelNotFoundError, match="was not found"):
            generate_response([{"role": "user", "content": "hi"}], model="invalid/model", max_retries=3)
        assert mock_post.call_count == 1


def test_rate_limit_429_retries_and_succeeds(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-testkey")
    resp_429 = MagicMock()
    resp_429.status_code = 429
    resp_429.text = "Too Many Requests"

    resp_200 = MagicMock()
    resp_200.status_code = 200
    resp_200.json.return_value = {
        "choices": [{"message": {"content": "Success after backoff"}}]
    }

    with patch("requests.post", side_effect=[resp_429, resp_200]) as mock_post, \
         patch("time.sleep", return_value=None):
        result = generate_response([{"role": "user", "content": "hi"}], max_retries=3)
        assert result == "Success after backoff"
        assert mock_post.call_count == 2


def test_server_error_500_retries_and_succeeds(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-testkey")
    resp_500 = MagicMock()
    resp_500.status_code = 500
    resp_500.text = "Internal Server Error"

    resp_200 = MagicMock()
    resp_200.status_code = 200
    resp_200.json.return_value = {
        "choices": [{"message": {"content": "Recovered"}}]
    }

    with patch("requests.post", side_effect=[resp_500, resp_200]) as mock_post, \
         patch("time.sleep", return_value=None):
        result = generate_response([{"role": "user", "content": "hi"}], max_retries=3)
        assert result == "Recovered"
        assert mock_post.call_count == 2


def test_timeout_exhausts_retries(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-testkey")
    with patch("requests.post", side_effect=requests.Timeout("Timed out")) as mock_post, \
         patch("time.sleep", return_value=None):
        with pytest.raises(NVIDIATimeoutError, match="timed out"):
            generate_response([{"role": "user", "content": "hi"}], timeout=5.0, max_retries=2)
        assert mock_post.call_count == 2


def test_empty_content_raises_error(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-testkey")
    resp_200 = MagicMock()
    resp_200.status_code = 200
    resp_200.json.return_value = {"choices": [{"message": {"content": ""}}]}

    with patch("requests.post", return_value=resp_200):
        with pytest.raises(NVIDIAClientError, match="empty response"):
            generate_response([{"role": "user", "content": "hi"}])


def test_extract_json_variants():
    # Direct JSON
    assert extract_json_from_text('{"name": "test", "score": 10}') == {"name": "test", "score": 10}

    # Markdown fence
    markdown = "Here is the result:\n```json\n{\"name\": \"fenced\", \"score\": 20}\n```\nHope it helps!"
    assert extract_json_from_text(markdown) == {"name": "fenced", "score": 20}

    # Raw block fence
    raw_fence = "```\n{\"name\": \"raw_fence\", \"score\": 30}\n```"
    assert extract_json_from_text(raw_fence) == {"name": "raw_fence", "score": 30}

    # Embedded braces
    embedded = "Analysis complete. {\"name\": \"embedded\", \"score\": 40} is the output."
    assert extract_json_from_text(embedded) == {"name": "embedded", "score": 40}

    # JSON Array
    array = "[{\"name\": \"item1\", \"score\": 1}]"
    assert extract_json_from_text(array) == [{"name": "item1", "score": 1}]

    # Invalid
    with pytest.raises(NVIDIAValidationError):
        extract_json_from_text("This text has no JSON content at all.")


def test_generate_structured_success(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-testkey")
    resp_200 = MagicMock()
    resp_200.status_code = 200
    resp_200.json.return_value = {
        "choices": [{"message": {"content": '{"name": "test_org", "score": 95}'}}]
    }

    with patch("requests.post", return_value=resp_200):
        obj = generate_structured(DummySchema, "Instructions", "Analyze this")
        assert isinstance(obj, DummySchema)
        assert obj.name == "test_org"
        assert obj.score == 95


def test_list_models_and_validation(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-testkey")
    resp_200 = MagicMock()
    resp_200.status_code = 200
    resp_200.json.return_value = {
        "data": [{"id": "nvidia/nemotron-3.5-bolt-e4b"}, {"id": "mistralai/mistral-large-4-1t-a52b"}]
    }

    with patch("requests.get", return_value=resp_200):
        models = list_available_models()
        assert "nvidia/nemotron-3.5-bolt-e4b" in models
        # Should not raise
        validate_model_availability("nvidia/nemotron-3.5-bolt-e4b")

        # Non-existent model must raise
        with pytest.raises(NVIDIAModelNotFoundError, match="is not available"):
            validate_model_availability("nonexistent/custom-model")
