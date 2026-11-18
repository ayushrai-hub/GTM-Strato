"""Real integration tests communicating with the live NVIDIA Build API.

Requires NVIDIA_API_KEY in the environment.
"""

from __future__ import annotations

import os
import pytest
from pydantic import BaseModel

from services.nvidia_client import (
    DEFAULT_MODEL,
    NVIDIAAuthError,
    NVIDIAModelNotFoundError,
    generate_response,
    generate_structured,
    list_available_models,
)


class PingResponse(BaseModel):
    status: str
    message: str


@pytest.fixture(autouse=True)
def check_api_key():
    if not os.getenv("NVIDIA_API_KEY"):
        pytest.skip("NVIDIA_API_KEY is not set in environment; skipping live integration tests.")


def test_live_models_endpoint():
    """Verify live connection to NVIDIA models endpoint."""
    models = list_available_models()
    assert len(models) > 0
    assert any("nemotron" in m or "mistral" in m for m in models)


def test_live_chat_completion():
    """Verify live chat completion with NVIDIA Build API."""
    messages = [
        {"role": "system", "content": "You are a concise assistant. Respond strictly with 'PONG'."},
        {"role": "user", "content": "PING"},
    ]
    response = generate_response(messages, max_tokens=20)
    assert response is not None
    assert len(response.strip()) > 0
    assert "PONG" in response.upper()


def test_live_structured_generation():
    """Verify structured output parsing with live NVIDIA inference."""
    schema = PingResponse
    instructions = "You are a JSON service. Output valid JSON matching the schema."
    user_input = "Set status to 'healthy' and message to 'All systems operational'."

    result = generate_structured(
        schema=schema,
        instructions=instructions,
        user_input=user_input,
        max_tokens=100,
        temperature=0.1,
    )
    assert isinstance(result, PingResponse)
    assert result.status.lower() == "healthy"
    assert len(result.message) > 0


def test_live_invalid_api_key_raises_auth_error(monkeypatch):
    """Verify invalid API key returns HTTP 401/403 and raises NVIDIAAuthError."""
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-invalid-key-test-999999999")
    with pytest.raises(NVIDIAAuthError):
        generate_response([{"role": "user", "content": "hello"}], max_retries=1)


def test_live_invalid_model_raises_not_found():
    """Verify non-existent model ID raises NVIDIAModelNotFoundError."""
    with pytest.raises(NVIDIAModelNotFoundError):
        generate_response(
            [{"role": "user", "content": "hello"}],
            model="nonexistent-vendor/completely-fake-model-id-99",
            max_retries=1,
        )
