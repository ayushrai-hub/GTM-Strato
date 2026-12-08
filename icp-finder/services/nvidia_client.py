"""Centralized NVIDIA Build API client for all AI operations."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, TypeVar

import requests
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

DEFAULT_API_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-bolt-e4b"


class NVIDIAClientError(Exception):
    """Base exception for NVIDIA API client errors."""


class NVIDIAConfigurationError(NVIDIAClientError):
    """Raised when required credentials or model configurations are missing."""


class NVIDIAAuthError(NVIDIAClientError):
    """Raised when authentication fails (HTTP 401/403)."""


class NVIDIAModelNotFoundError(NVIDIAClientError):
    """Raised when the specified model is not found or unavailable (HTTP 404)."""


class NVIDIARateLimitError(NVIDIAClientError):
    """Raised when the API rate limit is exceeded (HTTP 429)."""


class NVIDIAServerError(NVIDIAClientError):
    """Raised when NVIDIA API encounters a server error (HTTP 500, 502, 503, 504)."""


class NVIDIATimeoutError(NVIDIAClientError):
    """Raised when a request to NVIDIA API times out."""


class NVIDIAValidationError(NVIDIAClientError):
    """Raised when the response cannot be parsed or validated against the expected schema."""


def sanitize_message(message: str, api_key: str | None = None) -> str:
    """Sanitize error messages to ensure API keys are never leaked in logs or errors."""
    sanitized = str(message)
    if api_key:
        sanitized = sanitized.replace(api_key, "[redacted]")
    # Also redact any potential nvapi- tokens
    sanitized = re.sub(r"nvapi-[A-Za-z0-9_\-]+", "[redacted]", sanitized)
    sanitized = re.sub(r"Bearer\s+[A-Za-z0-9_\-]+", "Bearer [redacted]", sanitized)
    return sanitized


def get_configured_credentials() -> tuple[str, str, str]:
    """Retrieve the API key, model, and base URL from environment or defaults."""
    api_key = os.getenv("NVIDIA_API_KEY", "").strip()
    model = os.getenv("NVIDIA_MODEL", "").strip() or DEFAULT_MODEL
    base_url = os.getenv("NVIDIA_BASE_URL", "").strip() or DEFAULT_API_URL
    return api_key, model, base_url.rstrip("/")


def list_available_models(api_key: str | None = None, base_url: str | None = None) -> list[str]:
    """Query the NVIDIA models endpoint to list available models."""
    key = api_key or os.getenv("NVIDIA_API_KEY", "").strip()
    url = (base_url or os.getenv("NVIDIA_BASE_URL", "").strip() or DEFAULT_API_URL).rstrip("/")
    if not key:
        raise NVIDIAConfigurationError("NVIDIA_API_KEY is missing. Set it in .env before querying models.")

    endpoint = f"{url}/models"
    try:
        response = requests.get(
            endpoint,
            headers={"Authorization": f"Bearer {key}", "Accept": "application/json"},
            timeout=30,
        )
    except requests.Timeout as exc:
        raise NVIDIATimeoutError("Request to list NVIDIA models timed out.") from exc
    except requests.RequestException as exc:
        raise NVIDIAClientError(f"Network error querying models endpoint: {sanitize_message(str(exc), key)}") from exc

    if response.status_code in (401, 403):
        raise NVIDIAAuthError(
            f"Authentication failed ({response.status_code}) while listing models: "
            f"{sanitize_message(response.text, key)[:200]}"
        )
    if response.status_code >= 500:
        raise NVIDIAServerError(f"NVIDIA server error ({response.status_code}) while listing models.")
    if response.status_code != 200:
        raise NVIDIAClientError(
            f"Failed to list models ({response.status_code}): {sanitize_message(response.text, key)[:200]}"
        )

    try:
        data = response.json()
        models = [item["id"] for item in data.get("data", []) if "id" in item]
        return sorted(models)
    except Exception as exc:
        raise NVIDIAClientError(f"Failed to parse models response: {exc}") from exc


def validate_model_availability(model: str, api_key: str | None = None) -> None:
    """Validate that the configured model is available without substituting another model."""
    try:
        available = list_available_models(api_key=api_key)
    except Exception as exc:
        logger.warning("Could not query NVIDIA models endpoint to verify availability: %s", exc)
        return

    if available and model not in available:
        raise NVIDIAModelNotFoundError(
            f"The configured model '{model}' is not available on NVIDIA Build API. "
            f"Please set a valid model ID in NVIDIA_MODEL. Available models include: {', '.join(available[:5])}..."
        )


def generate_response(
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    timeout: float = 120.0,
    response_format: dict[str, Any] | None = None,
    max_retries: int = 3,
) -> str:
    """Send a chat completion request to the NVIDIA Build API with retries for transient errors."""
    api_key, default_model, base_url = get_configured_credentials()
    target_model = model or default_model

    if not api_key:
        raise NVIDIAConfigurationError("NVIDIA_API_KEY is missing. Set it in .env before running an analysis.")
    if not target_model:
        raise NVIDIAConfigurationError("NVIDIA_MODEL is missing. Set it in .env or use the default model.")

    endpoint = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    payload: dict[str, Any] = {
        "model": target_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format is not None:
        payload["response_format"] = response_format

    attempt = 0
    backoff = 1.0

    while True:
        attempt += 1
        try:
            response = requests.post(endpoint, headers=headers, json=payload, timeout=timeout)
        except requests.Timeout as exc:
            if attempt < max_retries:
                logger.warning(
                    "NVIDIA request timed out after %.1fs (attempt %d/%d). Retrying in %.1fs...",
                    timeout,
                    attempt,
                    max_retries,
                    backoff,
                )
                time.sleep(backoff)
                backoff *= 2
                continue
            raise NVIDIATimeoutError(
                f"NVIDIA API request timed out after {timeout} seconds. The model may be overloaded."
            ) from exc
        except (requests.ConnectionError, requests.RequestException) as exc:
            if attempt < max_retries:
                logger.warning(
                    "Network error connecting to NVIDIA API (attempt %d/%d). Retrying in %.1fs...",
                    attempt,
                    max_retries,
                    backoff,
                )
                time.sleep(backoff)
                backoff *= 2
                continue
            raise NVIDIAClientError(
                f"Failed to connect to NVIDIA API: {sanitize_message(str(exc), api_key)}"
            ) from exc

        # Handle HTTP status codes
        status_code = response.status_code
        if status_code == 200:
            break

        error_text = sanitize_message(response.text, api_key)

        # 401 / 403: Authentication errors — do NOT retry blindly
        if status_code in (401, 403):
            raise NVIDIAAuthError(
                f"NVIDIA API authentication failed ({status_code}): Invalid or unauthorized API key. "
                "Check your NVIDIA_API_KEY."
            )

        # 404: Model not found or endpoint missing — do NOT retry blindly
        if status_code == 404:
            raise NVIDIAModelNotFoundError(
                f"NVIDIA API model '{target_model}' was not found (404). "
                f"Verify NVIDIA_MODEL in .env. Detail: {error_text[:200]}"
            )

        # 400: Bad request — could be unsupported response_format, try dropping response_format
        if status_code == 400:
            if response_format is not None and "response_format" in payload:
                logger.info("Retrying request without response_format after 400 error...")
                payload.pop("response_format", None)
                continue
            raise NVIDIAClientError(f"NVIDIA API rejected request (400): {error_text[:300]}")

        # 429: Rate limit — retry with backoff
        if status_code == 429:
            if attempt < max_retries:
                logger.warning(
                    "NVIDIA API rate limit hit (429, attempt %d/%d). Waiting %.1fs...",
                    attempt,
                    max_retries,
                    backoff,
                )
                time.sleep(backoff)
                backoff *= 2
                continue
            raise NVIDIARateLimitError(
                "NVIDIA API rate limit exceeded. Please wait a moment and try again."
            )

        # 500, 502, 503, 504: Server errors — retry with backoff
        if status_code in (500, 502, 503, 504):
            if attempt < max_retries:
                logger.warning(
                    "NVIDIA API server error (%d, attempt %d/%d). Retrying in %.1fs...",
                    status_code,
                    attempt,
                    max_retries,
                    backoff,
                )
                time.sleep(backoff)
                backoff *= 2
                continue
            raise NVIDIAServerError(
                f"NVIDIA API server error ({status_code}). Detail: {error_text[:200]}"
            )

        # Any other unexpected status code
        raise NVIDIAClientError(
            f"NVIDIA API returned unexpected status code {status_code}: {error_text[:300]}"
        )

    try:
        data = response.json()
    except Exception as exc:
        raise NVIDIAClientError("NVIDIA API returned a non-JSON response body.") from exc

    choices = data.get("choices")
    if not choices or not isinstance(choices, list):
        raise NVIDIAClientError("NVIDIA API response does not contain choices.")

    message_obj = choices[0].get("message", {})
    content = message_obj.get("content")

    # If content is empty but reasoning is present, or if content is whitespace
    if not content or not str(content).strip():
        # Check if content is inside another field
        reasoning = message_obj.get("reasoning_content")
        if reasoning and str(reasoning).strip():
            logger.warning("NVIDIA model generated reasoning tokens but empty content.")
            content = reasoning
        else:
            raise NVIDIAClientError("NVIDIA API returned an empty response.")

    return str(content)


def extract_json_from_text(raw_text: str) -> Any:
    """Safely extract and parse JSON from raw text, handling markdown fences and surrounding commentary."""
    text = raw_text.strip()

    # 1. Try parsing full text directly
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. Extract from markdown code blocks ```json ... ``` or ``` ... ```
    code_block_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if code_block_match:
        try:
            return json.loads(code_block_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    # 3. Locate the outermost JSON object: first '{' to last '}'
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        candidate = text[first_brace : last_brace + 1].strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # 4. Locate the outermost JSON array: first '[' to last ']'
    first_bracket = text.find("[")
    last_bracket = text.rfind("]")
    if first_bracket != -1 and last_bracket != -1 and last_bracket > first_bracket:
        candidate = text[first_bracket : last_bracket + 1].strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    raise NVIDIAValidationError(
        f"Could not extract valid JSON from the model response. Raw output preview: {text[:250]}..."
    )


def model_to_example_dict(cls: type[BaseModel]) -> dict[str, Any]:
    """Recursively generate an example JSON-compatible dictionary skeleton from a Pydantic model."""
    from enum import Enum

    example: dict[str, Any] = {}
    for name, field in cls.model_fields.items():
        if field.exclude:
            continue
        annotation = field.annotation
        origin = getattr(annotation, "__origin__", None)
        args = getattr(annotation, "__args__", ())

        if origin is list:
            item_type = args[0] if args else str
            if isinstance(item_type, type) and issubclass(item_type, BaseModel):
                example[name] = [model_to_example_dict(item_type)]
            elif isinstance(item_type, type) and issubclass(item_type, Enum):
                example[name] = [item_type._member_names_[0]]
            else:
                example[name] = ["string"]
        elif isinstance(annotation, type) and issubclass(annotation, BaseModel):
            example[name] = model_to_example_dict(annotation)
        elif isinstance(annotation, type) and issubclass(annotation, Enum):
            example[name] = annotation._member_names_[0]
        elif annotation is int:
            example[name] = 0
        elif annotation is float:
            example[name] = 0.0
        elif annotation is bool:
            example[name] = True
        else:
            example[name] = "string"
    return example


def repair_data_against_schema(data: Any, schema: type[Any]) -> Any:
    """Repair common small LLM anomalies such as leading colons in keys (': ' -> key)."""
    if not isinstance(schema, type) or not issubclass(schema, BaseModel):
        return data

    if not isinstance(data, dict):
        return data

    fields = schema.model_fields
    missing_required = [name for name, f in fields.items() if f.is_required() and name not in data]

    repaired: dict[str, Any] = {}
    for k, v in data.items():
        clean_k = str(k).strip().lstrip(":").strip()
        if not clean_k and missing_required:
            final_k = missing_required.pop(0)
        else:
            final_k = clean_k or str(k)

        if final_k in fields:
            field_type = fields[final_k].annotation
            origin = getattr(field_type, "__origin__", None)
            args = getattr(field_type, "__args__", ())

            if isinstance(v, dict) and isinstance(field_type, type) and issubclass(field_type, BaseModel):
                repaired[final_k] = repair_data_against_schema(v, field_type)
            elif (
                isinstance(v, list)
                and origin is list
                and args
                and isinstance(args[0], type)
                and issubclass(args[0], BaseModel)
            ):
                repaired[final_k] = [repair_data_against_schema(item, args[0]) for item in v]
            else:
                repaired[final_k] = v
        else:
            repaired[final_k] = v
    return repaired


def generate_structured(
    schema: type[T],
    instructions: str,
    user_input: str,
    model: str | None = None,
    max_tokens: int = 4096,
    temperature: float = 0.2,
    max_attempts: int = 2,
) -> T:
    """Generate structured output validated against a Pydantic schema using NVIDIA Build API."""
    try:
        example_structure = json.dumps(model_to_example_dict(schema), indent=2)
        structure_hint = f"REQUIRED_OUTPUT_JSON_STRUCTURE:\n{example_structure}"
    except Exception:
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        structure_hint = f"JSON_SCHEMA:\n{schema_json}"

    system_prompt = (
        f"{instructions.strip()}\n\n"
        "CRITICAL REQUIREMENTS:\n"
        "1. You must respond strictly with a valid JSON object matching the requested structure.\n"
        "2. Do not include markdown codeblocks, explanations, greetings, or commentary.\n"
        "3. Ensure all keys in the structure are present with non-empty values.\n\n"
        f"{structure_hint}"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input},
    ]

    last_error: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            # We attempt with response_format first
            raw_response = generate_response(
                messages=messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            parsed_data = extract_json_from_text(raw_response)
            parsed_data = repair_data_against_schema(parsed_data, schema)
            validated = schema.model_validate(parsed_data)
            return validated
        except (NVIDIAAuthError, NVIDIAModelNotFoundError, NVIDIAConfigurationError):
            # Do not retry auth/config/missing-model errors
            raise
        except (NVIDIAValidationError, ValidationError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            logger.warning(
                "Structured generation validation failed on attempt %d/%d: %s",
                attempt,
                max_attempts,
                exc,
            )
            if attempt < max_attempts:
                # Add corrective guidance to messages for next attempt
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous response could not be validated against the schema. "
                            f"Error details: {str(exc)[:300]}. "
                            "Please correct the errors and output ONLY valid JSON adhering to the schema."
                        ),
                    }
                )

    raise NVIDIAValidationError(
        f"Failed to generate structured data matching {schema.__name__}: {last_error}"
    ) from last_error
