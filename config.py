from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import os

from dotenv import load_dotenv


@dataclass
class AppConfig:
    genai_endpoint: str
    genai_api_key: str
    genai_model: Optional[str]
    genai_api_version: Optional[str]
    input_dir: Path
    output_dir: Path
    request_timeout: int = 60
    temperature: float = 0.2
    max_retries: int = 3
    verify_tls: bool = True
    api_key_header: str = "api-key"
    api_key_prefix: str = ""
    prompt_chunk_chars: int = 12000


class ConfigError(Exception):
    """Raised when required configuration is missing or invalid."""


def load_app_config(env_path: Optional[Path] = None) -> AppConfig:
    """Load configuration from the environment and validate required fields."""
    if env_path is not None:
        load_dotenv(env_path, override=True)
    else:
        load_dotenv(override=True)

    genai_endpoint = _first_non_empty("GENAIHUB_LLM_API_URL", "GENAI_HUB_ENDPOINT")
    if not genai_endpoint:
        raise ConfigError("Missing GenAI Hub endpoint configuration")

    genai_api_key = _first_non_empty(
        "GENAIHUB_LLM_API_KEY",
        "GENAI_HUB_API_KEY",
        "OPENAI_SDK_API_KEY",
        "AZURE_OPENAI_API_KEY",
    )
    if not genai_api_key:
        raise ConfigError("Missing GenAI Hub API key configuration")

    genai_model = _first_non_empty(
        "GENAI_HUB_MODEL",
        "AZURE_OPENAI_CHAT_DEPLOYMENT",
        "OPENAI_SDK_CHAT_DEPLOYMENT",
    )
    if genai_model:
        genai_model = genai_model.strip()

    genai_api_version = _first_non_empty(
        "GENAIHUB_LLM_API_VERSION",
        "GENAI_HUB_API_VERSION",
        "OPENAI_SDK_API_VERSION",
        "AZURE_OPENAI_API_VERSION",
    )
    if genai_api_version:
        genai_api_version = genai_api_version.strip()
    request_timeout = _to_int(
        _first_non_empty("GENAI_HUB_TIMEOUT", "GENAIHUB_TIMEOUT"),
        default=60,
    )
    temperature = _to_float(
        _first_non_empty("GENAI_HUB_TEMPERATURE", "GENAIHUB_TEMPERATURE"),
        default=0.2,
    )
    max_retries = _to_int(
        _first_non_empty("GENAI_HUB_MAX_RETRIES", "GENAIHUB_MAX_RETRIES"),
        default=3,
    )

    prompt_chunk_chars = _to_int(
        _first_non_empty("GENAI_PROMPT_CHARS_PER_CHUNK", "GENAIHUB_PROMPT_CHUNK_SIZE", "GENAI_HUB_PROMPT_CHUNK_SIZE"),
        default=12000,
    )

    raw_input_dir = _first_non_empty("INPUT_DIRECTORY", "SOURCE_PDF_DIR")
    if not raw_input_dir:
        raise ConfigError("Missing input directory configuration")
    input_dir = Path(_cleanup_path(raw_input_dir))

    raw_output_dir = _first_non_empty(
        "OUTPUT_DIRECTORY",
        "STRUCTURED_OUTPUT_DIRECTORY",
    )
    if raw_output_dir:
        output_dir = Path(_cleanup_path(raw_output_dir))
    else:
        output_dir = input_dir.parent / "structured_output"

    if not input_dir.exists() or not input_dir.is_dir():
        raise ConfigError(
            f"Input directory does not exist or is not a directory: {input_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    verify_tls = _to_bool(
        _first_non_empty("GENAIHUB_VERIFY_TLS", "GENAI_HUB_VERIFY_TLS"),
        default=True,
    )

    default_header = "api-key" if os.getenv("GENAIHUB_LLM_API_URL") else "Authorization"
    default_prefix = "" if default_header == "api-key" else "Bearer "
    api_key_header = (
        os.getenv("GENAI_HUB_AUTH_HEADER", default_header).strip() or default_header
    )
    api_key_prefix = os.getenv("GENAI_HUB_AUTH_PREFIX", default_prefix)

    return AppConfig(
        genai_endpoint=genai_endpoint.strip(),
        genai_api_key=genai_api_key.strip(),
        genai_model=genai_model if genai_model else None,
        genai_api_version=genai_api_version if genai_api_version else None,
        input_dir=input_dir,
        output_dir=output_dir,
        request_timeout=request_timeout,
        temperature=temperature,
        max_retries=max_retries,
        verify_tls=verify_tls,
        api_key_header=api_key_header,
        api_key_prefix=api_key_prefix,
        prompt_chunk_chars=prompt_chunk_chars,
    )


def _first_non_empty(*keys: str) -> Optional[str]:
    for key in keys:
        value = os.getenv(key)
        if value is not None and value.strip() != "":
            return value
    return None


def _cleanup_path(raw_value: str) -> str:
    value = raw_value.strip().strip("\"").strip("'")
    return value


def _to_int(value: Optional[str], *, default: int) -> int:
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ConfigError(f"Invalid integer configuration value: {value}") from exc


def _to_float(value: Optional[str], *, default: float) -> float:
    if value is None or value.strip() == "":
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ConfigError(f"Invalid float configuration value: {value}") from exc


def _to_bool(value: Optional[str], *, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}
