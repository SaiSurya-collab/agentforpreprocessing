from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

try:
    import httpx
except ImportError:  # pragma: no cover - optional dependency
    httpx = None  # type: ignore[assignment]

import requests

try:
    from openai import AzureOpenAI
except ImportError:  # pragma: no cover - optional dependency
    AzureOpenAI = None  # type: ignore[assignment]

try:
    from semantic_kernel import Kernel
    from semantic_kernel.connectors.ai.open_ai import AzureChatCompletion
except ImportError:  # pragma: no cover - optional dependency
    Kernel = None  # type: ignore[assignment]
    AzureChatCompletion = None  # type: ignore[assignment]

import asyncio

logger = logging.getLogger(__name__)


class GenAIHubError(Exception):
    """Raised when the GenAI Hub API response is invalid or fails."""


class GenAIHubClient:
    def __init__(
        self,
        *,
        endpoint: str,
        api_key: str,
        model: Optional[str],
        api_version: Optional[str],
        temperature: float,
        timeout: int,
        max_retries: int = 3,
        verify_tls: bool = True,
        api_key_header: str = "api-key",
        api_key_prefix: str = "",
    ) -> None:
        self.endpoint = endpoint
        self.api_key = api_key
        self.model = model.strip() if model else None
        self.api_version = api_version.strip() if api_version else None
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.verify_tls = verify_tls
        self.api_key_header = api_key_header
        self.api_key_prefix = api_key_prefix or ""
        self._parsed_endpoint = urlparse(self.endpoint)
        if self.model is None:
            self.model = self._infer_model_from_endpoint()
        if self.api_version is None:
            self.api_version = self._infer_api_version()
        self._prefixed_api_key = f"{self.api_key_prefix}{self.api_key}"
        self._http_client: Any = None
        self._semantic_kernel, self._semantic_service_id = self._maybe_build_semantic_kernel()
        self._azure_client = self._maybe_build_azure_client()

    def generate(self, prompt: str) -> Dict[str, Any]:
        """Send the prompt to GenAI Hub/Azure OpenAI and parse the JSON response."""
        payload = self._build_payload(prompt)
        headers = self._build_headers()
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                content, meta = self._dispatch_request(payload, headers)
                structured_text = self._coerce_json_string(content)
                logger.info(
                    "LLM request attempt %s/%s succeeded via %s (status=%s)",
                    attempt,
                    self.max_retries,
                    meta.get("transport", "unknown"),
                    meta.get("status_code", "n/a"),
                )
                return json.loads(structured_text)
            except (GenAIHubError, requests.RequestException, ValueError) as exc:
                last_error = exc
                logger.warning(
                    "LLM request attempt %s/%s failed: %s",
                    attempt,
                    self.max_retries,
                    exc,
                )
        raise GenAIHubError(f"Failed to obtain response from GenAI Hub: {last_error}")

    def _build_payload(self, prompt: str) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a documentation analyst who rewrites source content into a clean, step-by-step knowledge article that is ready for Retrieval Augmented Generation (RAG). "
                        "Maintain factual accuracy while improving readability, structure, and instructional clarity."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
        }
        if self.model:
            payload["model"] = self.model
        return payload

    def _compose_semantic_kernel_prompt(self, payload: Dict[str, Any]) -> str:
        messages = payload.get("messages", [])
        lines: list[str] = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    def _dispatch_request(self, payload: Dict[str, Any], headers: Dict[str, str]) -> tuple[str, Dict[str, Any]]:
        if self._semantic_kernel is not None:
            try:
                return self._invoke_semantic_kernel(payload)
            except GenAIHubError as exc:
                logger.warning(
                    "Semantic Kernel invocation failed; falling back to Azure client: %s",
                    exc,
                )
                self._semantic_kernel = None
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(
                    "Semantic Kernel invocation raised unexpected error; fallback to Azure client: %s",
                    exc,
                )
                self._semantic_kernel = None
        if self._azure_client is not None:
            try:
                return self._invoke_azure(payload)
            except GenAIHubError as exc:
                logger.warning(
                    "Azure OpenAI invocation failed; falling back to HTTP client: %s",
                    exc,
                )
                self._cleanup_azure_client()
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(
                    "Azure OpenAI invocation raised unexpected error; fallback to HTTP: %s",
                    exc,
                )
                self._cleanup_azure_client()
        return self._invoke_http(payload, headers)

    def _build_headers(self) -> Dict[str, str]:
        return {
            self.api_key_header: self._prefixed_api_key,
            "Content-Type": "application/json",
        }

    def _invoke_semantic_kernel(self, payload: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
        if self._semantic_kernel is None:
            raise GenAIHubError("Semantic Kernel is not configured")
        prompt_text = self._compose_semantic_kernel_prompt(payload)

        async def _run() -> str:
            response = await self._semantic_kernel.invoke_prompt(
                prompt_text,
                service_id=self._semantic_service_id,
                temperature=self.temperature,
            )
            return str(response)

        try:
            content = asyncio.run(_run())
        except Exception as exc:  # pragma: no cover - network call
            raise GenAIHubError(f"Semantic Kernel request failed: {exc}") from exc
        meta = {"transport": "semantic_kernel", "status_code": 200}
        return content, meta

    def _invoke_azure(self, payload: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
        if self._azure_client is None:
            raise GenAIHubError("Azure OpenAI client is not configured")
        if not self.model:
            raise GenAIHubError("Azure OpenAI deployment/model is not configured")
        try:
            completion = self._azure_client.chat.completions.create(
                model=self.model,
                messages=payload["messages"],
                temperature=self.temperature,
            )
        except Exception as exc:  # pragma: no cover - network call
            raise GenAIHubError(f"Azure OpenAI request failed: {exc}") from exc
        content = self._extract_azure_content(completion)
        meta = {"transport": "azure_sdk", "status_code": 200}
        return content, meta

    def _invoke_http(self, payload: Dict[str, Any], headers: Dict[str, str]) -> tuple[str, Dict[str, Any]]:
        response = requests.post(
            self.endpoint,
            headers=headers,
            json=payload,
            timeout=self.timeout,
            verify=self.verify_tls,
        )
        if response.status_code >= 400:
            raise GenAIHubError(
                f"GenAI Hub error {response.status_code}: {response.text[:500]}"
            )
        data = response.json()
        content = self._extract_content(data)
        meta = {"transport": "http", "status_code": response.status_code}
        return content, meta

    def _extract_content(self, data: Dict[str, Any]) -> str:
        if "choices" in data:
            choices = data["choices"]
            if not choices:
                raise GenAIHubError("GenAI Hub response did not include choices")
            message = choices[0].get("message")
            if not message or "content" not in message:
                raise GenAIHubError("GenAI Hub response missing message content")
            return message["content"]

        if "content" in data:
            return data["content"]

        raise GenAIHubError("Unable to extract content from GenAI Hub response")

    def _extract_azure_content(self, completion: Any) -> str:
        choices = getattr(completion, "choices", None)
        if not choices:
            raise GenAIHubError("Azure OpenAI response did not include choices")
        message = getattr(choices[0], "message", None)
        if message is None:
            raise GenAIHubError("Azure OpenAI response missing message")
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                    continue
                text = getattr(item, "text", None)
                if text:
                    parts.append(str(text))
                    continue
                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        parts.append(str(text))
            combined = "".join(parts).strip()
            if combined:
                return combined
        raise GenAIHubError(
            "Unable to extract text content from Azure OpenAI response"
        )

    def _coerce_json_string(self, content: str) -> str:
        if not isinstance(content, str):
            raise GenAIHubError("LLM response content is not a string")
        stripped = content.strip()
        if stripped.startswith("```"):
            lines = [
                line for line in stripped.splitlines() if not line.strip().startswith("```")
            ]
            stripped = "\n".join(lines).strip()
        return stripped

    def _cleanup_azure_client(self) -> None:
        if self._http_client is not None:
            try:
                self._http_client.close()
            except Exception:  # pragma: no cover - best effort
                logger.debug("Failed to close httpx client during fallback")
            self._http_client = None
        self._azure_client = None

    def _maybe_build_semantic_kernel(self) -> tuple[Optional["Kernel"], Optional[str]]:
        if Kernel is None or AzureChatCompletion is None:
            logger.info("Semantic Kernel not available; skipping SK integration")
            return None, None
        if self.model is None or self.api_version is None:
            return None, None
        if self.api_key_header.lower() != "api-key" or self.api_key_prefix:
            logger.info("Semantic Kernel currently supports only default api-key authentication; skipping SK integration")
            return None, None
        try:
            azure_endpoint = self._infer_azure_endpoint()
        except GenAIHubError as exc:
            logger.warning("Unable to configure Semantic Kernel: %s", exc)
            return None, None
        try:
            kernel = Kernel()
            service_id = "azure-openai-sk"
            chat_service = AzureChatCompletion(
                service_id=service_id,
                endpoint=azure_endpoint,
                api_key=self.api_key,
                deployment_name=self.model,
                api_version=self.api_version,
            )
            kernel.add_service(chat_service)
            logger.debug("Configured Semantic Kernel Azure chat service for %s", azure_endpoint)
            return kernel, service_id
        except Exception as exc:  # pragma: no cover - configuration path
            logger.warning("Failed to initialise Semantic Kernel: %s", exc)
            return None, None

    def _maybe_build_azure_client(self) -> Optional["AzureOpenAI"]:
        if AzureOpenAI is None:
            logger.info(
                "Azure OpenAI SDK not available; falling back to HTTP requests client"
            )
            return None
        if httpx is None:
            logger.warning(
                "httpx is not available; cannot configure Azure OpenAI client"
            )
            return None
        if not self.model:
            logger.warning(
                "Azure OpenAI deployment/model not provided; using HTTP requests client"
            )
            return None
        if not self.api_version:
            logger.warning(
                "Azure OpenAI api-version not provided; using HTTP requests client"
            )
            return None
        try:
            azure_endpoint = self._infer_azure_endpoint()
        except GenAIHubError as exc:
            logger.warning("%s", exc)
            return None
        timeout = httpx.Timeout(self.timeout)
        self._http_client = httpx.Client(timeout=timeout, verify=self.verify_tls)
        kwargs: Dict[str, Any] = {
            "azure_endpoint": azure_endpoint,
            "api_key": self.api_key,
            "api_version": self.api_version,
            "http_client": self._http_client,
        }
        if self.api_key_header.lower() != "api-key" or self.api_key_prefix:
            kwargs["default_headers"] = {
                self.api_key_header: self._prefixed_api_key
            }
        client = AzureOpenAI(**kwargs)
        logger.debug("Configured Azure OpenAI client for %s", azure_endpoint)
        return client

    def _infer_model_from_endpoint(self) -> Optional[str]:
        path = self._parsed_endpoint.path
        marker = "/deployments/"
        if marker in path:
            remainder = path.split(marker, 1)[1]
            return remainder.split("/", 1)[0] if remainder else None
        return None

    def _infer_api_version(self) -> Optional[str]:
        query = parse_qs(self._parsed_endpoint.query).get("api-version", [None])[0]
        candidates = [
            query,
            os.getenv("GENAIHUB_LLM_API_VERSION"),
            os.getenv("GENAI_HUB_API_VERSION"),
            os.getenv("OPENAI_SDK_API_VERSION"),
            os.getenv("AZURE_OPENAI_API_VERSION"),
        ]
        for candidate in candidates:
            if candidate and candidate.strip():
                return candidate.strip()
        return None

    def _infer_azure_endpoint(self) -> str:
        path = self._parsed_endpoint.path
        prefix, _, _ = path.partition("/openai/")
        base_path = prefix
        azure_endpoint = f"{self._parsed_endpoint.scheme}://{self._parsed_endpoint.netloc}"
        if base_path:
            azure_endpoint = f"{azure_endpoint}{base_path}"
        azure_endpoint = azure_endpoint.rstrip("/")
        if not azure_endpoint:
            raise GenAIHubError(
                "Could not derive Azure endpoint from GENAIHUB_LLM_API_URL"
            )
        return azure_endpoint
