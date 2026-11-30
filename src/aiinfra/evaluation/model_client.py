"""OpenAI-compatible HTTP client implementing AgentModelClient for vLLM and llama-server."""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any


class OpenAICompatibleAgentClient:
    """Stdlib urllib OpenAI chat-completions client implementing `AgentModelClient`."""

    def __init__(
        self,
        api_base: str,
        model: str,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens_per_turn: int | None = None,
    ) -> None:
        if not isinstance(api_base, str) or not api_base.strip():
            raise ValueError("api_base must be a non-empty URL string")
        cleaned_base = api_base.strip().rstrip("/")
        parsed = urllib.parse.urlparse(cleaned_base)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(
                f"api_base must be an http:// or https:// URL with host, got {api_base!r}"
            )
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0.0:
            raise ValueError(f"timeout_seconds must be > 0, got {timeout_seconds}")
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError(f"temperature must be >= 0, got {temperature}")
        if max_tokens_per_turn is not None and (
            isinstance(max_tokens_per_turn, bool)
            or not isinstance(max_tokens_per_turn, int)
            or max_tokens_per_turn <= 0
        ):
            raise ValueError(
                f"max_tokens_per_turn must be a positive integer or None, got {max_tokens_per_turn!r}"
            )

        self.api_base = cleaned_base
        self.model = model.strip()
        self.api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self.timeout_seconds = float(timeout_seconds)
        self.temperature = float(temperature)
        self.seed = seed
        self.max_tokens_per_turn = int(max_tokens_per_turn) if max_tokens_per_turn is not None else None

        if cleaned_base.endswith("/chat/completions"):
            self.endpoint_url = cleaned_base
            self._fallback_endpoint_url: str | None = None
        else:
            self.endpoint_url = f"{cleaned_base}/chat/completions"
            # Support vLLM servers when caller supplies bare http://host:port without /v1.
            self._fallback_endpoint_url = (
                f"{cleaned_base}/v1/chat/completions" if parsed.path.rstrip("/") == "" else None
            )

    def _post_json(self, url: str, payload_bytes: bytes, headers: dict[str, str]) -> dict[str, Any]:
        req = urllib.request.Request(url, data=payload_bytes, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            raw_body = resp.read().decode("utf-8")
        parsed = json.loads(raw_body)
        if not isinstance(parsed, dict):
            raise RuntimeError(f"Expected JSON object from {url}, got {type(parsed).__name__}")
        return parsed

    def generate(self, messages: list[dict[str, Any]], max_new_tokens: int) -> tuple[str, int]:
        """Generate the next assistant turn from OpenAI-compatible `/chat/completions`."""
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be > 0, got {max_new_tokens}")

        effective_max_tokens = (
            min(int(max_new_tokens), self.max_tokens_per_turn)
            if self.max_tokens_per_turn is not None
            else int(max_new_tokens)
        )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": effective_max_tokens,
            "temperature": self.temperature,
        }
        if self.seed is not None:
            payload["seed"] = int(self.seed)

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            data = self._post_json(self.endpoint_url, body_bytes, headers)
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and self._fallback_endpoint_url is not None:
                try:
                    data = self._post_json(self._fallback_endpoint_url, body_bytes, headers)
                except urllib.error.HTTPError as fallback_exc:
                    err_body = fallback_exc.read().decode("utf-8", errors="replace")[:500]
                    raise RuntimeError(
                        f"OpenAI-compatible endpoint {self._fallback_endpoint_url} returned "
                        f"HTTP {fallback_exc.code}: {err_body}"
                    ) from fallback_exc
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as fallback_exc:
                    raise RuntimeError(
                        f"OpenAI-compatible request to {self._fallback_endpoint_url} failed: {fallback_exc}"
                    ) from fallback_exc
            else:
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
                raise RuntimeError(
                    f"OpenAI-compatible endpoint {self.endpoint_url} returned HTTP {exc.code}: {err_body}"
                ) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"OpenAI-compatible request to {self.endpoint_url} failed: {exc}"
            ) from exc

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise RuntimeError(f"Missing choices[0] in chat completion response: {data!r}")
        message = choices[0].get("message")
        if not isinstance(message, Mapping):
            raise RuntimeError(f"Missing choices[0].message in response: {data!r}")

        raw_content = message.get("content")
        content = "" if raw_content is None else (raw_content if isinstance(raw_content, str) else str(raw_content))

        reasoning = message.get("reasoning_content")
        if (
            isinstance(reasoning, str)
            and reasoning.strip()
            and "<think>" not in content
        ):
            thought_block = f"<think>\n{reasoning.strip()}\n</think>"
            text = f"{thought_block}\n\n{content.lstrip()}" if content.strip() else thought_block
        else:
            text = content

        usage = data.get("usage")
        if (
            isinstance(usage, Mapping)
            and isinstance(usage.get("completion_tokens"), int)
            and not isinstance(usage.get("completion_tokens"), bool)
            and usage["completion_tokens"] >= 0
        ):
            completion_tokens = int(usage["completion_tokens"])
        else:
            completion_tokens = len(text.split())

        return text, completion_tokens
