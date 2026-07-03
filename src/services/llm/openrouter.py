import os
import time
from typing import Any, List, Optional

from openai import OpenAI
from transformers import AutoTokenizer

from .base import LLMBase


class OpenRouter(LLMBase):
    """
    LLM service backed by the OpenRouter API (https://openrouter.ai).
    
    Uses the OpenAI Python SDK pointed at OpenRouter's base URL.
    Supports model fallback: if the primary model returns a 402 (Payment Required),
    the next model in `model_list` is tried automatically.
    """

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        model: str = None,
        api_key: str = None,
        model_list: Optional[List[str]] = None,
        token_log_path: str = None,
        max_tokens: int = 120000,
        temperature: float = 0.7,
        timeout: float = 120.0,
    ):
        self.model = model or os.getenv("OPENROUTER_MODEL")
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")

        if not self.api_key:
            raise ValueError("OpenRouter requires an api_key (or OPENROUTER_API_KEY env var).")
        if not self.model and not model_list:
            raise ValueError("OpenRouter requires a model name or model_list.")

        self.model_list = model_list or [self.model]
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout

        self._client = OpenAI(
            base_url=self.BASE_URL,
            api_key=self.api_key,
            timeout=self.timeout,
        )

        super().__init__(token_log_path=token_log_path)

    @property
    def repo_id(self) -> str:
        """Alias for model name, for compatibility with HuggingFace interface."""
        return self.model

    def _count_tokens(self, model: str, text: str) -> int:
        # Rough estimate: ~4 characters per token for most models
        return len(text) // 4

    @staticmethod
    def _extract_text_from_response(response: Any) -> str:
        """Extract text robustly from OpenRouter/OpenAI SDK response variants."""
        choices = getattr(response, "choices", None)
        if not choices and isinstance(response, dict):
            choices = response.get("choices")

        if not choices:
            # Bubble up useful error detail when upstream returns a non-standard shape.
            error_obj = getattr(response, "error", None)
            if error_obj is None and isinstance(response, dict):
                error_obj = response.get("error")
            raise ValueError(f"OpenRouter response missing choices. error={error_obj}, response={response}")

        first_choice = choices[0]

        message = getattr(first_choice, "message", None)
        if message is None and isinstance(first_choice, dict):
            message = first_choice.get("message")

        content = None
        if message is not None:
            content = getattr(message, "content", None)
            if content is None and isinstance(message, dict):
                content = message.get("content")

        if content is None:
            # Some providers expose plain text in choice.text.
            content = getattr(first_choice, "text", None)
            if content is None and isinstance(first_choice, dict):
                content = first_choice.get("text")

        if isinstance(content, str):
            text = content.strip()
            if text:
                return text
            raise ValueError("OpenRouter response content is empty string")

        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, str):
                    if item.strip():
                        parts.append(item.strip())
                    continue
                if isinstance(item, dict):
                    val = item.get("text") or item.get("content") or ""
                    val = str(val).strip()
                    if val:
                        parts.append(val)
                    continue
                val = str(item).strip()
                if val:
                    parts.append(val)

            text = "\n".join(parts).strip()
            if text:
                return text
            raise ValueError("OpenRouter response content list has no textual parts")

        if content is not None:
            text = str(content).strip()
            if text:
                return text
        
        return ""
        # raise ValueError(f"Unable to extract text from OpenRouter response choice: {first_choice}")


    # ------------------------------------------------------------------ #
    #  Core call                                                          #
    # ------------------------------------------------------------------ #

    def call(self, prompt: str) -> str:
        last_exc = None

        for model in self.model_list:
            t0 = time.time()
            prompt_tokens = None
            completion_tokens = None

            try:
                response = self._client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )

                latency_ms = int((time.time() - t0) * 1000)

                text = self._extract_text_from_response(response)

                if response.usage:
                    prompt_tokens = response.usage.prompt_tokens
                    completion_tokens = response.usage.completion_tokens

                self._accumulate_stats(
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=latency_ms,
                    success=True,
                )

                return text

            except Exception as e:
                last_exc = e
                latency_ms = int((time.time() - t0) * 1000)

                self._accumulate_stats(
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=None,
                    latency_ms=latency_ms,
                    success=False,
                    error=str(e),
                )

                msg = str(e)
                if "402" in msg or "Payment Required" in msg:
                    continue
                else:
                    raise

        if last_exc:
            raise last_exc
        raise RuntimeError("OpenRouter: no models configured or all models failed")
