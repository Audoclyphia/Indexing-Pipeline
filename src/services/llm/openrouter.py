import os
import time
from typing import List, Optional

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
        max_tokens: int = 4096,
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

                text = response.choices[0].message.content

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
