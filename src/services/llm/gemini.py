import os
import time
from typing import List, Optional

from google import genai

from .base import LLMBase


class Gemini(LLMBase):
    """
    LLM service backed by the Google Gemini API.

    Uses the google-genai SDK.
    Supports model fallback: if the primary model returns a 429 or quota error,
    the next model in `model_list` is tried automatically.
    """

    def __init__(
        self,
        model: str = None,
        api_key: str = None,
        model_list: Optional[List[str]] = None,
        token_log_path: str = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ):
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")

        if not self.api_key:
            raise ValueError("Gemini requires an api_key (or GEMINI_API_KEY env var).")

        self.model_list = model_list or [self.model]
        self.max_tokens = max_tokens
        self.temperature = temperature

        self._client = genai.Client(api_key=self.api_key)

        super().__init__(token_log_path=token_log_path)

    @property
    def repo_id(self) -> str:
        """Alias for model name, for compatibility with HuggingFace interface."""
        return self.model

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
                response = self._client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config={
                        "max_output_tokens": self.max_tokens,
                        "temperature": self.temperature,
                    },
                )

                latency_ms = int((time.time() - t0) * 1000)

                text = response.text

                # Extract token usage from usage_metadata
                if response.usage_metadata:
                    prompt_tokens = response.usage_metadata.prompt_token_count
                    completion_tokens = response.usage_metadata.candidates_token_count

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
                if "429" in msg or "quota" in msg.lower() or "Resource has been exhausted" in msg:
                    continue
                else:
                    raise

        if last_exc:
            raise last_exc
        raise RuntimeError("Gemini: no models configured or all models failed")
