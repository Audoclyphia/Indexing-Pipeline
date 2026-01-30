import os
import json
import time
from typing import List, Optional, Dict, Any

import httpx
from transformers import AutoTokenizer

from .base import LLMBase
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace


class HuggingFace(LLMBase):
    def __init__(
        self,
        repo_id: str = None,
        task: str = None,
        api_token: str = None,
        model_list: Optional[List[str]] = None,
        token_log_path: str = None,  # <-- add a log file path
    ):
        self.repo_id = repo_id or os.getenv("HUGGINGFACE_REPO_ID")
        self.task = task or os.getenv("HUGGINGFACE_TASK")
        self.api_token = api_token or os.getenv("HUGGINGFACE_API_TOKEN")
        if not all([self.repo_id, self.task, self.api_token]):
            raise ValueError("HuggingFace requires repo_id, task, and api_token to be set.")

        self.model_list = model_list or [self.repo_id]
        self._endpoints = {}
        self._tokenizers = {}  # repo_id -> tokenizer cache
        self.token_log_path = token_log_path or os.getenv("LLM_TOKEN_LOG_PATH", "llm_token_log.jsonl")

    def _make_endpoint(self, repo_id: str):
        if repo_id not in self._endpoints:
            self._endpoints[repo_id] = HuggingFaceEndpoint(
                repo_id=repo_id,
                task=self.task,
                huggingfacehub_api_token=self.api_token,
            )
        return self._endpoints[repo_id]

    def _get_tokenizer(self, repo_id: str):
        """
        Load & cache tokenizer for token counting.
        Note: For hosted HF inference, server-side prompt formatting can differ slightly;
        this is still the standard approach for client-side accounting.
        """
        if repo_id not in self._tokenizers:
            self._tokenizers[repo_id] = AutoTokenizer.from_pretrained(repo_id, use_fast=True)
        return self._tokenizers[repo_id]

    def _count_tokens(self, repo_id: str, text: str) -> int:
        tok = self._get_tokenizer(repo_id)
        # encode() returns token ids; length is token count
        return len(tok.encode(text))

    def _append_jsonl(self, row: Dict[str, Any]) -> None:
        with open(self.token_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def call(self, prompt: str) -> str:
        last_exc = None

        for model in self.model_list:
            t0 = time.time()

            # ---- BEFORE: token count for prompt
            try:
                prompt_tokens = self._count_tokens(model, prompt)
            except Exception:
                # If tokenizer can't be loaded, don't break the call
                prompt_tokens = None

            try:
                endpoint = self._make_endpoint(model)
                llm = ChatHuggingFace(llm=endpoint)

                resp = llm.invoke(prompt)

                # Normalize response text
                if hasattr(resp, "content"):
                    text = resp.content
                elif isinstance(resp, str):
                    text = resp
                else:
                    text = str(resp)

                latency_ms = int((time.time() - t0) * 1000)

                # ---- AFTER: token count for completion
                try:
                    completion_tokens = self._count_tokens(model, text)
                except Exception:
                    completion_tokens = None

                total_tokens = None
                if prompt_tokens is not None and completion_tokens is not None:
                    total_tokens = prompt_tokens + completion_tokens

                # ---- LOG
                self._append_jsonl({
                    "ts": time.time(),
                    "model": model,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "latency_ms": latency_ms,
                    "success": True,
                })

                return text

            except Exception as e:
                last_exc = e
                latency_ms = int((time.time() - t0) * 1000)

                # Log failure too (useful for tracking retries/fallbacks)
                self._append_jsonl({
                    "ts": time.time(),
                    "model": model,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": None,
                    "total_tokens": None,
                    "latency_ms": latency_ms,
                    "success": False,
                    "error": str(e),
                })

                # Detect HTTP 402 / Payment Required
                msg = str(e)
                is_402 = False
                try:
                    if isinstance(e, httpx.HTTPStatusError) and e.response is not None and e.response.status_code == 402:
                        is_402 = True
                except Exception:
                    pass

                if "402" in msg or "Payment Required" in msg or is_402:
                    continue
                else:
                    raise

        if last_exc:
            raise last_exc
        raise RuntimeError("HuggingFace: no models configured or all models failed")