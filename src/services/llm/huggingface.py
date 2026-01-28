import os
from typing import List, Optional
from .base import LLMBase

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
import httpx



class HuggingFace(LLMBase):
    def __init__(self, repo_id: str = None, task: str = None, api_token: str = None, model_list: Optional[List[str]] = None):
        self.repo_id = repo_id or os.getenv("HUGGINGFACE_REPO_ID")
        self.task = task or os.getenv("HUGGINGFACE_TASK")
        self.api_token = api_token or os.getenv("HUGGINGFACE_API_TOKEN")
        if not all([self.repo_id, self.task, self.api_token]):
            raise ValueError("HuggingFace requires repo_id, task, and api_token to be set.")

        # model_list: list of repo_ids to try, fallback to [self.repo_id]
        self.model_list = model_list or [self.repo_id]
        self._endpoints = {}

    def _make_endpoint(self, repo_id: str):
        if repo_id not in self._endpoints:
            self._endpoints[repo_id] = HuggingFaceEndpoint(
                repo_id=repo_id,
                task=self.task,
                huggingfacehub_api_token=self.api_token,
            )
        return self._endpoints[repo_id]

    def call(self, prompt: str) -> str:
        last_exc = None
        for model in self.model_list:
            try:
                endpoint = self._make_endpoint(model)
                llm = ChatHuggingFace(llm=endpoint)
                # Many HF wrappers support invoke() or __call__
                resp = llm.invoke(prompt)
                # `resp` may be a Chainlit/LangChain response object; handle common cases
                if hasattr(resp, 'content'):
                    return resp.content
                if isinstance(resp, str):
                    return resp
                # Try to stringify
                return str(resp)

            except Exception as e:
                last_exc = e
                # Detect HTTP 402 / Payment Required in common HTTP clients
                msg = str(e)
                is_402 = False
                try:
                    # httpx HTTPStatusError
                    if isinstance(e, httpx.HTTPStatusError) and e.response is not None and e.response.status_code == 402:
                        is_402 = True
                except Exception:
                    pass

                if '402' in msg or 'Payment Required' in msg or is_402:
                    # Try next model
                    continue
                else:
                    # Non-402 fatal error — re-raise
                    raise

        # If we exhausted models, re-raise last exception if present
        if last_exc:
            raise last_exc
        raise RuntimeError("HuggingFace: no models configured or all models failed")
