import os
from .base import LLMBase

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

class HuggingFace(LLMBase):
    def __init__(self, repo_id: str = None, task: str = None, api_token: str = None):
        self.repo_id = repo_id or os.getenv("HUGGINGFACE_REPO_ID")
        self.task = task or os.getenv("HUGGINGFACE_TASK")
        self.api_token = api_token or os.getenv("HUGGINGFACE_API_TOKEN")
        if not all([self.repo_id, self.task, self.api_token]):
            raise ValueError("HuggingFace requires repo_id, task, and api_token to be set.")
        
        endpoint = HuggingFaceEndpoint(
            repo_id=self.repo_id,
            task=self.task,
            huggingfacehub_api_token=self.api_token
        )

        self.llm = ChatHuggingFace(llm=endpoint)

    def call(self, prompt: str) -> str:
        return self.llm.invoke(prompt).content
