import os

from .base import EmbeddingBase
from typing import Any

from chromadb.utils import embedding_functions

class SentenceTransformerEmbedding(EmbeddingBase):
    def __init__(self, model_name: str = None):
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL_NAME")

        self.model = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=self.model_name)

    def encode(self, text: str) -> Any:
        return self.model.encode(text)