from pydantic_settings import BaseSettings
from dotenv import load_dotenv
import os

from src.services.llm.base import LLMBase
from src.services.embedding.base import EmbeddingBase
from src.services.knowledge_graph.base import KnowledgeGraphBase

from src.services.llm.huggingface import HuggingFace
from src.services.embedding.sentence_transformer import SentenceTransformerEmbedding
from src.services.knowledge_graph.neo4j import Neo4jKnowledgeGraph


load_dotenv()

class Settings(BaseSettings):
    def __init__(self, llm_model: LLMBase = None, embed_model: EmbeddingBase = None, knowledge_graph: KnowledgeGraphBase = None):
        self.llm_model = llm_model if llm_model else HuggingFace()
        self.embed_model = embed_model if embed_model else SentenceTransformerEmbedding()
        self.knowledge_graph = knowledge_graph if knowledge_graph else Neo4jKnowledgeGraph()
        self.supported_languages = {"python" : ["py"]}
        self.dependency_file_names = ["requirements.txt", "Pipfile", "pyproject.toml"]
        self.irrelevant_directories = ["__pycache__", ".venv", "venv", ".git"]
        
        
    def get_llm(self):
        return self.llm_model
    
    def get_embed_model(self):
        return self.embed_model
    
    def get_knowledge_graph(self):
        return self.knowledge_graph