from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from dotenv import load_dotenv
from functools import lru_cache
from typing import TYPE_CHECKING, Optional
from typing import List
import os
from src.schemas.entities.repository import Repository

# Only import for type hints, not at runtime (avoids chromadb loading)
if TYPE_CHECKING:
    from src.services.llm.base import LLMBase
    from src.services.embedding.base import EmbeddingBase
    from src.services.knowledge_graph.base import KnowledgeGraphBase


# Load .env file before settings are initialized
# override=True ensures .env values win over stale system/shell env vars
load_dotenv(override=True)


class RabbitMQSettings(BaseSettings):
    """RabbitMQ connection settings."""
    model_config = SettingsConfigDict(
        env_prefix="RABBITMQ_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    url: str = Field(
        default="amqp://guest:guest@localhost:5672/",
        description="RabbitMQ connection URL"
    )
    heartbeat_seconds: int = Field(
        default=60,
        description="Heartbeat interval in seconds"
    )
    blocked_connection_timeout_seconds: int = Field(
        default=300,
        description="Timeout for blocked connection in seconds"
    )
    input_queue: str = Field(
        default="audoc_indexing",
        description="Queue for receiving indexing tasks from GitHub backend"
    )
    output_queue: str = Field(
        default="audoc_generation",
        description="Queue for sending results to Multi-Agents service"
    )
    backend_queue: str = Field(
        default="audoc_backend",
        description="Queue for sending repository state updates to Platform Backend"
    )
    prefetch_count: int = Field(
        default=1,
        description="Number of messages to prefetch"
    )
    retry_delay_seconds: int = Field(
        default=5,
        description="Delay between reconnection attempts"
    )
    publish_retry_count: int = Field(
        default=3,
        description="Number of publish retries on transient connection errors"
    )


class Settings(BaseSettings):
    """Main application settings."""
    
    # RabbitMQ settings
    rabbitmq: RabbitMQSettings = Field(default_factory=RabbitMQSettings)
    
    # Lazy-loaded services
    _llm_model: Optional["LLMBase"] = None
    _embed_model: Optional["EmbeddingBase"] = None
    _knowledge_graph: Optional["KnowledgeGraphBase"] = None
    _code_embed_model: Optional["EmbeddingBase"] = None
    
    # Configuration
    supported_languages: dict = {
        "python": ["py"],
        "java": ["java"],
        "javascript": ["js", "jsx", "mjs", "cjs"],
        "cpp": ["cpp", "cc", "cxx", "h", "hpp"],
        "html": ["html"],
    }
    dependency_file_names: list = [
        "requirements.txt", "Pipfile", "pyproject.toml", "pom.xml", 
        "package.json", "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
        ".proto", "Dockerfile", "docker-compose.yml", "docker-compose.yaml", "Makefile"
    ]
    irrelevant_directories: list = ["__pycache__", ".venv", "venv", ".git"]

    repository: Optional[Repository] = None
    semantic_validation_enabled: bool = Field(
        default=True,
        description="Enable semantic summary validation after each generated batch"
    )
    semantic_validation_faithfulness_threshold: float = Field(
        default=0.75,
        description="Minimum accepted faithfulness score"
    )
    semantic_validation_truthfulness_threshold: float = Field(
        default=0.75,
        description="Minimum accepted truthfulness score"
    )
    semantic_validation_rubric_threshold: float = Field(
        default=0.70,
        description="Minimum accepted rubric score"
    )
    semantic_validation_max_retries: int = Field(
        default=1,
        description="Maximum validation and repair attempts per batch"
    )
    semantic_validation_max_nodes_per_call: int = Field(
        default=10, # to be checked
        description="Maximum nodes included in a single validator LLM call"
    )
    semantic_validation_fail_open: bool = Field(
        default=True,
        description="Keep generated summaries if validator cannot reach a passing result"
    )
    semantic_validation_max_code_chars: int = Field(
        default=5000, # to be checked
        description="Maximum code snippet characters used for validation evidence extraction"
    )
    semantic_validation_rubric_path: str = Field(
        default="",
        description="Optional path to a custom semantic validation rubric file"
    )
    semantic_validation_max_workers: int = Field(
        default=3,
        description="Maximum parallel workers for LLM-based validation operations"
    )
    # Hugging Face models (comma-separated in env or list)
    # huggingface_models: List[str] = Field(default_factory=lambda: [
    #     "google/flan-t5-small",
    #     "google/flan-t5-base",
    # ])
    
    class Config:
        arbitrary_types_allowed = True
        
    def get_llm(self) -> "LLMBase":
        """Lazy-load LLM service."""
        if self._llm_model is None:
            # from src.services.llm.huggingface import HuggingFace
            # self._llm_model = HuggingFace()
            from src.services.llm.openrouter import OpenRouter
            self._llm_model = OpenRouter()
            # from src.services.llm.gemini import Gemini
            # self._llm_model = Gemini()
        return self._llm_model
    
    def get_embed_model(self) -> "EmbeddingBase":
        """Lazy-load embedding service."""
        if self._embed_model is None:
            from src.services.embedding.sentence_transformer import SentenceTransformerEmbedding
            self._embed_model = SentenceTransformerEmbedding()
        return self._embed_model
    
    def get_code_embed_model(self) -> "EmbeddingBase":
        """Lazy-load code embedding service."""
        if self._code_embed_model is None:
            from src.services.embedding.sentence_transformer import SentenceTransformerEmbedding
            self._code_embed_model = SentenceTransformerEmbedding(model_name=os.getenv("CODE_EMBEDDING_MODEL_NAME", "flax-sentence-embeddings/st-codesearch-distilroberta-base"))
        return self._code_embed_model
    
    def get_knowledge_graph(self) -> "KnowledgeGraphBase":
        """Lazy-load knowledge graph service."""
        if self._knowledge_graph is None:
            from src.services.knowledge_graph.neo4j import Neo4jKnowledgeGraph
            repo_id = self.repository.identifier if self.repository else None
            self._knowledge_graph = Neo4jKnowledgeGraph(repo_id=repo_id)
        return self._knowledge_graph


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()