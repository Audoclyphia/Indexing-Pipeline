"""
MCP server configuration.
Loads env vars and provides lazy access to pipeline services.
"""

import os
from functools import lru_cache
from dotenv import load_dotenv

load_dotenv()


class MCPTestConfig:
    """Configuration for the MCP test server, mirrors src/core/config.Settings."""

    # Neo4j
    NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USERNAME: str = os.getenv("NEO4J_USERNAME", "neo4j")
    NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "password")
    NEO4J_DATABASE: str = os.getenv("NEO4J_DATABASE", "neo4j")

    # HuggingFace
    HF_REPO_ID: str = os.getenv("HUGGINGFACE_REPO_ID", "google/flan-t5-small")
    HF_TASK: str = os.getenv("HUGGINGFACE_TASK", "text2text-generation")
    HF_TOKEN: str = os.getenv("HUGGINGFACE_API_TOKEN", "")

    # Embedding - set EMBEDDING_MODEL_NAME in .env to match the model used to create KG embeddings
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-base-en-v1.5")
    EMBEDDING_DIMS: int = int(os.getenv("EMBEDDING_DIMENSIONS", "768"))

    # Reranker model
    RERANKER_MODEL: str = os.getenv("RERANKER_MODEL_NAME", "BAAI/bge-reranker-v2-m3")

    # # Test isolation
    # TEST_PREFIX: str = os.getenv("MCP_TEST_PREFIX", "mcp_test_")

    @staticmethod
    @lru_cache()
    def get_settings():
        """Return a pipeline Settings instance for test tools."""
        from src.core.config import Settings
        return Settings()

    # Code Embedding
    CODE_EMBEDDING_MODEL: str = os.getenv("CODE_EMBEDDING_MODEL_NAME", "flax-sentence-embeddings/st-codesearch-distilroberta-base")

    @staticmethod
    @lru_cache()
    def get_embedding_model():
        """Return a cached SentenceTransformerEmbedding instance."""
        from src.services.embedding.sentence_transformer import SentenceTransformerEmbedding
        return SentenceTransformerEmbedding(model_name=MCPTestConfig.EMBEDDING_MODEL)

    @staticmethod
    @lru_cache()
    def get_code_embed_model():
        """Return a cached SentenceTransformerEmbedding instance for code embeddings."""
        from src.services.embedding.sentence_transformer import SentenceTransformerEmbedding
        return SentenceTransformerEmbedding(model_name=MCPTestConfig.CODE_EMBEDDING_MODEL)

    @staticmethod
    @lru_cache()
    def get_knowledge_graph():
        """Return a cached Neo4jKnowledgeGraph instance."""
        from src.services.knowledge_graph.neo4j import Neo4jKnowledgeGraph
        return Neo4jKnowledgeGraph(embedding_dimensions=MCPTestConfig.EMBEDDING_DIMS)
    
    @staticmethod
    @lru_cache()
    def get_reranker():
        """Return a cached CrossEncoderReranker instance."""
        from src.services.reranker.cross_encoder_reranker import CrossEncoderReranker
        return CrossEncoderReranker(model_name=MCPTestConfig.RERANKER_MODEL)