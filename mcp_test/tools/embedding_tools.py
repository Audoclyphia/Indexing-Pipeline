import numpy as np
from typing import Any, Dict

from mcp_test.config import MCPTestConfig
from mcp_test.fixtures.factory import NodeFactory


def register(mcp):
    """Register all embedding test tools on the MCP server instance."""

    @mcp.tool()
    def encode_text(text: str) -> Dict[str, Any]:
        """Encode text → vector. Tests SentenceTransformerEmbedding.encode()."""
        model = MCPTestConfig.get_embedding_model()
        embedding = model.encode(text)
        return {
            "status": "pass",
            "model": model.model_name,
            "dimensions": len(embedding),
            "preview": embedding[:5],
            "is_valid": len(embedding) > 0 and all(isinstance(v, float) for v in embedding),
        }

    @mcp.tool()
    def code_embedding(code_snippet: str, function_name: str = "example") -> Dict[str, Any]:
        """Generate code embedding via Embedder component."""
        from src.components.embedder.embedder import Embedder

        node = NodeFactory.create(name=function_name, code=code_snippet)
        embedder = Embedder()
        embedding = embedder.code_embedding(node)
        return {
            "status": "pass",
            "node_uri": node.uri,
            "dimensions": len(embedding),
            "preview": embedding[:5],
        }

    @mcp.tool()
    def similarity(texta: str, textb: str) -> Dict[str, Any]:
        """Test similarity between two texts using SentenceTransformerEmbedding."""
        model = MCPTestConfig.get_embedding_model()
        embedding_a = model.encode(texta)
        embedding_b = model.encode(textb)
        similarity = np.dot(embedding_a, embedding_b) / (np.linalg.norm(embedding_a) * np.linalg.norm(embedding_b))
        return {
            "status": "pass",
            "similarity": similarity,
            "is_similar": similarity > 0.7,  # Arbitrary threshold for "similar"
        }