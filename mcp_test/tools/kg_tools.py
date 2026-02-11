from typing import Any, Dict, Optional, List

from mcp_test.config import MCPTestConfig
from mcp_test.fixtures.factory import NodeFactory

def register(mcp):

    @mcp.tool()
    def get_vector_index_info() -> Dict[str, Any]:
        """
        Get information about vector indexes in Neo4j including dimensions.
        Use this to diagnose dimension mismatches.
        """
        try:
            kg = MCPTestConfig.get_knowledge_graph()
            result = kg.kg.query(
                """
                SHOW INDEXES
                YIELD name, type, labelsOrTypes, properties, options
                WHERE type = 'VECTOR'
                RETURN name, labelsOrTypes, properties, options
                """
            )
            indexes = []
            for r in result:
                opts = r.get("options", {}) or {}
                index_config = opts.get("indexConfig", {}) or {}
                indexes.append({
                    "name": r["name"],
                    "labels": r["labelsOrTypes"],
                    "properties": r["properties"],
                    "dimensions": index_config.get("vector.dimensions"),
                    "similarity": index_config.get("vector.similarity_function"),
                })
            return {"status": "pass", "indexes": indexes}
        except Exception as e:
            return {"status": "fail", "error": str(e)}

    @mcp.tool()
    def recreate_vector_index(index_name: str, dimensions: int = 768) -> Dict[str, Any]:
        """
        Drop and recreate a vector index with correct dimensions.
        This does NOT delete embeddings - only rebuilds the index structure.
        
        Args:
            index_name: Name of the index (e.g. 'kg_text_embedding_vector_idx' or 'kg_code_embedding_vector_idx')
            dimensions: Vector dimensions (default 768)
        """
        try:
            kg = MCPTestConfig.get_knowledge_graph()
            
            # Map index name to property
            index_to_prop = {
                "kg_text_embedding_vector_idx": "text_embedding",
                "kg_code_embedding_vector_idx": "code_embedding",
            }
            prop = index_to_prop.get(index_name)
            if not prop:
                return {"status": "fail", "error": f"Unknown index: {index_name}"}
            
            # Drop existing index
            kg.kg.query(f"DROP INDEX {index_name} IF EXISTS")
            
            # Recreate with correct dimensions
            kg._create_vector_index(
                index_name=index_name,
                label="KGNode",
                property_name=prop,
                dimensions=dimensions,
                similarity="cosine",
            )
            
            return {
                "status": "pass",
                "message": f"Recreated {index_name} with {dimensions} dimensions",
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}

    @mcp.tool()
    def check_stored_embedding_dims() -> Dict[str, Any]:
        """
        Check the actual dimensions of embeddings stored in KGNode properties.
        Use this to determine what dimensions the vector index should have.
        """
        try:
            kg = MCPTestConfig.get_knowledge_graph()
            result = kg.kg.query(
                """
                MATCH (n:KGNode)
                WHERE n.text_embedding IS NOT NULL OR n.code_embedding IS NOT NULL
                WITH n LIMIT 5
                RETURN 
                    n.uri AS uri,
                    size(n.text_embedding) AS text_dims,
                    size(n.code_embedding) AS code_dims
                """
            )
            return {
                "status": "pass",
                "samples": [
                    {
                        "uri": r["uri"],
                        "text_embedding_dims": r["text_dims"],
                        "code_embedding_dims": r["code_dims"],
                    }
                    for r in result
                ],
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}
 
    @mcp.tool()
    def kg_vector_search(query_text: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Vector similarity search against kg_text_embedding_vector_idx.
        Tests: Neo4j vector index created by _create_vector_index().
        """
        try:
            model = MCPTestConfig.get_embedding_model()
            vector = model.encode(query_text) 
            kg = MCPTestConfig.get_knowledge_graph()

            result = kg.kg.query( 
                """
                CALL db.index.vector.queryNodes('kg_text_embedding_vector_idx', $topK, $vec)
                YIELD node, score
                RETURN node.uri AS uri, node.name AS name, score, node.summary_purpose AS summary
                ORDER BY score DESC
                """,
                params={"topK": top_k, "vec": vector},
            )
            return {
                "status": "pass",
                "query": query_text[:50],
                "count": len(result),
                "results": [
                    {"uri": r["uri"], "name": r["name"], "score": round(r["score"], 4), "summary": r["summary"]}
                    for r in result[:top_k]
                ],
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}
        
    @mcp.tool()
    def evaluate_retrieval(query: str, retrieved_uris: List[str], relevant_uris: List[str]) -> Dict[str, Any]:
        """
        Evaluate retrieval quality using precision, recall, and MRR.
        
        Args:
            query: The original query
            retrieved_uris: List of URIs returned by search (in order)
            relevant_uris: List of URIs that are actually relevant (ground truth)
        """
        retrieved = set(retrieved_uris)
        relevant = set(relevant_uris)
        
        # Precision: how many retrieved are relevant
        true_positives = len(retrieved & relevant)
        precision = true_positives / len(retrieved) if retrieved else 0
        
        # Recall: how many relevant were retrieved
        recall = true_positives / len(relevant) if relevant else 0
        
        # F1 score
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # MRR: Mean Reciprocal Rank - position of first relevant result
        mrr = 0
        for i, uri in enumerate(retrieved_uris):
            if uri in relevant:
                mrr = 1 / (i + 1)
                break
        
        # Precision@k for different k values
        precision_at = {}
        for k in [1, 3, 5, 10]:
            if k <= len(retrieved_uris):
                top_k = set(retrieved_uris[:k])
                precision_at[f"P@{k}"] = len(top_k & relevant) / k
        
        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "mrr": round(mrr, 4),
            "precision_at_k": precision_at,
            "true_positives": true_positives,
            "retrieved_count": len(retrieved),
            "relevant_count": len(relevant),
        }