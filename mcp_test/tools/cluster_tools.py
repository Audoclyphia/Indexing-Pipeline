from typing import Any, Dict, List
from mcp_test.config import MCPTestConfig


def register(mcp):
    
    @mcp.tool()
    def get_all_clusters() -> Dict[str, Any]:
        """Fetch all cluster nodes and their members."""
        try:
            kg = MCPTestConfig.get_knowledge_graph()
            result = kg.kg.query(
                """
                MATCH (c:KGNode {kind: 'CLUSTER'})
                OPTIONAL MATCH (m:KGNode)-[:BELONGS_TO]->(c)
                RETURN c.uri AS cluster_uri, c.name AS cluster_name,
                       c.summary_feature_domain AS feature_domain,
                       collect(m.uri) AS member_uris,
                       size(collect(m.uri)) AS member_count
                ORDER BY member_count DESC
                """
            )
            return {
                "status": "pass",
                "count": len(result),
                "clusters": [
                    {
                        "uri": r["cluster_uri"],
                        "name": r["cluster_name"],
                        "feature_domain": r["feature_domain"],
                        "member_count": r["member_count"],
                        "member_uris": r["member_uris"]
                    }
                    for r in result
                ]
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}

    @mcp.tool()
    def evaluate_cluster_coherence(cluster_uri: str) -> Dict[str, Any]:
        """
        Evaluate semantic coherence within a cluster by measuring
        average pairwise similarity of member embeddings.
        """
        try:
            kg = MCPTestConfig.get_knowledge_graph()
            members = kg.kg.query(
                """
                MATCH (m:KGNode)-[:BELONGS_TO]->(c:KGNode {uri: $uri})
                WHERE m.text_embedding IS NOT NULL
                RETURN m.uri AS uri, m.name AS name, m.text_embedding AS embedding
                """,
                params={"uri": cluster_uri}
            )
            
            if len(members) < 2:
                return {"status": "pass", "coherence_score": 1.0, "note": "Too few members"}
            
            import numpy as np
            embeddings = [np.array(m["embedding"]) for m in members]
            similarities = []
            for i in range(len(embeddings)):
                for j in range(i + 1, len(embeddings)):
                    sim = np.dot(embeddings[i], embeddings[j]) / (
                        np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j])
                    )
                    similarities.append(sim)
            
            avg_similarity = np.mean(similarities)
            return {
                "status": "pass",
                "cluster_uri": cluster_uri,
                "member_count": len(members),
                "coherence_score": round(float(avg_similarity), 4),
                "interpretation": "high" if avg_similarity > 0.7 else "medium" if avg_similarity > 0.5 else "low"
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}

    @mcp.tool()
    def cluster_aware_search(query_text: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Two-stage retrieval: find relevant clusters first, then search within them.
        Compare against flat search to measure cluster utility.
        """
        try:
            model = MCPTestConfig.get_embedding_model()
            query_vec = model.encode(query_text)
            kg = MCPTestConfig.get_knowledge_graph()
            
            # Stage 1: Find relevant clusters
            cluster_results = kg.kg.query(
                """
                MATCH (c:KGNode {kind: 'CLUSTER'})
                WHERE c.text_embedding IS NOT NULL
                WITH c, 
                     gds.similarity.cosine(c.text_embedding, $vec) AS score
                RETURN c.uri AS uri, c.name AS name, score
                ORDER BY score DESC LIMIT 3
                """,
                params={"vec": query_vec}
            )
            
            if not cluster_results:
                return {"status": "pass", "note": "No clusters found", "results": []}
            
            cluster_uris = [r["uri"] for r in cluster_results]
            
            # Stage 2: Search within top clusters
            member_results = kg.kg.query(
                """
                MATCH (m:KGNode)-[:BELONGS_TO]->(c:KGNode)
                WHERE c.uri IN $cluster_uris AND m.text_embedding IS NOT NULL
                WITH m, gds.similarity.cosine(m.text_embedding, $vec) AS score
                RETURN m.uri AS uri, m.name AS name, score, m.summary_purpose AS summary
                ORDER BY score DESC LIMIT $topK
                """,
                params={"cluster_uris": cluster_uris, "vec": query_vec, "topK": top_k}
            )
            
            return {
                "status": "pass",
                "query": query_text,
                "top_clusters": [{"uri": r["uri"], "name": r["name"], "score": round(r["score"], 4)} for r in cluster_results],
                "results": [
                    {"uri": r["uri"], "name": r["name"], "score": round(r["score"], 4), "summary": r["summary"]}
                    for r in member_results
                ]
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}
