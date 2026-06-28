import json
import os
from datetime import datetime
from typing import Any, Dict, Optional, List, Tuple

from mcp_test.config import MCPTestConfig
from mcp_test.fixtures.factory import NodeFactory
from src.schemas.node import Node, NodeKind, SemanticSummary
from src.core.config import get_settings

# Default benchmark file path
BENCHMARK_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "benchmark.json")

class KG_tools:
    def get_all_nodes() -> Dict[str, Any]:
        try:
            kg = MCPTestConfig.get_knowledge_graph()
            nodes = kg.get_all_nodes_uri()
            return {
                "status": "pass",
                "count": len(nodes),
                "nodes": [{"uri": node} for node in nodes],
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}    
    
    def get_node_details(node_uris: List[str]) -> Dict[str, Any]:
        try:
            kg = MCPTestConfig.get_knowledge_graph()
            result = kg.kg.query(
                """
                MATCH (n) WHERE n.uri IN $uris
                RETURN n.uri AS uri, n.name AS name, n.kind AS kind,
                       n.file_path AS file_path,
                       n.summary_purpose AS summary_purpose,
                       n.summary_feature_domain AS summary_feature_domain
                """,
                params={"uris": node_uris},
            )
            if not result:
                return {"status": "fail", "error": f"No nodes found for: {node_uris}"}
            found_uris = {r["uri"] for r in result}
            missing_uris = [u for u in node_uris if u not in found_uris]
            nodes = [
                {
                    "uri": r["uri"],
                    "name": r["name"],
                    "kind": r["kind"],
                    "file_path": r["file_path"],
                    "summary_purpose": r["summary_purpose"],
                    "summary_feature_domain": r["summary_feature_domain"],
                }
                for r in result
            ]
            response = {
                "status": "pass",
                "count": len(nodes),
                "nodes": nodes,
            }
            if missing_uris:
                response["missing_uris"] = missing_uris
            return response
        except Exception as e:
            return {"status": "fail", "error": str(e)}
    
    def get_node_code_details(node_uris: List[str]) -> Dict[str, Any]:
        try:
            kg = MCPTestConfig.get_knowledge_graph()
            result = kg.kg.query(
                """
                MATCH (n) WHERE n.uri IN $uris
                RETURN n.uri AS uri, n.name AS name, n.kind AS kind,
                       n.file_path AS file_path,
                       n.code_snippet AS code_snippet
                """,
                params={"uris": node_uris},
            )
            if not result:
                return {"status": "fail", "error": f"No nodes found for: {node_uris}"}
            found_uris = {r["uri"] for r in result}
            missing_uris = [u for u in node_uris if u not in found_uris]
            nodes = [
                {
                    "uri": r["uri"],
                    "name": r["name"],
                    "kind": r["kind"],
                    "file_path": r["file_path"],
                    "code_snippet": r["code_snippet"],
                }
                for r in result
            ]
            response = {
                "status": "pass",
                "count": len(nodes),
                "nodes": nodes,
            }
            if missing_uris:
                response["missing_uris"] = missing_uris
            return response
        except Exception as e:
            return {"status": "fail", "error": str(e)}
    
    def kg_vector_search(
        query_text: str,
        top_k: int = 5,
        repo_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        try:
            settings = get_settings()
            model = settings.get_embed_model()
            vector = model.encode(query_text)
            kg = settings.get_knowledge_graph()

            
            # target project/repo.  fetch_k = top_k * 5 (min 50) ensures we
            # still get top_k relevant nodes even in a dense multi-tenant KG.
            fetch_k = max(top_k * 5, 50)

            # Build the WHERE clause based on what filters are provided.
            # repo_id == "all" means "don't restrict by repo" (show all repos
            # in the project).
            where_clause = "node.repo_id = $repo_id"
            

            result = kg.query(
                f"""
                CALL db.index.vector.queryNodes('kg_text_embedding_vector_idx', $fetchK, $vec)
                YIELD node, score
                WHERE {where_clause} AND node.kind <> 'CLUSTER'
                RETURN node.uri       AS uri,
                       node.name      AS name,
                       node.kind      AS kind,
                       node.file_path AS file_path,
                       score,
                       node.summary_purpose AS summary,
                       node.code_snippet    AS code_snippet
                ORDER BY score DESC
                """,
                params={
                    "fetchK":     fetch_k,
                    "vec":        vector,
                    "repo_id":    repo_id,
                },
            )
            return {
                "status":  "pass",
                "query":   query_text,
                "count":   len(result[:top_k]),
                "results": [
                    {
                        "uri":             r["uri"],
                        "name":            r["name"],
                        "kind":            r["kind"],
                        "score":           round(r["score"], 4),
                    }
                    for r in result[:top_k]
                ],
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}
    
    def kg_code_vector_search(query_code: str, top_k: int = 5) -> Dict[str, Any]:
        try:
            code_model = MCPTestConfig.get_code_embed_model()
            vector = code_model.encode(query_code)
            kg = MCPTestConfig.get_knowledge_graph()

            result = kg.kg.query(
                """
                CALL db.index.vector.queryNodes('kg_code_embedding_vector_idx', $topK, $vec)
                YIELD node, score
                RETURN node.uri AS uri, node.name AS name, score,
                       node.summary_purpose AS summary, node.code_snippet AS code_snippet
                ORDER BY score DESC
                """,
                params={"topK": top_k, "vec": vector},
            )
            return {
                "status": "pass",
                "query": query_code,
                "model": code_model.model_name,
                "count": len(result),
                "results": [
                    {
                        "uri": r["uri"],
                        "name": r["name"],
                        "score": round(r["score"], 4),
                        "summary": r["summary"],
                        "code_snippet": r["code_snippet"][:200] if r["code_snippet"] else None,
                    }
                    for r in result[:top_k]
                ],
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}
    
    def evaluate_retrieval(query: str, retrieved_uris: List[str], relevant_uris: List[str]) -> Dict[str, Any]:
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
    
    def get_related_nodes(node_uri: str, relation_type: str = None) -> Dict[str, Any]:
        try:
            kg = MCPTestConfig.get_knowledge_graph()
            related = kg.get_all_related_nodes(node_uri, relation_type)
            
            return {
                "status": "pass",
                "source_uri": node_uri,
                "relation_type": relation_type or "ALL",
                "count": len(related),
                "related_nodes": [
                    {
                        "uri": node.uri,
                        "name": node.name,
                        "kind": node.kind.value if hasattr(node.kind, 'value') else str(node.kind),
                        "summary": node.summary.purpose if node.summary else None
                    }
                    for node in related
                ]
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}
    
    def save_code_benchmark_result(query: str, metrics: Dict[str, Any], file_path: str = None) -> Dict[str, Any]:
        try:
            default_file = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "code_benchmark.json",
            )
            target_file = file_path or default_file

            entry = {
                "query": query,
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "metrics": metrics,
            }

            existing_data = []
            if os.path.exists(target_file):
                try:
                    with open(target_file, 'r', encoding='utf-8') as f:
                        content = f.read().strip()
                        if content:
                            existing_data = json.loads(content)
                            if not isinstance(existing_data, list):
                                existing_data = [existing_data]
                except (json.JSONDecodeError, IOError):
                    existing_data = []

            existing_data.append(entry)

            with open(target_file, 'w', encoding='utf-8') as f:
                json.dump(existing_data, f, indent=2, ensure_ascii=False)

            return {
                "status": "pass",
                "message": "Code benchmark result saved",
                "file_path": target_file,
                "total_benchmarks": len(existing_data),
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}
    
    def save_benchmark_result(benchmark_data: Dict[str, Any], file_path: str = None) -> Dict[str, Any]:
        try:
            target_file = file_path or BENCHMARK_FILE
            
            # Ensure timestamp is present
            if "timestamp" not in benchmark_data:
                benchmark_data["timestamp"] = datetime.utcnow().isoformat() + "Z"
            
            # Load existing data or initialize empty list
            existing_data = []
            if os.path.exists(target_file):
                try:
                    with open(target_file, 'r', encoding='utf-8') as f:
                        content = f.read().strip()
                        if content:
                            existing_data = json.loads(content)
                            if not isinstance(existing_data, list):
                                existing_data = [existing_data]
                except (json.JSONDecodeError, IOError):
                    existing_data = []
            
            # Append new benchmark result
            existing_data.append(benchmark_data)
            
            # Write back to file
            with open(target_file, 'w', encoding='utf-8') as f:
                json.dump(existing_data, f, indent=2, ensure_ascii=False)
            
            return {
                "status": "pass",
                "message": f"Benchmark result appended successfully",
                "file_path": target_file,
                "total_benchmarks": len(existing_data),
                "benchmark_id": len(existing_data) - 1
            }
        except Exception as e:
            return {"status": "fail", "error": str(e)}
        
    def rerank_nodes(query: str, candidate_uris: List[str], top_n: int = 5) -> Dict[str, Any]:
        try:
            reranker = MCPTestConfig.get_reranker()
            kg = MCPTestConfig.get_knowledge_graph()
            result = kg.kg.query(
                    """
                    MATCH (n) WHERE n.uri IN $uris
                    RETURN n.uri AS uri, n.name AS name, n.kind AS kind,
                           n.file_path AS file_path,
                           n.summary_purpose AS summary_purpose,
                           n.summary_feature_domain AS summary_feature_domain,
                           n.code_snippet AS code_snippet
                    """,
                    params={"uris": candidate_uris},
                )
            if not result:
                return {"status": "fail", "error": f"No nodes found for the provided URIs"}

            candidates = []
            skipped = []
            for r in result:
                # Skip nodes with missing required fields
                kind_val = r.get("kind") or r["kind"]
                if not kind_val or kind_val not in [e.value for e in NodeKind]:
                    skipped.append({"uri": r["uri"], "reason": f"invalid or missing kind: {kind_val}"})
                    continue

                summary = SemanticSummary(
                    purpose=r["summary_purpose"] or "",
                    feature_domain=r["summary_feature_domain"] or "",
                )
                node = Node(
                    uri=r["uri"],
                    name=r["name"],
                    kind=kind_val,
                    file_path=r["file_path"] or "",
                    code_snippet=r["code_snippet"],
                    summary=summary,
                )
                candidates.append(node)

            if not candidates:
                return {"status": "fail", "error": "No valid candidates after filtering", "skipped": skipped}

            ranked = reranker.rerank(query, candidates, top_n=top_n)

            response = {
                "status": "pass",
                "query": query,
                "count": len(ranked),
                "results": [
                    {
                        "uri": node.uri,
                        "name": node.name,
                        "kind": node.kind.value if hasattr(node.kind, 'value') else str(node.kind),
                        "file_path": node.file_path,
                        "score": round(float(score), 4),
                        "summary_purpose": node.summary.purpose if node.summary else None,
                    }
                    for node, score in ranked
                ],
            }
            if skipped:
                response["skipped_nodes"] = skipped
            return response
        except Exception as e:
            return {"status": "fail", "error": str(e)}


def register(mcp):

    @mcp.tool()
    def get_all_nodes() -> Dict[str, Any]:
        """Fetch all nodes in the knowledge graph."""
        return KG_tools.get_all_nodes()

    @mcp.tool()
    def get_node_details(node_uris: List[str]) -> Dict[str, Any]:
        """
        Fetch full details of one or more nodes by their URIs.
        Returns each node's name, kind, file_path, summary (purpose + feature_domain).
        
        Args:
            node_uris: A list of URIs of the nodes to retrieve.
        """
        return KG_tools.get_node_details(node_uris)

    @mcp.tool()
    def get_node_code_details(node_uris: List[str]) -> Dict[str, Any]:
        """
        Fetch full details of one or more nodes by their URIs.
        Returns each node's name, kind, file_path, code snippet.
        
        Args:
            node_uris: A list of URIs of the nodes to retrieve.
        """
        return KG_tools.get_node_code_details(node_uris)

    @mcp.tool()
    def kg_vector_search(
        query_text: str,
        top_k: int = 5,
        repo_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Vector similarity search against kg_text_embedding_vector_idx.
        Tests: Neo4j vector index created by _create_vector_index().
        """
        return KG_tools.kg_vector_search(query_text, top_k, repo_id=repo_id)
        
    @mcp.tool()
    def kg_code_vector_search(query_code: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Vector similarity search against kg_code_embedding_vector_idx using the code embedding model.
        Use this for code-related queries where you want to match against raw code embeddings.

        Args:
            query_code: The code snippet or code-related query to search for.
            top_k: Number of top results to return (default 5).
        """
        return KG_tools.kg_code_vector_search(query_code, top_k)

    @mcp.tool()
    def evaluate_retrieval(query: str, retrieved_uris: List[str], relevant_uris: List[str]) -> Dict[str, Any]:
        """
        Evaluate retrieval quality using precision, recall, and MRR.
        
        Args:
            query: The original query
            retrieved_uris: List of URIs returned by search (in order)
            relevant_uris: List of URIs that are actually relevant (ground truth)
        """
        return KG_tools.evaluate_retrieval(query, retrieved_uris, relevant_uris)

    @mcp.tool()
    def get_related_nodes(node_uri: str, relation_type: str = None) -> Dict[str, Any]:
        """
        Get nodes related to a given node via graph relationships.
        
        Args:
            node_uri: The URI of the node to find relations for
            relation_type: Optional specific relation type (CONTAINS, USES, DEPENDS, INHERITS, BELONGS_TO, IMPLEMENTS)
        """
        return KG_tools.get_related_nodes(node_uri, relation_type)

    @mcp.tool()
    def save_code_benchmark_result(query: str, metrics: Dict[str, Any], file_path: str = None) -> Dict[str, Any]:
        """
        Append a lightweight code benchmark result (query + metrics only) to code_benchmark.json.

        Args:
            query: The code query that was benchmarked.
            metrics: The evaluation metrics dict (precision, recall, f1, mrr, precision_at_k, etc.).
            file_path: Optional custom file path (defaults to code_benchmark.json in project root).
        """
        return KG_tools.save_code_benchmark_result(query, metrics, file_path)

    @mcp.tool()
    def save_benchmark_result(benchmark_data: Dict[str, Any], file_path: str = None) -> Dict[str, Any]:
        """
        Append a benchmark result to the benchmark.json file.
        
        Args:
            benchmark_data: The benchmark result JSON structure containing:
                - query: The search query
                - timestamp: ISO format timestamp (auto-generated if not provided)
                - search_results: List of retrieved nodes with scores
                - related_nodes: List of actual related nodes
                - evaluation_metrics: Precision, recall, F1, MRR, etc.
                - status: success/partial/failed
                - notes: Optional observations
            file_path: Optional custom file path (defaults to benchmark.json in project root)
        """
        return KG_tools.save_benchmark_result(benchmark_data, file_path)

    @mcp.tool()
    def rerank_nodes(query: str, candidate_uris: List[str], top_n: int = 5) -> Dict[str, Any]:
        """Rerank a list of candidate nodes based on their relevance to the query using the CrossEncoderReranker.

        Args:
            query: The search query to rerank against.
            candidate_uris: List of node URIs to rerank.
            top_n: Number of top results to return (default 5).
        """
        return KG_tools.rerank_nodes(query, candidate_uris, top_n)