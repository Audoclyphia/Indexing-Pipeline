"""
Retrieval metrics for evaluating indexing pipeline's node retrieval quality.

Uses both:
- ID-based metrics (Ragas): Compare retrieved URIs vs ground truth URIs
- Custom metrics: Precision@k, Recall@k, MRR for k=1,5,10,20
"""

import sys
from pathlib import Path
from typing import List, Dict, Any
from dataclasses import dataclass

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from mcp_test.tools.kg_tools import KG_tools
from mcp_test.tools.cluster_tools import ClusterTools


@dataclass
class RetrievalResult:
    """Container for retrieval results."""
    query: str
    retrieved_uris: List[str]
    retrieved_names: List[str]
    scores: List[float]
    summaries: List[str]


@dataclass
class RetrievalMetrics:
    """Container for computed retrieval metrics."""
    precision_at_1: float
    precision_at_5: float
    precision_at_10: float
    precision_at_20: float
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    recall_at_20: float
    mrr: float
    ndcg_at_10: float
    hit_rate_at_10: float
    
    def to_dict(self) -> Dict[str, float]:
        return {
            "precision@1": self.precision_at_1,
            "precision@5": self.precision_at_5,
            "precision@10": self.precision_at_10,
            "precision@20": self.precision_at_20,
            "recall@1": self.recall_at_1,
            "recall@5": self.recall_at_5,
            "recall@10": self.recall_at_10,
            "recall@20": self.recall_at_20,
            "mrr": self.mrr,
            "ndcg@10": self.ndcg_at_10,
            "hit_rate@10": self.hit_rate_at_10,
        }


class IndexingPipelineRetriever:
    """Wrapper around KG_tools for structured retrieval."""
    
    def __init__(self, use_code_search: bool = False):
        """
        Args:
            use_code_search: If True, use kg_code_vector_search instead of kg_vector_search
        """
        self.use_code_search = use_code_search
    
    def retrieve(self, query: str, top_k: int = 20) -> RetrievalResult:
        """
        Retrieve nodes from the knowledge graph.
        
        Args:
            query: Search query
            top_k: Number of results to retrieve (default 20 to cover all k values)
        
        Returns:
            RetrievalResult with URIs, names, scores, and summaries
        """
        # result = KG_tools.kg_vector_search(query, top_k=top_k)
        result = ClusterTools.cluster_aware_search(query, top_k=top_k)
        if self.use_code_search:
            result = KG_tools.kg_code_vector_search(query, top_k=top_k)
        else:
            result = KG_tools.kg_vector_search(query, top_k=30)
            uris = [r["uri"] for r in result["results"]]
            # reranked_result = KG_tools.rerank_nodes(query, uris, top_n=top_k)
        
        if result["status"] == "fail":
            raise RuntimeError(f"Retrieval failed: {result['error']}")
        
        results = result["results"]
        
        return RetrievalResult(
            query=query,
            retrieved_uris=[r["uri"] for r in results],
            retrieved_names=[r["name"] for r in results],
            scores=[r["score"] for r in results],
            summaries=[r.get("summary", "") or "" for r in results],
        )


def compute_precision_at_k(retrieved_uris: List[str], relevant_uris: List[str], k: int) -> float:
    """
    Compute Precision@k: proportion of top-k retrieved that are relevant.
    
    Args:
        retrieved_uris: Ordered list of retrieved URIs
        relevant_uris: Set of ground truth relevant URIs
        k: Cutoff position
    
    Returns:
        Precision@k value between 0 and 1
    """
    if k == 0 or not retrieved_uris:
        return 0.0
    
    top_k = retrieved_uris[:k]
    relevant_set = set(relevant_uris)
    hits = sum(1 for uri in top_k if uri in relevant_set)
    
    return hits / k


def compute_recall_at_k(retrieved_uris: List[str], relevant_uris: List[str], k: int) -> float:
    """
    Compute Recall@k: proportion of relevant items found in top-k.
    
    Args:
        retrieved_uris: Ordered list of retrieved URIs
        relevant_uris: Set of ground truth relevant URIs
        k: Cutoff position
    
    Returns:
        Recall@k value between 0 and 1
    """
    if not relevant_uris:
        return 0.0
    
    top_k = set(retrieved_uris[:k])
    relevant_set = set(relevant_uris)
    hits = len(top_k & relevant_set)
    
    return hits / len(relevant_set)


def compute_mrr(retrieved_uris: List[str], relevant_uris: List[str]) -> float:
    """
    Compute Mean Reciprocal Rank: 1/position of first relevant result.
    
    Args:
        retrieved_uris: Ordered list of retrieved URIs
        relevant_uris: Set of ground truth relevant URIs
    
    Returns:
        MRR value between 0 and 1
    """
    relevant_set = set(relevant_uris)
    
    for i, uri in enumerate(retrieved_uris):
        if uri in relevant_set:
            return 1.0 / (i + 1)
    
    return 0.0


def compute_ndcg_at_k(retrieved_uris: List[str], relevant_uris: List[str], k: int) -> float:
    """
    Compute Normalized Discounted Cumulative Gain at k.
    Uses binary relevance (1 if in ground truth, 0 otherwise).
    
    Args:
        retrieved_uris: Ordered list of retrieved URIs
        relevant_uris: Set of ground truth relevant URIs
        k: Cutoff position
    
    Returns:
        NDCG@k value between 0 and 1
    """
    import math
    
    if not relevant_uris or k == 0:
        return 0.0
    
    relevant_set = set(relevant_uris)
    
    # DCG: sum of relevance / log2(position + 1)
    dcg = 0.0
    for i, uri in enumerate(retrieved_uris[:k]):
        if uri in relevant_set:
            dcg += 1.0 / math.log2(i + 2)  # +2 because position is 1-indexed
    
    # Ideal DCG: all relevant items at top positions
    ideal_dcg = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(relevant_uris))))
    
    if ideal_dcg == 0:
        return 0.0
    
    return dcg / ideal_dcg


def compute_hit_rate_at_k(retrieved_uris: List[str], relevant_uris: List[str], k: int) -> float:
    """
    Compute Hit Rate@k: 1 if any relevant item in top-k, 0 otherwise.
    
    Args:
        retrieved_uris: Ordered list of retrieved URIs
        relevant_uris: Set of ground truth relevant URIs
        k: Cutoff position
    
    Returns:
        1.0 if hit, 0.0 otherwise
    """
    top_k = set(retrieved_uris[:k])
    relevant_set = set(relevant_uris)
    
    return 1.0 if top_k & relevant_set else 0.0


def compute_all_retrieval_metrics(
    retrieved_uris: List[str], 
    relevant_uris: List[str]
) -> RetrievalMetrics:
    """
    Compute all retrieval metrics for a single query.
    
    Args:
        retrieved_uris: Ordered list of retrieved URIs
        relevant_uris: List of ground truth relevant URIs
    
    Returns:
        RetrievalMetrics dataclass with all computed metrics
    """
    return RetrievalMetrics(
        precision_at_1=compute_precision_at_k(retrieved_uris, relevant_uris, 1),
        precision_at_5=compute_precision_at_k(retrieved_uris, relevant_uris, 5),
        precision_at_10=compute_precision_at_k(retrieved_uris, relevant_uris, 10),
        precision_at_20=compute_precision_at_k(retrieved_uris, relevant_uris, 20),
        recall_at_1=compute_recall_at_k(retrieved_uris, relevant_uris, 1),
        recall_at_5=compute_recall_at_k(retrieved_uris, relevant_uris, 5),
        recall_at_10=compute_recall_at_k(retrieved_uris, relevant_uris, 10),
        recall_at_20=compute_recall_at_k(retrieved_uris, relevant_uris, 20),
        mrr=compute_mrr(retrieved_uris, relevant_uris),
        ndcg_at_10=compute_ndcg_at_k(retrieved_uris, relevant_uris, 10),
        hit_rate_at_10=compute_hit_rate_at_k(retrieved_uris, relevant_uris, 10),
    )


def aggregate_metrics(all_metrics: List[RetrievalMetrics]) -> Dict[str, float]:
    """
    Aggregate metrics across multiple queries (mean values).
    
    Args:
        all_metrics: List of RetrievalMetrics from individual queries
    
    Returns:
        Dictionary with mean values for each metric
    """
    if not all_metrics:
        return {}
    
    metric_names = [
        "precision_at_1", "precision_at_5", "precision_at_10", "precision_at_20",
        "recall_at_1", "recall_at_5", "recall_at_10", "recall_at_20",
        "mrr", "ndcg_at_10", "hit_rate_at_10"
    ]
    
    aggregated = {}
    for name in metric_names:
        values = [getattr(m, name) for m in all_metrics]
        aggregated[f"mean_{name}"] = sum(values) / len(values)
    
    return aggregated


# ============================================================================
# Ragas ID-Based Metrics Integration (for reference/comparison)
# ============================================================================

def create_ragas_retrieval_sample(
    query: str,
    retrieved_uris: List[str],
    relevant_uris: List[str]
) -> Dict[str, Any]:
    """
    Create a sample dict compatible with Ragas ID-based metrics.
    
    Ragas expects:
    - user_input: the query
    - retrieved_contexts: list of context strings (we use URIs)
    - reference_contexts: list of ground truth strings (we use URIs)
    
    For ID-based comparison, we treat URIs as the "context IDs".
    """
    return {
        "user_input": query,
        "retrieved_contexts": retrieved_uris,  # These are our "context IDs"
        "reference_contexts": relevant_uris,   # Ground truth "context IDs"
    }


if __name__ == "__main__":
    # Quick test
    retrieved = ["uri1", "uri2", "uri3", "uri4", "uri5"]
    relevant = ["uri2", "uri4", "uri6"]
    
    metrics = compute_all_retrieval_metrics(retrieved, relevant)
    print("Test metrics:")
    for k, v in metrics.to_dict().items():
        print(f"  {k}: {v:.4f}")