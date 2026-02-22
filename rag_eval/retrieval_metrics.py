"""
Retrieval metrics for evaluating indexing pipeline's node retrieval quality.

Uses:
- Deterministic IR metrics: Precision@k, Recall@k, MRR, NDCG, Hit Rate
- Ragas ID-based metrics: IDBasedContextPrecision, IDBasedContextRecall (cross-validation)
- Ragas semantic summary metrics: ContextPrecision, ContextRecall, ContextEntityRecall
  (LLM-based evaluation of retrieved summaries vs ground truth summaries)
"""

import asyncio
import logging
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ragas imports
from ragas import SingleTurnSample
from ragas.metrics import (
    IDBasedContextPrecision,
    IDBasedContextRecall,
    LLMContextPrecisionWithoutReference,
    LLMContextRecall,
    NonLLMContextRecall,
)
from ragas.llms import LangchainLLMWrapper

from langchain_openai import ChatOpenAI
from openai import AsyncOpenAI
from datetime import datetime, timezone

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from mcp_test.tools.kg_tools import KG_tools

logger = logging.getLogger(__name__)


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
    """Container for deterministic IR metrics + Ragas ID-based cross-validation."""
    # Deterministic IR metrics (custom implementations)
    precision_at_1: Optional[float] = None
    precision_at_5: Optional[float] = None
    precision_at_10: Optional[float] = None
    precision_at_20: Optional[float] = None
    recall_at_1: Optional[float] = None
    recall_at_5: Optional[float] = None
    recall_at_10: Optional[float] = None
    recall_at_20: Optional[float] = None
    mrr: Optional[float] = None
    ndcg_at_10: Optional[float] = None
    hit_rate_at_10: Optional[float] = None

    # Ragas ID-based metrics (cross-validation against custom metrics)
    ragas_id_precision: Optional[float] = None
    ragas_id_recall: Optional[float] = None

    def to_dict(self) -> Dict[str, Optional[float]]:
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
            "ragas_id_precision": self.ragas_id_precision,
            "ragas_id_recall": self.ragas_id_recall,
        }


@dataclass
class SummaryRetrievalMetrics:
    """Container for Ragas semantic metrics on retrieved summaries.

    These evaluate the *content quality* of retrieved node summaries
    against ground-truth summaries, using LLM-based Ragas metrics.
    """
    context_precision: Optional[float] = None
    context_recall: Optional[float] = None
    nonllm_context_recall: Optional[float] = None

    def to_dict(self) -> Dict[str, Optional[float]]:
        return {
            "context_precision": self.context_precision,
            "context_recall": self.context_recall,
            "nonllm_context_recall": self.nonllm_context_recall,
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
        try:
            if self.use_code_search:
                result = KG_tools.kg_code_vector_search(query, top_k=top_k)
            else:
                result = KG_tools.kg_vector_search(query, top_k=top_k)
        except Exception as e:
            raise RuntimeError(f"Neo4j connection failed with Retrieval error: {e}")
        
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


async def compute_ragas_id_metrics(
    retrieved_uris: List[str],
    relevant_uris: List[str],
) -> Dict[str, Optional[float]]:
    """
    Compute Ragas ID-based Context Precision and Recall for cross-validation
    against the custom deterministic metrics.

    Uses retrieved_context_ids / reference_context_ids on a
    SingleTurnSample - no LLM needed.
    """
    sample = SingleTurnSample(
        retrieved_context_ids=retrieved_uris,
        reference_context_ids=relevant_uris,
    )

    id_precision_scorer = IDBasedContextPrecision()
    id_recall_scorer = IDBasedContextRecall()

    try:
        precision = await id_precision_scorer.single_turn_ascore(sample)
    except Exception as e:
        logger.warning(f"Ragas IDBasedContextPrecision failed: {e}")
        precision = None

    try:
        recall = await id_recall_scorer.single_turn_ascore(sample)
    except Exception as e:
        logger.warning(f"Ragas IDBasedContextRecall failed: {e}")
        recall = None

    return {"ragas_id_precision": precision, "ragas_id_recall": recall}


def compute_all_retrieval_metrics(
    retrieved_uris: List[str], 
    relevant_uris: List[str]
) -> RetrievalMetrics:
    """
    Compute all deterministic retrieval metrics for a single query.

    Ragas ID-based metrics are computed separately via
    compute_ragas_id_metrics (async) and merged by the caller.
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
    """Aggregate retrieval metrics across multiple queries (mean values)."""
    if not all_metrics:
        return {}
    
    metric_names = [
        "precision_at_1", "precision_at_5", "precision_at_10", "precision_at_20",
        "recall_at_1", "recall_at_5", "recall_at_10", "recall_at_20",
        "mrr", "ndcg_at_10", "hit_rate_at_10",
        "ragas_id_precision", "ragas_id_recall",
    ]
    
    aggregated = {}
    for name in metric_names:
        values = [getattr(m, name) for m in all_metrics if getattr(m, name) is not None]
        aggregated[f"mean_{name}"] = sum(values) / len(values) if values else None
    
    return aggregated


def aggregate_summary_metrics(
    all_metrics: List[SummaryRetrievalMetrics],
) -> Dict[str, Optional[float]]:
    """Aggregate summary-based retrieval metrics across multiple queries."""
    if not all_metrics:
        return {}

    metric_names = ["context_precision", "context_recall", "nonllm_context_recall"]
    aggregated: Dict[str, Optional[float]] = {}

    for name in metric_names:
        values = [getattr(m, name) for m in all_metrics if getattr(m, name) is not None]
        aggregated[f"mean_{name}"] = sum(values) / len(values) if values else None

    return aggregated


# ============================================================================
# Ragas Semantic Summary Metrics (using SingleTurnSample API)
# ============================================================================


def _build_ragas_llm(model_override: Optional[str] = None):
    """Build a LangchainLLMWrapper for Ragas metrics.

    Uses OPENROUTER_EVAL_MODEL so evaluation doesn't bottleneck on a
    slow reasoning model.
    """
    model = model_override or os.environ.get(
        "OPENROUTER_EVAL_MODEL",
        os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-nano-9b-v2:free"),
    )
    logger.info(f"Ragas eval LLM: {model}")

    langchain_llm = ChatOpenAI(
        model=model,
        openai_api_key=os.environ.get("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
        timeout=120,
        max_retries=3,
    )
    return LangchainLLMWrapper(langchain_llm)


async def compute_all_summary_metrics(
    query: str,
    retrieved_summaries: List[str],
    reference: str,
    max_contexts: int = 5,
) -> SummaryRetrievalMetrics:
    """
    Evaluate retrieved node summaries using Ragas context-level metrics.

    Uses the SingleTurnSample API which is the stable, documented approach.

    Metrics computed:
      - LLMContextPrecisionWithoutReference: Are the top-ranked retrieved
        summaries more useful for answering the query? (1 LLM call total,
        not per-context). Does NOT need a reference.
      - LLMContextRecall: Do the retrieved summaries cover all claims in
        the reference? Decomposes reference into claims, checks each.
      - NonLLMContextRecall: Word-overlap recall between retrieved contexts
        and reference (no LLM needed, fast baseline).

    Args:
        query: The user question.
        retrieved_summaries: Summaries of the retrieved nodes.
        reference: Ground-truth reference text.
        max_contexts: Max number of contexts to evaluate (limits LLM cost).
                      Top-ranked contexts are kept. Default 5.

    Returns:
        SummaryRetrievalMetrics with scores.
    """
    if not retrieved_summaries:
        return SummaryRetrievalMetrics()

    # Limit contexts to control LLM calls
    truncated = retrieved_summaries[:max_contexts]

    # Build the sample with the fields each metric needs
    sample = SingleTurnSample(
        user_input=query,
        retrieved_contexts=truncated,
        reference=reference,
        reference_contexts=[reference],
        # response is required by some metrics; use empty string since we're
        # evaluating retrieval, not generation
        response="",
    )

    llm = _build_ragas_llm()
    result = SummaryRetrievalMetrics()

    # --- LLMContextPrecisionWithoutReference --------------------------------
    # Judges whether retrieved contexts are useful for the query.
    # Single LLM call that returns a verdict per context, then computes
    # average precision score. Does NOT need reference.
    try:
        scorer = LLMContextPrecisionWithoutReference(llm=llm)
        score = await scorer.single_turn_ascore(sample)
        result.context_precision = float(score)
        logger.info(f"  ContextPrecision: {score:.4f}")
    except Exception as e:
        logger.warning(f"LLMContextPrecisionWithoutReference failed: {str(e)[:200]}")

    # Small delay to avoid rate limits
    await asyncio.sleep(2)

    # --- LLMContextRecall ---------------------------------------------------
    # Decomposes reference into claims, checks if each claim is supported
    # by the retrieved contexts. Typically 1-2 LLM calls.
    try:
        scorer = LLMContextRecall(llm=llm)
        score = await scorer.single_turn_ascore(sample)
        result.context_recall = float(score)
        logger.info(f"  ContextRecall: {score:.4f}")
    except Exception as e:
        logger.warning(f"LLMContextRecall failed: {str(e)[:200]}")

    # --- NonLLMContextRecall ------------------------------------------------
    # Word-overlap based recall (no LLM needed). Fast baseline.
    try:
        scorer = NonLLMContextRecall()
        score = await scorer.single_turn_ascore(sample)
        result.nonllm_context_recall = float(score)
        logger.info(f"  NonLLMContextRecall: {score:.4f}")
    except Exception as e:
        logger.warning(f"NonLLMContextRecall failed: {str(e)[:200]}")

    return result


if __name__ == "__main__":
    # Quick deterministic-metrics test
    retrieved = ["uri1", "uri2", "uri3", "uri4", "uri5"]
    relevant = ["uri2", "uri4", "uri6"]

    metrics = compute_all_retrieval_metrics(retrieved, relevant)
    print("Deterministic IR metrics:")
    for k, v in metrics.to_dict().items():
        if v is not None:
            print(f"  {k}: {v:.4f}")

    # Quick Ragas ID-based test
    async def _test_ragas_id():
        id_metrics = await compute_ragas_id_metrics(retrieved, relevant)
        print("\nRagas ID-based (cross-validation):")
        for k, v in id_metrics.items():
            print(f"  {k}: {v}")

    asyncio.run(_test_ragas_id())