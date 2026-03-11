"""
Generation metrics for evaluating RAG answer quality.

Uses Ragas metrics:
- Faithfulness: Is the answer grounded in the retrieved context?
- AnswerRelevancy: Is the answer relevant to the question?
- FactualCorrectness: Does the answer match the reference answer?
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from dotenv import load_dotenv

# Load environment variables
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")

# Ragas imports
from ragas import SingleTurnSample
from ragas.metrics import (
    Faithfulness,
    # ResponseRelevancy, 
    FactualCorrectness,
    SemanticSimilarity,
)
from ragas.llms import LangchainLLMWrapper
# from ragas.embeddings import LangchainEmbeddingsWrapper

# LangChain for Ragas integration
from local_llm import get_local_llm

from src.services.embedding.sentence_transformer import SentenceTransformerEmbedding

@dataclass
class GenerationMetricsResult:
    """Container for generation metric scores."""
    faithfulness: Optional[float]
    response_relevancy: Optional[float]
    factual_correctness: Optional[float]
    semantic_similarity: Optional[float]
    
    def to_dict(self) -> Dict[str, Optional[float]]:
        return {
            "faithfulness": self.faithfulness,
            "response_relevancy": self.response_relevancy,
            "factual_correctness": self.factual_correctness,
            "semantic_similarity": self.semantic_similarity,
        }


class GenerationMetricsEvaluator:
    """Evaluator for RAG generation quality using Ragas metrics."""
    
    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: str = "https://openrouter.ai/api/v1",
    ):
        """
        Args:
            model: LLM model for evaluation (defaults to OPENROUTER_MODEL)
            api_key: API key (defaults to OPENROUTER_API_KEY)
            base_url: API base URL
        """
        self.model = model or os.environ.get("LOCAL_HF_MODEL", "Qwen/Qwen2.5-3B-Instruct")
        
        # Initialize LangChain LLM for Ragas
        from ragas.llms import LangchainLLMWrapper
        self.llm = LangchainLLMWrapper(get_local_llm())
        
        try:
            self.embeddings = SentenceTransformerEmbedding()
        except Exception:
            self.embeddings = None
        
        # Initialize metrics
        self.faithfulness = Faithfulness(llm=self.llm)
        # self.response_relevancy = ResponseRelevancy(llm=self.llm, embeddings=self.embeddings) if self.embeddings else None
        self.factual_correctness = FactualCorrectness(llm=self.llm)
        self.semantic_similarity = SemanticSimilarity(embeddings=self.embeddings) if self.embeddings else None
    
    async def evaluate_single(
        self,
        query: str,
        response: str,
        contexts: List[str],
        reference: Optional[str] = None,
    ) -> GenerationMetricsResult:
        """
        Evaluate a single RAG response.
        
        Args:
            query: User question
            response: Generated answer
            contexts: List of context strings used for generation
            reference: Optional reference/expected answer for factual correctness
        
        Returns:
            GenerationMetricsResult with all metric scores
        """
        # Create Ragas sample
        sample = SingleTurnSample(
            user_input=query,
            response=response,
            retrieved_contexts=contexts,
            reference=reference,
        )
        
        results = GenerationMetricsResult(
            faithfulness=None,
            response_relevancy=None,
            factual_correctness=None,
            semantic_similarity=None,
        )
        
        import logging
        logger = logging.getLogger(__name__)
        
        # Compute faithfulness
        try:
            logger.info("  Computing Faithfulness...")
            results.faithfulness = await self.faithfulness.single_turn_ascore(sample)
            logger.info(f"  Faithfulness: {results.faithfulness:.4f}")
        except Exception as e:
            logger.error(f"  Faithfulness evaluation failed: {e}")
        
        # Compute response relevancy
        if hasattr(self, 'response_relevancy') and self.response_relevancy:
            try:
                logger.info("  Computing Response Relevancy...")
                results.response_relevancy = await self.response_relevancy.single_turn_ascore(sample)
                logger.info(f"  Response Relevancy: {results.response_relevancy:.4f}")
            except Exception as e:
                logger.error(f"  Response relevancy evaluation failed: {e}")
        
        # Compute factual correctness (requires reference)
        if reference:
            try:
                logger.info("  Computing Factual Correctness...")
                results.factual_correctness = await self.factual_correctness.single_turn_ascore(sample)
                logger.info(f"  Factual Correctness: {results.factual_correctness:.4f}")
            except Exception as e:
                logger.error(f"  Factual correctness evaluation failed: {e}")
        
        # Compute semantic similarity (requires reference)
        if reference and hasattr(self, 'semantic_similarity') and self.semantic_similarity:
            try:
                logger.info("  Computing Semantic Similarity...")
                results.semantic_similarity = await self.semantic_similarity.single_turn_ascore(sample)
                logger.info(f"  Semantic Similarity: {results.semantic_similarity:.4f}")
            except Exception as e:
                logger.error(f"  Semantic similarity evaluation failed: {e}")
        
        return results
    
    def evaluate_single_sync(
        self,
        query: str,
        response: str,
        contexts: List[str],
        reference: Optional[str] = None,
    ) -> GenerationMetricsResult:
        """Synchronous wrapper for evaluate_single."""
        import asyncio
        return asyncio.run(self.evaluate_single(query, response, contexts, reference))


def aggregate_generation_metrics(
    all_results: List[GenerationMetricsResult]
) -> Dict[str, Optional[float]]:
    """
    Aggregate generation metrics across multiple queries.
    
    Args:
        all_results: List of GenerationMetricsResult from individual queries
    
    Returns:
        Dictionary with mean values for each metric
    """
    if not all_results:
        return {}
    
    metrics = ["faithfulness", "response_relevancy", "factual_correctness", "semantic_similarity"]
    aggregated = {}
    
    for metric in metrics:
        values = [getattr(r, metric) for r in all_results if getattr(r, metric) is not None]
        if values:
            aggregated[f"mean_{metric}"] = sum(values) / len(values)
        else:
            aggregated[f"mean_{metric}"] = None
    
    return aggregated


if __name__ == "__main__":
    import asyncio
    
    async def test():
        evaluator = GenerationMetricsEvaluator()
        
        result = await evaluator.evaluate_single(
            query="What activation functions are available?",
            response="The library includes Sigmoid, ReLU, Tanh, and Linear activation functions.",
            contexts=["Sigmoid class implements activation function", "ReLU provides rectified linear unit"],
            reference="Available activation functions include Sigmoid, ReLU, Tanh, and Linear."
        )
        
        print("Generation metrics:")
        for k, v in result.to_dict().items():
            print(f"  {k}: {v}")
    
    asyncio.run(test())