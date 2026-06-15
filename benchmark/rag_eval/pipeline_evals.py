"""
Main evaluation script for indexing pipeline RAG evaluation.

Evaluates:
1. Retrieval quality: Precision@k, Recall@k, MRR, NDCG
2. Generation quality: Faithfulness, Response Relevancy, Factual Correctness
"""

import os
import sys
import time
import json
import asyncio
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict

from dotenv import load_dotenv

# Load environment variables
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")

# Add paths
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from retrieval_metrics import (
    IndexingPipelineRetriever,
    compute_all_retrieval_metrics,
    aggregate_metrics,
    RetrievalMetrics,
)
from generation_pipeline import RAGGenerator, build_context_strings
from generation_metrics import GenerationMetricsEvaluator, aggregate_generation_metrics

# Import dataset - use direct path import to avoid conflict with evals.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "evals" / "datasets"))
from lms_clustering_eval_dataset import data_samples

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Complete evaluation result for a single query."""
    query: str
    ground_truth_uris: List[str]
    grading_notes: str
    
    # Retrieval results
    retrieved_uris: List[str]
    retrieval_scores: List[float]
    retrieval_metrics: Dict[str, float]
    
    # Generation results
    generated_answer: str
    generation_metrics: Dict[str, Optional[float]]
    
    # Metadata
    timestamp: str
    
    # Cost and Latency
    cost_usd: float = 0.0
    latency_seconds: float = 0.0


class PipelineEvaluator:
    """Main evaluator for the indexing pipeline."""
    
    def __init__(
        self,
        retriever: Optional[IndexingPipelineRetriever] = None,
        generator: Optional[RAGGenerator] = None,
        gen_evaluator: Optional[GenerationMetricsEvaluator] = None,
        top_k: int = 20,
        evaluate_generation: bool = True,
    ):
        """
        Args:
            retriever: Node retriever (defaults to text-based search)
            generator: RAG generator
            gen_evaluator: Generation metrics evaluator
            top_k: Number of nodes to retrieve
            evaluate_generation: Whether to run generation evaluation (slower)
        """
        self.retriever = retriever or IndexingPipelineRetriever(use_code_search=False)
        self.generator = generator or RAGGenerator(include_code=False)
        self.gen_evaluator = gen_evaluator
        self.top_k = top_k
        self.evaluate_generation = evaluate_generation
        
        if evaluate_generation and not gen_evaluator:
            self.gen_evaluator = GenerationMetricsEvaluator()
    
    async def evaluate_single(self, sample: Dict[str, Any]) -> EvaluationResult:
        """
        Evaluate a single query sample.
        
        Args:
            sample: Dict with 'question', 'ground_truth_uris', 'grading_notes'
        
        Returns:
            EvaluationResult with all metrics
        """
        query = sample["question"]
        ground_truth_uris = sample["ground_truth_uris"]
        grading_notes = sample["grading_notes"]
        
        logger.info(f"Evaluating: {query[:50]}...")
        
        # Step 1: Retrieve nodes
        retrieval_start = time.perf_counter()
        try:
            retrieval_result = self.retriever.retrieve(query, top_k=self.top_k)
            retrieved_uris = retrieval_result.retrieved_uris
            retrieval_scores = retrieval_result.scores
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            retrieved_uris = []
            retrieval_scores = []
        retrieval_latency = time.perf_counter() - retrieval_start
        
        # Step 2: Compute retrieval metrics
        retrieval_metrics = compute_all_retrieval_metrics(retrieved_uris, ground_truth_uris)
        
        # Step 3: Generate answer
        generated_answer = ""
        generation_metrics = {}
        gen_latency = 0.0
        gen_cost = 0.0
        eval_latency = 0.0
        eval_cost = 0.0
        
        if self.evaluate_generation and retrieved_uris:
            try:
                gen_result = self.generator.generate(query, retrieved_uris)
                generated_answer = gen_result.answer
                gen_latency = gen_result.latency_seconds
                gen_cost = gen_result.cost_usd
                
                # Step 4: Evaluate generation
                if self.gen_evaluator:
                    context_strings = build_context_strings(gen_result.contexts)
                    gen_metrics = await self.gen_evaluator.evaluate_single(
                        query=query,
                        response=generated_answer,
                        contexts=context_strings,
                        reference=grading_notes,  # Use grading notes as reference
                    )
                    generation_metrics = gen_metrics.to_dict()
                    eval_latency = gen_metrics.latency_seconds
                    eval_cost = gen_metrics.cost_usd
            except Exception as e:
                logger.error(f"Generation evaluation failed: {e}")
                generation_metrics = {"error": str(e)}
        
        total_latency = retrieval_latency + gen_latency + eval_latency
        total_cost = gen_cost + eval_cost
        
        return EvaluationResult(
            query=query,
            ground_truth_uris=ground_truth_uris,
            grading_notes=grading_notes,
            retrieved_uris=retrieved_uris,
            retrieval_scores=retrieval_scores,
            retrieval_metrics=retrieval_metrics.to_dict(),
            generated_answer=generated_answer,
            generation_metrics=generation_metrics,
            cost_usd=total_cost,
            latency_seconds=total_latency,
            timestamp=datetime.utcnow().isoformat() + "Z",
        )
    
    async def evaluate_dataset(
        self,
        samples: List[Dict[str, Any]],
        save_results: bool = True,
        output_dir: str = "evals/experiments",
    ) -> Dict[str, Any]:
        """
        Evaluate all samples in the dataset.
        
        Args:
            samples: List of query samples
            save_results: Whether to save results to file
            output_dir: Directory for output files
        
        Returns:
            Dict with individual results and aggregated metrics
        """
        results = []
        retrieval_metrics_list = []
        generation_metrics_list = []
        
        for i, sample in enumerate(samples):
            logger.info(f"Processing sample {i+1}/{len(samples)}")
            
            try:
                result = await self.evaluate_single(sample)
                results.append(asdict(result))
                
                # Collect for aggregation
                retrieval_metrics_list.append(
                    RetrievalMetrics(**{k.replace("@", "_at_"): v for k, v in result.retrieval_metrics.items() if not k.startswith("mean_")})
                )
                
                if result.generation_metrics and "error" not in result.generation_metrics:
                    from generation_metrics import GenerationMetricsResult
                    generation_metrics_list.append(GenerationMetricsResult(**result.generation_metrics))
                    
            except Exception as e:
                logger.error(f"Failed to evaluate sample {i+1}: {e}")
                results.append({
                    "query": sample["question"],
                    "error": str(e),
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                })
        
        # Aggregate metrics
        agg_retrieval = aggregate_metrics(retrieval_metrics_list) if retrieval_metrics_list else {}
        agg_generation = aggregate_generation_metrics(generation_metrics_list) if generation_metrics_list else {}
        
        # Aggregate Cost & Latency
        valid_results = [r for r in results if "error" not in r]
        total_experiment_cost = sum(r.get("cost_usd", 0.0) for r in valid_results)
        total_experiment_latency = sum(r.get("latency_seconds", 0.0) for r in valid_results)
        mean_cost = total_experiment_cost / len(valid_results) if valid_results else 0.0
        mean_latency = total_experiment_latency / len(valid_results) if valid_results else 0.0

        final_results = {
            "experiment_name": f"pipeline_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "config": {
                "top_k": self.top_k,
                "evaluate_generation": self.evaluate_generation,
                "num_samples": len(samples),
            },
            "aggregated_metrics": {
                "retrieval": agg_retrieval,
                "generation": agg_generation,
                "total_cost_usd": total_experiment_cost,
                "mean_cost_usd": mean_cost,
                "total_latency_seconds": total_experiment_latency,
                "mean_latency_seconds": mean_latency,
            },
            "individual_results": results,
        }
        
        # Save results
        if save_results:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            filename = f"pipeline_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            filepath = output_path / filename
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(final_results, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Results saved to: {filepath}")
            
            # Also save as CSV for easy viewing
            self._save_csv_summary(final_results, output_path)
        
        return final_results
    
    def _save_csv_summary(
        self,
        final_results: Dict[str, Any],
        output_path: Path
    ):
        """Save a CSV summary of results."""
        import csv
        
        results = final_results["individual_results"]
        agg_metrics = final_results["aggregated_metrics"]
        agg_retrieval = agg_metrics.get("retrieval", {})
        agg_generation = agg_metrics.get("generation", {})
        
        total_cost = agg_metrics.get("total_cost_usd", 0.0)
        mean_cost = agg_metrics.get("mean_cost_usd", 0.0)
        total_latency = agg_metrics.get("total_latency_seconds", 0.0)
        mean_latency = agg_metrics.get("mean_latency_seconds", 0.0)
        
        filename = f"{final_results['experiment_name']}_summary.csv"
        filepath = output_path / filename
        
        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow([
                "query", 
                "precision@1", "precision@5", "precision@10", "precision@20",
                "recall@1", "recall@5", "recall@10", "recall@20",
                "mrr", "ndcg@10", "hit_rate@10",
                "faithfulness", "response_relevancy", "factual_correctness",
                "cost_usd", "latency_seconds",
                "num_retrieved", "num_ground_truth"
            ])
            
            # Individual results
            for r in results:
                if "error" in r:
                    continue
                    
                rm = r.get("retrieval_metrics", {})
                gm = r.get("generation_metrics", {})
                
                writer.writerow([
                    r.get("query", "")[:100],
                    rm.get("precision@1", ""),
                    rm.get("precision@5", ""),
                    rm.get("precision@10", ""),
                    rm.get("precision@20", ""),
                    rm.get("recall@1", ""),
                    rm.get("recall@5", ""),
                    rm.get("recall@10", ""),
                    rm.get("recall@20", ""),
                    rm.get("mrr", ""),
                    rm.get("ndcg@10", ""),
                    rm.get("hit_rate@10", ""),
                    gm.get("faithfulness", ""),
                    gm.get("response_relevancy", ""),
                    gm.get("factual_correctness", ""),
                    f"{r.get('cost_usd', 0.0):.6f}",
                    f"{r.get('latency_seconds', 0.0):.2f}",
                    len(r.get("retrieved_uris", [])),
                    len(r.get("ground_truth_uris", [])),
                ])
            
            # Aggregated row
            writer.writerow([])
            writer.writerow(["=== AGGREGATED METRICS ==="])
            writer.writerow([
                "MEAN / TOTAL",
                agg_retrieval.get("mean_precision_at_1", ""),
                agg_retrieval.get("mean_precision_at_5", ""),
                agg_retrieval.get("mean_precision_at_10", ""),
                agg_retrieval.get("mean_precision_at_20", ""),
                agg_retrieval.get("mean_recall_at_1", ""),
                agg_retrieval.get("mean_recall_at_5", ""),
                agg_retrieval.get("mean_recall_at_10", ""),
                agg_retrieval.get("mean_recall_at_20", ""),
                agg_retrieval.get("mean_mrr", ""),
                agg_retrieval.get("mean_ndcg_at_10", ""),
                agg_retrieval.get("mean_hit_rate_at_10", ""),
                agg_generation.get("mean_faithfulness", ""),
                agg_generation.get("mean_response_relevancy", ""),
                agg_generation.get("mean_factual_correctness", ""),
                f"Total: {total_cost:.6f} / Mean: {mean_cost:.6f}",
                f"Total: {total_latency:.2f} / Mean: {mean_latency:.2f}",
            ])
        
        logger.info(f"CSV summary saved to: {filepath}")


async def main():
    """Run the full pipeline evaluation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate indexing pipeline RAG")
    parser.add_argument("--top-k", type=int, default=20, help="Number of nodes to retrieve")
    parser.add_argument("--no-generation", action="store_true", help="Skip generation evaluation")
    parser.add_argument("--dry-run", action="store_true", help="Test with first 2 samples only")
    parser.add_argument("--output-dir", type=str, default="evals/experiments", help="Output directory")
    
    args = parser.parse_args()
    
    # Select samples
    samples = data_samples[:2] if args.dry_run else data_samples
    
    logger.info(f"Starting evaluation with {len(samples)} samples")
    logger.info(f"Top-K: {args.top_k}, Generation Eval: {not args.no_generation}")
    
    evaluator = PipelineEvaluator(
        top_k=args.top_k,
        evaluate_generation=not args.no_generation,
    )
    
    results = await evaluator.evaluate_dataset(
        samples=samples,
        save_results=True,
        output_dir=args.output_dir,
    )
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)
    
    print("\n📊 Retrieval Metrics (Mean):")
    for k, v in results["aggregated_metrics"]["retrieval"].items():
        if v is not None:
            print(f"  {k}: {v:.4f}")
    
    print("\n📝 Generation Metrics (Mean):")
    for k, v in results["aggregated_metrics"]["generation"].items():
        if v is not None:
            print(f"  {k}: {v:.4f}")
            
    print("\n💰 Cost & Latency Metrics:")
    print(f"  Total Cost (USD):  ${results['aggregated_metrics']['total_cost_usd']:.6f}")
    print(f"  Mean Cost (USD):   ${results['aggregated_metrics']['mean_cost_usd']:.6f}")
    print(f"  Total Latency (s): {results['aggregated_metrics']['total_latency_seconds']:.2f}s")
    print(f"  Mean Latency (s):  {results['aggregated_metrics']['mean_latency_seconds']:.2f}s")
    
    print(f"\n✅ Results saved to: {args.output_dir}/")


if __name__ == "__main__":
    asyncio.run(main())