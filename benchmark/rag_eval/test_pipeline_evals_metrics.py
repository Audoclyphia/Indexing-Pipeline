import os
import sys
import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from pathlib import Path

# Add the parent directory and project root to the path so we can import from rag_eval and root directories
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from generation_pipeline import RAGGenerator, GenerationResult
from generation_metrics import GenerationMetricsEvaluator, GenerationMetricsResult
from pipeline_evals import PipelineEvaluator, EvaluationResult


def test_rag_generator_cost_and_latency_tracking():
    """Test that RAGGenerator tracks latency and calculates LLM costs correctly."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Test answer"
    
    # Mock token usage returned in OpenAI API response
    mock_response.usage = MagicMock()
    mock_response.usage.prompt_tokens = 1000
    mock_response.usage.completion_tokens = 500
    
    mock_client.chat.completions.create.return_value = mock_response
    
    generator = RAGGenerator(llm_client=mock_client, model="test-model")
    
    # Mock _fetch_node_details to avoid DB/KG dependencies
    with patch.object(generator, "_fetch_node_details", return_value=[]):
        result = generator.generate("What is X?", ["uri1"])
        
        # Verify basic results
        assert result.answer == "Test answer"
        assert result.input_tokens == 1000
        assert result.output_tokens == 500
        assert result.latency_seconds > 0.0
        
        # Verify cost: (1000/1M)*0.14 + (500/1M)*0.28 = 0.00014 + 0.00014 = 0.00028
        expected_cost = (1000 / 1_000_000) * 0.14 + (500 / 1_000_000) * 0.28
        assert abs(result.cost_usd - expected_cost) < 1e-9


@pytest.mark.asyncio
async def test_generation_metrics_cost_and_latency_tracking():
    """Test that GenerationMetricsEvaluator tracks latency and costs via callbacks."""
    evaluator = GenerationMetricsEvaluator(model="test-model", api_key="test-key")
    
    # Mock single_turn_ascore for metrics to avoid actual LLM calls
    evaluator.faithfulness = MagicMock()
    evaluator.faithfulness.single_turn_ascore = AsyncMock(return_value=0.9)
    evaluator.response_relevancy = MagicMock()
    evaluator.response_relevancy.single_turn_ascore = AsyncMock(return_value=0.85)
    evaluator.factual_correctness = MagicMock()
    evaluator.factual_correctness.single_turn_ascore = AsyncMock(return_value=0.95)
    evaluator.semantic_similarity = MagicMock()
    evaluator.semantic_similarity.single_turn_ascore = AsyncMock(return_value=0.9)
    
    # Mock the Langchain callback manager to simulate token count accumulation
    mock_cb = MagicMock()
    mock_cb.prompt_tokens = 2000
    mock_cb.completion_tokens = 1000
    
    with patch("generation_metrics.get_openai_callback") as mock_get_cb:
        mock_get_cb.return_value.__enter__.return_value = mock_cb
        
        results = await evaluator.evaluate_single(
            query="What is X?",
            response="Answer",
            contexts=["Context"],
            reference="Expected Answer"
        )
        
        assert results.faithfulness == 0.9
        assert results.latency_seconds > 0.0
        
        # Verify cost calculation: (2000/1M)*0.14 + (1000/1M)*0.28 = 0.00028 + 0.00028 = 0.00056
        expected_cost = (2000 / 1_000_000) * 0.14 + (1000 / 1_000_000) * 0.28
        assert abs(results.cost_usd - expected_cost) < 1e-9


@pytest.mark.asyncio
async def test_pipeline_evaluator_cost_and_latency_aggregation(tmp_path):
    """Test that PipelineEvaluator aggregates cost and latency across query datasets."""
    mock_retriever = MagicMock()
    mock_retrieval_result = MagicMock()
    mock_retrieval_result.retrieved_uris = ["uri1"]
    mock_retrieval_result.scores = [0.9]
    mock_retriever.retrieve.return_value = mock_retrieval_result
    
    mock_generator = MagicMock()
    mock_gen_result = GenerationResult(
        query="What is X?",
        answer="Answer",
        contexts=[],
        context_text="Context",
        input_tokens=100,
        output_tokens=50,
        cost_usd=0.0001,
        latency_seconds=1.5
    )
    mock_generator.generate.return_value = mock_gen_result
    
    mock_gen_evaluator = MagicMock()
    mock_eval_result = GenerationMetricsResult(
        faithfulness=0.8,
        response_relevancy=0.9,
        factual_correctness=0.85,
        semantic_similarity=0.9,
        cost_usd=0.0003,
        latency_seconds=2.5
    )
    mock_gen_evaluator.evaluate_single = AsyncMock(return_value=mock_eval_result)
    
    evaluator = PipelineEvaluator(
        retriever=mock_retriever,
        generator=mock_generator,
        gen_evaluator=mock_gen_evaluator,
        evaluate_generation=True
    )
    
    samples = [
        {"question": "Q1", "ground_truth_uris": ["uri1"], "grading_notes": "N1"},
        {"question": "Q2", "ground_truth_uris": ["uri1"], "grading_notes": "N2"},
    ]
    
    output_dir = tmp_path / "experiments"
    
    # Run evaluation
    results = await evaluator.evaluate_dataset(
        samples=samples,
        save_results=True,
        output_dir=str(output_dir)
    )
    
    # Verify aggregation
    # Cost per sample: generator cost (0.0001) + evaluator cost (0.0003) = 0.0004
    # Total for 2 samples = 0.0008
    assert abs(results["aggregated_metrics"]["total_cost_usd"] - 0.0008) < 1e-9
    assert abs(results["aggregated_metrics"]["mean_cost_usd"] - 0.0004) < 1e-9
    
    # Latency per sample: retrieval latency + gen latency (1.5) + eval latency (2.5)
    # Total should be at least 2 * (1.5 + 2.5) = 8.0 seconds
    assert results["aggregated_metrics"]["total_latency_seconds"] >= 8.0
    
    # Verify file emission
    experiments_files = list(output_dir.glob("*.json"))
    csv_files = list(output_dir.glob("*.csv"))
    assert len(experiments_files) == 1
    assert len(csv_files) == 1
