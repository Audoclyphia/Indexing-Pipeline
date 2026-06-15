"""
RAG Generation pipeline for indexing pipeline evaluation.

Takes retrieved nodes and generates answers using LLM.
"""

import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from mcp_test.tools.kg_tools import KG_tools


def _estimate_tokens(text: str) -> int:
    """Estimate token count using tiktoken when available, else fallback to character length."""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(str(text)))
    except ImportError:
        return max(1, int(len(str(text)) / 3.5))


@dataclass
class GenerationContext:
    """Context built from retrieved nodes for generation."""
    uri: str
    name: str
    kind: str
    summary_purpose: str
    summary_feature_domain: str
    code_snippet: Optional[str] = None


@dataclass 
class GenerationResult:
    """Result of RAG generation."""
    query: str
    answer: str
    contexts: List[GenerationContext]
    context_text: str  # Formatted context string sent to LLM
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_seconds: float = 0.0


class RAGGenerator:
    """RAG Generator using retrieved nodes as context."""
    
    def __init__(
        self,
        llm_client: Optional[OpenAI] = None,
        model: Optional[str] = None,
        include_code: bool = False,
        max_context_tokens: int = 4000,
    ):
        """
        Args:
            llm_client: OpenAI-compatible client (defaults to OpenRouter)
            model: Model name (defaults to OPENROUTER_MODEL env var)
            include_code: Whether to include code snippets in context
            max_context_tokens: Approximate max tokens for context
        """
        self.client = llm_client or OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ.get("OPENROUTER_API_KEY")
        )
        self.model = model or os.environ.get("OPENROUTER_MODEL", "google/gemini-2.0-flash-001")
        self.include_code = include_code
        self.max_context_tokens = max_context_tokens
    
    def _fetch_node_details(self, uris: List[str]) -> List[GenerationContext]:
        """Fetch full node details from knowledge graph."""
        if not uris:
            return []
        
        # Get summary details
        result = KG_tools.get_node_details(uris)
        if result["status"] == "fail":
            return []
        
        nodes_map = {n["uri"]: n for n in result["nodes"]}
        
        # Optionally get code snippets
        code_map = {}
        if self.include_code:
            code_result = KG_tools.get_node_code_details(uris)
            if code_result["status"] == "pass":
                code_map = {n["uri"]: n.get("code_snippet") for n in code_result["nodes"]}
        
        contexts = []
        for uri in uris:
            if uri in nodes_map:
                node = nodes_map[uri]
                contexts.append(GenerationContext(
                    uri=uri,
                    name=node.get("name", ""),
                    kind=node.get("kind", ""),
                    summary_purpose=node.get("summary_purpose", "") or "",
                    summary_feature_domain=node.get("summary_feature_domain", "") or "",
                    code_snippet=code_map.get(uri),
                ))
        
        return contexts
    
    def _format_context(self, contexts: List[GenerationContext]) -> str:
        """Format contexts into a string for the LLM prompt."""
        if not contexts:
            return "No relevant code elements found."
        
        parts = []
        for i, ctx in enumerate(contexts, 1):
            part = f"""
### Code Element {i}: {ctx.name}
- **Type**: {ctx.kind}
- **URI**: {ctx.uri}
- **Purpose**: {ctx.summary_purpose}
- **Feature Domain**: {ctx.summary_feature_domain}
"""
            if self.include_code and ctx.code_snippet:
                # Truncate code if too long
                code = ctx.code_snippet[:500] + "..." if len(ctx.code_snippet) > 500 else ctx.code_snippet
                part += f"""
```
{code}
```
"""
            parts.append(part.strip())
        
        return "\n\n".join(parts)
    
    def _build_prompt(self, query: str, context_text: str) -> str:
        """Build the RAG prompt."""
        return f"""You are a code assistant helping developers understand a codebase. 
Answer the question based ONLY on the provided code context. If the context doesn't contain enough information, say so.

## Retrieved Code Context:
{context_text}

## Question:
{query}

## Answer:
Provide a clear, concise answer based on the code context above."""
    
    def generate(
        self, 
        query: str, 
        retrieved_uris: List[str],
        max_contexts: int = 10
    ) -> GenerationResult:
        """
        Generate an answer using retrieved nodes as context.
        
        Args:
            query: User question
            retrieved_uris: URIs of retrieved nodes (ordered by relevance)
            max_contexts: Maximum number of contexts to include
        
        Returns:
            GenerationResult with answer and context information
        """
        start_time = time.perf_counter()
        
        # Fetch node details
        contexts = self._fetch_node_details(retrieved_uris[:max_contexts])
        
        # Format context
        context_text = self._format_context(contexts)
        
        # Build prompt
        prompt = self._build_prompt(query, context_text)
        
        input_tokens = 0
        output_tokens = 0
        
        # Generate response
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful code assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=1000,
            )
            answer = response.choices[0].message.content.strip()
            
            # Extract token usage if available
            if hasattr(response, "usage") and response.usage:
                input_tokens = getattr(response.usage, "prompt_tokens", 0) or 0
                output_tokens = getattr(response.usage, "completion_tokens", 0) or 0
            else:
                input_tokens = _estimate_tokens(prompt)
                output_tokens = _estimate_tokens(answer)
        except Exception as e:
            answer = f"Generation failed: {str(e)}"
            input_tokens = _estimate_tokens(prompt)
            output_tokens = _estimate_tokens(answer)
            
        latency_seconds = time.perf_counter() - start_time
        
        # Cost calculation ($0.14 per 1M input tokens, $0.28 per 1M output tokens)
        input_cost = (input_tokens / 1_000_000) * 0.14
        output_cost = (output_tokens / 1_000_000) * 0.28
        cost_usd = input_cost + output_cost
        
        return GenerationResult(
            query=query,
            answer=answer,
            contexts=contexts,
            context_text=context_text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            latency_seconds=latency_seconds,
        )


def build_context_strings(contexts: List[GenerationContext]) -> List[str]:
    """
    Convert GenerationContext list to strings for Ragas metrics.
    
    Ragas Faithfulness expects 'contexts' as List[str].
    """
    return [
        f"{ctx.name} ({ctx.kind}): {ctx.summary_purpose} {ctx.summary_feature_domain}"
        for ctx in contexts
    ]


if __name__ == "__main__":
    # Quick test
    generator = RAGGenerator(include_code=False)
    
    # Test with a sample query (requires Neo4j connection)
    test_uris = [
        "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/Sigmoid.java#CLASS:Sigmoid"
    ]
    
    result = generator.generate(
        query="What activation functions are available?",
        retrieved_uris=test_uris
    )
    
    print(f"Query: {result.query}")
    print(f"Answer: {result.answer[:200]}...")
    print(f"Contexts used: {len(result.contexts)}")