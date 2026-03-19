import json
import re
from typing import List, Dict
from pydantic import ValidationError
from src.schemas.node import SemanticSummary, Node
from src.core.config import Settings

class SemanticEngine:
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()

    def _extract_json(self, text: str) -> str:
        """Extract JSON from LLM response, handling markdown code blocks."""
        text = text.strip()
        
        # Try to extract JSON from markdown code blocks (```json ... ``` or ``` ... ```)
        code_block_pattern = r'```(?:json)?\s*([\s\S]*?)\s*```'
        match = re.search(code_block_pattern, text)
        if match:
            return match.group(1).strip()
        
        # If no code block, try to find JSON object directly
        # Look for content between first { and last }
        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end != -1 and end > start:
            return text[start:end + 1]
        
        # Return as-is if no JSON structure found
        return text
    
    def generate_semantics(self, nodes: List[Node]) -> Dict[str, SemanticSummary]:
        results = {}
        for node in nodes:
            try:
                if not node.code_snippet:
                    continue
                summary = self.generate(node)
                results[node.uri] = summary
            except ValidationError as e:
                print(f"Failed to generate semantics for node {node.uri}: {e}")
        return results

    def generate(self, node: Node) -> SemanticSummary:
        llm = self.config.get_llm()

        schema_hint = {
            "purpose": "string",
            "feature_domain": "string",
            "complexity_score": "integer between 1-10, calculated as Cyclomatic Complexity: Start at 1, then add 1 for each if/elif, loop, case, catch, and logical &&/||",
            "is_cross_repo_candidate": """set to T if this node shows ANY of these signals:
  * Makes HTTP or gRPC calls to an external URL or service
  * Publishes or consumes messages on a queue (RabbitMQ, Kafka, SQS, etc.)
  * Uses a service client class (e.g. PaymentClient, AuthServiceStub, EmailService)
  * Reads a service URL or endpoint from environment variables (os.getenv, os.environ)
  * Imports a package that appears to be a client SDK for an external service
  * Contains hardcoded URLs to other services (http://, https://, grpc://)
Set to F if the node is purely internal logic with no external service communication.
""",
            # "side_effects": "string|null",
            # "technical_tags": ["string", "..."],
            # "extracted_claims": ["string", "..."],
        }

        prompt_content = f"""
You are an AI technical writer. Produce a high-level semantic analysis of the code.

Return ONLY valid JSON (no markdown, no extra text) matching this shape:
{json.dumps(schema_hint, indent=2)}

Rules:
- Do not mention bugs, errors, or syntax issues.
- Do not suggest improvements or refactors.
- Do not include code snippets.

Code:
{node.code_snippet}
""".strip()

        raw = llm.call(prompt_content)  # expected to be JSON text

        # Clean up the response - extract JSON from markdown blocks if present
        cleaned_json = self._extract_json(raw)

        # Parse + validate into your Pydantic model
        try:
            return SemanticSummary.model_validate_json(cleaned_json)
        except ValidationError as e:
            # Log the issue for debugging
            print(f"Failed to parse LLM response for node {node.uri}: {e}")
            print(f"Raw response: {raw[:500]}...")
            raise