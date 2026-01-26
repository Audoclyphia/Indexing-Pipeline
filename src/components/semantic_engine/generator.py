import json
from pydantic import ValidationError
from src.schemas.node import SemanticSummary, Node
from src.core.config import Settings

class SemanticEngine:
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()

    def generate(self, node: Node) -> SemanticSummary:
        llm = self.config.get_llm()

        schema_hint = {
            "purpose": "string",
            "side_effects": "string|null",
            "complexity_score": "High|Medium|Low|null",
            "technical_tags": ["string", "..."],
            "extracted_claims": ["string", "..."],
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

        # Parse + validate into your Pydantic model
        try:
            return SemanticSummary.model_validate_json(raw)
        except ValidationError:
            # If your LLM sometimes wraps JSON in text, you can add a cleanup step here
            # or implement a retry with a "return only JSON" correction prompt.
            raise