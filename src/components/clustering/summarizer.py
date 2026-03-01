from src.core.config import Settings

from typing import List

from src.schemas.node import Node, SemanticSummary

class Summarizer:
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()
        self.llm = self.config.get_llm()
        
    def summarize_node(self, representatives: List[Node]) -> SemanticSummary:
        purposes = [node.summary.purpose for node in representatives if node.summary]
        
        prompt = f"""
You are a technical writer summarizing a group of related code elements that together implement a single feature.
You will be given the purposes of each code element in the group (extracted from functions, classes, or modules).
Your task is to write a concise but informative summary of the overall feature that these elements collectively provide.

**Guidelines:**
- The summary should be 1–2 sentences, capturing the primary user‑facing capability or system functionality.
- Synthesize the individual purposes into a coherent whole—do not simply concatenate them.
- Use language suitable for a README's "Features" section.
- Base your answer solely on the provided purposes; do not invent details.

**Input purposes:**
{''.join(f'- {p}' for p in purposes)}

**Output only the summary sentence(s).**
"""
        
        purpose = self.llm.call(prompt)
        return SemanticSummary(
            purpose=purpose,
            technical_tags=["cluster"]
        )