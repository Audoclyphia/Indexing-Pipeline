from src.core.config import Settings

from typing import List

from src.schemas.node import Node, SemanticSummary

class Summarizer:
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()
        self.llm = self.config.get_llm()
        
    def summarize_node(self, representatives: List[Node]) -> SemanticSummary:
        purposes = [node.summary.purpose for node in representatives if node.summary]
        
        prompt = f"""Analyze these related code purposes and create a cluster summary:

{'\n'.join(f'- {p}' for p in purposes)}

Return only the cluster's main purpose."""
        
        purpose = self.llm.call(prompt)
        return SemanticSummary(
            purpose=purpose,
            technical_tags=["cluster"]
        )