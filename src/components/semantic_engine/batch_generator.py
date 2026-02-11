from typing import List, Dict
from src.schemas.node import Node, SemanticSummary
from src.components.semantic_engine.generator import SemanticEngine
from src.core.config import Settings
import json
import os

class BatchSemanticEngine(SemanticEngine):
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()
        self.threshold = int(os.getenv("SEMANTIC_NODE_BATCH_MAX_INPUT_TOKENS", "2000"))
        self.max_nodes = int(os.getenv("SEMANTIC_NODE_BATCH_MAX_NODES", "5"))
        self.llm = self.config.get_llm()

    def generate_semantics(self, nodes: List[Node]) -> Dict[str, SemanticSummary]:
        i = 0
        results = {}
        while i < len(nodes):
            token_size = 0
            node_count = 0
            sent_nodes = []
            while token_size < self.threshold and node_count < self.max_nodes and i < len(nodes):
                node = nodes[i]
                i += 1
                if not node.code_snippet:
                    continue
                node_tokens = self.llm._count_tokens(self.llm.repo_id, node.code_snippet)
                if token_size + node_tokens > self.threshold:
                    break
                token_size += node_tokens
                node_count += 1
                sent_nodes.append(node)
            if sent_nodes:
                batch_results = self.generate_batch(sent_nodes)
                results.update(batch_results)
        return results

    def generate_batch(self, nodes: List[Node]) -> Dict[str, SemanticSummary]:
        batch_data = {
            str(idx): {
                "name": node.name,
                "kind": node.kind.value,
                "code": node.code_snippet
            }
            for idx, node in enumerate(nodes)
        }

        prompt = f"""
You MUST return valid JSON only.
No explanations, no markdown, no extra text.

Analyze the following code elements and return a JSON object.

Rules:
- The top-level JSON must be an object
- Keys MUST be exactly the IDs provided
- Each value must contain:
  - purpose (string)
  - feature_domain (string - the high-level user-facing feature this code contributes to (e.g., 'Authentication', 'Payment Processing', 'Data Export')) 
- Use null if unknown
- Do NOT add or remove keys

Input:
{json.dumps(batch_data, indent=2)}
"""

        for attempt in range(3):
            response = self.llm.call(prompt)
            cleaned = self._extract_json(response)
            
            try:
                parsed = json.loads(cleaned)
                break
            except json.JSONDecodeError as e:
                if attempt == 2:
                    print(f"Failed to parse JSON after 3 attempts: {e}")
                    print(f"Raw response: {response[:500]}...")
                    return {}

        results = {}
        for idx, summary in parsed.items():
            node = nodes[int(idx)]
            results[node.uri] = SemanticSummary(
                purpose=summary.get("purpose", ""),
                feature_domain=summary.get("feature_domain", ""),
                # side_effects=summary.get("side_effects"),
                # complexity_score=summary.get("complexity_score"),
                # technical_tags=[],
                # extracted_claims=[]
            )

        return results
        