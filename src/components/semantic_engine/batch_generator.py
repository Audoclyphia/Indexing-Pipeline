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
        self.max_nodes = int(os.getenv("BATCH_MAX_NODES", "5"))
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
You are an expert software engineer analyzing code to generate structured summaries.
You will receive a batch of code elements (functions, classes, modules).
Your task is to output **valid JSON only** with no extra text, markdown, or explanations.

**Instructions:**

1. **purpose** – Describe *what* this code does in a concise but informative way.  
   - Focus on its primary responsibility and the problem it solves.  
   - Aim for 1–2 sentences. Do not include implementation details unless they are essential to understanding the purpose.  
   - Be specific enough to distinguish this element from others.  
   *Example for a login function*: "Authenticates a user by validating credentials (email/password) against the database and issues a JWT session token upon success."  
   *Example for a utility function*: "Parses a CSV file from a given path, validates required columns, and returns a list of dictionaries."

2. **feature_domain** – Identify the high‑level, user‑facing feature this code contributes to. Use a short noun phrase (e.g., "User Authentication", "Payment Processing", "Data Export", "Real‑time Notifications").  
   - Be consistent across nodes that belong to the same feature.  
   - If the code is infrastructure or utility (e.g., logging, configuration), use "Infrastructure – Logging" or "Utilities – String Helpers".  
   - If unsure, infer from the code's context (names, dependencies, file path).

3. **complexity_score** (integer between 1-10, calculated as Cyclomatic Complexity: Start at 1, then add 1 for each if/elif, loop, case, catch, and logical &&/||)
4. **outbound_calls** (array of strings) — concise outbound integration descriptors only.
    - Example: "HTTP POST /api/login", "Queue publish auth.login.request", "gRPC AuthService/Login"
    - Return [] when no outbound integration signal exists.
5. **inbound_contracts** (array of strings) — concise inbound contract descriptors only.
    - Example: "HTTP endpoint POST /api/login", "Queue consumer auth.login.request", "gRPC service AuthService/Login"
    - Return [] when no inbound contract signal exists.
6. **is_cross_repo_candidate** (string) — return ONLY "T" or "F".
     Set to T if this node is likely to participate in cross-repository integration in EITHER direction:
    * OUTBOUND: makes HTTP/gRPC/service-client/queue calls or reads service endpoints
    * INBOUND: exposes API handlers/endpoints/RPC services, public contracts/interfaces, reusable exported service methods, or shared infra adapters
     Set to F only if this node is clearly private/internal implementation logic with no realistic cross-repo usage surface.

**Output Format:**  
The JSON object must have keys exactly matching the IDs provided in the input. Do NOT add or remove keys

Input batch:
{json.dumps(batch_data, indent=2)}

Now produce the JSON output.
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
                purpose=summary.get("purpose") or "",
                feature_domain=summary.get("feature_domain") or "",
                complexity_score=summary.get("complexity_score"),
                outbound_calls=self._normalize_string_list(summary.get("outbound_calls")),
                inbound_contracts=self._normalize_string_list(summary.get("inbound_contracts")),
                is_cross_repo_candidate=self._normalize_cross_repo_candidate(summary.get("is_cross_repo_candidate")),
                # side_effects=summary.get("side_effects"),
                # technical_tags=[],
                # extracted_claims=[]
            )

        return results
        