from typing import Any, Dict, List, Optional, Set
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.schemas.node import Node, SemanticSummary, NodeKind
from src.schemas.relation import Relation
from src.components.semantic_engine.generator import SemanticEngine
from src.components.semantic_engine.validator import SemanticValidator
from src.components.semantic_engine.deep_eval import DeepEvaluator
from src.core.config import Settings
import json
import os

class TopologicalSemanticGenerator(SemanticEngine):
    def __init__(
        self,
        config: Settings = None,
        relations: Optional[List[Relation]] = None,
        existing_semantics: Optional[Dict[str, SemanticSummary]] = None
    ):
        self.config = config if config else Settings()
        self.threshold = int(os.getenv("SEMANTIC_NODE_BATCH_MAX_INPUT_TOKENS", "10000"))
        self.max_nodes = int(os.getenv("BATCH_MAX_NODES", "10"))
        self.llm = self.config.get_llm()
        self.relations: List[Relation] = relations or []
        # Unchanged/previously-known summaries keyed by node uri.
        self.existing_semantics: Dict[str, Any] = existing_semantics or {}
        self.validator = SemanticValidator(self.config)
        self.max_workers = int(os.getenv("SEMANTIC_MAX_WORKERS", "3"))
        

    def generate_semantics(
        self,
        nodes: List[Node]
    ) -> Dict[str, SemanticSummary]:
        results: Dict[str, SemanticSummary] = {}
        nodes_with_code: List[Node] = [node for node in nodes if node.code_snippet]
        if not nodes_with_code:
            return results

        node_map = {node.uri: node for node in nodes_with_code}
        token_cache = {
            node.uri: self.llm._count_tokens(self.llm.repo_id, node.code_snippet)
            for node in nodes_with_code
        }

        file_nodes: List[str] = [
            node.uri for node in nodes_with_code if node.kind == NodeKind.FILE
        ]

        graph = self._build_graph(self.relations, node_map)
        batches = self._build_batches(node_map, token_cache, file_nodes, graph)

        levels = self._compute_batch_levels(batches, self.relations)

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            for level in levels:
                futures = {
                    executor.submit(
                        self.generate_batch, batches[i], self.relations, self.existing_semantics
                    ): i
                    for i in level
                }
                for future in as_completed(futures):
                    batch_idx = futures[future]
                    batch_results = future.result()
                    results.update(batch_results)
                    # Let subsequent levels use newly-generated summaries as external context.
                    for uri, summary in batch_results.items():
                        self.existing_semantics[uri] = summary

        return results

    @staticmethod
    def _compute_batch_levels(
        batches: List[List[Node]],
        relations: List[Relation],
    ) -> List[List[int]]:

        n = len(batches)
        if n <= 1:
            return [list(range(n))]

        # Map each node URI to its batch index
        uri_to_batch: Dict[str, int] = {}
        for idx, batch in enumerate(batches):
            for node in batch:
                uri_to_batch[node.uri] = idx

        # Build adjacency list and in-degree count
        adj: List[Set[int]] = [set() for _ in range(n)]
        in_degree: List[int] = [0] * n

        for relation in relations:
            batch_src = uri_to_batch.get(relation.src)
            batch_dst = uri_to_batch.get(relation.dst)
            # Only care about edges that cross batch boundaries
            if batch_src is not None and batch_dst is not None and batch_src != batch_dst:
                if batch_dst not in adj[batch_src]:
                    adj[batch_src].add(batch_dst)
                    in_degree[batch_dst] += 1

        # Group nodes into topological levels
        levels: List[List[int]] = []
        queue: deque[int] = deque(i for i in range(n) if in_degree[i] == 0)

        while queue:
            level = list(queue)
            levels.append(level)
            next_queue: deque[int] = deque()
            for node in level:
                for neighbor in adj[node]:
                    in_degree[neighbor] -= 1
                    if in_degree[neighbor] == 0:
                        next_queue.append(neighbor)
            queue = next_queue

        return levels

    def _build_graph(
        self,
        relations: List[Relation],
        node_map: Dict[str, Node]
    ) -> Dict[str, Dict[str, List[str]]]:
        graph: Dict[str, Dict[str, List[str]]] = {
            uri: {"CONTAINS": [], "OTHER": []}
            for uri in node_map
        }

        for relation in relations:
            if relation.src not in node_map or relation.dst not in node_map:
                continue
            relation_group = "CONTAINS" if relation.type == "CONTAINS" else "OTHER"
            if relation.dst not in graph[relation.src][relation_group]:
                graph[relation.src][relation_group].append(relation.dst)

        return graph

    
    def _build_batches(
        self,
        node_map: Dict[str, Node],
        token_cache: Dict[str, int],
        file_nodes: List[str],
        graph: Dict[str, Dict[str, List[str]]]
    ) -> List[List[Node]]:
        batches: List[List[Node]] = []
        current_batch: List[Node] = []
        current_tokens = 0

        # "done" includes unchanged nodes (already summarized) and nodes already assigned to a batch.
        done: Set[str] = set(self.existing_semantics.keys())
        visit_state: Dict[str, int] = {}  # 0: unseen, 1: visiting, 2: processed

        def flush_batch() -> None:
            nonlocal current_batch, current_tokens
            if current_batch:
                batches.append(current_batch)
                current_batch = []
                current_tokens = 0

        def add_node_to_batch(uri: str) -> None:
            nonlocal current_tokens
            if uri in done:
                return

            node = node_map.get(uri)
            if not node:
                done.add(uri)
                return

            node_tokens = token_cache.get(uri, 0)
            batch_is_full = len(current_batch) >= self.max_nodes
            would_exceed_tokens = bool(current_batch) and (current_tokens + node_tokens > self.threshold)

            if batch_is_full or would_exceed_tokens:
                flush_batch()

            current_batch.append(node)
            current_tokens += node_tokens
            done.add(uri)

        def traverse_graph(uri: str) -> None:
            if uri in done:
                return
            if uri not in node_map:
                return

            state = visit_state.get(uri, 0)
            if state == 1:
                # Cycle detected for this path.
                return
            if state == 2:
                return

            visit_state[uri] = 1

            contains_nodes = graph.get(uri, {}).get("CONTAINS", [])
            for child_uri in contains_nodes:
                if child_uri not in done:
                    traverse_graph(child_uri)

            other_nodes = graph.get(uri, {}).get("OTHER", [])
            for related_uri in other_nodes:
                if related_uri not in done:
                    traverse_graph(related_uri)

            add_node_to_batch(uri)
            visit_state[uri] = 2

        for file_uri in file_nodes:
            traverse_graph(file_uri)

        # Include nodes not reachable from file roots.
        for uri in node_map.keys():
            if uri not in done:
                traverse_graph(uri)

        flush_batch()
        return batches
    
    def generate_batch(
        self,
        nodes: List[Node],
        relations: List[Relation],
        existing_semantics: Optional[Dict[str, SemanticSummary]] = None
    ) -> Dict[str, SemanticSummary]:
        existing_semantics = existing_semantics or {}
        batch_uris = {node.uri for node in nodes}
        node_by_uri = {node.uri: node for node in nodes}
        related_map: Dict[str, List[Dict[str, str]]] = {node.uri: [] for node in nodes}

        for relation in relations:
            src_in = relation.src in batch_uris
            dst_in = relation.dst in batch_uris
            # Add relation info if at least one end is in batch
            if src_in and dst_in:
                related_map[relation.src].append({
                    "type": relation.type,
                    "name": node_by_uri[relation.dst].name,
                    "kind": node_by_uri[relation.dst].kind.value
                })
                related_map[relation.dst].append({
                    "type": f"IS_{relation.type}_BY",
                    "name": node_by_uri[relation.src].name,
                    "kind": node_by_uri[relation.src].kind.value
                })
            elif src_in and relation.dst in existing_semantics:
                # Related node not in batch but has existing semantic
                related_map[relation.src].append({
                    "type": relation.type,
                    "name": relation.dst.split(":")[-1] if ":" in relation.dst else relation.dst,
                    "purpose": self._summary_purpose(existing_semantics[relation.dst])
                })
            elif dst_in and relation.src in existing_semantics:
                related_map[relation.dst].append({
                    "type": f"IS_{relation.type}_BY",
                    "name": relation.src.split(":")[-1] if ":" in relation.src else relation.src,
                    "purpose": self._summary_purpose(existing_semantics[relation.src])
                })

        batch_data = {
            str(idx): {
                "name": node.name,
                "kind": node.kind.value,
                "file_path": node.file_path,
                "related_nodes": related_map.get(node.uri, []),
                "code": node.code_snippet
            }
            for idx, node in enumerate(nodes)
        }

        prompt = f"""
You MUST return valid JSON only.
No explanations, no markdown, no extra text.

Important Context:
1. For FILE and CLASS nodes, method bodies are intentionally stubbed out (`pass` or empty). DO NOT penalize them for lacking implementation bodies. Instead, evaluate their purpose and functionality by examining their `related_nodes` (which contain their child functions/methods), along with their signatures and structure.
2. Rely primarily on code logic, structure, and signatures rather than comments, which may be inaccurate or outdated.

Analyze the following code elements and return a JSON object.

Rules:
The top-level JSON must be an object
Keys MUST be exactly the IDs provided
Each value must contain:
purpose (string)
feature_domain (string - the high-level user-facing feature this code contributes to (e.g., 'Authentication', 'Payment Processing', 'Data Export'))
complexity_score (integer between 1-10, calculated as Cyclomatic Complexity: Start at 1, then add 1 for each if/elif, loop, case, catch, and logical &&/||)
outbound_calls (array of strings - concise outbound integration descriptors, e.g., "HTTP POST /api/login")
inbound_contracts (array of strings - concise inbound contract descriptors, e.g., "HTTP endpoint POST /api/login")
is_cross_repo_candidate (string) — return ONLY "T" or "F".
Set to T if this node is likely to participate in cross-repository integration in EITHER direction:

OUTBOUND/CONSUMER signals (this node calls outside):
  * Makes HTTP or gRPC calls to an external URL or service
  * Publishes or consumes messages on a queue (RabbitMQ, Kafka, SQS, etc.)
  * Uses a service client class (e.g. PaymentClient, AuthServiceStub, EmailService)
  * Reads a service URL or endpoint from environment variables (os.getenv, os.environ)
  * Imports a package that appears to be a client SDK for an external service
  * Contains hardcoded URLs to other services (http://, https://, grpc://)

INBOUND/PROVIDER signals (other repos could call/use this node):
    * Defines API handlers/endpoints/controllers/RPC services
    * Defines public interfaces/contracts/DTOs/schemas/events likely shared
    * Defines reusable service/utility components with stable exported/public methods
    * If related_nodes contain inbound relations like IS_USES_BY / IS_IMPLEMENTS_BY / IS_INHERITS_BY, treat this as strong provider evidence

Set to F only when the node is clearly private/internal implementation logic with no realistic cross-repo usage surface.
When no outbound_calls or inbound_contracts are present, return empty arrays.
Do NOT add or remove keys

Input:
{json.dumps(batch_data, indent=2)}
"""

        parsed = None
        for attempt in range(3):
            response = self.llm.call(prompt)
            cleaned = self._extract_json(response)
            
            try:
                parsed = json.loads(cleaned)
                # Validate that keys are numeric indices
                if all(k.isdigit() for k in parsed.keys()):
                    break
                else:
                    print(f"Attempt {attempt+1}: Invalid response structure, retrying...")
                    parsed = None
            except json.JSONDecodeError as e:
                if attempt == 2:
                    print(f"Failed to parse JSON after 3 attempts: {e}")
                    print(f"Raw response: {response[:500]}...")
        
        if not parsed:
            return {}

        results = {}
        for idx, summary in parsed.items():
            if not idx.isdigit():
                continue
            idx_int = int(idx)
            if idx_int >= len(nodes):
                continue
            node = nodes[idx_int]
            results[node.uri] = SemanticSummary(
                purpose=summary.get("purpose") or "",
                feature_domain=summary.get("feature_domain") or "",
                complexity_score=int(summary.get("complexity_score") or 0),
                outbound_calls=self._normalize_string_list(summary.get("outbound_calls")),
                inbound_contracts=self._normalize_string_list(summary.get("inbound_contracts")),
                is_cross_repo_candidate=self._normalize_cross_repo_candidate(summary.get("is_cross_repo_candidate"), node.kind),
                # side_effects=summary.get("side_effects"),
                # technical_tags=[],
                # extracted_claims=[]
            )

        return results

    @staticmethod
    def _summary_purpose(summary: Any) -> str:
        if isinstance(summary, SemanticSummary):
            return summary.purpose or ""
        if isinstance(summary, dict):
            return str(summary.get("purpose") or "")
        if summary is None:
            return ""
        return str(summary)
