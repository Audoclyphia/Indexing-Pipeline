from typing import List, Dict, Optional, Set, Tuple
from src.schemas.node import Node, SemanticSummary
from src.schemas.relation import Relation
from src.components.semantic_engine.generator import SemanticEngine
from src.core.config import Settings
import json
import os

class SmartBatchSemanticEngine(SemanticEngine):
    def __init__(self, config: Settings = None, relations: List[Relation] = None, existing_semantics: Dict[str, SemanticSummary] = None):
        self.config = config if config else Settings()
        self.threshold = int(os.getenv("SEMANTIC_NODE_BATCH_MAX_INPUT_TOKENS", "10000"))
        self.max_nodes = int(os.getenv("BATCH_MAX_NODES", "10"))
        self.llm = self.config.get_llm()
        self.allowed_relation_types = {"INHERITS", "USES", "IMPLEMENTS"}
        self.relations: List[Relation] = relations
        self.existing_semantics: Dict[str, SemanticSummary] = existing_semantics
        
        from src.components.semantic_engine.validator import SemanticValidator
        self.validator = SemanticValidator(self.config)

    def generate_semantics(
        self,
        nodes: List[Node]
    ) -> Dict[str, SemanticSummary]:
        results: Dict[str, SemanticSummary] = {}
        existing_semantics = self.existing_semantics or {}
        nodes_with_code = [node for node in nodes if node.code_snippet]
        if not nodes_with_code:
            return results

        node_map = {node.uri: node for node in nodes_with_code}
        token_cache = {
            node.uri: self.llm._count_tokens(self.llm.repo_id, node.code_snippet)
            for node in nodes_with_code
        }

        adjacency = self._build_adjacency(self.relations or [], node_map)
        batches = self._build_batches(nodes_with_code, node_map, token_cache, adjacency)

        for batch in batches:
            batch_results = self.generate_batch(batch, self.relations or [], existing_semantics)
            
            batch_results = self.validator.validate_batch(
                nodes=batch,
                summaries=batch_results,
                relations=self.relations or [],
                existing_semantics=existing_semantics,
            )
            
            results.update(batch_results)
            # Let subsequent batches use newly-generated summaries as external context.
            for uri, summary in batch_results.items():
                existing_semantics[uri] = summary

        return results

    def _build_adjacency(self, relations: List, node_map: Dict[str, Node]) -> Dict[str, Dict[str, int]]:
        adjacency: Dict[str, Dict[str, int]] = {uri: {} for uri in node_map}
        for relation in relations:
            if relation.type not in self.allowed_relation_types:
                continue
            if relation.src in node_map and relation.dst in node_map:
                adjacency[relation.src][relation.dst] = 1
                adjacency[relation.dst][relation.src] = 1
        return adjacency

    def _build_batches(
        self,
        nodes: List[Node],
        node_map: Dict[str, Node],
        token_cache: Dict[str, int],
        adjacency: Dict[str, Dict[str, int]]
    ) -> List[List[Node]]:
        
        unassigned: Set[str] = set(node.uri for node in nodes)
        node_degree = {
            uri: sum(adjacency.get(uri, {}).values())
            for uri in node_map
        }

        def select_seed() -> str:
            return max(unassigned, key=lambda u: node_degree.get(u, 0))

        batches: List[List[Node]] = []

        while unassigned:
            seed_uri = select_seed()
            batch_nodes: List[Node] = []
            token_size = 0

            def try_add(uri: str) -> None:
                nonlocal token_size
                if uri not in unassigned:
                    return
                node = node_map[uri]
                tokens = token_cache[uri]

                if not batch_nodes and tokens > self.threshold:
                    batch_nodes.append(node)
                    token_size += tokens
                    unassigned.remove(uri)
                    return

                if len(batch_nodes) >= self.max_nodes:
                    return
                if token_size + tokens > self.threshold:
                    return

                batch_nodes.append(node)
                token_size += tokens
                unassigned.remove(uri)

            try_add(seed_uri)

            # Add related nodes of seed
            for uri, _ in sorted(adjacency.get(seed_uri, {}).items(), key=lambda x: x[1], reverse=True):
                try_add(uri)

            # Try to add more nodes, prioritizing those related to already-added nodes
            added_snapshot = [n.uri for n in batch_nodes]
            for added_uri in added_snapshot:
                for related_uri, _ in sorted(adjacency.get(added_uri, {}).items(), key=lambda x: x[1], reverse=True):
                    try_add(related_uri)

            # Fill remaining capacity with highest-degree unassigned nodes
            for uri in sorted(list(unassigned), key=lambda u: node_degree.get(u, 0), reverse=True):
                try_add(uri)

            if batch_nodes:
                batches.append(batch_nodes)

        return batches

    def generate_batch(
        self,
        nodes: List[Node],
        relations: List,
        existing_semantics: Optional[Dict[str, SemanticSummary]] = None
    ) -> Dict[str, SemanticSummary]:
        existing_semantics = existing_semantics or {}
        batch_uris = {node.uri for node in nodes}
        node_by_uri = {node.uri: node for node in nodes}
        related_map: Dict[str, List[Dict[str, str]]] = {node.uri: [] for node in nodes}

        for relation in relations:
            if relation.type not in self.allowed_relation_types:
                continue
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
                    "purpose": existing_semantics[relation.dst].purpose
                })
            elif dst_in and relation.src in existing_semantics:
                related_map[relation.dst].append({
                    "type": f"IS_{relation.type}_BY",
                    "name": relation.src.split(":")[-1] if ":" in relation.src else relation.src,
                    "purpose": existing_semantics[relation.src].purpose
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
        