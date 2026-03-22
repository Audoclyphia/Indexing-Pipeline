from itertools import product
import json
import logging
import os
from typing import Any, Dict, List, Tuple

from src.core.config import Settings
from src.schemas.node import Node
from src.schemas.relation import Relation
from src.services.knowledge_graph.base import KnowledgeGraphBase
from src.services.llm.base import LLMBase

logger = logging.getLogger(__name__)

class CrossRepoLinker:
    RELATION_TYPE = "EXTERNAL_REPO_CALL"

    def __init__(self, config: Settings, repo_ids: List[str]):
        self.config: Settings = config
        self.kg: KnowledgeGraphBase = self.config.get_knowledge_graph()
        self.llm: LLMBase = self.config.get_llm()
        self.repo_ids: List[str] = repo_ids  # List of repo_ids to link
        self.batch_size: int = int(os.getenv("BATCH_MAX_NODES", "20"))
        self.max_nodes_per_repo_prompt: int = int(
            os.getenv("CROSS_REPO_MAX_NODES_PER_REPO_PROMPT", "100")
        )
        self.min_confidence: float = float(os.getenv("CROSS_REPO_MIN_CONFIDENCE", "0.25"))

    def repo_linking(self) -> List[Relation]:
        """Run the full cross-repo linking pipeline and return inferred relations."""
        if len(self.repo_ids) < 2:
            logger.info("Cross-repo linking skipped: fewer than 2 repositories available.")
            return []

        logger.info("Starting cross-repo linking for repos: %s", ", ".join(self.repo_ids))

        candidate_nodes_per_repo: Dict[str, List[Node]] = {}
        for repo in self.repo_ids:
            candidate_nodes_per_repo[repo] = self._fetch_candidate_nodes(repo)

        if not candidate_nodes_per_repo:
            logger.info("No candidate nodes found for cross-repo linking.")
            return []

        all_relations: List[Relation] = []
        repo_list = list(candidate_nodes_per_repo.keys())
        for i, repo_a in enumerate(repo_list):
            for repo_b in repo_list[i + 1 :]:
                nodes_a = self._linkable_nodes(candidate_nodes_per_repo[repo_a])
                nodes_b = self._linkable_nodes(candidate_nodes_per_repo[repo_b])

                if not nodes_a or not nodes_b:
                    continue

                chunks_a = self._chunk_nodes(nodes_a, self.max_nodes_per_repo_prompt)
                chunks_b = self._chunk_nodes(nodes_b, self.max_nodes_per_repo_prompt)

                for chunk_a, chunk_b in product(chunks_a, chunks_b):
                    all_relations.extend(
                        self.infer_relations_from_node_sets(repo_a, chunk_a, repo_b, chunk_b)
                    )

        # Keep deterministic unique relations per run.
        deduped: Dict[Tuple[str, str, str], Relation] = {}
        for relation in all_relations:
            deduped[(relation.src, relation.dst, relation.type)] = relation

        final_relations = list(deduped.values())
        logger.info("Inferred %s cross-repo relations.", len(final_relations))
        return final_relations

    def _fetch_candidate_nodes(self, repo_id: str) -> List[Node]:
        """Fetch only semantic-engine marked candidates from KG."""
        return self.kg.get_cross_repo_candidates(repo_id=repo_id)

    @staticmethod
    def _has_outbound(node: Node) -> bool:
        return bool(node.summary and node.summary.outbound_calls and len(node.summary.outbound_calls) > 0)

    @staticmethod
    def _has_inbound(node: Node) -> bool:
        return bool(node.summary and node.summary.inbound_contracts and len(node.summary.inbound_contracts) > 0)

    def _linkable_nodes(self, nodes: List[Node]) -> List[Node]:
        """Keep nodes that have at least one useful integration signal."""
        return [node for node in nodes if self._has_outbound(node) or self._has_inbound(node)]

    @staticmethod
    def _chunk_nodes(nodes: List[Node], chunk_size: int) -> List[List[Node]]:
        return [nodes[i : i + chunk_size] for i in range(0, len(nodes), chunk_size)]

    def infer_relations_from_node_sets(
        self,
        repo_a: str,
        nodes_a: List[Node],
        repo_b: str,
        nodes_b: List[Node],
    ) -> List[Relation]:
        """Send two repo node sets to the LLM and let it infer cross-repo pairs."""
        prompt = self._build_repo_pair_prompt(repo_a, nodes_a, repo_b, nodes_b)
        node_lookup = {node.uri: node for node in (nodes_a + nodes_b)}

        raw = None
        for attempt in range(3):
            try:
                raw = self.llm.call(prompt)
                return self._parse_node_set_response(raw, node_lookup)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                logger.warning("LLM batch attempt %s failed: %s", attempt + 1, exc)

        logger.error("All 3 attempts failed for batch. Raw: %s", raw[:300] if raw else "None")
        return []

    def _build_repo_pair_prompt(
        self,
        repo_a: str,
        nodes_a: List[Node],
        repo_b: str,
        nodes_b: List[Node],
    ) -> str:
        """Construct a repo-pair prompt where the LLM discovers matching pairs itself."""

        def serialize(node: Node) -> Dict[str, Any]:
            return {
                "uri": node.uri,
                "name": node.name,
                "kind": node.kind.value,
                "repo_id": node.repo_id,
                "file_path": node.file_path,
                "purpose": node.summary.purpose if node.summary else "",
                "outbound_calls": node.summary.outbound_calls if node.summary else [],
                "inbound_contracts": node.summary.inbound_contracts if node.summary else [],
                "endpoint_path": (node.metadata or {}).get("url", "") if isinstance(node.metadata, dict) else "",
            }

        payload = {
            "repo_a": repo_a,
            "repo_b": repo_b,
            "nodes": {
                "repo_a_nodes": [serialize(node) for node in nodes_a],
                "repo_b_nodes": [serialize(node) for node in nodes_b],
            },
        }

        schema_hint = {
            "relations": [
                {
                    "src_uri": "string - URI of caller/client/producer",
                    "dst_uri": "string - URI of provider/receiver",
                    "confidence": "number between 0.0 and 1.0",
                    "evidence_type": "one of: explicit_http_call | explicit_rpc_call | explicit_queue_producer_consumer | explicit_sdk_client_call",
                    "reasoning": "string - one sentence explaining why this relation exists",
                }
            ]
        }

        return f"""
You are an expert software architect analyzing a multi-repository system.

You are given TWO repositories and their nodes with semantic signals.
Your job is to discover all meaningful DIRECT cross-service relations between nodes across repo boundaries.

RULES:
- Return only positive relations in the output (do not include non-matches).
- Never infer relations from semantic similarity, shared feature domain, similar names, architecture assumptions, or transitive chains.
- Do not create transitive links (A -> B because A -> C and C -> B). Only direct invocations are allowed.
- src and dst must come from DIFFERENT repositories ({repo_a} and {repo_b}).
- Directionality is strict: src is caller/client/producer and dst is provider/receiver.
- Prefer HIGH RECALL among valid direct links.
- Use normalized matching for routes/contracts. Treat '/api/users/{{id}}', '/api/users/:id', and '/api/users/123' as equivalent route families.
- A valid match can be based on aligned protocol + route/topic/method semantics even if strings are not identical.
- Favor nodes where src.outbound_calls aligns with dst.inbound_contracts.
- Return ONLY valid JSON - no markdown, no extra text.
- Output schema: {json.dumps(schema_hint, indent=2)}

Allowed evidence examples:
- HTTP: fetch('/api/users'), axios.post('https://service-x/...'), requests.get('http://...')
- RPC/SDK: grpc stub call, service client method that clearly targets dst service
- Queue: publish/send in src and matching consumer intent in dst

Rejected examples:
- "Both are in Auth domain"
- "Names look related"
- "They are probably connected"
- "Backend probably calls frontend"
- "A chain suggests they are connected"
- Any relation without explicit signal support from outbound_calls/inbound_contracts

INPUT NODES:
{json.dumps(payload, indent=2)}

Return only the JSON object.
""".strip()

    def _parse_node_set_response(self, raw: str, node_lookup: Dict[str, Node]) -> List[Relation]:
        """Parse and validate inferred relations from node-set LLM output."""

        cleaned = self._extract_json(raw)
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("LLM response root must be a JSON object")

        entries = data.get("relations", [])
        if not isinstance(entries, list):
            raise ValueError("LLM response must include 'relations' as a list")

        relations: List[Relation] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue

            src_uri = entry.get("src_uri", "")
            dst_uri = entry.get("dst_uri", "")
            try:
                confidence = float(entry.get("confidence", 0.0))
            except (TypeError, ValueError):
                confidence = 0.0
            evidence_type = str(entry.get("evidence_type", "") or "")
            reasoning = entry.get("reasoning", "")

            src_node = node_lookup.get(src_uri)
            dst_node = node_lookup.get(dst_uri)
            if src_node is None or dst_node is None:
                logger.warning("Skipping relation: URI not in provided node sets.")
                continue

            src_repo = self._extract_repo(src_uri)
            dst_repo = self._extract_repo(dst_uri)
            if src_repo == dst_repo:
                logger.warning("Skipping relation: src and dst are in same repo '%s'.", src_repo)
                continue

            if not self._has_outbound(src_node) or not self._has_inbound(dst_node):
                logger.warning("Skipping relation: src/dst do not satisfy outbound->inbound signal requirement.")
                continue

            if confidence < self.min_confidence:
                logger.debug(
                    "Skipping low-confidence relation: %s -%s-> %s (%s)",
                    src_uri,
                    self.RELATION_TYPE,
                    dst_uri,
                    confidence,
                )
                continue

            relation = Relation(
                src=src_uri,
                dst=dst_uri,
                type=self.RELATION_TYPE,
                props={
                    "confidence": confidence,
                    "evidence_type": evidence_type,
                    "reasoning": reasoning,
                    "inferred_by": "llm_cross_repo_linker",
                },
            )
            logger.info(
                "  %s: %s --[%s]--> %s: %s (conf=%.2f)",
                src_repo,
                src_uri.split("#")[-1],
                self.RELATION_TYPE,
                dst_repo,
                dst_uri.split("#")[-1],
                confidence,
            )
            relations.append(relation)

        return relations

    @staticmethod
    def _extract_json(text: str) -> str:
        """Extract JSON content from LLM response, stripping markdown fences."""
        import re

        match = re.search(r"```(?:json)?\s*([\s\S]+?)```", text)
        if match:
            return match.group(1).strip()

        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            return text[start:end]

        return text.strip()

    @staticmethod
    def _extract_repo(uri: str) -> str:
        """Extract 'owner/repo' from 'repo://owner/repo/path#KIND:name'."""
        without_scheme = uri.replace("repo://", "")
        parts = without_scheme.split("/")
        if len(parts) >= 2:
            return f"{parts[0]}/{parts[1]}"
        return uri
