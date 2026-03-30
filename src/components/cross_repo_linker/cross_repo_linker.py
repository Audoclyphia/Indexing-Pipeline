import json
import logging
import math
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
        self.embed_model = self.config.get_embed_model()
        self.repo_ids: List[str] = repo_ids  # List of repo_ids to link
        self.batch_size: int = int(os.getenv("BATCH_MAX_NODES", "80"))
        self.embedding_similarity_threshold: float = float(
            os.getenv("CROSS_REPO_EMBEDDING_SIMILARITY_THRESHOLD", "0.62")
        )
        self.max_candidate_pairs_per_repo_pair: int = int(
            os.getenv("CROSS_REPO_MAX_CANDIDATE_PAIRS_PER_REPO_PAIR", "0")
        )
        self.min_confidence: float = float(os.getenv("CROSS_REPO_MIN_CONFIDENCE", "0.25"))

    def repo_linking(self, target_repo: str = None) -> List[Relation]:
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
        if target_repo:
            for repo in repo_list:
                if repo == target_repo:
                    continue
                src_nodes = [node for node in self._linkable_nodes(candidate_nodes_per_repo[repo] + candidate_nodes_per_repo[target_repo]) if self._has_outbound(node)]
                dst_nodes = [node for node in self._linkable_nodes(candidate_nodes_per_repo[repo] + candidate_nodes_per_repo[target_repo]) if self._has_inbound(node)]

                if not src_nodes or not dst_nodes:
                    continue

                candidate_pairs = self._build_embedding_candidates(src_nodes, dst_nodes)
                if not candidate_pairs:
                    logger.info(
                        "No embedding candidates above threshold for repo pair %s <-> %s (threshold=%.2f).",
                        target_repo,
                        repo,
                        self.embedding_similarity_threshold,
                    )
                    continue

                pair_batches = self._chunk_items(candidate_pairs, self.batch_size)
                for pair_batch in pair_batches:
                    all_relations.extend(
                        self.infer_relations_from_candidate_pairs(target_repo, repo, pair_batch)
                    )
        else:
            for i, repo_a in enumerate(repo_list):
                for repo_b in repo_list[i + 1 :]:
                    src_nodes = [node for node in self._linkable_nodes(candidate_nodes_per_repo[repo_a] + candidate_nodes_per_repo[repo_b]) if self._has_outbound(node)]
                    dst_nodes = [node for node in self._linkable_nodes(candidate_nodes_per_repo[repo_b] + candidate_nodes_per_repo[repo_a]) if self._has_inbound(node)]

                    if not src_nodes or not dst_nodes:
                        continue

                    candidate_pairs = self._build_embedding_candidates(src_nodes, dst_nodes)
                    if not candidate_pairs:
                        logger.info(
                            "No embedding candidates above threshold for repo pair %s <-> %s (threshold=%.2f).",
                            repo_a,
                            repo_b,
                            self.embedding_similarity_threshold,
                        )
                        continue

                    pair_batches = self._chunk_items(candidate_pairs, self.batch_size)
                    for pair_batch in pair_batches:
                        all_relations.extend(
                            self.infer_relations_from_candidate_pairs(repo_a, repo_b, pair_batch)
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
    def _chunk_items(items: List[Any], chunk_size: int) -> List[List[Any]]:
        if chunk_size <= 0:
            return [items]
        return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]

    def _build_embedding_candidates(self, src_nodes: List[Node], dst_nodes: List[Node]) -> List[Dict[str, Any]]:
        """Build candidate node pairs by comparing outbound_calls to inbound_contracts embeddings."""
        outbound_signals: List[Tuple[Node, str]] = []
        inbound_signals: List[Tuple[Node, str]] = []

        for node in src_nodes:
            if not node.summary:
                continue
            for signal in node.summary.outbound_calls or []:
                text = str(signal).strip()
                if text:
                    outbound_signals.append((node, text))

        for node in dst_nodes:
            if not node.summary:
                continue
            for signal in node.summary.inbound_contracts or []:
                text = str(signal).strip()
                if text:
                    inbound_signals.append((node, text))

        if not outbound_signals or not inbound_signals:
            return []

        embeddings = self._embed_signal_texts([text for _, text in outbound_signals + inbound_signals])
        candidates: Dict[Tuple[str, str], Dict[str, Any]] = {}
        total_compared = 0

        for src_node, outbound_signal in outbound_signals:
            src_emb = embeddings.get(outbound_signal)
            if not src_emb:
                continue

            for dst_node, inbound_signal in inbound_signals:
                if dst_node.repo_id == src_node.repo_id:
                    continue
                dst_emb = embeddings.get(inbound_signal)
                if not dst_emb:
                    continue
                total_compared += 1

                score = self._cosine_similarity(src_emb, dst_emb)
                if score < self.embedding_similarity_threshold:
                    continue

                key = (src_node.uri, dst_node.uri)
                existing = candidates.get(key)
                if existing is None or score > existing["embedding_similarity"]:
                    candidates[key] = {
                        "src_node": src_node,
                        "dst_node": dst_node,
                        "embedding_similarity": score,
                        "matched_outbound_signal": outbound_signal,
                        "matched_inbound_contract": inbound_signal,
                    }

        candidate_list = sorted(
            candidates.values(),
            key=lambda item: item["embedding_similarity"],
            reverse=True,
        )

        if self.max_candidate_pairs_per_repo_pair > 0:
            candidate_list = candidate_list[: self.max_candidate_pairs_per_repo_pair]

        logger.info(
            "Embedding prefilter: outbound=%s inbound=%s compared=%s passed=%s threshold=%.2f",
            len(outbound_signals),
            len(inbound_signals),
            total_compared,
            len(candidate_list),
            self.embedding_similarity_threshold,
        )
        return candidate_list

    def _embed_signal_texts(self, signal_texts: List[str]) -> Dict[str, List[float]]:
        unique_texts = list(dict.fromkeys(signal_texts))
        return {text: self.embed_model.encode(text) for text in unique_texts}

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        if not a or not b:
            return 0.0
        if len(a) != len(b):
            return 0.0

        dot = 0.0
        norm_a = 0.0
        norm_b = 0.0
        for i in range(len(a)):
            av = float(a[i])
            bv = float(b[i])
            dot += av * bv
            norm_a += av * av
            norm_b += bv * bv

        denominator = math.sqrt(norm_a) * math.sqrt(norm_b)
        if denominator <= 1e-12:
            return 0.0
        return dot / denominator

    def infer_relations_from_candidate_pairs(
        self,
        repo_a: str,
        repo_b: str,
        candidate_pairs: List[Dict[str, Any]],
    ) -> List[Relation]:
        """Send embedding-selected candidate pairs to the LLM for strict validation."""
        prompt = self._build_candidate_pair_prompt(repo_a, repo_b, candidate_pairs)
        node_lookup = {
            pair["src_node"].uri: pair["src_node"]
            for pair in candidate_pairs
        }
        node_lookup.update(
            {
                pair["dst_node"].uri: pair["dst_node"]
                for pair in candidate_pairs
            }
        )

        raw = None
        for attempt in range(3):
            try:
                raw = self.llm.call(prompt)
                return self._parse_node_set_response(raw, node_lookup)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                logger.warning("LLM candidate-batch attempt %s failed: %s", attempt + 1, exc)

        logger.error("All 3 attempts failed for candidate batch. Raw: %s", raw[:300] if raw else "None")
        return []

    def _build_candidate_pair_prompt(
        self,
        repo_a: str,
        repo_b: str,
        candidate_pairs: List[Dict[str, Any]],
    ) -> str:
        """Construct a prompt where LLM validates only embedding-selected candidate pairs."""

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

        unique_nodes: Dict[str, Node] = {}
        serialized_pairs: List[Dict[str, Any]] = []
        for pair in candidate_pairs:
            src_node: Node = pair["src_node"]
            dst_node: Node = pair["dst_node"]
            unique_nodes[src_node.uri] = src_node
            unique_nodes[dst_node.uri] = dst_node
            serialized_pairs.append(
                {
                    "src_uri": src_node.uri,
                    "dst_uri": dst_node.uri,
                    "embedding_similarity": round(float(pair["embedding_similarity"]), 4),
                    "matched_outbound_signal": pair["matched_outbound_signal"],
                    "matched_inbound_contract": pair["matched_inbound_contract"],
                }
            )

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

        payload = {
            "repo_a": repo_a,
            "repo_b": repo_b,
            "nodes": [serialize(node) for node in unique_nodes.values()],
            "candidate_pairs": serialized_pairs,
        }

        return f"""
You are an expert software architect validating cross-repository integration relations.

You are given embedding-selected candidate pairs from two repositories.
Your job is to keep only DIRECT and evidence-supported relations.

RULES:
- Only evaluate the provided candidate_pairs.
- Return only positive validated relations.
- Never infer relations from semantic similarity alone; require explicit support in outbound_calls/inbound_contracts.
- src and dst must come from DIFFERENT repositories ({repo_a} and {repo_b}).
- Directionality is strict: src is caller/client/producer and dst is provider/receiver.
- Do not create transitive links.
- Return ONLY valid JSON - no markdown, no extra text.
- Output schema: {json.dumps(schema_hint, indent=2)}

INPUT:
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
