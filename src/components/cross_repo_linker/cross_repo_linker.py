from src.core.config import Settings
from typing import List, Dict, Tuple
from src.schemas.node import Node
from src.schemas.relation import Relation
from src.services.knowledge_graph.base import KnowledgeGraphBase
from src.services.llm.base import LLMBase
import logging
from itertools import product
import math
import os
import json

logger = logging.getLogger(__name__)

class CrossRepoLinker:
    def __init__(self, config: Settings, repo_ids: List[str]):
        self.config: Settings = config
        self.kg: KnowledgeGraphBase = self.config.get_knowledge_graph()
        self.llm: LLMBase = self.config.get_llm()
        self.repo_ids: List[str] = repo_ids  # List of repo_ids to link
        self.batch_size: int = int(os.getenv("BATCH_MAX_NODES", "20"))



    def repo_linking(self) -> List[Relation]:
        """
        Run the full cross-repo linking pipeline.
        Returns the list of inferred cross-repo relations (already written to KG).
        """

        logger.info(f"Starting cross-repo linking for repos: {', '.join(self.repo_ids)}")
        # 1. Fetch candidate nodes from KG
        candidate_nodes_per_repo = {}
        for repo in self.repo_ids:
            candidate_nodes_per_repo[repo] = self._fetch_candidate_nodes(repo)
        # 2. Build candidate pairs and generate linking features
        if not candidate_nodes_per_repo:
            logger.info("No candidate nodes found for cross-repo linking.")
            return []
        candidate_pairs = self._build_candidate_pairs(candidate_nodes_per_repo) 
        # 3. Use LLM to predict if pairs are cross-repo links
        all_relations = []
        batches = self._batch_pairs(candidate_pairs, self.batch_size)
        for batch in batches:
            all_relations.extend(self.infer_relations(batch))

        logger.info(f"Inferred {len(all_relations)} cross-repo relations. Writing to KG...")
        return all_relations


    # Helper methods for each step would go here
    # Fetch candidate nodes
    def _fetch_candidate_nodes(self, repo_id: str) -> List[Node]:
        """
        Instead of fetching all CLASSes/FUNCTIONs, only fetch nodes that
        the LLM flagged as cross-repo candidates during semantic generation.
        """
        return self.kg.get_cross_repo_candidates(repo_id=repo_id)

    # Build candidate pairs
    def _build_candidate_pairs(self, nodes_per_repo: Dict[str, List[Node]]) -> List[Tuple[Node, Node]]:
        """Create pairs of nodes across different repos, but only if they show signals of being cross-repo candidates, to save LLM tokens."""
        # Create pairs of nodes across different repos
        pairs = []
        repo_list = list(nodes_per_repo.keys())
        for i, repo_a in enumerate(repo_list):
            for repo_b in repo_list[i+1:]:
                nodes_a = nodes_per_repo[repo_a]
                nodes_b = nodes_per_repo[repo_b]

                for node_a, node_b in product(nodes_a, nodes_b):
                    if self._should_consider_pair(node_a, node_b):
                        pairs.append((node_a, node_b))  
        return pairs

    def _should_consider_pair(self, node_a: Node, node_b: Node) -> bool:
        """Apply heuristic rules to filter out pairs that are unlikely to be cross-repo links, to save LLM tokens."""
        if node_a.text_embedding and node_b.text_embedding:
            sim = self._cosine_similarity(node_a.text_embedding, node_b.text_embedding)
            return sim >= float(0.6)  # configurable threshold

        return False  # no signal found — skip to save tokens
    
    def _cosine_similarity(self, vec_a: List[float], vec_b: List[float]) -> float:
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        mag_a = math.sqrt(sum(a * a for a in vec_a))
        mag_b = math.sqrt(sum(b * b for b in vec_b))
        if mag_a == 0 or mag_b == 0:
            return 0.0
        return dot / (mag_a * mag_b)
    
    # Batch pairs
    @staticmethod
    def _batch_pairs(
        pairs: List[Tuple[Node, Node]], batch_size: int
    ) -> List[List[Tuple[Node, Node]]]:
        return [pairs[i: i + batch_size] for i in range(0, len(pairs), batch_size)]
    
    # Infer relations using LLM
    def infer_relations(self, pairs: List[Tuple[Node, Node]]) -> List[Relation]:
        """
        Sends a batch of (src_node, dst_node) pairs to the LLM and asks it
        to decide which relations exist and of what type.
        """
        prompt = self._build_prompt(pairs)

        raw = None
        for attempt in range(3):
            try:
                raw = self.llm.call(prompt)
                parsed = self._parse_llm_response(raw, pairs)
                return parsed
            except (json.JSONDecodeError, KeyError, ValueError) as e:
                logger.warning(f"  LLM batch attempt {attempt + 1} failed: {e}")

        logger.error(f"  All 3 attempts failed for batch. Raw: {raw[:300] if raw else 'None'}")
        return []
    
    def _build_prompt(self, pairs: List[Tuple[Node, Node]]) -> str:
        """
        Constructs the LLM prompt with all candidate pairs for this batch.
        Each pair is given an index. The LLM only returns entries for pairs
        where a real relation exists (it can skip pairs with no relation).
        """
        ALLOWED_TYPES = [
            "External_REPO_CALL",
        ]

        pairs_data = {}
        for idx, (src, dst) in enumerate(pairs):
            pairs_data[str(idx)] = {
                "src": {
                    "uri": src.uri,
                    "name": src.name,
                    "kind": src.kind.value,
                    "repo_id": src.repo_id,
                    "purpose": src.summary.purpose if src.summary else "",
                    "feature_domain": src.summary.feature_domain if src.summary else "",
                },
                "dst": {
                    "uri": dst.uri,
                    "name": dst.name,
                    "kind": dst.kind.value,
                    "repo_id": dst.repo_id,
                    "purpose": dst.summary.purpose if dst.summary else "",
                    "feature_domain": dst.summary.feature_domain if dst.summary else "",
                },
            }

        schema_hint = {
            "<pair_index>": {
                "src_uri": "string — URI of the SOURCE node (must be one of the input URIs)",
                "dst_uri": "string — URI of the DESTINATION node (must be one of the input URIs)",
                "confidence": "number between 0.0 and 1.0",
                "reasoning": "string — one sentence explaining why this relation exists",
            }
        }

        return f"""
You are an expert software architect analyzing a multi-repository system.

You are given pairs of code nodes from DIFFERENT repositories.
Your job is to determine whether a meaningful cross-service relation exists between them.

RULES:
- Only return pairs where a REAL cross-service relation is highly likely.
- If no relation exists for a pair, do NOT include it in the output.
- The src and dst must come from DIFFERENT repositories.
- Directionality matters: src INITIATES the relation toward dst.
- Return ONLY valid JSON — no markdown, no extra text.
- Output schema: {json.dumps(schema_hint, indent=2)}

CANDIDATE PAIRS:
{json.dumps(pairs_data, indent=2)}

Return only the JSON object. Omit pairs with no relation.
""".strip()
    
    def _parse_llm_response(
        self, raw: str, pairs: List[Tuple[Node, Node]]
    ) -> List[Relation]:
        """
        Parses the LLM JSON response and validates each inferred relation.
        """
        # Build a lookup of all valid URIs in this batch for validation
        valid_uris = {node.uri for pair in pairs for node in pair}

        cleaned = self._extract_json(raw)
        data = json.loads(cleaned)

        relations = []
        for idx_str, entry in data.items():
            src_uri = entry.get("src_uri", "")
            dst_uri = entry.get("dst_uri", "")
            confidence = float(entry.get("confidence", 0.0))
            reasoning = entry.get("reasoning", "")

            # Validate URIs are from the input batch
            if src_uri not in valid_uris:
                logger.warning(f"  Skipping: src_uri '{src_uri}' not in batch.")
                continue
            if dst_uri not in valid_uris:
                logger.warning(f"  Skipping: dst_uri '{dst_uri}' not in batch.")
                continue

            # Validate repos are different (cross-repo only)
            src_repo = self._extract_repo(src_uri)
            dst_repo = self._extract_repo(dst_uri)
            if src_repo == dst_repo:
                logger.warning(f"  Skipping: src and dst are in the same repo '{src_repo}'.")
                continue

            # Confidence threshold — discard weak guesses
            if confidence < 0.5:
                logger.debug(f"  Skipping low-confidence relation: {src_uri} -External_REPO_CALL-> {dst_uri} ({confidence})")
                continue

            relation = Relation(
                src=src_uri,
                dst=dst_uri,
                type="External_REPO_CALL",
                props={
                    "confidence": confidence,
                    "reasoning": reasoning,
                    "inferred_by": "llm_cross_repo_linker",
                },
            )
            logger.info(
                f"  ✔ {src_repo}: {src_uri.split('#')[-1]} "
                f"--[External_REPO_CALL]--> "
                f"{dst_repo}: {dst_uri.split('#')[-1]} "
                f"(conf={confidence:.2f})"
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
        # Find the first { and last }
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            return text[start:end]
        return text.strip()
    
    @staticmethod
    def _extract_repo(uri: str) -> str:
        """Extract 'owner/repo' from 'repo://owner/repo/path#KIND:name'."""
        # uri format: repo://owner/repo-name/...
        without_scheme = uri.replace("repo://", "")
        parts = without_scheme.split("/")
        if len(parts) >= 2:
            return f"{parts[0]}/{parts[1]}"
        return uri