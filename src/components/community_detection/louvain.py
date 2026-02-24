import networkx as nx
import community as community_louvain
import json
from typing import Dict, List, Tuple
from collections import defaultdict
from src.core.config import Settings
from src.schemas.node import Node, NodeKind, SemanticSummary
from src.schemas.relation import Relation


class LouvainCommunityDetection:
    def __init__(self, config: Settings):
        self.config = config
        self.kg = config.get_knowledge_graph()
        self.llm = config.get_llm()
        self.graph = nx.Graph()
        self.dendrogram = None
        self.communities = {}
        self.repo_id = (
            self.config.repository.full_name
            if (self.config.repository
                and getattr(self.config.repository, "full_name", None))
            else "unknown"
        )
        self.batch_size = 30

    # ──────────────────────────────────────────────────────────
    #  GRAPH LOADING
    # ──────────────────────────────────────────────────────────

    def load_graph(self):
        self.graph.clear()

        if self.repo_id != "unknown":
            cypher = (
                "MATCH (n:KGNode)-[r]->(m:KGNode) "
                "WHERE n.uri CONTAINS $repo "
                "AND n.summary_purpose IS NOT NULL "
                "AND m.summary_purpose IS NOT NULL "
                "RETURN n.uri, m.uri"
            )
            edges = self.kg.query(cypher, {"repo": self.repo_id})
        else:
            cypher = "MATCH (n:KGNode)-[r]->(m:KGNode) RETURN n.uri, m.uri"
            edges = self.kg.query(cypher)

        for edge in edges:
            self.graph.add_edge(edge["n.uri"], edge["m.uri"])

    # ──────────────────────────────────────────────────────────
    #  COMMUNITY DETECTION
    # ──────────────────────────────────────────────────────────

    def detect_communities(self) -> Dict[str, int]:
        self.load_graph()
        self.dendrogram = community_louvain.generate_dendrogram(self.graph)
        self.communities = community_louvain.partition_at_level(
            self.dendrogram, 0
        )
        return self.communities

    def _group_by_community(self) -> Dict[int, List[str]]:
        groups = defaultdict(list)
        for node, comm_id in self.communities.items():
            groups[comm_id].append(node)
        return dict(groups)

    def get_top_representatives(
        self, top_k: int = 10, method: str = "degree"
    ) -> Dict[int, List[tuple]]:
        groups = self._group_by_community()
        representatives = {}

        for comm_id, nodes in groups.items():
            subgraph = self.graph.subgraph(nodes)

            if subgraph.number_of_edges() == 0:
                scores = {n: 1.0 for n in subgraph.nodes()}
            elif method == "degree":
                scores = nx.degree_centrality(subgraph)
            elif method == "pagerank":
                scores = nx.pagerank(subgraph)
            elif method == "betweenness":
                scores = nx.betweenness_centrality(subgraph)
            else:
                raise ValueError(f"Unknown method: {method}")

            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            representatives[comm_id] = ranked[:top_k]

        return representatives

    # ──────────────────────────────────────────────────────────
    #  FLAT COMMUNITY NODES
    # ──────────────────────────────────────────────────────────

    def create_community_nodes(
        self, top_k: int = 10, method: str = "degree"
    ) -> Tuple[List[Node], List[Relation]]:
        representatives = self.get_top_representatives(top_k, method)
        community_nodes = []
        community_relations = []

        for comm_id, ranked_nodes in representatives.items():
            member_uris = [
                n for n, cid in self.communities.items() if cid == comm_id
            ]
            summary = self._generate_summary_for_nodes(member_uris, top_k)
            print(f"Community {comm_id}: {len(member_uris)} members")
            community_uri = self._make_community_uri(level=0, comm_id=comm_id)

            community_nodes.append(Node(
                uri=community_uri,
                name=f"Cluster_{comm_id}",
                kind=NodeKind.CLUSTER,
                file_path="",
                summary=summary,
                metadata={"size": len(member_uris)},
            ))

            for member_uri in member_uris:
                community_relations.append(Relation(
                    src=member_uri,
                    dst=community_uri,
                    type="BELONGS_TO",
                ))

        return community_nodes, community_relations

    # ──────────────────────────────────────────────────────────
    #  HIERARCHY ACCESS
    # ──────────────────────────────────────────────────────────

    def get_hierarchy_depth(self) -> int:
        if not self.dendrogram:
            raise ValueError("Run detect_communities() first")
        return len(self.dendrogram)

    def get_communities_at_level(self, level: int) -> Dict[str, int]:
        if not self.dendrogram:
            raise ValueError("Run detect_communities() first")
        if level < 0 or level >= len(self.dendrogram):
            raise ValueError(
                f"Level must be 0..{len(self.dendrogram) - 1}, got {level}"
            )
        return community_louvain.partition_at_level(self.dendrogram, level)

    def get_full_hierarchy(self) -> Dict[int, Dict[str, int]]:
        return {
            level: community_louvain.partition_at_level(self.dendrogram, level)
            for level in range(len(self.dendrogram))
        }

    def get_subcommunities(
        self, parent_comm_id: int, parent_level: int
    ) -> Dict[int, List[str]]:
        if parent_level == 0:
            return {}
        parent_partition = self.get_communities_at_level(parent_level)
        child_partition = self.get_communities_at_level(parent_level - 1)

        parent_nodes = {
            n for n, c in parent_partition.items() if c == parent_comm_id
        }
        subcommunities = defaultdict(list)
        for node in parent_nodes:
            subcommunities[child_partition[node]].append(node)
        return dict(subcommunities)

    # ──────────────────────────────────────────────────────────
    #  BATCHED LLM CALLS (reusable)
    # ──────────────────────────────────────────────────────────

    def _batch_generate_summaries(
        self, context_map: Dict[int, str]
    ) -> Dict[int, str]:
        """
        Takes {comm_id: context_string} and returns {comm_id: summary_string}.
        Sends contexts to LLM in batches of self.batch_size.
        
        Flow:
          1. Split context_map into chunks of batch_size
          2. For each chunk, build prompt → call LLM → parse JSON
          3. Merge all results into one dict
          4. Fallback to empty string for any failed/missing entries
        """
        summary_map: Dict[int, str] = {}
        comm_ids = list(context_map.keys())

        # Split into batches
        batches = [
            comm_ids[i:i + self.batch_size]
            for i in range(0, len(comm_ids), self.batch_size)
        ]

        print(f"[LLM Batch] {len(context_map)} communities → "
              f"{len(batches)} batches of ≤{self.batch_size}")

        for batch_idx, batch_ids in enumerate(batches):
            # Build the batch payload: {comm_id: context}
            batch_payload = {
                str(cid): context_map[cid] for cid in batch_ids
            }

            prompt = self._build_batch_prompt(batch_payload)

            try:
                result = self.llm.call(prompt)
                parsed = self._parse_batch_response(result)

                for str_id, summary in parsed.items():
                    summary_map[int(str_id)] = summary

                print(f"[LLM Batch] Batch {batch_idx + 1}/{len(batches)}: "
                      f"got {len(parsed)} summaries")

            except (json.JSONDecodeError, Exception) as e:
                print(f"[LLM Batch] Batch {batch_idx + 1} failed: {e}")
                # Mark all in this batch as failed
                for cid in batch_ids:
                    summary_map.setdefault(cid, "")

        # Ensure every comm_id has an entry (even if empty)
        for cid in context_map:
            summary_map.setdefault(cid, "")

        return summary_map

    def _build_batch_prompt(self, batch_payload: Dict[str, str]) -> str:
        return f"""You are an expert code analyst generating semantic summaries for knowledge graph nodes.

**Instructions:**
Your task is to output **valid JSON only** with no extra text, markdown, or explanations.
You will receive a batch of nodes in JSON format. Each node has:
- context: representative entities with their types, labels, and descriptions

For each node, generate a concise 2-3 sentence summary that captures the common theme or purpose of that community.

Return a JSON object where each key is the node id and the value is the "summary_purpose".

Example input Structure:
{{
  "0": "context",
  "1": "context"
}}

Example output Structure:
{{
  "0": "summary_purpose",
  "1": "summary_purpose"
}}

Now process the following batch:
{json.dumps(batch_payload, indent=2)}
"""

    def _parse_batch_response(self, raw_response: str) -> Dict[str, str]:
        """Parse LLM JSON response with cleanup for common issues."""
        cleaned = raw_response.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        return json.loads(cleaned.strip())

    # ──────────────────────────────────────────────────────────
    #  HIERARCHICAL COMMUNITY NODES
    # ──────────────────────────────────────────────────────────

    def create_hierarchical_community_nodes(
        self, top_k: int = 10
    ) -> Tuple[List[Node], List[Relation]]:
        hierarchy = self.get_full_hierarchy()
        depth = self.get_hierarchy_depth()
        community_nodes = []
        community_relations = []

        for level in range(depth):
            partition = hierarchy[level]

            # ── Group nodes by community at this level ──
            groups = defaultdict(list)
            for node_uri, comm in partition.items():
                groups[comm].append(node_uri)

            print(f"Level {level}: {len(groups)} communities")

            # ────────────────────────────────────────────────
            # PASS 1: Prepare all contexts (fast, no LLM)
            # ────────────────────────────────────────────────
            context_map: Dict[int, str] = {}
            for comm_id, members in groups.items():
                context_map[comm_id] = self._build_context_for_nodes(
                    members, top_k
                )

            # ────────────────────────────────────────────────
            # PASS 2: Batch LLM calls for all communities
            # ────────────────────────────────────────────────
            summary_map = self._batch_generate_summaries(context_map)

            # ────────────────────────────────────────────────
            # PASS 3: Build nodes and relations
            # ────────────────────────────────────────────────
            for comm_id, members in groups.items():
                community_uri = self._make_community_uri(
                    level=level, comm_id=comm_id
                )
                summary_text = summary_map.get(comm_id, "")

                community_nodes.append(Node(
                    uri=community_uri,
                    name=f"L{level}_Cluster_{comm_id}",
                    kind=NodeKind.CLUSTER,
                    file_path="",
                    summary=SemanticSummary(purpose=summary_text),
                    metadata={"level": level, "size": len(members)},
                ))

                print(f"  Community {comm_id}: {len(members)} members ✓")

                if level == 0:
                    # Leaf level: KGNode → Community
                    for member_uri in members:
                        community_relations.append(Relation(
                            src=member_uri,
                            dst=community_uri,
                            type="BELONGS_TO",
                        ))
                else:
                    # Parent level: Community → child Communities
                    child_partition = hierarchy[level - 1]
                    child_comm_ids = {
                        child_partition[m] for m in members
                    }
                    for child_comm_id in child_comm_ids:
                        child_uri = self._make_community_uri(
                            level=level - 1, comm_id=child_comm_id
                        )
                        community_relations.append(Relation(
                            src=community_uri,
                            dst=child_uri,
                            type="CONTAINS",
                        ))

        print(f"\n[Hierarchy] Total: {len(community_nodes)} nodes, "
              f"{len(community_relations)} relations")
        return community_nodes, community_relations

    # ──────────────────────────────────────────────────────────
    #  HELPERS
    # ──────────────────────────────────────────────────────────

    def _build_context_for_nodes(
        self, member_uris: List[str], top_k: int
    ) -> str:
        """
        Builds a text context string for a community.
        Pure computation — no LLM call.
        """
        if not member_uris:
            return "Empty community."

        subgraph = self.graph.subgraph(member_uris)

        if subgraph.number_of_nodes() == 0:
            return "Empty community."
        elif subgraph.number_of_edges() == 0:
            scores = {n: 1.0 for n in subgraph.nodes()}
        else:
            scores = nx.pagerank(subgraph)

        top_uris = [
            n for n, _ in sorted(
                scores.items(), key=lambda x: x[1], reverse=True
            )
        ][:top_k]

        details = self._fetch_node_details(top_uris)
        if not details:
            return "Community with no describable members."

        return "\n".join(
            f"- [{d.get('type', '?')}] {d.get('label', d['uri'])}: "
            f"{d.get('description', 'N/A')}"
            for d in details
        )

    def _fetch_node_details(self, uris: List[str]) -> List[Dict]:
        cypher = (
            "MATCH (n:KGNode) WHERE n.uri IN $uris "
            "RETURN n.uri AS uri, n.name AS label, "
            "       n.summary_purpose AS description, n.kind AS type"
        )
        return self.kg.query(cypher, {"uris": uris})

    def _make_community_uri(self, level: int, comm_id: int) -> str:
        return f"repo://{self.repo_id}#CLUSTER:L{level}_{comm_id}"