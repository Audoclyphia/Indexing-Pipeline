import networkx as nx
import community as community_louvain
import json
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from src.core.config import Settings
from src.schemas.node import Node, NodeKind, SemanticSummary
from src.schemas.relation import Relation


class LouvainCommunityDetection:
    """
    Detects feature-level clusters in a code knowledge graph.
    Single flat level — each cluster represents a system feature/module.

    Result:
        Cluster_0: "Authentication & JWT handling" (23 nodes)
        Cluster_1: "Payment processing via Stripe" (18 nodes)
        Cluster_2: "User profile management" (15 nodes)
        ...
    """

    def __init__(self, config: Settings, nodes: List[Node] = None, relations: List[Relation] = None):
        self.config = config
        self.kg = config.get_knowledge_graph()
        self.llm = config.get_llm()
        self.graph = nx.Graph()
        self.communities: Dict[str, int] = {}
        self.repo_id = (
            self.config.repository.full_name
            if (self.config.repository
                and getattr(self.config.repository, "full_name", None))
            else "unknown"
        )

        # ── Config ──
        self.resolution = 1.0
        self.min_community_size = 3
        self.batch_size = 30

        # ── In-memory node details cache (used when nodes aren't in KG yet) ──
        self._node_cache: Dict[str, Dict] = {}
        
        # ── Build graph from nodes/relations if provided ──
        if nodes and relations:
            self._build_graph_from_data(nodes, relations)

    # ──────────────────────────────────────────────────────────
    #  GRAPH LOADING
    # ──────────────────────────────────────────────────────────

    def _build_graph_from_data(self, nodes: List[Node], relations: List[Relation]):
        """Build graph from provided nodes and relations."""
        self.graph.clear()
        
        # Add all nodes with summaries
        nodes_with_summary = [n for n in nodes if n.summary]
        node_uris = {n.uri for n in nodes_with_summary}

        # Build in-memory cache so _fetch_node_details doesn't need the KG
        self._node_cache = {
            n.uri: {
                "uri": n.uri,
                "label": n.name,
                "description": n.summary.purpose if n.summary else "N/A",
                "type": str(n.kind),
            }
            for n in nodes_with_summary
        }
        
        # Add nodes to graph
        for uri in node_uris:
            self.graph.add_node(uri)
        
        # Add edges from relations
        for rel in relations:
            if rel.src in node_uris and rel.dst in node_uris:
                self.graph.add_edge(rel.src, rel.dst)
        
        print(f"Built graph from data: {self.graph.number_of_nodes()} nodes, "
              f"{self.graph.number_of_edges()} edges")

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
            cypher = (
                "MATCH (n:KGNode)-[r]->(m:KGNode) "
                "RETURN n.uri, m.uri"
            )
            edges = self.kg.query(cypher)

        for edge in edges:
            self.graph.add_edge(edge["n.uri"], edge["m.uri"])

        print(f"Loaded graph: {self.graph.number_of_nodes()} nodes, "
              f"{self.graph.number_of_edges()} edges")

    # ──────────────────────────────────────────────────────────
    #  DETECTION
    # ──────────────────────────────────────────────────────────

    def detect(self) -> Dict[str, int]:
        """
        Main entry point:
          1. Load graph from KG (if not already built)
          2. Find optimal resolution
          3. Run Louvain at best resolution
          4. Pick best dendrogram level
          5. Merge tiny communities
        """
        # Only load from KG if graph is empty
        if self.graph.number_of_nodes() == 0:
            self.load_graph()

        if self.graph.number_of_nodes() == 0:
            print("Empty graph, nothing to detect.")
            return {}

        # Step 1: Find best resolution
        self.resolution = self._find_optimal_resolution()

        # Step 2: Generate dendrogram at that resolution
        dendrogram = community_louvain.generate_dendrogram(
            self.graph, resolution=self.resolution
        )

        # Step 3: Pick the best level from dendrogram
        optimal_level = self._find_optimal_level(dendrogram)
        self.communities = community_louvain.partition_at_level(
            dendrogram, optimal_level
        )

        self._print_summary()
        return self.communities

    # ──────────────────────────────────────────────────────────
    #  AUTO-TUNE RESOLUTION
    # ──────────────────────────────────────────────────────────

    def _find_optimal_resolution(
        self,
        min_res: float = 0.3,
        max_res: float = 3.0,
        steps: int = 10,
    ) -> float:
        n_nodes = self.graph.number_of_nodes()
        target_comms = max(3, int(n_nodes ** 0.5))

        best_res = 1.0
        best_score = -1

        print(f"\nFinding optimal resolution "
              f"(target ~{target_comms} communities):")
        print(f"{'Res':>6} {'Comms':>6} {'Mod':>8} {'Score':>8}")
        print("-" * 34)

        for res in [min_res + i * (max_res - min_res) / steps
                    for i in range(steps + 1)]:

            partition = community_louvain.best_partition(
                self.graph, resolution=res
            )
            num_comms = len(set(partition.values()))
            modularity = community_louvain.modularity(
                partition, self.graph
            )

            comm_penalty = abs(num_comms - target_comms) / target_comms
            score = (
                0.6 * modularity
                + 0.4 * (1.0 - min(comm_penalty, 1.0))
            )

            marker = ""
            if score > best_score:
                best_score = score
                best_res = res
                marker = " ← best"

            print(f"{res:>6.2f} {num_comms:>6} "
                  f"{modularity:>8.4f} {score:>8.4f}{marker}")

        print(f"\n  ✅ Optimal resolution: {best_res:.2f}")
        return best_res

    # ──────────────────────────────────────────────────────────
    #  AUTO-SELECT DENDROGRAM LEVEL
    # ──────────────────────────────────────────────────────────

    def _find_optimal_level(self, dendrogram) -> int:
        n_nodes = self.graph.number_of_nodes()
        target = max(3, int(n_nodes ** 0.5))

        best_level = 0
        best_distance = float('inf')

        print(f"\nDendrogram has {len(dendrogram)} levels:")
        for level in range(len(dendrogram)):
            partition = community_louvain.partition_at_level(
                dendrogram, level
            )
            num_comms = len(set(partition.values()))
            avg_size = n_nodes / max(num_comms, 1)
            distance = abs(num_comms - target)

            marker = ""
            if distance < best_distance:
                best_distance = distance
                best_level = level
                marker = " ← best"

            print(f"  Level {level}: {num_comms} communities "
                  f"(avg {avg_size:.0f} nodes each){marker}")

        print(f"\n  ✅ Using level {best_level}")
        return best_level
    
    # ──────────────────────────────────────────────────────────
    #  BUILD CLUSTER NODES
    # ──────────────────────────────────────────────────────────

    def build_community_nodes(
        self, top_k: int = 10
    ) -> Tuple[List[Node], List[Relation]]:
        """
        Creates one Cluster node per community with LLM summary,
        plus BELONGS_TO relations from member nodes.
        """
        if not self.communities:
            raise ValueError("Run detect() first")

        groups = defaultdict(list)
        for node, comm in self.communities.items():
            groups[comm].append(node)

        # ── PASS 1: Build context for each community ──
        print(f"\nPreparing contexts for {len(groups)} communities...")
        context_map: Dict[int, str] = {}
        for comm_id, members in groups.items():
            context_map[comm_id] = self._build_context(members, top_k)

        # ── PASS 2: Batch LLM calls ──
        print("Generating summaries...")
        summary_map = self._batch_generate_summaries(context_map)

        # ── PASS 3: Create nodes and relations ──
        community_nodes = []
        community_relations = []

        for comm_id, members in groups.items():
            community_uri = self._make_uri(comm_id)

            centroid = self._compute_centroid(members)

            community_nodes.append(Node(
                uri=community_uri,
                name=f"Cluster_{comm_id}",
                kind=NodeKind.CLUSTER,
                file_path="",
                summary=SemanticSummary(
                    purpose=summary_map.get(comm_id, ""),
                    feature_domain=""
                ),
                metadata={
                    "size": len(members),
                    "resolution": self.resolution,
                    "centroid": centroid,
                },
            ))

            for member_uri in members:
                community_relations.append(Relation(
                    src=member_uri,
                    dst=community_uri,
                    type="BELONGS_TO",
                ))

        print(f"  Created {len(community_nodes)} clusters, "
              f"{len(community_relations)} relations")
        return community_nodes, community_relations

    # ──────────────────────────────────────────────────────────
    #  CONTEXT BUILDING
    # ──────────────────────────────────────────────────────────

    def _build_context(self, member_uris: List[str], top_k: int) -> str:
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

    # ──────────────────────────────────────────────────────────
    #  BATCHED LLM
    # ──────────────────────────────────────────────────────────

    def _batch_generate_summaries(
        self, context_map: Dict[int, str]
    ) -> Dict[int, str]:
        summary_map: Dict[int, str] = {}
        comm_ids = list(context_map.keys())

        batches = [
            comm_ids[i:i + self.batch_size]
            for i in range(0, len(comm_ids), self.batch_size)
        ]

        print(f"  {len(context_map)} communities → "
              f"{len(batches)} batches of ≤{self.batch_size}")

        for batch_idx, batch_ids in enumerate(batches):
            batch_payload = {
                str(cid): context_map[cid] for cid in batch_ids
            }

            prompt = self._build_batch_prompt(batch_payload)

            try:
                result = self.llm.call(prompt)
                parsed = self._parse_response(result)
                for str_id, summary in parsed.items():
                    summary_map[int(str_id)] = summary
                print(f"  Batch {batch_idx + 1}/{len(batches)}: "
                      f"{len(parsed)} summaries ✓")
            except Exception as e:
                print(f"  Batch {batch_idx + 1} failed: {e}")
                for cid in batch_ids:
                    summary_map.setdefault(cid, "")

        for cid in context_map:
            summary_map.setdefault(cid, "")

        return summary_map

    def _build_batch_prompt(self, batch_payload: Dict[str, str]) -> str:
        return f"""You are an expert code analyst generating semantic summaries \
for knowledge graph community clusters.

**Instructions:**
Output **valid JSON only** — no markdown, no explanations.

For each community, write a concise 2-3 sentence summary capturing 
its theme and purpose based on its representative members.

Input format:  {{"id": "member descriptions"}}
Output format: {{"id": "summary"}}

Communities:
{json.dumps(batch_payload, indent=2)}"""

    def _parse_response(self, raw: str) -> Dict[str, str]:
        cleaned = raw.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        return json.loads(cleaned.strip())

    # ──────────────────────────────────────────────────────────
    #  HELPERS
    # ──────────────────────────────────────────────────────────

    def _fetch_node_details(self, uris: List[str]) -> List[Dict]:
        # Use in-memory cache when nodes were passed directly (not yet in KG)
        if self._node_cache:
            return [self._node_cache[uri] for uri in uris if uri in self._node_cache]

        cypher = (
            "MATCH (n:KGNode) WHERE n.uri IN $uris "
            "RETURN n.uri AS uri, n.name AS label, "
            "       n.summary_purpose AS description, "
            "       n.kind AS type"
        )
        return self.kg.query(cypher, {"uris": uris})

    def _make_uri(self, comm_id: int) -> str:
        return f"repo://{self.repo_id}#CLUSTER:{comm_id}"
    
    def _compute_centroid(self, member_uris: List[str]) -> Optional[List[float]]:
        """Average embedding of all members to produce a cluster centroid."""
        q = """
        MATCH (n:KGNode)
        WHERE n.uri IN $uris AND n.text_embedding IS NOT NULL
        RETURN n.text_embedding AS emb
        """
        rows = self.kg.query(q, {"uris": member_uris})
        if not rows:
            return None

        vectors = [np.array(r["emb"]) for r in rows]
        centroid = np.mean(vectors, axis=0)
        return centroid.tolist()


    def _print_summary(self):
        groups = defaultdict(list)
        for node, comm in self.communities.items():
            groups[comm].append(node)

        sizes = sorted(
            [len(m) for m in groups.values()], reverse=True
        )
        print(f"\n  Final Partition:")
        print(f"    Communities:  {len(groups)}")
        print(f"    Total nodes:  {sum(sizes)}")
        print(f"    Sizes (desc): "
              f"{sizes[:10]}{'...' if len(sizes) > 10 else ''}")
        print(f"    Min/Max/Avg:  "
              f"{min(sizes)}/{max(sizes)}/{sum(sizes)/len(sizes):.1f}")