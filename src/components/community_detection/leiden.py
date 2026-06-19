import json
import networkx as nx
import numpy as np
import igraph as ig
import leidenalg
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

from src.core.config import Settings
from src.schemas.node import Node, NodeKind, SemanticSummary
from src.schemas.relation import Relation


class LeidenCommunityDetection:
    """
    Detects feature-level clusters in a code knowledge graph using the
    Leiden algorithm (Traag, Waltman & van Eck, 2019).

    The Leiden algorithm improves on Louvain by guaranteeing internally
    well-connected communities and converging to higher-quality partitions.

    Public interface is identical to LouvainCommunityDetection so the two
    can be swapped or run side-by-side for comparison:

        detector = LeidenCommunityDetection(config)
        communities = detector.detect()            # Dict[node_uri, community_id]
        nodes, rels = detector.build_community_nodes(top_k=20)

    Result (example):
        Cluster_0: "Authentication & JWT handling" (23 nodes)
        Cluster_1: "Payment processing via Stripe" (18 nodes)
        Cluster_2: "User profile management" (15 nodes)
        ...
    """

    def __init__(
        self,
        config: Settings,
        nodes: List[Node] = None,
        relations: List[Relation] = None,
    ):
        self.config = config
        self.kg = config.get_knowledge_graph()
        self.llm = config.get_llm()
        self.graph = nx.Graph()
        self.communities: Dict[str, int] = {}
        self.repo_id = self.config.repository.identifier

        # ── Config ──
        self.resolution = 1.0
        self.min_community_size = 3
        self.batch_size = 10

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

        print(
            f"Built graph from data: {self.graph.number_of_nodes()} nodes, "
            f"{self.graph.number_of_edges()} edges"
        )

    def load_graph(self):
        """Load graph from the knowledge graph store."""
        self.graph.clear()

        edges = self.kg.get_summary_edges(repo_id=self.repo_id)

        for edge in edges:
            self.graph.add_edge(edge["src"], edge["dst"])

        print(
            f"Loaded graph: {self.graph.number_of_nodes()} nodes, "
            f"{self.graph.number_of_edges()} edges"
        )

    # ──────────────────────────────────────────────────────────
    #  NETWORKX → IGRAPH CONVERSION
    # ──────────────────────────────────────────────────────────

    def _nx_to_igraph(self, nx_graph: nx.Graph) -> Tuple[ig.Graph, List[str]]:
        """
        Convert a NetworkX graph to an igraph Graph required by leidenalg.

        Returns
        -------
        ig_graph : ig.Graph
            The converted igraph graph (undirected, unweighted).
        node_list : List[str]
            Ordered list of node URIs; index i → igraph vertex i.
        """
        node_list = list(nx_graph.nodes())
        node_index = {uri: i for i, uri in enumerate(node_list)}

        edges = [
            (node_index[u], node_index[v])
            for u, v in nx_graph.edges()
        ]

        ig_graph = ig.Graph(n=len(node_list), edges=edges, directed=False)
        return ig_graph, node_list

    # ──────────────────────────────────────────────────────────
    #  DETECTION
    # ──────────────────────────────────────────────────────────

    def detect(self) -> Dict[str, int]:
        """
        Main entry point:
          1. Load graph from KG (if not already built)
          2. Find optimal resolution via sweep
          3. Run Leiden at best resolution
          4. Merge tiny communities
        """
        # Only load from KG if graph is empty
        if self.graph.number_of_nodes() == 0:
            self.load_graph()

        if self.graph.number_of_nodes() == 0:
            print("Empty graph, nothing to detect.")
            return {}

        # Step 1: Find best resolution
        self.resolution = self._find_optimal_resolution()

        # Step 2: Convert and run Leiden at optimal resolution
        ig_graph, node_list = self._nx_to_igraph(self.graph)

        partition = leidenalg.find_partition(
            ig_graph,
            leidenalg.RBConfigurationVertexPartition,
            resolution_parameter=self.resolution,
            seed=42,
        )

        # Step 3: Map igraph membership back to URI → community_id
        self.communities = {
            node_list[i]: partition.membership[i]
            for i in range(len(node_list))
        }

        # Step 4: Merge small communities into their nearest larger neighbour
        self._merge_small_communities()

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
        """
        Sweep resolution values and pick the one that best balances
        modularity and a target community count (same scoring as Louvain).
        """
        n_nodes = self.graph.number_of_nodes()
        target_comms = max(3, int(n_nodes ** 0.5))

        ig_graph, node_list = self._nx_to_igraph(self.graph)

        best_res = 1.0
        best_score = -1.0

        print(f"\nFinding optimal resolution "
              f"(target ~{target_comms} communities):")
        print(f"{'Res':>6} {'Comms':>6} {'Mod':>8} {'Score':>8}")
        print("-" * 34)

        for res in [
            min_res + i * (max_res - min_res) / steps
            for i in range(steps + 1)
        ]:
            partition = leidenalg.find_partition(
                ig_graph,
                leidenalg.RBConfigurationVertexPartition,
                resolution_parameter=res,
                seed=42,
            )
            num_comms = len(partition)
            modularity = partition.modularity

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

            print(
                f"{res:>6.2f} {num_comms:>6} "
                f"{modularity:>8.4f} {score:>8.4f}{marker}"
            )

        print(f"\n  ✅ Optimal resolution: {best_res:.2f}")
        return best_res

    # ──────────────────────────────────────────────────────────
    #  SMALL COMMUNITY MERGING
    # ──────────────────────────────────────────────────────────

    def _merge_small_communities(self):
        """
        Reassign nodes in communities smaller than min_community_size
        to the neighbouring community with the most shared edges.
        Falls back to the largest community if no neighbours exist.
        """
        groups = defaultdict(list)
        for node, comm in self.communities.items():
            groups[comm].append(node)

        large_comms = {
            cid for cid, members in groups.items()
            if len(members) >= self.min_community_size
        }

        if not large_comms:
            return  # nothing to merge into

        # Build set of all large-community nodes for quick lookup
        large_comm_nodes = {
            node for cid in large_comms for node in groups[cid]
        }

        for cid, members in list(groups.items()):
            if cid in large_comms:
                continue  # already big enough

            # For each tiny-community node, vote via graph neighbours
            vote: Dict[int, int] = defaultdict(int)
            for node in members:
                for nbr in self.graph.neighbors(node):
                    nbr_comm = self.communities.get(nbr)
                    if nbr_comm is not None and nbr_comm in large_comms:
                        vote[nbr_comm] += 1

            if vote:
                best_large = max(vote, key=vote.__getitem__)
            else:
                # No neighbouring large community — pick the largest overall
                best_large = max(large_comms, key=lambda c: len(groups[c]))

            for node in members:
                self.communities[node] = best_large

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
        community_nodes: List[Node] = []
        community_relations: List[Relation] = []

        for comm_id, members in groups.items():
            community_uri = self._make_uri(comm_id)
            centroid = self._compute_centroid(members)

            community_nodes.append(
                Node(
                    uri=community_uri,
                    repo_id=self.repo_id,
                    name=f"Cluster_{comm_id}",
                    kind=NodeKind.CLUSTER,
                    file_path="",
                    summary=SemanticSummary(
                        purpose=summary_map.get(comm_id, ""),
                        feature_domain="",
                    ),
                    metadata={
                        "size": len(members),
                        "resolution": self.resolution,
                        "centroid": centroid,
                        "algorithm": "leiden",
                    },
                )
            )

            for member_uri in members:
                community_relations.append(
                    Relation(
                        src=member_uri,
                        dst=community_uri,
                        type="BELONGS_TO",
                    )
                )

        print(
            f"  Created {len(community_nodes)} clusters, "
            f"{len(community_relations)} relations"
        )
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
            comm_ids[i: i + self.batch_size]
            for i in range(0, len(comm_ids), self.batch_size)
        ]

        print(
            f"  {len(context_map)} communities → "
            f"{len(batches)} batches of ≤{self.batch_size}"
        )

        for batch_idx, batch_ids in enumerate(batches):
            batch_payload = {str(cid): context_map[cid] for cid in batch_ids}
            prompt = self._build_batch_prompt(batch_payload)

            try:
                result = self.llm.call(prompt)
                parsed = self._parse_response(result)
                for str_id, summary in parsed.items():
                    summary_map[int(str_id)] = summary
                print(
                    f"  Batch {batch_idx + 1}/{len(batches)}: "
                    f"{len(parsed)} summaries ✓"
                )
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
        """Use in-memory cache when nodes were passed directly (not in KG yet)."""
        if self._node_cache:
            return [
                self._node_cache[uri]
                for uri in uris
                if uri in self._node_cache
            ]
        return self.kg.get_node_display_details(uris, repo_id=self.repo_id)

    def _make_uri(self, comm_id: int) -> str:
        return f"repo://{self.repo_id}#LEIDEN_CLUSTER:{comm_id}"

    def _compute_centroid(self, member_uris: List[str]) -> Optional[List[float]]:
        """Average embedding of all members to produce a cluster centroid."""
        embeddings = self.kg.get_node_embeddings(member_uris, repo_id=self.repo_id)
        if not embeddings:
            return None

        vectors = [np.array(emb) for emb in embeddings]
        centroid = np.mean(vectors, axis=0)
        return centroid.tolist()

    def _print_summary(self):
        groups = defaultdict(list)
        for node, comm in self.communities.items():
            groups[comm].append(node)

        sizes = sorted(
            [len(m) for m in groups.values()], reverse=True
        )
        print(f"\n  Final Partition (Leiden):")
        print(f"    Communities:  {len(groups)}")
        print(f"    Total nodes:  {sum(sizes)}")
        print(
            f"    Sizes (desc): "
            f"{sizes[:10]}{'...' if len(sizes) > 10 else ''}"
        )
        print(
            f"    Min/Max/Avg:  "
            f"{min(sizes)}/{max(sizes)}/{sum(sizes)/len(sizes):.1f}"
        )
