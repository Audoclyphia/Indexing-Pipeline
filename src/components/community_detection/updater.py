"""
Community Detection Strategy.

Decides whether to run full Louvain detection or incrementally assign
new / modified nodes to existing communities.
"""

import logging
from typing import Dict, List, Tuple, Optional, Set
from collections import Counter

import numpy as np

from src.core.config import Settings
from src.schemas.node import Node, NodeKind, SemanticSummary
from src.schemas.relation import Relation
from src.components.community_detection.louvain import LouvainCommunityDetection
from src.components.community_detection.leiden import LeidenCommunityDetection

logger = logging.getLogger(__name__)


class CommunityDetectionStrategy:
    """
    Drop-in replacement for the orchestrator's generate_communities().

    Mirrors ClusteringStrategy:
      - should_recluster(nodes)  → bool
      - process_communities(nodes, relations)
            → (List[Node], List[Relation])

    Incremental path assigns nodes via:
      1. Neighbor-majority vote (topology-aware)
      2. Embedding-similarity fallback (centroid cosine)
    """

    # ── Tuneable thresholds ──────────────────────────────────
    RECLUSTER_CHANGE_RATIO = 0.30       # >30 % changed nodes → full regen
    UNASSIGNED_CEILING = 0.20           # >20 % unassigned after assign → regen
    CENTROID_SIMILARITY_FLOOR = 0.40    # min cosine sim for embedding fallback
    VOTE_MIN_CONFIDENCE = 0.60          # >60 % votes for winner → accept
    EMBEDDING_MARGIN = 0.05             # min gap between top-2 centroids

    def __init__(self, config: Settings):
        self.config = config
        self.repo_id = self.config.repository.identifier
        self.kg = config.get_knowledge_graph()
        self.repo_id = (
            config.repository.full_name
            if config.repository and getattr(config.repository, "full_name", None)
            else "unknown"
        )

    # ─────────────────────────────────────────────────────────
    #  PUBLIC API  (same shape as ClusteringStrategy)
    # ─────────────────────────────────────────────────────────

    def should_recluster(self, new_nodes: List[Node]) -> bool:
        """Decide whether to run full Louvain or assign incrementally."""
        stats = self._get_repository_stats()

        # First time — no clusters yet
        if stats["cluster_count"] == 0:
            return True

        # No existing non-cluster nodes → first real run
        if stats["total_nodes"] == 0:
            return True

        # Large batch of changes
        change_ratio = len(new_nodes) / stats["total_nodes"]
        if change_ratio > self.RECLUSTER_CHANGE_RATIO:
            logger.info(
                f"[CommunityStrategy] change_ratio={change_ratio:.2%} "
                f"> {self.RECLUSTER_CHANGE_RATIO:.0%} → full regen"
            )
            return True

        # Already heavily fragmented
        if stats["total_nodes"] > 0:
            unassigned_ratio = stats["unassigned_count"] / stats["total_nodes"]
            if unassigned_ratio > self.UNASSIGNED_CEILING:
                logger.info(
                    f"[CommunityStrategy] unassigned_ratio={unassigned_ratio:.2%} "
                    f"> {self.UNASSIGNED_CEILING:.0%} → full regen"
                )
                return True

        return False

    def process_communities(
        self,
        nodes: List[Node],
        relations: List[Relation],
    ) -> Tuple[List[Node], List[Relation]]:
        """
        Main entry point — decides strategy and executes.

        Parameters
        ----------
        nodes : all nodes from the current pipeline run (new + modified)
        relations : all relations from the current pipeline run

        Returns
        -------
        (cluster_nodes, cluster_relations) ready to extend into
        orchestrator's self.nodes / self.relations.
        """
        if self.should_recluster(nodes):
            return self._full_recluster(nodes, relations)

        # ── Incremental path ────────────────────────────────
        stats = self._get_repository_stats()
        total_after = stats["total_nodes"] + len(nodes)
        unassigned_before = stats["unassigned_count"]

        cluster_nodes, cluster_relations = self._incremental_assign(nodes)

        # How many of the new nodes got assigned?
        assigned_count = len(cluster_relations)
        unassigned_after = unassigned_before + (len(nodes) - assigned_count)
        unassigned_rate = unassigned_after / total_after if total_after > 0 else 0

        if unassigned_rate > self.UNASSIGNED_CEILING:
            logger.info(
                f"[CommunityStrategy] Post-assign unassigned={unassigned_rate:.2%} "
                f"> {self.UNASSIGNED_CEILING:.0%} → falling back to full regen"
            )
            return self._full_recluster(nodes, relations)

        # Re-summarize any clusters whose membership changed
        affected_uris = {r.dst for r in cluster_relations if r.type == "BELONGS_TO"}
        if affected_uris:
            updated = self._refresh_cluster_summaries(affected_uris)
            cluster_nodes.extend(updated)

        logger.info(
            f"[CommunityStrategy] Incremental: "
            f"{assigned_count}/{len(nodes)} assigned, "
            f"{len(cluster_nodes)} clusters updated"
        )
        return cluster_nodes, cluster_relations

    # ─────────────────────────────────────────────────────────
    #  FULL RECLUSTER
    # ─────────────────────────────────────────────────────────

    def _full_recluster(
        self,
        nodes: List[Node],
        relations: List[Relation],
    ) -> Tuple[List[Node], List[Relation]]:
        """Delete old clusters, run Louvain from scratch."""
        self._delete_existing_clusters()

        nodes, relations = self.kg.get_graph(self.repo_id)

        detector = LeidenCommunityDetection(self.config, nodes, relations)
        detector.detect()
        cluster_nodes, cluster_relations = detector.build_community_nodes(top_k=20)

        logger.info(
            f"[CommunityStrategy] Full regen: "
            f"{len(cluster_nodes)} clusters, {len(cluster_relations)} relations"
        )
        return cluster_nodes, cluster_relations

    # ─────────────────────────────────────────────────────────
    #  INCREMENTAL ASSIGNMENT
    # ─────────────────────────────────────────────────────────

    def _incremental_assign(
        self, nodes: List[Node]
    ) -> Tuple[List[Node], List[Relation]]:
        """
        Assign new nodes to existing communities.

        Strategy (per node):
          1. Neighbor-majority vote — look at the node's graph neighbors
             already in a community, pick the community with the most votes.
          2. Embedding fallback — if no neighbors are assigned, compare the
             node's text_embedding against cluster centroids via cosine sim.
        """
        relations: List[Relation] = []

        # Pre-load KG state
        membership = self._load_current_membership()     # uri → cluster_uri
        neighbor_map = self._load_neighbors([n.uri for n in nodes])
        cluster_centroids = self._load_cluster_centroids()

        for node in nodes:
            cluster_uri = self._vote_for_community(
                node.uri,
                neighbor_map.get(node.uri, []),
                membership,
            )
            if not cluster_uri:
                cluster_uri = self._assign_by_embedding(
                    node.text_embedding, cluster_centroids
                )

            if cluster_uri:
                relations.append(
                    Relation(src=node.uri, dst=cluster_uri, type="BELONGS_TO")
                )

        # No new cluster nodes in incremental mode
        return [], relations

    # ─────────────────────────────────────────────────────────
    #  VOTE / EMBED HELPERS
    # ─────────────────────────────────────────────────────────

    @staticmethod
    def _vote_for_community(
        node_uri: str,
        neighbors: List[str],
        membership: Dict[str, str],
    ) -> Optional[str]:
        """Plurality vote among the node's neighbours' communities."""
        if not neighbors:
            return None

        votes: Counter = Counter()
        for nbr in neighbors:
            cluster = membership.get(nbr)
            if cluster:
                votes[cluster] += 1

        if not votes:
            return None

        total_votes = sum(votes.values())
        best_cluster, best_count = votes.most_common(1)[0]

        # ── Confidence gate: reject ambiguous assignments ──
        # If the winner doesn't hold >60% of votes, this node is
        # a bridge between communities — let embedding decide.
        confidence = best_count / total_votes
        if confidence < CommunityDetectionStrategy.VOTE_MIN_CONFIDENCE:
            logger.debug(
                f"[Vote] {node_uri}: top cluster {best_cluster} has only "
                f"{confidence:.0%} of votes ({votes.most_common()}) — skipping"
            )
            return None

        return best_cluster

    def _assign_by_embedding(
        self,
        embedding: Optional[List[float]],
        cluster_centroids: Dict[str, List[float]],
    ) -> Optional[str]:
        """Cosine-similarity fallback against cluster centroids."""
        if embedding is None or not cluster_centroids:
            return None

        node_vec = np.array(embedding)
        scores: List[Tuple[str, float]] = []

        for c_uri, centroid in cluster_centroids.items():
            c_vec = np.array(centroid)
            sim = float(
                np.dot(node_vec, c_vec)
                / (np.linalg.norm(node_vec) * np.linalg.norm(c_vec) + 1e-12)
            )
            scores.append((c_uri, sim))

        scores.sort(key=lambda x: x[1], reverse=True)

        if not scores or scores[0][1] < self.CENTROID_SIMILARITY_FLOOR:
            return None

        # Margin check: reject ambiguous assignment
        if len(scores) >= 2:
            margin = scores[0][1] - scores[1][1]
            if margin < self.EMBEDDING_MARGIN:
                logger.debug(
                    f"[Embedding] Ambiguous: top-2 margin {margin:.4f} "
                    f"< {self.EMBEDDING_MARGIN} — skipping"
                )
                return None

        return scores[0][0]

    # ─────────────────────────────────────────────────────────
    #  REFRESH SUMMARIES
    # ─────────────────────────────────────────────────────────

    def _refresh_cluster_summaries(
        self, cluster_uris: Set[str]
    ) -> List[Node]:
        """
        Re-generate LLM summaries only for clusters whose membership
        changed. Uses LeidenCommunityDetection's batched LLM path.
        """
        detector = LeidenCommunityDetection(self.config)
        updated_nodes: List[Node] = []

        context_map: Dict[int, str] = {}
        uri_to_idx: Dict[str, int] = {}

        for idx, cluster_uri in enumerate(cluster_uris):
            member_uris = self._get_cluster_member_uris(cluster_uri)
            if not member_uris:
                continue
            uri_to_idx[cluster_uri] = idx
            details = self._fetch_node_details(member_uris[:30])
            if details:
                context_map[idx] = "\n".join(
                    f"- [{d.get('type', '?')}] {d.get('label', d['uri'])}: "
                    f"{d.get('description', 'N/A')}"
                    for d in details
                )
            else:
                context_map[idx] = "Community with no describable members."

        if not context_map:
            return []

        summary_map = detector._batch_generate_summaries(context_map)

        for cluster_uri, idx in uri_to_idx.items():
            summary_text = summary_map.get(idx, "")
            updated_nodes.append(
                Node(
                    uri=cluster_uri,
                    repo_id=self.repo_id,
                    name="",
                    kind=NodeKind.CLUSTER,
                    file_path="",
                    summary=SemanticSummary(purpose=summary_text),
                )
            )

        logger.info(
            f"[CommunityStrategy] Refreshed summaries for "
            f"{len(updated_nodes)} clusters"
        )
        return updated_nodes

    # ─────────────────────────────────────────────────────────
    #  KG QUERIES
    # ─────────────────────────────────────────────────────────

    def _get_repository_stats(self) -> dict:
        """Get repo stats — same shape as ClusteringStrategy."""
        query = """
        MATCH (n:KGNode)
        WHERE n.uri CONTAINS $repo
        WITH n
        OPTIONAL MATCH (c:KGNode {kind: 'CLUSTER'})
        WHERE c.uri CONTAINS $repo
        RETURN
            count(DISTINCT n) AS total_nodes,
            count(DISTINCT c) AS cluster_count
        """
        try:
            result = self.kg.query(query, {"repo": self.repo_id})
            if result:
                total_nodes = result[0]["total_nodes"]
                cluster_count = result[0]["cluster_count"]

                unassigned_count = 0
                if cluster_count > 0:
                    uq = """
                    MATCH (n:KGNode)
                    WHERE n.uri CONTAINS $repo
                      AND n.kind <> 'CLUSTER'
                      AND n.kind <> 'REPOSITORY'
                      AND n.kind <> 'MODULE'
                      AND NOT (n)-[:BELONGS_TO]->(:KGNode {kind: 'CLUSTER'})
                    RETURN count(n) AS unassigned_count
                    """
                    ur = self.kg.query(uq, {"repo": self.repo_id})
                    unassigned_count = ur[0]["unassigned_count"] if ur else 0

                return {
                    "total_nodes": total_nodes,
                    "cluster_count": cluster_count,
                    "unassigned_count": unassigned_count,
                }
        except Exception:
            pass

        return {"total_nodes": 0, "cluster_count": 0, "unassigned_count": 0}

    def _load_current_membership(self) -> Dict[str, str]:
        """uri → cluster_uri for all nodes with a BELONGS_TO edge."""
        q = """
        MATCH (n:KGNode)-[:BELONGS_TO]->(c:KGNode {kind: 'CLUSTER'})
        WHERE n.uri CONTAINS $repo
        RETURN n.uri AS node, c.uri AS cluster
        """
        rows = self.kg.query(q, {"repo": self.repo_id})
        return {r["node"]: r["cluster"] for r in rows}

    def _load_neighbors(self, uris: List[str]) -> Dict[str, List[str]]:
        """Graph neighbors (excl. BELONGS_TO / CONTAINS) for given URIs."""
        q = """
        MATCH (n:KGNode)-[r]-(m:KGNode)
        WHERE n.uri IN $uris
          AND type(r) <> 'BELONGS_TO'
          AND type(r) <> 'CONTAINS'
          AND m.kind <> 'CLUSTER'
          AND m.kind <> 'REPOSITORY'
        RETURN n.uri AS src, collect(DISTINCT m.uri) AS neighbors
        """
        rows = self.kg.query(q, {"uris": uris})
        return {r["src"]: r["neighbors"] for r in rows}

    def _load_cluster_centroids(self) -> Dict[str, List[float]]:
        """centroid vectors for every cluster in this repo."""
        q = """
        MATCH (c:KGNode {kind: 'CLUSTER'})
        WHERE c.uri CONTAINS $repo AND c.centroid IS NOT NULL
        RETURN c.uri AS uri, c.centroid AS centroid
        """
        rows = self.kg.query(q, {"repo": self.repo_id})
        return {r["uri"]: r["centroid"] for r in rows}

    def _get_cluster_member_uris(self, cluster_uri: str) -> List[str]:
        q = """
        MATCH (n:KGNode)-[:BELONGS_TO]->(c:KGNode {uri: $uri})
        RETURN n.uri AS uri
        """
        rows = self.kg.query(q, {"uri": cluster_uri})
        return [r["uri"] for r in rows]

    def _fetch_node_details(self, uris: List[str]) -> List[Dict]:
        q = """
        MATCH (n:KGNode) WHERE n.uri IN $uris
        RETURN n.uri AS uri, n.name AS label,
               n.summary_purpose AS description, n.kind AS type
        """
        return self.kg.query(q, {"uris": uris})

    def _delete_existing_clusters(self):
        """Remove all CLUSTER nodes (and edges) for this repo."""
        q = """
        MATCH (c:KGNode {kind: 'CLUSTER'})
        WHERE c.uri STARTS WITH $repo_prefix
        DETACH DELETE c
        """
        try:
            self.kg.query(q, {"repo_prefix": f"repo://{self.repo_id}"})
        except Exception:
            pass
