from typing import List, Optional
import numpy as np
from src.schemas.node import Node, NodeKind
from src.schemas.relation import Relation
from src.core.config import Settings


class ClusterAssigner:
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()
        self.kg = self.config.get_knowledge_graph()
        
    def assign_nodes_to_clusters(self, new_nodes: List[Node]) -> List[Relation]:
        """Assign new nodes to existing clusters based on centroid similarity."""
        # Get existing clusters from KG
        clusters = self._get_existing_clusters()
        if not clusters:
            return []
        
        # Filter nodes with embeddings
        nodes_with_embeddings = [n for n in new_nodes if n.text_embedding]
        if not nodes_with_embeddings:
            return []
        
        relations = []
        for node in nodes_with_embeddings:
            cluster_uri = self._find_nearest_cluster(node, clusters)
            if cluster_uri:
                relations.append(Relation(
                    src=node.uri,
                    dst=cluster_uri,
                    type="BELONGS_TO"
                ))
        
        return relations
    
    def _get_existing_clusters(self) -> List[Node]:
        """Retrieve all cluster nodes from knowledge graph."""
        query = """
        MATCH (c:KGNode {kind: 'CLUSTER'})
        RETURN properties(c) AS props
        """
        try:
            results = self.kg.query(query)
            clusters = []
            for row in results:
                cluster = self.kg._props_to_node(row['props'])
                if cluster.centroid:
                    clusters.append(cluster)
            return clusters
        except Exception:
            return []
    
    def _find_nearest_cluster(self, node: Node, clusters: List[Node], threshold: float = 0.7) -> Optional[str]:
        """Find nearest cluster using cosine similarity."""
        node_emb = np.array(node.text_embedding)
        
        best_cluster = None
        best_similarity = threshold
        
        for cluster in clusters:
            cluster_emb = np.array(cluster.centroid)
            similarity = self._cosine_similarity(node_emb, cluster_emb)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_cluster = cluster.uri
        
        return best_cluster
    
    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
