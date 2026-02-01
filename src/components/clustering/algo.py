from typing import List
import numpy as np
import hdbscan
import umap
from src.schemas.node import Node, NodeKind
from src.core.config import Settings
from src.schemas.relation import Relation


class ClusterGenerator:
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()
        self.embed_model = self.config.get_embed_model()
        
    def cluster_nodes(self, nodes: List[Node]) -> tuple[List[Node], List[Relation]]:
        """Generate cluster nodes and relations from semantic embeddings."""
        # Filter nodes with text embeddings
        nodes_with_embeddings = [n for n in nodes if n.text_embedding]
        if len(nodes_with_embeddings) < 2:
            return [], []
        
        # Use UMAP for dimensionality reduction
        reducer = umap.UMAP(
            n_neighbors=30,      # locality; higher => broader clusters
            n_components=10,     # reduced dims
            metric="cosine",
            random_state=42,
        )
        
        # Extract embeddings
        embeddings = np.array([n.text_embedding for n in nodes_with_embeddings])
        embeddings = self._l2_normalize(embeddings)
        embeddings = reducer.fit_transform(embeddings)
        
        # Cluster using HDBSCAN
        clusterer = hdbscan.HDBSCAN(min_cluster_size=2, min_samples=1, metric='euclidean', cluster_selection_method='eom')
        labels = clusterer.fit_predict(embeddings)
        
        # Create cluster nodes and relations
        cluster_nodes = []
        cluster_relations = []
        
        for cluster_id in set(labels):
            if cluster_id == -1:  # Skip noise
                continue
                
            # Get nodes in this cluster
            cluster_members = [n for n, lbl in zip(nodes_with_embeddings, labels) if lbl == cluster_id]
            
            # Calculate centroid from original text embeddings
            member_embeddings = np.array([n.text_embedding for n in cluster_members])
            centroid = np.mean(member_embeddings, axis=0)
            
            # Create cluster node with centroid
            cluster_uri = self._make_cluster_uri(cluster_id)
            cluster_node = Node(
                uri=cluster_uri,
                name=f"Cluster_{cluster_id}",
                kind=NodeKind.CLUSTER,
                file_path="",
                centroid=centroid.tolist(),
                metadata={"size": len(cluster_members)}
            )
            cluster_nodes.append(cluster_node)
            
            # Create BELONGS_TO relations
            for member in cluster_members:
                cluster_relations.append(Relation(
                    src=member.uri,
                    dst=cluster_uri,
                    type="BELONGS_TO"
                ))
        
        return cluster_nodes, cluster_relations
    
    def _make_cluster_uri(self, cluster_id: int) -> str:
        repo = getattr(self.config, 'repository', None)
        repo_id = repo.full_name if (repo and getattr(repo, 'full_name', None)) else "unknown"
        return f"repo://{repo_id}#CLUSTER:{cluster_id}"
    
    @staticmethod
    def _l2_normalize(X: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        return X / norms
