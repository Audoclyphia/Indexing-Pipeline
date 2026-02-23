from typing import List
import numpy as np
import hdbscan
import umap
from src.schemas.node import Node, NodeKind
from src.core.config import Settings
from src.schemas.relation import Relation
from src.components.clustering.summarizer import Summarizer

class ClusterGenerator:
    def __init__(self, config: Settings = None, cluster_on_text: bool = True):
        self.config = config if config else Settings()
        self.embed_model = self.config.get_embed_model()
        self.cluster_on_text = cluster_on_text
        
    def cluster_nodes(self, nodes: List[Node]) -> tuple[List[Node], List[Relation]]:
        """Generate cluster nodes and relations from semantic embeddings."""
        # Filter nodes with text embeddings
        if self.cluster_on_text:
            nodes_with_embeddings = [n for n in nodes if n.text_embedding]
        else:
            nodes_with_embeddings = [n for n in nodes if n.graph_embedding]
        if len(nodes_with_embeddings) < 4:
            return [], []
        
        # Use UMAP for dimensionality reduction
        n_samples = len(nodes_with_embeddings)
        n_components = min(10, max(2, n_samples - 2))
        n_neighbors = min(15, max(2, n_samples - 1))
        
        reducer = umap.UMAP(
            n_neighbors=5,  # larger = more global structure
            n_components=10,   # more room for nuance
            metric="cosine",
            min_dist=0.0,        # pack clusters tight (critical for HDBSCAN)
            random_state=42,
        )
        
        # Extract embeddings and L2-normalize for cosine-equivalent distance
        if self.cluster_on_text:
            embeddings = np.array([n.text_embedding for n in nodes_with_embeddings])
        else:
            embeddings = np.array([n.graph_embedding for n in nodes_with_embeddings])
        embeddings = self._l2_normalize(embeddings)  # normalize INPUT (good)
        embeddings = reducer.fit_transform(embeddings)
        # DO NOT L2-normalize UMAP output — let HDBSCAN use euclidean directly
        # embeddings = self._l2_normalize(embeddings)  # Normalize UMAP output for cosine-equivalent euclidean
        
        # Cluster using HDBSCAN with euclidean on normalized embeddings (equivalent to cosine)
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=5,          # allow smaller feature groups
            min_samples=3,               # lower density threshold
            metric='euclidean',          # native on UMAP output
            cluster_selection_method='eom',
            cluster_selection_epsilon=0.0,  # merge very close clusters
        )
        labels = clusterer.fit_predict(embeddings)
        probs = getattr(clusterer, 'membership_vector_', None)
        
        # Create cluster nodes and relations
        cluster_nodes = []
        cluster_relations = []
        
        for cluster_id in set(labels):
            if cluster_id == -1:  # Skip noise
                continue
                
            # Get nodes in this cluster
            cluster_members = [n for n, lbl in zip(nodes_with_embeddings, labels) if lbl == cluster_id]
            
            # Calculate centroid from original text embeddings
            if self.cluster_on_text:
                member_embeddings = np.array([n.text_embedding for n in cluster_members])
            else:
                member_embeddings = np.array([n.graph_embedding for n in cluster_members])
            centroid = np.mean(member_embeddings, axis=0)

            # Get top representatives based on distance to centroid
            member_indices = [i for i, lbl in enumerate(labels) if lbl == cluster_id]
            if probs is not None:
                # Sort by membership probability (higher is better)
                sorted_indices = sorted(member_indices, key=lambda i: probs[i], reverse=True)
            else:
                # Sort by distance to centroid (closer is better)
                distances = [np.linalg.norm(embeddings[i] - np.mean(embeddings[member_indices], axis=0)) for i in member_indices]
                sorted_indices = [member_indices[i] for i in np.argsort(distances)]
            
            representatives = [nodes_with_embeddings[i] for i in sorted_indices[:10]]

            summarizer = Summarizer(config=self.config)
            summary = summarizer.summarize_node(representatives)
            
            # Create cluster node with centroid
            cluster_uri = self._make_cluster_uri(cluster_id)
            cluster_node = Node(
                uri=cluster_uri,
                name=f"Cluster_{cluster_id}",
                kind=NodeKind.CLUSTER,
                file_path="",
                centroid=centroid.tolist(),
                metadata={"size": len(cluster_members)},
                summary=summary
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
