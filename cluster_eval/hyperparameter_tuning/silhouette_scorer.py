import numpy as np
from typing import List, Dict, Tuple
from sklearn.metrics import silhouette_score, silhouette_samples
from src.schemas.node import Node


class SilhouetteScorer:
    """Calculate Silhouette Score for clustering quality evaluation."""
    
    @staticmethod
    def calculate_score(
        nodes: List[Node],
        labels: np.ndarray,
        metric: str = "euclidean"
    ) -> float:
        """
        Calculate overall Silhouette Score for clusters.
        
        Args:
            nodes: List of nodes with embeddings
            labels: Cluster labels for each node
            metric: Distance metric ('euclidean', 'cosine', etc.)
            
        Returns:
            Silhouette Score (-1 to 1, higher is better)
        """
        embeddings = np.array([n.text_embedding for n in nodes if n.text_embedding])
        if len(embeddings) < 2 or len(set(labels)) < 2:
            return 0.0
        
        return silhouette_score(embeddings, labels, metric=metric)
    
    @staticmethod
    def calculate_samples(
        nodes: List[Node],
        labels: np.ndarray,
        metric: str = "euclidean"
    ) -> np.ndarray:
        """
        Calculate Silhouette Score for each sample.
        
        Args:
            nodes: List of nodes with embeddings
            labels: Cluster labels for each node
            metric: Distance metric
            
        Returns:
            Array of silhouette scores per sample
        """
        embeddings = np.array([n.text_embedding for n in nodes if n.text_embedding])
        if len(embeddings) < 2 or len(set(labels)) < 2:
            return np.array([])
        
        return silhouette_samples(embeddings, labels, metric=metric)
    
    @staticmethod
    def get_cluster_scores(
        nodes: List[Node],
        labels: np.ndarray,
        metric: str = "euclidean"
    ) -> Dict[int, Dict[str, float]]:
        """
        Get average Silhouette Score per cluster.
        
        Args:
            nodes: List of nodes with embeddings
            labels: Cluster labels for each node
            metric: Distance metric
            
        Returns:
            Dict mapping cluster_id to {'score': float, 'size': int}
        """
        sample_scores = SilhouetteScorer.calculate_samples(nodes, labels, metric)
        if len(sample_scores) == 0:
            return {}
        
        cluster_scores = {}
        for cluster_id in set(labels):
            if cluster_id == -1:  # Skip noise
                continue
            mask = labels == cluster_id
            cluster_scores[cluster_id] = {
                "score": np.mean(sample_scores[mask]),
                "size": np.sum(mask)
            }
        
        return cluster_scores
