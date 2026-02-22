import numpy as np
import umap
import hdbscan
from typing import List, Dict, Tuple
from itertools import product
from src.schemas.node import Node
from src.components.clustering.silhouette_scorer import SilhouetteScorer


class ClusteringTuner:
    """Tune UMAP and HDBSCAN hyperparameters using Silhouette Score."""
    
    @staticmethod
    def tune_parameters(
        nodes: List[Node],
        param_grid: Dict = None
    ) -> Dict:
        """
        Test different hyperparameter combinations and return best config.
        
        Args:
            nodes: List of nodes with text_embeddings
            param_grid: Dict of parameters to test
            
        Returns:
            Best configuration with score and parameters
        """
        if param_grid is None:
            param_grid = {
                'umap_n_neighbors': [5, 10, 15, 20, 30, 50],
                'umap_n_components': [2, 5, 10, 15, 20],
                'umap_min_dist': [0.0, 0.1, 0.25],
                'hdbscan_min_cluster_size': [3, 5, 7, 8, 12],
                'hdbscan_min_samples': [2, 3],
                'hdbscan_cluster_selection_epsilon': [0.0, 0.1, 0.2, 0.3, 0.5]
            }
        
        embeddings = np.array([n.text_embedding for n in nodes])
        n_samples = len(embeddings)
        embeddings = ClusteringTuner._l2_normalize(embeddings)
        
        results = []
        
        # Generate all combinations
        keys = param_grid.keys()
        values = param_grid.values()
        
        for combo in product(*values):
            params = dict(zip(keys, combo))
            
            # Validate parameters
            if params['umap_n_neighbors'] >= n_samples:
                continue
            if params['umap_n_components'] >= n_samples - 1:
                continue
            
            try:
                labels, score = ClusteringTuner._test_config(embeddings, params)
                
                if score > 0:  # Valid clustering
                    results.append({
                        'params': params,
                        'score': score,
                        'n_clusters': len(set(labels)) - (1 if -1 in labels else 0),
                        'n_noise': np.sum(labels == -1)
                    })
                    print(f"Score: {score:.4f} | Clusters: {len(set(labels))-1} | Params: {params}")
            except Exception as e:
                continue
        
        if not results:
            return {}
        
        # Return best by score
        best = max(results, key=lambda x: x['score'])
        print(f"\n✓ Best Score: {best['score']:.4f}")
        print(f"  Clusters: {best['n_clusters']}, Noise: {best['n_noise']}")
        print(f"  Params: {best['params']}")
        
        return best
    
    @staticmethod
    def _test_config(embeddings: np.ndarray, params: Dict) -> Tuple[np.ndarray, float]:
        """Test a single parameter configuration."""
        # UMAP reduction
        reducer = umap.UMAP(
            n_neighbors=params['umap_n_neighbors'],
            n_components=params['umap_n_components'],
            min_dist=params['umap_min_dist'],
            metric='cosine',
            random_state=42
        )
        reduced = reducer.fit_transform(embeddings)
        
        # HDBSCAN clustering
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=params['hdbscan_min_cluster_size'],
            min_samples=params['hdbscan_min_samples'],
            metric='euclidean',
            cluster_selection_method='eom',
            cluster_selection_epsilon=params['hdbscan_cluster_selection_epsilon']
        )
        labels = clusterer.fit_predict(reduced)
        
        # Calculate score (exclude noise points)
        mask = labels != -1
        if np.sum(mask) < 2 or len(set(labels[mask])) < 2:
            return labels, 0.0
        
        from sklearn.metrics import silhouette_score
        score = silhouette_score(reduced[mask], labels[mask], metric='euclidean')
        
        return labels, score
    
    @staticmethod
    def _l2_normalize(X: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        return X / norms


def tune_from_kg():
    """Load data from KG and run hyperparameter tuning."""
    from src.core.config import Settings
    from src.schemas.node import NodeKind
    
    config = Settings()
    kg = config.get_knowledge_graph()
    
    # Load all nodes with embeddings (not just clustered ones)
    cypher = """
    MATCH (n:KGNode)
    WHERE n.text_embedding IS NOT NULL AND n.kind <> 'CLUSTER'
    RETURN n.uri AS uri, n.name AS name, n.kind AS kind,
           n.file_path AS file_path, n.text_embedding AS text_embedding
    """
    
    rows = kg.query(cypher) or []
    if not rows:
        print("No nodes with embeddings found")
        return
    
    nodes = [
        Node(
            uri=row["uri"],
            name=row["name"],
            kind=NodeKind(row["kind"]),
            file_path=row["file_path"],
            text_embedding=row["text_embedding"]
        )
        for row in rows
    ]
    
    print(f"Tuning with {len(nodes)} nodes...\n")
    
    # Quick grid for testing (expand for thorough search)
    param_grid = {
        'umap_n_neighbors': [5, 10, 15, 20],
        'umap_n_components': [2, 5, 10],
        'umap_min_dist': [0.0, 0.1, 0.25],
        'hdbscan_min_cluster_size': [3, 5, 7],
        'hdbscan_min_samples': [2, 3],
        'hdbscan_cluster_selection_epsilon': [0.0, 0.1, 0.2]
    }
    
    best = ClusteringTuner.tune_parameters(nodes, param_grid)
    return best


if __name__ == "__main__":
    tune_from_kg()
