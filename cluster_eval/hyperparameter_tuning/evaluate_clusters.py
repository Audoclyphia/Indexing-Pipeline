import numpy as np
import umap
from typing import List, Dict
from src.core.config import Settings
from src.schemas.node import Node, NodeKind
from src.components.clustering.silhouette_scorer import SilhouetteScorer


def load_clusters_from_kg(config: Settings = None) -> tuple[List[Node], np.ndarray]:
    """Load nodes and their cluster labels from knowledge graph."""
    config = config or Settings()
    kg = config.get_knowledge_graph()
    
    # Query nodes with embeddings and their cluster assignments
    cypher = """
    MATCH (n:KGNode)-[:BELONGS_TO]->(c:KGNode)
    WHERE c.kind = 'CLUSTER' AND n.text_embedding IS NOT NULL
    RETURN n.uri AS uri, n.name AS name, n.kind AS kind, 
           n.file_path AS file_path, n.text_embedding AS text_embedding,
           c.name AS cluster_name
    ORDER BY c.name
    """
    
    rows = kg.query(cypher) or []
    if not rows:
        return [], np.array([])
    
    nodes = []
    labels = []
    
    for row in rows:
        node = Node(
            uri=row["uri"],
            name=row["name"],
            kind=NodeKind(row["kind"]),
            file_path=row["file_path"],
            text_embedding=row["text_embedding"]
        )
        nodes.append(node)
        
        # Extract cluster ID from name like "Cluster_0", "Cluster_1"
        cluster_name = row["cluster_name"]
        cluster_id = int(cluster_name.split("_")[1])
        labels.append(cluster_id)
    
    return nodes, np.array(labels)


def calculate_silhouette_scores(metric: str = "euclidean", use_reduced: bool = True) -> Dict[str, any]:
    """Calculate and display Silhouette Scores for clusters.
    
    Args:
        metric: Distance metric for scoring
        use_reduced: If True, apply UMAP reduction before scoring (matches clustering process)
    """
    nodes, labels = load_clusters_from_kg()
    
    if len(nodes) == 0:
        print("No clustered nodes found in knowledge graph")
        return {}
    
    print(f"Loaded {len(nodes)} nodes across {len(set(labels))} clusters")
    
    # Get embeddings
    embeddings = np.array([n.text_embedding for n in nodes])
    
    if use_reduced:
        print("\nApplying UMAP reduction (matching clustering process)...")
        # Apply same UMAP transformation as in clustering
        embeddings = _l2_normalize(embeddings)
        reducer = umap.UMAP(
            n_neighbors=5,
            n_components=10,
            metric="cosine",
            min_dist=0.0,
            random_state=42
        )
        embeddings = reducer.fit_transform(embeddings)
    
    # Calculate Silhouette Score
    from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score
    overall_score = silhouette_score(embeddings, labels, metric=metric)
    print(f"\nSilhouette Score: {overall_score:.4f} (higher is better, range: -1 to 1)")
    
    # Calculate Davies-Bouldin Index
    db_index = davies_bouldin_score(embeddings, labels)
    print(f"Davies-Bouldin Index: {db_index:.4f} (lower is better, range: 0 to ∞)")
    
    # Per-cluster scores
    sample_scores = silhouette_samples(embeddings, labels, metric=metric)
    cluster_scores = {}
    for cluster_id in set(labels):
        mask = labels == cluster_id
        cluster_scores[cluster_id] = {
            "score": np.mean(sample_scores[mask]),
            "size": np.sum(mask)
        }
    
    print("\nPer-Cluster Silhouette Scores:")
    for cluster_id, metrics in sorted(cluster_scores.items()):
        print(f"  Cluster {cluster_id}: score={metrics['score']:.4f}, size={metrics['size']}")
    
    return {
        "silhouette_score": overall_score,
        "davies_bouldin_index": db_index,
        "cluster_scores": cluster_scores,
        "num_nodes": len(nodes),
        "num_clusters": len(set(labels))
    }


def _l2_normalize(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return X / norms


if __name__ == "__main__":
    print("Evaluating with UMAP-reduced embeddings (matches clustering):")
    print("="*60)
    results = calculate_silhouette_scores(use_reduced=True)
