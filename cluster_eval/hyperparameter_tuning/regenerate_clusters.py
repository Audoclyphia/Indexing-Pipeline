from typing import List
from src.core.config import Settings
from src.schemas.node import Node, NodeKind
from src.components.clustering.algo import ClusterGenerator


def remove_existing_clusters(config: Settings = None):
    """Delete all cluster nodes and BELONGS_TO relations from KG."""
    config = config or Settings()
    kg = config.get_knowledge_graph()
    
    print("Removing existing clusters...")
    
    # Delete all cluster nodes and their relationships
    cypher = """
    MATCH (c:KGNode)
    WHERE c.kind = 'CLUSTER'
    DETACH DELETE c
    """
    kg.query(cypher)
    
    print("✓ Existing clusters removed")


def load_all_nodes(config: Settings = None) -> List[Node]:
    """Load all non-cluster nodes with embeddings from KG."""
    config = config or Settings()
    kg = config.get_knowledge_graph()
    
    cypher = """
    MATCH (n:KGNode)
    WHERE n.text_embedding IS NOT NULL AND n.kind <> 'CLUSTER'
    RETURN n.uri AS uri, n.name AS name, n.kind AS kind,
           n.file_path AS file_path, n.text_embedding AS text_embedding,
           n.summary_purpose AS summary_purpose,
           n.summary_feature_domain AS summary_feature_domain
    """
    
    rows = kg.query(cypher) or []
    
    from src.schemas.node import SemanticSummary
    
    nodes = []
    for row in rows:
        summary = None
        if row.get("summary_purpose"):
            summary = SemanticSummary(
                purpose=row["summary_purpose"],
                feature_domain=row.get("summary_feature_domain", "")
            )
        
        node = Node(
            uri=row["uri"],
            name=row["name"],
            kind=NodeKind(row["kind"]),
            file_path=row["file_path"],
            text_embedding=row["text_embedding"],
            summary=summary
        )
        nodes.append(node)
    
    nodes_with_summary = sum(1 for n in nodes if n.summary)
    print(f"  Nodes with summaries: {nodes_with_summary}/{len(nodes)}")
    
    return nodes


def regenerate_clusters(config: Settings = None):
    """Remove old clusters and generate new ones."""
    config = config or Settings()
    kg = config.get_knowledge_graph()
    
    # Step 1: Remove existing clusters
    remove_existing_clusters(config)
    
    # Step 2: Load all nodes
    print("\nLoading nodes...")
    nodes = load_all_nodes(config)
    print(f"✓ Loaded {len(nodes)} nodes")
    
    if len(nodes) < 4:
        print("Not enough nodes to cluster (minimum 4 required)")
        return
    
    # Step 3: Generate new clusters
    print("\nGenerating new clusters...")
    generator = ClusterGenerator(config)
    cluster_nodes, cluster_relations = generator.cluster_nodes(nodes)
    
    print(f"✓ Generated {len(cluster_nodes)} clusters")
    print(f"✓ Created {len(cluster_relations)} BELONGS_TO relations")
    
    # Step 4: Write to KG
    print("\nWriting to knowledge graph...")
    for cluster_node in cluster_nodes:
        kg.add_node(cluster_node)
    
    for relation in cluster_relations:
        kg.add_relation(relation)
    
    print("✓ Clusters regenerated successfully")
    
    # Summary
    print(f"\n{'='*50}")
    print(f"Summary:")
    print(f"  Total nodes: {len(nodes)}")
    print(f"  Clusters created: {len(cluster_nodes)}")
    print(f"  Nodes assigned: {len(cluster_relations)}")
    print(f"  Noise (unassigned): {len(nodes) - len(cluster_relations)}")
    print(f"{'='*50}")


if __name__ == "__main__":
    regenerate_clusters()
