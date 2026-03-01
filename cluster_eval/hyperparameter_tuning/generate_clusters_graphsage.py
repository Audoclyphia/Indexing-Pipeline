from typing import List
from src.core.config import Settings
from src.schemas.entities.repository import Repository
from src.schemas.node import Node, NodeKind
from src.components.clustering.algo import ClusterGenerator
from src.components.embedding_enhancer.graphsage import GraphEmbeddingEnhancer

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
    WHERE n.graph_embedding IS NOT NULL AND n.kind <> 'CLUSTER'
    RETURN n.uri AS uri, n.name AS name, n.kind AS kind,
           n.file_path AS file_path, n.graph_embedding AS graph_embedding,
           n.summary_purpose AS summary
    """
    
    rows = kg.query(cypher) or []
    
    from src.schemas.node import SemanticSummary
    
    nodes = []
    for row in rows:
        node = Node(
            uri=row["uri"],
            name=row["name"],
            kind=NodeKind(row["kind"]),
            file_path=row["file_path"],
            graph_embedding=row["graph_embedding"],
            summary=SemanticSummary(purpose=row["summary"]) if row["summary"] else None
        )
        nodes.append(node)
    
    print(f"  Nodes with graph_embedding: {len(nodes)}")
    
    return nodes

def main():
    """Generate clusters using GraphSAGE embeddings."""
    config = Settings()
    
    kg = config.get_knowledge_graph()
    
    config.repository = Repository(name="test", owner="AbanobEssam19", full_name="AbanobEssam19/test", clone_url="", html_url="", default_branch="master")
    
    # Step 1: Remove existing clusters
    remove_existing_clusters(config)
    
    enhancer = GraphEmbeddingEnhancer(config)

    enhancer.enhance()
    
    # Step 2: Load all nodes with graph embeddings
    nodes = load_all_nodes(config)
    
    if not nodes:
        print("No nodes with graph embeddings found. Exiting.")
        return
    
    # Step 3: Generate clusters using GraphSAGE embeddings
    generator = ClusterGenerator(config, cluster_on_text=False)
    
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
    main()