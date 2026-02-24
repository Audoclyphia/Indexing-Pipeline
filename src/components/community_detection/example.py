from src.services.knowledge_graph.neo4j import Neo4jKnowledgeGraph
from src.components.community_detection.louvain import LouvainCommunityDetection
from src.core.config import Settings
from src.components.graph_writer.writer import Writer
from src.schemas.entities.repository import Repository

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

def main():

    config = Settings()
    config.repository = Repository(name="test", owner="AbanobEssam19", full_name="AbanobEssam19/test", clone_url="", html_url="", default_branch="master")

    remove_existing_clusters(config)

    detector = LouvainCommunityDetection(config)

    # ── Initial run ──
    detector.detect_communities()

    # ── Explore hierarchy ──
    depth = detector.get_hierarchy_depth()
    print(f"Dendrogram has {depth} levels")

    for level in range(depth):
        partition = detector.get_communities_at_level(level)
        n_comms = len(set(partition.values()))
        print(f"  Level {level}: {n_comms} communities")

    # ── Write hierarchical communities to KG ──
    nodes, relations = detector.create_hierarchical_community_nodes(top_k=10)

    writer = Writer(config)
    writer.add_nodes(nodes)
    writer.add_relations(relations)

    print(f"Detected {len(set(detector.communities.values()))} communities")

if __name__ == "__main__":
    main()