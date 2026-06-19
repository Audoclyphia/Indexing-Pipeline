import time
from src.services.knowledge_graph.neo4j import Neo4jKnowledgeGraph
from src.components.community_detection.louvain import LouvainCommunityDetection
from src.components.community_detection.leiden import LeidenCommunityDetection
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


def _print_comparison(
    louvain_communities: dict,
    leiden_communities: dict,
    louvain_time: float,
    leiden_time: float,
):
    """Print a side-by-side comparison table for the two algorithms."""
    from collections import defaultdict

    def stats(communities: dict):
        groups = defaultdict(list)
        for node, comm in communities.items():
            groups[comm].append(node)
        sizes = sorted([len(m) for m in groups.values()], reverse=True)
        return {
            "communities": len(groups),
            "total_nodes": sum(sizes),
            "min": min(sizes) if sizes else 0,
            "max": max(sizes) if sizes else 0,
            "avg": sum(sizes) / len(sizes) if sizes else 0,
        }

    ls = stats(louvain_communities)
    ds = stats(leiden_communities)

    print("\n" + "=" * 58)
    print(f"{'ALGORITHM COMPARISON':^58}")
    print("=" * 58)
    print(f"{'Metric':<22} {'Louvain':>16} {'Leiden':>16}")
    print("-" * 58)
    print(f"{'Communities':<22} {ls['communities']:>16} {ds['communities']:>16}")
    print(f"{'Total nodes':<22} {ls['total_nodes']:>16} {ds['total_nodes']:>16}")
    print(f"{'Min cluster size':<22} {ls['min']:>16} {ds['min']:>16}")
    print(f"{'Max cluster size':<22} {ls['max']:>16} {ds['max']:>16}")
    print(f"{'Avg cluster size':<22} {ls['avg']:>15.1f} {ds['avg']:>15.1f}")
    print(f"{'Time (seconds)':<22} {louvain_time:>15.2f} {leiden_time:>15.2f}")
    print("=" * 58)


def main():
    config = Settings()
    config.repository = Repository(
        name="test",
        owner="Marcelino-10",
        full_name="Marcelino-10/test",
        clone_url="",
        html_url="",
        default_branch="master",
    )

    remove_existing_clusters(config)

    # ── Run Louvain ──────────────────────────────────────────
    # print("\n" + "=" * 58)
    # print("LOUVAIN COMMUNITY DETECTION")
    # print("=" * 58)
    # louvain = LouvainCommunityDetection(config)
    # t0 = time.perf_counter()
    # louvain.detect()
    # louvain_time = time.perf_counter() - t0
    # louvain_nodes, louvain_relations = louvain.build_community_nodes(top_k=20)

    # # Write Louvain clusters
    # writer = Writer(config)
    # writer.add_nodes(louvain_nodes)
    # writer.add_relations(louvain_relations)

    # ── Remove Louvain clusters before Leiden run ────────────
    # remove_existing_clusters(config)

    # ── Run Leiden ───────────────────────────────────────────
    print("\n" + "=" * 58)
    print("LEIDEN COMMUNITY DETECTION")
    print("=" * 58)
    leiden = LeidenCommunityDetection(config)
    t0 = time.perf_counter()
    leiden.detect()
    leiden_time = time.perf_counter() - t0
    leiden_nodes, leiden_relations = leiden.build_community_nodes(top_k=20)

    # Write Leiden clusters
    writer = Writer(config, "3e98aff8-18b8-4514-84d5-30dae5f1012a")
    writer.add_nodes(leiden_nodes)
    writer.add_relations(leiden_relations)

    # ── Print comparison ─────────────────────────────────────
    # _print_comparison(
    #     louvain.communities,
    #     leiden.communities,
    #     louvain_time,
    #     leiden_time,
    # )


if __name__ == "__main__":
    main()
