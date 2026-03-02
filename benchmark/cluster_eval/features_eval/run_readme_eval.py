"""
Example script to run README generation baseline evaluation.

Usage:
    python -m src.benchmarks.run_readme_eval --repo <repo_name>
"""

import argparse
from src.core.config import Settings
from src.services.knowledge_graph.neo4j import Neo4jKnowledgeGraph
from benchmark.cluster_eval.features_eval.evaluate_readme_approaches import ReadmeApproachEvaluator
from src.schemas.node import Node, NodeKind
from benchmark.cluster_eval.features_eval import generate_readme_prompts


def main():
    parser = argparse.ArgumentParser(description="Evaluate README generation approaches")
    parser.add_argument("--repo", type=str, required=True, help="Repository name to analyze")
    parser.add_argument("--output", type=str, default="benchmark/cluster_eval/features_eval/readme_comparison.json", help="Output file path")
    args = parser.parse_args()
    
    # Initialize services
    config = Settings()
    kg_service = Neo4jKnowledgeGraph()
    
    # Fetch all nodes from the repository
    print(f"Fetching nodes for repository: {args.repo}")
    node_uris = kg_service.get_all_nodes_uri(args.repo)
    
    # Get full node details
    nodes = []
    for uri in node_uris:
        cypher = "MATCH (n:KGNode {uri: $uri}) RETURN properties(n) AS props"
        result = kg_service.query(cypher, {"uri": uri})
        if result:
            nodes.append(kg_service._props_to_node(result[0]["props"]))
    
    print(f"Loaded {len(nodes)} nodes")
    
    # Filter to only nodes with embeddings and summaries
    valid_nodes = [n for n in nodes if n.text_embedding and n.summary]
    print(f"Found {len(valid_nodes)} nodes with embeddings and summaries")
    
    # Run evaluation
    evaluator = ReadmeApproachEvaluator(config=config)
    results = evaluator.evaluate_all_approaches(valid_nodes, kg_service)
    
    # Print summary
    evaluator.print_summary(results)
    
    # Export results
    evaluator.export_results(results, args.output)
    
    # Create and run the prompts
    generate_readme_prompts.main()


if __name__ == "__main__":
    main()
