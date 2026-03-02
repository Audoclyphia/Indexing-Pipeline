from typing import List, Dict
import json
from src.schemas.node import Node, NodeKind
from benchmark.cluster_eval.features_eval.readme_baselines import DirectoryBasedGrouping, FlatImportantNodes
from src.core.config import Settings


class ReadmeApproachEvaluator:
    """Compare clustering vs baseline approaches for README generation."""
    
    def __init__(self, config: Settings = None):
        self.config = config or Settings()
    
    def evaluate_all_approaches(self, nodes: List[Node], kg_service) -> Dict:
        """Run all three approaches and return results."""
        results = {}
        
        # 1. Clustering approach - load from KG
        print("Loading clusters from KG...")
        cluster_nodes = self._get_clusters(kg_service)
        results["clustering"] = {
            "num_features": len(cluster_nodes),
            "features": [
                {
                    "cluster_id": cn.name,
                    "feature_description": cn.summary.purpose if cn.summary else "",
                    "size": cn.metadata.get("size", 0)
                }
                for cn in cluster_nodes
            ]
        }
        
        # 2. Directory-based grouping - load modules from KG
        # print("Running directory-based grouping...")
        # dir_grouping = DirectoryBasedGrouping(config=self.config)
        # dir_features = dir_grouping.generate_features(kg_service, top_k_per_dir=3)
        # results["directory_based"] = {
        #     "num_features": len(dir_features),
        #     "features": dir_features
        # }
        
        # 3. Flat list of important nodes
        # print("Running flat important nodes...")
        # flat_approach = FlatImportantNodes(config=self.config)
        # k = len(cluster_nodes) if cluster_nodes else 15
        # flat_features = flat_approach.generate_features(nodes, kg_service, k=k)
        # results["flat_important"] = {
        #     "num_features": len(flat_features),
        #     "features": flat_features
        # }
        
        return results
    
    @staticmethod
    def _get_clusters(kg_service) -> List[Node]:
        """Load CLUSTER nodes from KG."""
        query = "MATCH (c:KGNode {kind: 'CLUSTER'}) RETURN properties(c) AS props"
        results = kg_service.query(query)
        return [kg_service._props_to_node(row['props']) for row in results]
    
    def export_results(self, results: Dict, output_path: str = "clusters_details.json"):
        """Export comparison results to JSON."""
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Results exported to {output_path}")
    
    def print_summary(self, results: Dict):
        """Print a summary comparison."""
        print("\n" + "="*60)
        print("README GENERATION APPROACH COMPARISON")
        print("="*60)
        
        for approach, data in results.items():
            print(f"\n{approach.upper().replace('_', ' ')}:")
            print(f"  Number of features: {data['num_features']}")
            print(f"  Sample features:")
            for i, feature in enumerate(data['features'][:3], 1):
                if approach == "clustering":
                    print(f"    {i}. {feature['cluster_id']} (size: {feature['size']})")
                    print(f"       {feature['feature_description'][:100]}...")
                elif approach == "directory_based":
                    print(f"    {i}. {feature['module']} ({feature['total_nodes']} nodes)")
                    print(f"       {feature['feature_description'][:100]}...")
                else:  # flat_important
                    print(f"    {i}. {feature['node_name']} ({feature['node_kind']})")
                    print(f"       {feature['feature_description'][:100]}...")
        
        print("\n" + "="*60)
