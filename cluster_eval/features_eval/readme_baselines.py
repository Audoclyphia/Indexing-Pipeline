from typing import List, Dict
import networkx as nx
from src.schemas.node import Node, NodeKind
from src.components.clustering.summarizer import Summarizer
from src.core.config import Settings


class NodeImportance:
    """Compute importance scores for nodes using graph centrality."""
    
    @staticmethod
    def compute_pagerank(nodes: List[Node], kg_service) -> Dict[str, float]:
        """Compute PageRank scores for all nodes."""
        node_uris = [n.uri for n in nodes]
        
        # Build graph from relations
        G = nx.DiGraph()
        for node in nodes:
            related = kg_service.get_related_nodes(node.uri, None)
            for rel_node in related:
                if rel_node.uri in node_uris:
                    G.add_edge(node.uri, rel_node.uri)
        
        # Compute PageRank
        pagerank_scores = nx.pagerank(G) if G.number_of_nodes() > 0 else {}
        return {uri: pagerank_scores.get(uri, 0) for uri in node_uris}


class DirectoryBasedGrouping:
    """Group nodes by MODULE and generate feature summaries."""
    
    def __init__(self, config: Settings = None):
        self.config = config or Settings()
        self.summarizer = Summarizer(config=self.config)
    
    def generate_features(self, kg_service, top_k_per_dir: int = 3) -> List[Dict]:
        """Generate features by grouping nodes by MODULE."""
        # Load modules from KG
        modules = self._get_modules(kg_service)
        
        features = []
        for module in modules:
            # Get nodes contained in this module
            contained_nodes = kg_service.get_related_nodes(module.uri, "CONTAINS")
            valid_nodes = [n for n in contained_nodes if n.summary]
            
            if not valid_nodes:
                continue
            
            # Compute importance for nodes in this module
            importance = NodeImportance.compute_pagerank(valid_nodes, kg_service)
            sorted_nodes = sorted(valid_nodes, key=lambda n: importance.get(n.uri, 0), reverse=True)
            representatives = sorted_nodes[:top_k_per_dir]
            
            # Generate summary
            summary = self.summarizer.summarize_node(representatives)
            features.append({
                "module": module.name,
                "feature_description": summary.purpose,
                "representative_nodes": [n.uri for n in representatives],
                "total_nodes": len(valid_nodes)
            })
        
        return features
    
    @staticmethod
    def _get_modules(kg_service) -> List[Node]:
        """Load MODULE nodes from KG."""
        query = "MATCH (m:KGNode {kind: 'MODULE'}) RETURN properties(m) AS props"
        results = kg_service.query(query)
        return [kg_service._props_to_node(row['props']) for row in results]


class FlatImportantNodes:
    """Select top-K most important nodes as features."""
    
    def __init__(self, config: Settings = None):
        self.config = config or Settings()
    
    def generate_features(self, nodes: List[Node], kg_service, k: int = 13) -> List[Dict]:
        """Generate features by selecting top-K important nodes."""
        # Filter non-cluster nodes with summaries
        valid_nodes = [n for n in nodes if n.kind != NodeKind.CLUSTER and n.summary]
        
        # Compute importance scores
        importance = NodeImportance.compute_pagerank(valid_nodes, kg_service)
        
        # Sort by importance
        sorted_nodes = sorted(valid_nodes, key=lambda n: importance.get(n.uri, 0), reverse=True)
        
        # Take top K
        top_nodes = sorted_nodes[:k]
        
        features = []
        for node in top_nodes:
            features.append({
                "node_uri": node.uri,
                "node_name": node.name,
                "node_kind": node.kind.value,
                "feature_description": node.summary.purpose,
                "importance_score": importance.get(node.uri, 0)
            })
        
        return features
