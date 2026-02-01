from typing import List
from src.schemas.node import Node
from src.core.config import Settings
from src.schemas.relation import Relation
from src.components.clustering.algo import ClusterGenerator
from src.components.clustering.assigner import ClusterAssigner


class ClusteringStrategy:
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()
        self.kg = self.config.get_knowledge_graph()
        
    def should_recluster(self, new_nodes: List[Node]) -> bool:
        """Decide whether to recluster or assign to existing clusters."""
        # Get repository stats
        stats = self._get_repository_stats()
        
        if stats['total_nodes'] == 0:
            return True  # First time - create clusters
        
        # Calculate change ratio
        change_ratio = len(new_nodes) / stats['total_nodes']
        
        # Recluster if:
        # 1. Change ratio > 30% (major refactor)
        # 2. No existing clusters
        # 3. Cluster quality degraded
        if change_ratio > 0.3:
            return True
        
        if stats['cluster_count'] == 0:
            return True
        
        return False
    
    def process_clustering(self, nodes: List[Node]) -> tuple[List[Node], List[Relation]]:
        """Main entry point - decides strategy and executes."""
        if self.should_recluster(nodes):
            return self._full_recluster(nodes)
        else:
            stats = self._get_repository_stats()
            total_nodes = stats['total_nodes']
            total_nodes += len(nodes)  # after adding new nodes
            unassigned_count = stats['unassigned_count']
            cluster_nodes, relations = self._incremental_assign(nodes)
            
            # Check unassignment rate after assignment
            unassigned_count += len(nodes) - len(relations)
            unassignment_rate = unassigned_count / total_nodes if total_nodes > 0 else 0
            
            if unassignment_rate > 0.2:
                # Too many unassigned - recluster
                return self._full_recluster(nodes)
            
            return cluster_nodes, relations
    
    def _full_recluster(self, nodes: List[Node]) -> tuple[List[Node], List[Relation]]:
        """Full reclustering - delete old clusters and create new ones."""
        # Delete existing clusters
        self._delete_existing_clusters()
        
        # Generate new clusters
        generator = ClusterGenerator(self.config)
        return generator.cluster_nodes(nodes)
    
    def _incremental_assign(self, nodes: List[Node]) -> tuple[List[Node], List[Relation]]:
        """Assign new nodes to existing clusters."""
        assigner = ClusterAssigner(self.config)
        relations = assigner.assign_nodes_to_clusters(nodes)
        return [], relations  # No new cluster nodes, only relations
    
    def _get_repository_stats(self) -> dict:
        """Get repository statistics from KG."""
        repo = getattr(self.config, 'repository', None)
        repo_id = repo.full_name if (repo and getattr(repo, 'full_name', None)) else "unknown"
        
        query = """
        MATCH (n:KGNode)
        WHERE n.uri STARTS WITH $repo_prefix
        WITH n
        OPTIONAL MATCH (c:KGNode {kind: 'CLUSTER'})
        WHERE c.uri STARTS WITH $repo_prefix
        RETURN 
            count(DISTINCT n) as total_nodes,
            count(DISTINCT c) as cluster_count
        """
        
        try:
            result = self.kg.query(query, {"repo_prefix": f"repo://{repo_id}"})
            if result:
                total_nodes = result[0]['total_nodes']
                cluster_count = result[0]['cluster_count']
                
                # Only query for unassigned if clusters exist
                unassigned_count = 0
                if cluster_count > 0:
                    unassigned_query = """
                    MATCH (n:KGNode) 
                    WHERE n.uri STARTS WITH $repo_prefix 
                      AND n.kind <> 'CLUSTER'
                      AND NOT (n)-[:BELONGS_TO]->(:KGNode {kind: 'CLUSTER'})
                    RETURN count(n) AS unassigned_count
                    """
                    unassigned_result = self.kg.query(unassigned_query, {"repo_prefix": f"repo://{repo_id}"})
                    unassigned_count = unassigned_result[0]['unassigned_count'] if unassigned_result else 0
                
                return {
                    'total_nodes': total_nodes,
                    'cluster_count': cluster_count,
                    'unassigned_count': unassigned_count
                }
        except Exception:
            pass
        
        return {'total_nodes': 0, 'cluster_count': 0, 'unassigned_count': 0}
    
    def _delete_existing_clusters(self):
        """Delete all existing cluster nodes and their relations."""
        repo = getattr(self.config, 'repository', None)
        repo_id = repo.full_name if (repo and getattr(repo, 'full_name', None)) else "unknown"
        
        query = """
        MATCH (c:KGNode {kind: 'CLUSTER'})
        WHERE c.uri STARTS WITH $repo_prefix
        DETACH DELETE c
        """
        
        try:
            self.kg.query(query, {"repo_prefix": f"repo://{repo_id}"})
        except Exception:
            pass
