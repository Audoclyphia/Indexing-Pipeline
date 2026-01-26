from src.core.config import Settings
from typing import List
from src.schemas.node import Node

class DiffAnalysis:
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()
        self.knowledge_graph = config.get_knowledge_graph()
        
    def check_diff(self, file_uri: str, nodes: List[Node]) -> List[Node]:
        existing_nodes = self.knowledge_graph.get_related_nodes(file_uri, "DEFINES")
        existing_node_map = {node.uri: node for node in existing_nodes}
        
        modified_nodes = []
        for node in nodes:
            if node.uri not in existing_node_map:
                modified_nodes.append(node)
            else:
                existing_node = existing_node_map[node.uri]
                # TO BE OPTIMIZED
                if node.code_snippet != existing_node.code_snippet:
                    modified_nodes.append(node)
                    
        return modified_nodes