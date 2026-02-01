from src.core.config import Settings
from typing import List, Dict
from src.schemas.node import Node

class DiffAnalysis:
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()
        
    def check_diff(self, modified_files_URIs: List[str], modified_files_nodes: Dict[str, List[Node]], old_nodes: Dict[str, List[Node]]) -> List[Node]:
        modified_nodes = []
        
        for file_uri in modified_files_URIs:
            for node in modified_files_nodes[file_uri]:
                changed = True
                for old_node in old_nodes.get(file_uri, []):
                    if node.uri == old_node.uri:
                        if node.code_snippet == old_node.code_snippet:
                            changed = False
                        break
                
                if changed:
                        modified_nodes.append(node)
            
        return modified_nodes