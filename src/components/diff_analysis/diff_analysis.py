from src.core.config import Settings
from typing import List, Dict
from src.schemas.node import Node

class DiffAnalysis:
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()
        
    def check_diff(self, modified_files_paths: List[str], modified_files_nodes: Dict[str, List[Node]], old_nodes: Dict[str, List[Node]]) -> List[Node]:
        added_nodes = []
        modified_nodes = []
        deleted_nodes = []
        
        for file_path in modified_files_paths:
            # Searching for modified and added nodes
            for node in modified_files_nodes[file_path]:
                changed = True
                found = False
                for old_node in old_nodes.get(file_path, []):
                    if node.uri == old_node.uri:
                        found = True
                        if node.code_hash == old_node.code_hash:
                            changed = False
                        break
                if found:
                    if changed:
                        modified_nodes.append(node)
                else:
                    added_nodes.append(node)
            
            # Searching for deleted nodes
            for old_node in old_nodes.get(file_path, []):
                found = False
                for node in modified_files_nodes[file_path]:
                    if node.uri == old_node.uri:
                        found = True
                        break
                if not found:
                    deleted_nodes.append(old_node)
            
        return added_nodes, modified_nodes, deleted_nodes