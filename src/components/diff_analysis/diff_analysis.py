from src.core.config import Settings
from typing import List, Dict
from src.schemas.node import Node, NodeKind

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
                        if self._is_equal(node, old_node):
                            changed = False
                        break
                if found:
                    if changed:
                        modified_nodes.append(node)
                elif node.kind != NodeKind.MODULE:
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
    
    def _is_equal(self, node1: Node, node2: Node) -> bool:
        """Compare two nodes for equality.

        Equality is based on core identity fields and a filtered view of the metadata.
        Certain metadata entries (e.g., line numbers, validation results) are considered
        non‑essential for diff purposes and are therefore ignored during comparison.
        """
        # Core identity checks – if any differ, nodes are not equal.
        if not (
            node1.uri == node2.uri
            and node1.code_hash == node2.code_hash
            and node1.name == node2.name
            and node1.kind == node2.kind
        ):
            return False

        # Define metadata keys that should be ignored for equality checks.
        # This set can be extended as new dynamic fields are introduced.
        ignored_keys = {"start_line", "end_line", "semantic_validation", "last_modified", "checksum"}

        # Filter out ignored keys from both nodes' metadata.
        meta1 = {k: v for k, v in node1.metadata.items() if k not in ignored_keys}
        meta2 = {k: v for k, v in node2.metadata.items() if k not in ignored_keys}

        return meta1 == meta2