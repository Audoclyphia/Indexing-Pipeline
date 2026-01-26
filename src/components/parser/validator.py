from src.schemas.node import Node, NodeKind
from src.schemas.relation import Relation
from typing import Tuple, List

import re


class Validator:
    def __init__(self):
        self.pattern = re.compile(
            r'^repo://(?P<repo_id>[A-Za-z0-9._-]+)/(?P<file_path>[^#]+)#(?P<kind>[A-Za-z0-9_-]+):(?P<name>[A-Za-z0-9._-]+)$'
        )
    def validate_node(self, node: Node) -> Tuple[bool, str]:
        match = self.pattern.fullmatch(node.uri)
        if not match:
            return False, "Invalid URI!"
        
        if node.name is None:
            return False, "Empty node name!"
        
        if node.kind not in NodeKind.__members__.values():
            return False, "Invalid node kind!"
        
        if node.kind != NodeKind.REPOSITORY and node.kind != NodeKind.MODULE and node.kind != NodeKind.CLUSTER and node.code_snippet is None:
            return False, "Empty code snippet!"
        
        return True, "Valid node." 
    
    def validate_relation(self, relation: Relation, uris: List[str]) -> Tuple[bool, str]:
        if not relation.src or not relation.dst:
            return False, "Source or destination URI is empty!"
        
        if relation.type is None or relation.type.strip() == "":
            return False, "Relation type is empty!"
        
        if relation.src not in uris:
            return False, "Source URI does not exist!"
        
        if relation.dst not in uris:
            return False, "Destination URI does not exist!"
        
        if relation.type == "INHERITS" and ("CLASS" not in relation.src or "CLASS" not in relation.dst):
            return False, "INHERITS relation must be between CLASS nodes!"
        
        return True, "Valid relation."
    
    def remove_duplicate(self, relations: List[Relation]) -> List[Relation]:
        unique_relations = {}
        for relation in relations:
            key = (relation.src, relation.dst, relation.type)
            if key not in unique_relations:
                unique_relations[key] = relation
        return list(unique_relations.values())
    
    def remove_duplicate(self, nodes: List[Node]) -> List[Node]:
        unique_nodes = {}
        for node in nodes:
            if node.uri not in unique_nodes:
                unique_nodes[node.uri] = node
        return list(unique_nodes.values())
    
    