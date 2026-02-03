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
        
        # Extract kinds from URIs
        src_kind = relation.src.split('#')[1].split(':')[0] if '#' in relation.src else None
        dst_kind = relation.dst.split('#')[1].split(':')[0] if '#' in relation.dst else None
        
        # Validate INHERITS: CLASS->CLASS or INTERFACE->INTERFACE
        if relation.type == "INHERITS":
            if src_kind not in ('CLASS', 'INTERFACE') or dst_kind not in ('CLASS', 'INTERFACE'):
                return False, f"INHERITS relation must be between CLASS/INTERFACE nodes, got {src_kind}->{dst_kind}!"
        
        # Validate IMPLEMENTS: CLASS->INTERFACE
        if relation.type == "IMPLEMENTS":
            if src_kind != 'CLASS' or dst_kind != 'INTERFACE':
                return False, f"IMPLEMENTS relation must be CLASS->INTERFACE, got {src_kind}->{dst_kind}!"
        
        if relation.src == relation.dst:
            return False, "Source and destination URIs are the same!"
        
        return True, "Valid relation."
    
    def remove_duplicate_relations(self, relations: List[Relation]) -> List[Relation]:
        unique_relations = {}
        for relation in relations:
            key = (relation.src, relation.dst, relation.type)
            if key not in unique_relations:
                unique_relations[key] = relation
            else:
                print("Dup Rel: ", relation)
        return list(unique_relations.values())
    
    def remove_duplicate_nodes(self, nodes: List[Node]) -> List[Node]:
        unique_nodes = {}
        for node in nodes:
            if node.uri not in unique_nodes:
                unique_nodes[node.uri] = node
            else:
                print("Dup Node: ", node)
        return list(unique_nodes.values())
    
    def validate(self, nodes: List[Node], relations: List[Relation], URIs: List[str]) -> Tuple[List[Node], List[Relation], List[str]]:
        valid_nodes = []
        valid_relations = []
        URIs.extend([node.uri for node in nodes])
        errors = []
        
        for node in nodes:
            is_valid, message = self.validate_node(node)
            if is_valid:
                valid_nodes.append(node)
            else:
                errors.append(f"Node {node.uri} invalid: {message}")
        
        for relation in relations:
            is_valid, message = self.validate_relation(relation, URIs)
            if is_valid:
                valid_relations.append(relation)
            else:
                errors.append(f"Relation {relation.src} -> {relation.dst} invalid: {message}")
        
        valid_nodes = self.remove_duplicate_nodes(valid_nodes)
        valid_relations = self.remove_duplicate_relations(valid_relations)
        
        return valid_nodes, valid_relations, errors
        