from typing import List
from .base import ParserResult
from src.schemas.relation import UnClearRelation, Relation
from src.schemas.node import Node

class Linker:
    def link(self, nodes: List[Node], unclear_relations: List[UnClearRelation], URIs: List[str]) -> List[Relation]:        
        URIs.extend([node.uri for node in nodes])
            
        relations = []
        for relation in unclear_relations:
            name, dist = relation.node_name, relation.dist
            dist = dist.replace('.', '/')
            
            # Find matching URIs, prioritize CLASS/INTERFACE over FILE
            matches = []
            for uri in URIs:
                # Skip self-references
                if uri == relation.src:
                    continue
                
                # Check if dist matches and name matches exactly
                if dist in uri:
                    # Extract the actual name from URI: repo://...#KIND:name
                    if '#' in uri and ':' in uri:
                        uri_parts = uri.split('#')
                        if len(uri_parts) == 2:
                            kind_name = uri_parts[1]
                            if ':' in kind_name:
                                kind, uri_name = kind_name.split(':', 1)
                                # Exact name match
                                if uri_name == name:
                                    # Prioritize CLASS/INTERFACE nodes
                                    if kind in ('CLASS', 'INTERFACE'):
                                        matches.insert(0, uri)  # Add to front
                                    else:
                                        matches.append(uri)  # Add to back
            
            # Use the best match (CLASS/INTERFACE preferred)
            if matches:
                props = {"line_num": relation.line_num} if relation.line_num is not None else {}
                relations.append(Relation(
                    src=relation.src,
                    dst=matches[0],
                    type=relation.type,
                    props=props
                ))
        
        return relations
    