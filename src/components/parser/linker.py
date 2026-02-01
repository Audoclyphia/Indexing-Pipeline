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
            for uri in URIs:
                if name in uri and dist in uri:
                    relations.append(Relation(
                        src=relation.src,
                        dst=uri,
                        type=relation.type
                    ))
                    break
        
        return relations
    