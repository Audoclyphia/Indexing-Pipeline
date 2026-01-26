from typing import List
from .base import ParserResult
from src.schemas.relation import UnClearRelation, Relation

class Linker:
    def link(self, parser_results: List[ParserResult]) -> List[Relation]:
        unclear_relations = []
        nodes = []
        
        for result in parser_results:
            unclear_relations.extend(result.unclear_relations)
            nodes.extend(result.nodes)
            
        relations = []
        for relation in unclear_relations:
            name, dist = relation.node_name, relation.dist
            dist = dist.replace('.', '/')
            for node in nodes:
                if name in node.uri and dist in node.uri:
                    relations.append(Relation(
                        src=relation.src,
                        dst=node.uri,
                        type=relation.type
                    ))
                    break
        
        return relations
    