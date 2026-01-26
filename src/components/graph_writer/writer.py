from src.schemas.node import Node
from src.schemas.relation import Relation
from src.core.config import Settings
from typing import List

class Writer:
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()
        self.knowledge_graph = config.get_knowledge_graph()

    def build_graph(self, nodes: List[Node], relations: List[Relation], repository_node: Node):
        self.knowledge_graph.build_graph(repository_node)
        self.add_nodes(nodes)
        
        
    def update_nodes(self, modified_nodes: List[Node]): 
        for node in modified_nodes:
            self.knowledge_graph.update_node(node)
            
    def add_nodes(self, nodes: List[Node]):
        for node in nodes:
            self.knowledge_graph.add_node(node)
            
    def add_relations(self, relation: List[Relation]):
        for rel in relation:
            self.knowledge_graph.add_relation(rel)
        
        
    def delete_nodes(self, nodes: List[Node]):
        for node in nodes:
            self.knowledge_graph.delete_node(node.uri)

    def delete_relations(self, relations: List[Relation]):
        for relation in relations:
            self.knowledge_graph.delete_relation(relation)