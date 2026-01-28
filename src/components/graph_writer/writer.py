from src.schemas.node import Node
from src.schemas.relation import Relation
from src.core.config import Settings
from typing import List

from src.schemas.entities.repository import Repository
from src.schemas.node import NodeKind

class Writer:
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()
        self.knowledge_graph = config.get_knowledge_graph()

    def build_graph(self, nodes: List[Node], relations: List[Relation], repository: Repository, dependencies_nodes: List[Node]):
        repo_full = repository.full_name if repository and getattr(repository, 'full_name', None) else "unknown"
        repository_uri = f"repo://{repo_full}"
        repository_node: Node = Node(uri=repository_uri, name=(repository.name if repository and getattr(repository, 'name', None) else repo_full), kind=NodeKind("REPOSITORY"), file_path="/")
        for node in dependencies_nodes:
            relations.append(Relation(src=repository_uri, dst=node.uri, type="DEPENDS"))
        for node in nodes:
            if node.kind in (NodeKind.MODULE, NodeKind.FILE):
                relations.append(Relation(src=repository_uri, dst=node.uri, type="CONTAINS"))
        self.knowledge_graph.build_graph(repository_node)
        self.add_nodes(dependencies_nodes)
        self.add_nodes(nodes)
        self.add_relations(relations)
        
        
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