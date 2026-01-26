from abc import ABC, abstractmethod
from src.schemas.node import Node
from src.schemas.relation import Relation
from typing import List

class KnowledgeGraphBase(ABC):
    @abstractmethod
    def add_node(self, node: Node) -> None:
        pass
    
    @abstractmethod
    def get_related_nodes(self, node_uri: str, relation_type: str) -> List[Node]:
        pass

    @abstractmethod
    def build_graph(self, repository_node: Node):
        pass

    @abstractmethod
    def add_relation(self, relation: Relation):
        pass

    @abstractmethod
    def delete_node(self, node_uri: str):
        pass

    @abstractmethod
    def delete_relation(self, relation: Relation):
        pass