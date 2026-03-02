from abc import ABC, abstractmethod
from src.schemas.node import Node
from src.schemas.relation import Relation
from typing import List, Dict, Any

class KnowledgeGraphBase(ABC):
    @abstractmethod
    def add_node(self, node: Node) -> None:
        pass
    
    @abstractmethod
    def get_related_nodes(self, node_uri: str, relation_type: str) -> List[Node]:
        pass
    
    @abstractmethod
    def get_related_nodes_batch(self, node_uris: List[str], relation_types: List[str]) -> Dict[str, List[Node]]:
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
    
    @abstractmethod
    def get_all_nodes_uri(self, repo_name: str = None) -> List[str]:
        pass
    
    @abstractmethod
    def delete_file_and_contents(self, file_uri: str):
        pass
    
    @abstractmethod
    def delete_outgoing_relations(self, node_uris: List[str]):
        pass

    @abstractmethod
    def get_all_nodes(self, repo_name: str = None) -> List[Node]:
        pass
    
    @abstractmethod
    def get_all_relations(self, repo_name: str = None) -> List[Relation]:
        pass
    
    @abstractmethod
    def query(self, cypher: str, params: Dict[str, Any] = None):
        pass