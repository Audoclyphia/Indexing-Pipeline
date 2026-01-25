from abc import ABC, abstractmethod
from src.schemas.node import Node

class KnowledgeGraphBase(ABC):
    @abstractmethod
    def add_node(self, node: Node) -> None:
        pass
