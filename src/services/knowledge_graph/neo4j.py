import os
from .base import KnowledgeGraphBase

from langchain_community.graphs import Neo4jGraph 

from src.schemas.node import Node


class Neo4jKnowledgeGraph(KnowledgeGraphBase):
    def __init__(self, uri: str = None, username: str = None, password: str = None, database: str = None):
        self.uri = uri or os.getenv("NEO4J_URI")
        self.username = username or os.getenv("NEO4J_USERNAME")
        self.password = password or os.getenv("NEO4J_PASSWORD")
        self.database = database or os.getenv("NEO4J_DATABASE")
        
        if not all([self.uri, self.username, self.password, self.database]):
            raise ValueError("Neo4j requires uri, username, password, and database to be set.")
        
        self.kg = Neo4jGraph(url=self.uri, username=self.username, password=self.password, database=self.database)

    def add_node(self, node: Node) -> None:
        pass