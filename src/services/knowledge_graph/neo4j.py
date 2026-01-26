import os
from .base import KnowledgeGraphBase

from langchain_community.graphs import Neo4jGraph 
from neo4j import GraphDatabase

from src.schemas.node import Node
from src.schemas.relation import Relation
from typing import List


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
    
    def get_related_nodes(self, node_uri, relation_type):
        pass
    
    def add_relation(self, relation: Relation) -> List[Node]:
        pass
    
    def build_graph(self, repository_node: Node):
        pass
    
    def delete_node(self, node_uri: str):
        pass
    
    def delete_relation(self, relation: Relation):
        pass
    