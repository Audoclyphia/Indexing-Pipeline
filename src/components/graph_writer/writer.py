from src.schemas.node import Node
from src.schemas.relation import Relation
from src.core.config import Settings
from typing import List

from src.schemas.entities.repository import Repository
from src.schemas.node import NodeKind
from src.schemas.entities.file import File

class Writer:
    def __init__(self, config: Settings, project_id: str):
        self.config = config
        self.knowledge_graph = self.config.get_knowledge_graph()
        self.repo_id = self.config.repository.identifier
        self.repository_uri = f"repo://{self.repo_id}"
        self.project_id = project_id

    def build_graph(self, nodes: List[Node], relations: List[Relation], dependencies_nodes: List[Node]):
        repository_node: Node = Node(uri=self.repository_uri, project_id=self.project_id, repo_id=self.repo_id, name=self.config.repository.name, kind=NodeKind("REPOSITORY"), file_path="/")
        self.knowledge_graph.build_graph(repository_node)
        
        self.add_dependencies(dependencies_nodes)
        
        self.add_nodes(nodes)
        self.add_relations(relations)
        
        
    def add_dependencies(self, dependencies: List[Node]):
        relations: List[Relation] = []
        for node in dependencies:
            relations.append(Relation(src=self.repository_uri, dst=node.uri, type="DEPENDS"))
            node.project_id = self.project_id
            self.knowledge_graph.add_node(node)
        self.add_relations(relations)
        
            
    def add_nodes(self, nodes: List[Node]):
        relations: List[Relation] = []
        for node in nodes:
            if node.kind in (NodeKind.MODULE, NodeKind.FILE):
                relations.append(Relation(src=self.repository_uri, dst=node.uri, type="CONTAINS"))
            node.project_id = self.project_id
            self.knowledge_graph.add_node(node)
            
        self.add_relations(relations)
            
    def add_relations(self, relation: List[Relation]):
        for rel in relation:
            self.knowledge_graph.add_relation(rel)
        
        
    def delete_nodes(self, nodes: List[Node]):
        for node in nodes:
            self.knowledge_graph.delete_node(node.uri)

    def delete_relations(self, relations: List[Relation]):
        for relation in relations:
            self.knowledge_graph.delete_relation(relation)
            
    def get_related_nodes(self, node_uri: str, relation: str = None):
        return self.knowledge_graph.get_related_nodes(node_uri, relation)
    
    def get_related_nodes_batch(self, nodes_uri: List[str], relation_types: List[str] = None):
        return self.knowledge_graph.get_related_nodes_batch(nodes_uri, relation_types)
    
    def get_subtree(self, root_uri: str):
        return self.knowledge_graph.get_subtree(root_uri)
    
    def get_subtree_batch(self, root_uris: List[str]):
        return self.knowledge_graph.get_subtree_batch(root_uris)
    
    def get_file_nodes(self, file_path: str):
        return self.knowledge_graph.get_file_nodes(file_path)
    
    def get_file_nodes_batch(self, file_paths: List[str]):
        return self.knowledge_graph.get_file_nodes_batch(file_paths)
    
    def get_all_nodes_uri(self): 
        return self.knowledge_graph.get_all_nodes_uri(self.config.repository.full_name)
    
    def delete_files(self, files: List[File]):
        """Delete file nodes and all their contained nodes."""
        for file in files:
            file_name = file.path.split("/")[-1]
            file_uri = f"{self.repository_uri}/{file.path}#FILE:{file_name}"
            self.knowledge_graph.delete_file_and_contents(file_uri)
    
    def delete_relations_with_nodes(self, nodes: List[Node]):
        """Delete all outgoing relations from the given nodes."""
        node_uris = [node.uri for node in nodes]
        self.knowledge_graph.delete_outgoing_relations(node_uris)
        
    def get_node_details(self, node_uri: str) -> Node:
        return self.knowledge_graph.get_node_details(node_uri)