from src.schemas.entities.task import DocumentationTask
from src.core.config import Settings

from src.services.llm.huggingface import HuggingFace
from src.services.knowledge_graph.neo4j import Neo4jKnowledgeGraph
from src.services.embedding.sentence_transformer import SentenceTransformerEmbedding
from src.schemas.entities.task import FileContent
from src.schemas.entities.file import File
from src.components.parser.factory import get_parser_for_language

from src.components.file_checker.checker import FileChecker

from src.components.parser.base import ParserResult
from src.components.parser.linker import Linker
from src.components.parser.validator import Validator

from src.schemas.node import Node, NodeKind, SemanticSummary
from src.schemas.relation import Relation

from typing import List
from src.components.semantic_engine.generator import SemanticEngine
from src.components.semantic_engine.batch_generator import BatchSemanticEngine
from src.components.graph_writer.writer import Writer

class Orchestrator:
    def __init__(self, task: DocumentationTask):
        self.settings = Settings()
        self.settings.repository = task.repository
        self.settings._embed_model = SentenceTransformerEmbedding()
        self.settings._llm_model = HuggingFace()
        self.settings._knowledge_graph = Neo4jKnowledgeGraph()
        
        self.task = task
        self.task_type = task.metadata.task_type
        self.added_files: List[File] = []
        self.modified_files: List[File] = []
        self.deleted_files: List[File] = []
        
        self.dependencies: List[Node] = []
        self.code_files: List[File] = []
        
        self.parser_results: List[ParserResult] = []
        
        self.nodes: List[Node] = []
        self.relations: List[Relation] = []
        self.clusters: List[Node] = []
        
    def run(self):
        print(f"Starting orchestration for task")
        # phase 1: file processing separate added, modified, deleted files
        self.seprate_files()
        print(f"Total files to process: ", len(self.added_files) + len(self.modified_files) + len(self.deleted_files))
                
        # phase 2: process code files separate dependency files and code files
        self.check_files(self.added_files)
        print(f"Total code files to parse: ", len(self.code_files))
        
        # phase 3: parsing code files
        self.parsing_code_files(self.code_files)
        print(f"Total nodes generated: ", len(self.nodes))

        # phase 4: generate semantic analysis for nodes
        self.semantic_generation()
        print(f"Semantic generation completed for nodes.")

        # phase 5: generate embeddings
        self.embedding_generation()
        print(f"Embedding generation completed for nodes.")

        # phase 6: generate clusters
        self.generate_clusters()
        print(f"Generated {len(self.clusters)} clusters.")

        # phase 7: store nodes and relations to knowledge graph
        self.kg_write()
        print(f"Knowledge graph write completed.")
        
        # print("Nodes :", self.nodes)
        # print("Relations :", self.relations)
        
    
    def seprate_files(self):
        # `file_contents` is a dict (path -> FileContent). iterate .items()
        for name, file in self.task.file_contents.items():
            self.added_files.append(File(path=file.path, content=file.content))
        return
        
    def check_files(self, files):
        checker = FileChecker(self.settings)
        for file in files:
            file_path = file.path
            if checker.is_irrelevent(file_path):
                continue
            if checker.is_dependency_file(file_path):
                file_name = file_path.split("/")[-1]
                file_uri = f"repo://{self.settings.repository.full_name}/{file.path}#DEPENDENCY:{file_name}"
                self.dependencies.append(Node(uri=file_uri, file_path=file.path, code_snippet=file.content, name=file_name, kind=NodeKind.FILE))
                continue
                
            lang = checker.get_file_language(file_path)
            
            self.code_files.append(File(path=file_path, content=file.content, language=lang))
            
        return

    def parsing_code_files(self, files):
        for file in files:
            parser = get_parser_for_language(file.language, self.settings)
            file_name = file.path.split("/")[-1]
            parser_result = parser.parse(file.path, file.content, file_name)
            self.parser_results.append(parser_result)
            self.nodes.extend(parser_result.nodes)
            self.relations.extend(parser_result.relations)
        linker = Linker()
        self.relations.extend(linker.link(self.parser_results))
        validator = Validator()
        self.nodes, self.relations, errors = validator.validate(self.nodes, self.relations)
        if errors:
            print("Validation errors found:")
            for error in errors:
                print(error)
                
        return
    
    
    def semantic_generation(self):
        semantic_engine = BatchSemanticEngine(self.settings)
        results = semantic_engine.generate_semantics(self.nodes)
        for node in self.nodes:
            if node.uri in results:
                node.summary = results[node.uri]
    
    def embedding_generation(self):
        """Generate embeddings for nodes with summaries"""
        embed_model = self.settings.get_embed_model()
        for node in self.nodes:
            # Generate text embedding from semantic summary
            if node.summary and node.summary.purpose:
                node.text_embedding = embed_model.encode(node.summary.purpose)
            
            # Generate code embedding from code snippet
            if node.code_snippet:
                node.code_embedding = embed_model.encode(node.code_snippet)
    
    def generate_clusters(self):
        from src.components.clustering.strategy import ClusteringStrategy
        strategy = ClusteringStrategy(self.settings)
        cluster_nodes, cluster_relations = strategy.process_clustering(self.nodes)
        self.clusters = cluster_nodes
        semantic_engine = SemanticEngine(self.settings)

        ### TODO: to be optimized later
        # results = semantic_engine.generate_semantics(self.clusters)
        # for node in self.clusters:
        #     if node.uri in results:
        #         node.summary = results[node.uri]
        
        self.nodes.extend(self.clusters)
        self.relations.extend(cluster_relations)
            
            
    def kg_write(self):
        kg_writer = Writer(self.settings)
        kg_writer.build_graph(self.nodes + self.clusters, self.relations, self.task.repository, self.dependencies)
        return