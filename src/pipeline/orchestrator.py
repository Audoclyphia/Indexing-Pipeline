from src.core.config import Settings
from typing import List, Dict
import logging

from src.services.knowledge_graph.neo4j import Neo4jKnowledgeGraph
from src.services.embedding.sentence_transformer import SentenceTransformerEmbedding

from src.schemas.entities.task import DocumentationTask
from src.schemas.entities.task import FileContent
from src.schemas.entities.file import File
from src.schemas.node import Node, NodeKind, SemanticSummary
from src.schemas.relation import Relation, UnClearRelation

from src.components.parser.factory import get_parser_for_language

from src.components.file_checker.checker import FileChecker

from src.components.parser.base import ParserResult
from src.components.diff_analysis.diff_analysis import DiffAnalysis
from src.components.parser.linker import Linker
from src.components.parser.validator import Validator
from src.components.embedder.embedder import Embedder

from src.components.semantic_engine.generator import SemanticEngine
from src.components.semantic_engine.batch_generator import BatchSemanticEngine
from src.components.semantic_engine.smart_batch_generator import SmartBatchSemanticEngine
from src.components.semantic_engine.topological_semantic_generator import TopologicalSemanticGenerator
from src.components.graph_writer.writer import Writer

from src.components.clustering.strategy import ClusteringStrategy
from src.components.community_detection.updater import CommunityDetectionStrategy

from src.components.cross_repo_linker.cross_repo_linker import CrossRepoLinker

# Observability
# from src.core.observability import benchmark, collector, node_count, cluster_count
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class Orchestrator:
    def __init__(self, task: DocumentationTask):
        self.settings = Settings()
        self.settings.repository = task.repository
        self.project_id = task.project_id
        self.repo_id = self.settings.repository.identifier
        
        print(f"Initialized Orchestrator with repo_id: {self.repo_id} and project_id: {self.project_id}")

        self.checker = FileChecker(self.settings)
        self.kg_writer = Writer(self.settings, self.project_id)
        self.embedder = Embedder(self.settings)
        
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
        
        self.added_nodes: List[str] = []
        self.modified_nodes: List[Node] = []
        self.deleted_nodes: List[Node] = []
        
    def run(self):
        logger.info(f"🚀 Starting orchestration for task.")
        if self.task_type == "reparse":
            self.reparse()
            return
        self.timer = time.time()
        # phase 1: file processing separate added, modified, deleted files
        self.seprate_files()
        logger.info(f"Total files to process:  {len(self.added_files) + len(self.modified_files) + len(self.deleted_files)}")
                
        # phase 2: process code files separate dependency files and code files
        logger.info(f"Checking files for dependencies and code files..")
        self.check_files()
        logger.info(f"Total dependency files: {len(self.dependencies)}")
        logger.info(f"Total code files to parse: {len(self.code_files)}")
        
        # phase 3: parsing code files
        logger.info(f"Parsing..")
        self.parsing_code_files()
        logger.info(f"Total nodes generated: {len(self.nodes)}")
        logger.info(f"Total relations generated: {len(self.relations)}")

        # phase 4: generate semantic analysis for nodes
        logger.info(f"Generating semantic analysis..")
        self.semantic_generation()
        logger.info(f"Semantic generation completed for nodes.")

        # phase 5: generate embeddings
        logger.info(f"Generating embeddings..")
        self.embedding_generation()
        logger.info(f"Embedding generation completed for nodes.")


        # phase 6: store nodes and relations to knowledge graph
        logger.info(f"Writing to knowledge graph..")
        self.kg_write()
        logger.info(f"Knowledge graph write completed.")

        # phase 7: link related nodes across repositories in the same project
        logger.info("Linking repositories across project..")
        self.link_repos()
        logger.info("Cross-repository linking completed.")
        
        # phase 8: generate clusters
        logger.info(f"Generating clusters..")
        # self.generate_clusters()
        self.generate_communities()
        logger.info(f"Generated {len(self.clusters)} clusters.")

        # phase 9: flush LLM token stats for the entire task
        self._flush_llm_stats()
    
    def _flush_llm_stats(self):
        """Flush accumulated LLM token stats to log file."""
        llm = self.settings.get_llm()
        if hasattr(llm, 'flush_stats'):
            stats = llm.flush_stats(files=len(self.code_files), nodes=len(self.nodes), relations=len(self.relations), total_time = time.time() - self.timer)
            if stats.get("call_count", 0) > 0:
                logger.info(f"LLM Stats - Calls: {stats['call_count']}, Total Tokens: {stats['total_tokens']}, Total Latency: {stats['latency_ms']}ms")
        
        
    
    def seprate_files(self):
        file_status: Dict[str, str] = {} # path -> status
        for file in self.task.file_changes:
            file_status[file.filename] = file.status
            if file.status == "DELETED":
                self.deleted_files.append(File(path=file.filename, content="", status="DELETED"))
        
        self.get_deleted_nodes()        
        
        for _, file in self.task.file_contents.items():
            if self.task_type == "initialize":
                self.added_files.append(File(path=file.path, content=file.content, status="ADDED"))
                continue
            status = file_status[file.path]
            if status == "ADDED" or status == "RENAMED":
                self.added_files.append(File(path=file.path, content=file.content, status="ADDED"))
            elif status == "MODIFIED":
                self.modified_files.append(File(path=file.path, content=file.content, status="MODIFIED"))
        return
    
    def get_deleted_nodes(self):
        file_paths = [
            file.path
            for file in self.deleted_files
        ]
        deleted_map: Dict[str, List[Node]] = self.kg_writer.get_file_nodes_batch(file_paths)
        for _, nodes in deleted_map.items():
            self.deleted_nodes.extend(nodes)
        
    def check_files(self):
        files = self.added_files + self.modified_files
        for file in files:
            file_path = file.path
            if self.checker.is_irrelevent(file_path):
                continue
            if self.checker.is_dependency_file(file_path):
                file_name = file_path.split("/")[-1]
                file_uri = f"repo://{self.repo_id}/{file.path}#FILE:{file_name}"
                self.dependencies.append(Node(uri=file_uri, repo_id=self.repo_id, file_path=file.path, code_snippet=file.content, name=file_name, kind=NodeKind.FILE))
                self.added_nodes.append(file_uri)
                continue
                
            lang = self.checker.get_file_language(file_path)
            if not lang:
                continue
            file.language = lang
            
            self.code_files.append(file)
            
        return

    # @benchmark("parsing_code_files")
    def parsing_code_files(self):
        start_time = time.time()

        modified_files_nodes: Dict[str, List[Node]] = {} # file_path -> Nodes
        modified_files_paths: List[str] = []
        unclear_relations: List[UnClearRelation] = []
        for file in self.code_files:
            parser = get_parser_for_language(file.language, self.settings)
            file_name = file.path.split("/")[-1]
            parser_result = parser.parse(file.path, file.content, file_name)
            self.relations.extend(parser_result.relations)
            unclear_relations.extend(parser_result.unclear_relations)
            if file.status == "MODIFIED":
                modified_files_nodes[file.path] = parser_result.nodes
                modified_files_paths.append(file.path)
                continue
            self.nodes.extend(parser_result.nodes)
        
        for node in self.nodes:
            self.added_nodes.append(node.uri)
            
        related_nodes = self.kg_writer.get_file_nodes_batch(modified_files_paths)
        
        diff_analyzer = DiffAnalysis(self.settings)
        
        added_nodes, modified_nodes, deleted_nodes = diff_analyzer.check_diff(modified_files_paths, modified_files_nodes, related_nodes)
        self.nodes.extend(added_nodes)
        self.nodes.extend(modified_nodes)
        
        for node in added_nodes:
            self.added_nodes.append(node.uri)
            
        for node in modified_nodes:
            self.modified_nodes.append(self.kg_writer.get_node_details(node.uri))
            
        self.deleted_nodes.extend(deleted_nodes)
        
        URIs = self.kg_writer.get_all_nodes_uri()
        linker = Linker()
        self.relations.extend(linker.link(self.nodes, unclear_relations, URIs))
        validator = Validator()
        self.nodes, self.relations, errors = validator.validate(self.nodes, self.relations, URIs)
        if errors:
            logger.error("Validation errors found:")
            for error in errors:
                logger.error(error)

        # Record metrics
        # node_count.add(len(self.nodes), {"type": "parsed"})
        # collector.record("parsing", time.time() - start_time, {
        #     "files_count": len(self.code_files),
        #     "nodes_generated": len(self.nodes)
        # })       
        return
    
    # @benchmark("semantic_generation")
    def semantic_generation(self):
        start_time = time.time()

        # Collect existing semantics from related nodes in KG
        existing_semantics: Dict[str, SemanticSummary] = {}
        
        node_uris = [node.uri for node in self.nodes]
        node_uri_set = set(node_uris)
        related_nodes_map = self.kg_writer.get_related_nodes_batch(
            node_uris, ["USES", "INHERITS", "IMPLEMENTS"]
        )
        
        # Flatten and dedupe related nodes, extract their existing semantics
        for _, related_nodes in related_nodes_map.items():
            for related_node in related_nodes:
                if (
                    related_node.summary
                    and related_node.uri not in node_uri_set
                    and related_node.uri not in existing_semantics
                ):
                    existing_semantics[related_node.uri] = related_node.summary
        
        semantic_engine = TopologicalSemanticGenerator(self.settings, self.relations, existing_semantics)
        results = semantic_engine.generate_semantics(self.nodes)
        for node in self.nodes:
            if node.uri in results:
                node.summary = results[node.uri]
        
        # collector.record("semantic_generation", time.time() - start_time, {
        #     "nodes_count": len(self.nodes),
        #     "engine_type": "SmartBatchSemanticEngine"
        # })
    
    def embedding_generation(self):
        """Generate embeddings for nodes with summaries"""
        for node in self.nodes:
            # Generate text embedding from semantic summary
            if node.summary and node.summary.purpose:
                node.text_embedding = self.embedder.embed(node)
    
    # @benchmark("clustering")
    def generate_clusters(self):
        start_time = time.time()
        strategy = ClusteringStrategy(self.settings)
        cluster_nodes, cluster_relations = strategy.process_clustering(self.nodes)

        # cluster_count.add(len(cluster_nodes), {"strategy": "adaptive"})
        # collector.record("clustering", time.time() - start_time, {
        #     "input_nodes": len(self.nodes),
        #     "clusters_created": len(cluster_nodes),
        #     "strategy": "adaptive"
        # })
        
        self.clusters = cluster_nodes
        
        self.nodes.extend(self.clusters)
        self.relations.extend(cluster_relations)
        for node in self.clusters:
            self.relations.append(Relation(
                src=self.kg_writer.repository_uri,
                dst=node.uri,
                type="CONTAINS"
            ))

    def generate_communities(self):
        strategy = CommunityDetectionStrategy(self.settings)
        self.clusters, cluster_relations = strategy.process_communities(
            self.nodes, self.relations
        )
        for node in self.clusters:
            node.text_embedding = self.embedder.embed_text(node)
        self.kg_writer.add_nodes(self.clusters)
        self.kg_writer.add_relations(cluster_relations)
            
            
    def kg_write(self):
        if self.task_type == "initialize":
            self.kg_writer.build_graph(self.nodes, self.relations, self.dependencies)
        elif self.task_type == "update":
            self.kg_writer.delete_files(self.deleted_files)
            self.kg_writer.delete_relations_with_nodes(self.modified_nodes + self.deleted_nodes)
            # add_node already uses MERGE, so it will update existing nodes
            self.kg_writer.add_dependencies(self.dependencies)
            self.kg_writer.add_nodes(self.nodes)
            self.kg_writer.add_relations(self.relations)
        
        return
    
    def link_repos(self): 
        repo_ids = self.kg_writer.knowledge_graph.get_all_repo_ids(self.task.project_id)
        if len(repo_ids) < 2:
            logger.info("Cross-repo linking skipped: fewer than 2 repositories in project.")
            return

        cross_repo_linker = CrossRepoLinker(self.settings, repo_ids)
        cros_relations = cross_repo_linker.repo_linking(self.repo_id)
        if cros_relations:
            self.kg_writer.add_relations(cros_relations)
        
        return
    
    def reparse(self):
        logger.info("🔁 Starting reparse task.")
        for _, file in self.task.file_contents.items():
            self.modified_files.append(File(path=file.path, content=file.content, status="MODIFIED"))

        self.check_files()
        logger.info(f"Total code files to reparse: {len(self.code_files)}")

        for file in self.code_files:
            parser = get_parser_for_language(file.language, self.settings)
            file_name = file.path.split("/")[-1]
            parser_result = parser.parse(file.path, file.content, file_name)
            self.nodes.extend(parser_result.nodes)

        # Preserve existing node fields; only code_snippet/code_hash are refreshed.
        file_paths = [file.path for file in self.code_files]
        existing_nodes_by_file = self.kg_writer.get_file_nodes_batch(file_paths)
        existing_nodes_by_uri = {
            node.uri: node
            for nodes in existing_nodes_by_file.values()
            for node in nodes
        }
        for node in self.nodes:
            existing = existing_nodes_by_uri.get(node.uri)
            if existing:
                node.summary = existing.summary
                node.text_embedding = existing.text_embedding
                node.centroid = existing.centroid
                node.metadata = existing.metadata

        self.kg_writer.add_nodes(self.nodes)

        logger.info("Reparse task completed.")
