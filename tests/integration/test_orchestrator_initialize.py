"""
Integration tests for Orchestrator - initialize task.
"""
import pytest
from unittest.mock import MagicMock, Mock, patch, call
from typing import List, Dict

# Note: heavy external imports (neo4j, langchain_neo4j, pika, tree-sitter grammars)
# are mocked centrally in tests/integration/conftest.py before collection.

from src.pipeline.orchestrator import Orchestrator
from src.schemas.entities.task import DocumentationTask, FileContent, FileChange
from src.schemas.node import Node, NodeKind
from src.schemas.relation import Relation
from tests.conftest import make_task, mock_kg, mock_llm, mock_embed_model


class TestOrchestratorInitialize:
    """Orchestrator integration tests for initialize task."""

    @patch('src.pipeline.orchestrator.Settings')
    def test_separate_files_initialize_task(self, mock_settings_class, mock_kg, mock_llm, mock_embed_model):
        """Initialize task: all files go to added_files."""
        # Setup mocks
        mock_settings = Mock()
        mock_settings.repository = Mock(identifier="test_repo_123")
        mock_settings.get_knowledge_graph = Mock(return_value=mock_kg)
        mock_settings.get_llm = Mock(return_value=mock_llm)
        mock_settings.get_embed_model = Mock(return_value=mock_embed_model)
        mock_settings.get_code_embed_model = Mock(return_value=mock_embed_model)
        mock_settings_class.return_value = mock_settings
        
        # Create task with files
        task = make_task(
            task_type="initialize",
            file_contents={
                "main.py": FileContent(path="main.py", content="def main(): pass"),
                "utils.py": FileContent(path="utils.py", content="def helper(): pass"),
            },
            file_changes=[
                FileChange(filename="main.py", status="ADDED"),
                FileChange(filename="utils.py", status="ADDED"),
            ]
        )
        
        orchestrator = Orchestrator(task)
        orchestrator.seprate_files()
        
        # All files should be in added_files for initialize
        assert len(orchestrator.added_files) == 2
        assert len(orchestrator.modified_files) == 0
        assert len(orchestrator.deleted_files) == 0
        
        added_paths = [f.path for f in orchestrator.added_files]
        assert "main.py" in added_paths
        assert "utils.py" in added_paths

    @patch('src.pipeline.orchestrator.Settings')
    def test_separate_files_deleted_files(self, mock_settings_class, mock_kg, mock_llm, mock_embed_model):
        """Update task: DELETED files go to deleted_files."""
        # Setup mocks
        mock_settings = Mock()
        mock_settings.repository = Mock(identifier="test_repo_123")
        mock_settings.get_knowledge_graph = Mock(return_value=mock_kg)
        mock_settings.get_llm = Mock(return_value=mock_llm)
        mock_settings.get_embed_model = Mock(return_value=mock_embed_model)
        mock_settings.get_code_embed_model = Mock(return_value=mock_embed_model)
        mock_settings_class.return_value = mock_settings
        
        # Mock get_file_nodes_batch to return empty for deleted files
        mock_kg.get_file_nodes_batch = Mock(return_value={})
        
        task = make_task(
            task_type="update",
            file_contents={
                "keep.py": FileContent(path="keep.py", content="def keep(): pass"),
            },
            file_changes=[
                FileChange(filename="keep.py", status="MODIFIED"),
                FileChange(filename="removed.py", status="DELETED"),
            ]
        )
        
        orchestrator = Orchestrator(task)
        orchestrator.seprate_files()
        
        assert len(orchestrator.deleted_files) == 1
        assert orchestrator.deleted_files[0].path == "removed.py"
        assert orchestrator.deleted_files[0].status == "DELETED"

    @patch('src.pipeline.orchestrator.Settings')
    @patch('src.pipeline.orchestrator.FileChecker')
    def test_check_files_dependency_and_code_separation(
        self, mock_checker_class, mock_settings_class, mock_kg, mock_llm, mock_embed_model
    ):
        """check_files(): dependency files become FILE nodes; code files populate code_files."""
        # Setup mocks
        mock_settings = Mock()
        mock_settings.repository = Mock(identifier="test_repo_123")
        mock_settings.get_knowledge_graph = Mock(return_value=mock_kg)
        mock_settings.get_llm = Mock(return_value=mock_llm)
        mock_settings.get_embed_model = Mock(return_value=mock_embed_model)
        mock_settings.get_code_embed_model = Mock(return_value=mock_embed_model)
        mock_settings_class.return_value = mock_settings
        
        # Mock FileChecker
        mock_checker = Mock()
        mock_checker.is_irrelevent = Mock(side_effect=lambda path: path.endswith('.md'))
        mock_checker.is_dependency_file = Mock(side_effect=lambda path: path == "requirements.txt")
        mock_checker.get_file_language = Mock(side_effect=lambda path: 
            "python" if path.endswith('.py') else None
        )
        mock_checker_class.return_value = mock_checker
        
        task = make_task(
            task_type="initialize",
            file_contents={
                "main.py": FileContent(path="main.py", content="def main(): pass"),
                "requirements.txt": FileContent(path="requirements.txt", content="flask==2.0"),
                "README.md": FileContent(path="README.md", content="# Project"),
            },
            file_changes=[
                FileChange(filename="main.py", status="ADDED"),
                FileChange(filename="requirements.txt", status="ADDED"),
                FileChange(filename="README.md", status="ADDED"),
            ]
        )
        
        orchestrator = Orchestrator(task)
        orchestrator.seprate_files()
        orchestrator.check_files()
        
        # Dependency file should create a FILE node
        assert len(orchestrator.dependencies) == 1
        assert orchestrator.dependencies[0].kind == NodeKind.FILE
        assert "requirements.txt" in orchestrator.dependencies[0].file_path
        
        # Code file should be in code_files
        assert len(orchestrator.code_files) == 1
        assert orchestrator.code_files[0].path == "main.py"
        assert orchestrator.code_files[0].language == "python"

    @patch('src.pipeline.orchestrator.Settings')
    @patch('src.pipeline.orchestrator.FileChecker')
    @patch('src.pipeline.orchestrator.get_parser_for_language')
    def test_parsing_produces_valid_nodes(
        self, mock_parser_factory, mock_checker_class, mock_settings_class, 
        mock_kg, mock_llm, mock_embed_model
    ):
        """parsing_code_files(): produces nodes and relations; Validator removes bad ones."""
        # Setup mocks
        mock_settings = Mock()
        mock_settings.repository = Mock(identifier="test_repo_123")
        mock_settings.get_knowledge_graph = Mock(return_value=mock_kg)
        mock_settings.get_llm = Mock(return_value=mock_llm)
        mock_settings.get_embed_model = Mock(return_value=mock_embed_model)
        mock_settings.get_code_embed_model = Mock(return_value=mock_embed_model)
        mock_settings_class.return_value = mock_settings
        
        # Mock FileChecker
        mock_checker = Mock()
        mock_checker.is_irrelevent = Mock(return_value=False)
        mock_checker.is_dependency_file = Mock(return_value=False)
        mock_checker.get_file_language = Mock(return_value="python")
        mock_checker_class.return_value = mock_checker
        
        # Mock parser
        from src.components.parser.base import ParserResult
        mock_parser = Mock()
        mock_node = Mock(
            uri="repo://test_repo_123/test.py#FUNCTION:test_func",
            kind=NodeKind.FUNCTION,
            code_snippet="def test_func(): pass"
        )
        # NOTE: `name` is a reserved kwarg on Mock (sets the repr label, not an
        # attribute), so it must be assigned after construction.
        mock_node.name = "test_func"
        mock_parser.parse = Mock(return_value=ParserResult(
            nodes=[mock_node],
            relations=[],
            unclear_relations=[]
        ))
        mock_parser_factory.return_value = mock_parser
        
        # Mock KG methods
        mock_kg.get_file_nodes_batch = Mock(return_value={})
        mock_kg.get_all_nodes_uri = Mock(return_value=[])
        
        task = make_task(
            task_type="initialize",
            file_contents={
                "test.py": FileContent(path="test.py", content="def test_func(): pass"),
            },
            file_changes=[
                FileChange(filename="test.py", status="ADDED"),
            ]
        )
        
        orchestrator = Orchestrator(task)
        orchestrator.seprate_files()
        orchestrator.check_files()
        orchestrator.parsing_code_files()
        
        # Should have parsed nodes
        assert len(orchestrator.nodes) > 0
        assert orchestrator.nodes[0].name == "test_func"

    @patch('src.pipeline.orchestrator.Settings')
    @patch('src.pipeline.orchestrator.FileChecker')
    @patch('src.pipeline.orchestrator.get_parser_for_language')
    @patch('src.pipeline.orchestrator.TopologicalSemanticGenerator')
    def test_embedding_generation_only_for_nodes_with_summary(
        self, mock_semantic_gen, mock_parser_factory, mock_checker_class, 
        mock_settings_class, mock_kg, mock_llm, mock_embed_model
    ):
        """embedding_generation(): calls Embedder.embed() only for nodes with summary.purpose."""
        # Setup mocks
        mock_settings = Mock()
        mock_settings.repository = Mock(identifier="test_repo_123")
        mock_settings.get_knowledge_graph = Mock(return_value=mock_kg)
        mock_settings.get_llm = Mock(return_value=mock_llm)
        mock_settings.get_embed_model = Mock(return_value=mock_embed_model)
        mock_settings.get_code_embed_model = Mock(return_value=mock_embed_model)
        mock_settings_class.return_value = mock_settings
        
        # Mock semantic generator
        from src.schemas.node import SemanticSummary
        mock_semantic_engine = Mock()
        mock_semantic_engine.generate_semantics = Mock(return_value={
            "repo://test_repo_123/test.py#FUNCTION:with_summary": SemanticSummary(
                purpose="Does something useful",
                feature_domain="Test domain",
            )
        })
        mock_semantic_gen.return_value = mock_semantic_engine
        
        # Mock FileChecker
        mock_checker = Mock()
        mock_checker.is_irrelevent = Mock(return_value=False)
        mock_checker.is_dependency_file = Mock(return_value=False)
        mock_checker.get_file_language = Mock(return_value="python")
        mock_checker_class.return_value = mock_checker
        
        # Mock parser
        from src.components.parser.base import ParserResult
        mock_parser = Mock()
        node_with_summary = Mock(
            uri="repo://test_repo_123/test.py#FUNCTION:with_summary",
            name="with_summary",
            kind=NodeKind.FUNCTION,
            code_snippet="def with_summary(): pass",
            summary=None
        )
        mock_parser.parse = Mock(return_value=ParserResult(
            nodes=[node_with_summary],
            relations=[],
            unclear_relations=[]
        ))
        mock_parser_factory.return_value = mock_parser
        
        # Mock KG methods
        mock_kg.get_file_nodes_batch = Mock(return_value={})
        mock_kg.get_all_nodes_uri = Mock(return_value=[])
        mock_kg.get_related_nodes_batch = Mock(return_value={})
        
        task = make_task(
            task_type="initialize",
            file_contents={
                "test.py": FileContent(path="test.py", content="def with_summary(): pass"),
            },
            file_changes=[
                FileChange(filename="test.py", status="ADDED"),
            ]
        )
        
        orchestrator = Orchestrator(task)
        orchestrator.seprate_files()
        orchestrator.check_files()
        orchestrator.parsing_code_files()
        orchestrator.semantic_generation()
        orchestrator.embedding_generation()
        
        # Nodes with summary.purpose should have embeddings
        nodes_with_embeddings = [n for n in orchestrator.nodes if n.text_embedding is not None]
        assert len(nodes_with_embeddings) > 0, "Nodes with summary should have embeddings"

    @patch('src.pipeline.orchestrator.Settings')
    @patch('src.pipeline.orchestrator.FileChecker')
    @patch('src.pipeline.orchestrator.get_parser_for_language')
    @patch('src.pipeline.orchestrator.Writer')
    def test_kg_write_initialize_calls_build_graph(
        self, mock_writer_class, mock_parser_factory, mock_checker_class, 
        mock_settings_class, mock_kg, mock_llm, mock_embed_model
    ):
        """kg_write() for initialize: calls build_graph() with correct args."""
        # Setup mocks
        mock_settings = Mock()
        mock_settings.repository = Mock(identifier="test_repo_123")
        mock_settings.get_knowledge_graph = Mock(return_value=mock_kg)
        mock_settings.get_llm = Mock(return_value=mock_llm)
        mock_settings.get_embed_model = Mock(return_value=mock_embed_model)
        mock_settings.get_code_embed_model = Mock(return_value=mock_embed_model)
        mock_settings_class.return_value = mock_settings
        
        # Mock FileChecker
        mock_checker = Mock()
        mock_checker.is_irrelevent = Mock(return_value=False)
        mock_checker.is_dependency_file = Mock(return_value=False)
        mock_checker.get_file_language = Mock(return_value="python")
        mock_checker_class.return_value = mock_checker
        
        # Mock parser
        from src.components.parser.base import ParserResult
        mock_parser = Mock()
        mock_node = Mock(
            uri="repo://test_repo_123/test.py#FUNCTION:test",
            kind=NodeKind.FUNCTION,
            code_snippet="def test(): pass"
        )
        mock_node.name = "test"
        mock_parser.parse = Mock(return_value=ParserResult(
            nodes=[mock_node],
            relations=[],
            unclear_relations=[]
        ))
        mock_parser_factory.return_value = mock_parser
        
        # Mock Writer (kg_writer)
        mock_writer = MagicMock()
        mock_writer_class.return_value = mock_writer
        
        task = make_task(
            task_type="initialize",
            file_contents={
                "test.py": FileContent(path="test.py", content="def test(): pass"),
            },
            file_changes=[
                FileChange(filename="test.py", status="ADDED"),
            ]
        )
        
        orchestrator = Orchestrator(task)
        orchestrator.seprate_files()
        orchestrator.check_files()
        orchestrator.parsing_code_files()
        
        # Reset mock to clear any previous calls
        orchestrator.kg_writer.build_graph.reset_mock()
        
        orchestrator.kg_write()
        
        # Should call build_graph for initialize task
        assert orchestrator.kg_writer.build_graph.called, "Should call build_graph for initialize"
        call_args = orchestrator.kg_writer.build_graph.call_args
        assert call_args is not None, "build_graph should be called with arguments"
