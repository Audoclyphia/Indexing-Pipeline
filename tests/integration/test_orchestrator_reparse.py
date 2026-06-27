"""
Integration tests for Orchestrator - reparse task.
"""
import pytest
from unittest.mock import MagicMock, Mock, patch

# Note: heavy external imports (neo4j, langchain_neo4j, pika, tree-sitter grammars)
# are mocked centrally in tests/integration/conftest.py before collection.

from src.pipeline.orchestrator import Orchestrator
from src.schemas.entities.task import DocumentationTask, FileContent
from src.schemas.node import Node, NodeKind, SemanticSummary
from tests.conftest import make_task, make_node


class TestOrchestratorReparse:
    """Orchestrator integration tests for reparse task."""

    @patch('src.pipeline.orchestrator.Settings')
    @patch('src.pipeline.orchestrator.FileChecker')
    @patch('src.pipeline.orchestrator.get_parser_for_language')
    def test_reparse_all_files_treated_as_modified(
        self, mock_parser_factory, mock_checker_class, mock_settings_class
    ):
        """Reparse task: all file_contents treated as MODIFIED."""
        # Setup mocks
        mock_kg = MagicMock()
        mock_settings = Mock()
        mock_settings.repository = Mock(identifier="test_repo_123")
        mock_settings.get_knowledge_graph = Mock(return_value=mock_kg)
        mock_settings.get_llm = Mock(return_value=MagicMock())
        mock_settings.get_embed_model = Mock(return_value=MagicMock())
        mock_settings.get_code_embed_model = Mock(return_value=MagicMock())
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
        new_node = Mock(
            uri="repo://test_repo_123/file1.py#FUNCTION:func1",
            name="func1",
            kind=NodeKind.FUNCTION,
            code_snippet="def func1(): pass"
        )
        mock_parser.parse = Mock(return_value=ParserResult(
            nodes=[new_node],
            relations=[],
            unclear_relations=[]
        ))
        mock_parser_factory.return_value = mock_parser
        
        # Mock KG
        mock_kg.get_file_nodes_batch = Mock(return_value={"file1.py": []})
        
        task = make_task(
            task_type="reparse",
            file_contents={
                "file1.py": FileContent(path="file1.py", content="def func1(): pass"),
                "file2.py": FileContent(path="file2.py", content="def func2(): pass"),
            },
            file_changes=[]
        )
        
        orchestrator = Orchestrator(task)
        orchestrator.reparse()
        
        # All files should be treated as modified
        assert len(orchestrator.modified_files) == 2
        file_paths = [f.path for f in orchestrator.modified_files]
        assert "file1.py" in file_paths
        assert "file2.py" in file_paths
        
        for file in orchestrator.modified_files:
            assert file.status == "MODIFIED"

    @patch('src.pipeline.orchestrator.Settings')
    @patch('src.pipeline.orchestrator.FileChecker')
    @patch('src.pipeline.orchestrator.get_parser_for_language')
    def test_reparse_preserves_existing_fields(
        self, mock_parser_factory, mock_checker_class, mock_settings_class
    ):
        """Reparse: existing summary, text_embedding, centroid, metadata preserved from KG."""
        # Setup mocks
        mock_kg = MagicMock()
        mock_settings = Mock()
        mock_settings.repository = Mock(identifier="test_repo_123")
        mock_settings.get_knowledge_graph = Mock(return_value=mock_kg)
        mock_settings.get_llm = Mock(return_value=MagicMock())
        mock_settings.get_embed_model = Mock(return_value=MagicMock())
        mock_settings.get_code_embed_model = Mock(return_value=MagicMock())
        mock_settings_class.return_value = mock_settings
        
        # Mock FileChecker
        mock_checker = Mock()
        mock_checker.is_irrelevent = Mock(return_value=False)
        mock_checker.is_dependency_file = Mock(return_value=False)
        mock_checker.get_file_language = Mock(return_value="python")
        mock_checker_class.return_value = mock_checker
        
        # Create existing node with metadata
        existing_summary = SemanticSummary(
            purpose="Original purpose",
            feature_domain="Original domain",
        )
        
        existing_node = make_node(
            "repo://test_repo_123/file.py#FUNCTION:func",
            NodeKind.FUNCTION,
            name="func",
            code_hash="old_hash",
            summary=existing_summary,
            text_embedding=[0.1, 0.2, 0.3],
            metadata={"original_key": "original_value"}
        )
        existing_node.centroid = [0.5, 0.6]
        
        # Mock parser to return node with new code
        from src.components.parser.base import ParserResult
        mock_parser = Mock()
        new_node = Mock(
            uri="repo://test_repo_123/file.py#FUNCTION:func",
            name="func",
            kind=NodeKind.FUNCTION,
            code_snippet="def func(): return 'new code'",
            code_hash="new_hash",
            summary=None,
            text_embedding=None,
            centroid=None,
            metadata={}
        )
        mock_parser.parse = Mock(return_value=ParserResult(
            nodes=[new_node],
            relations=[],
            unclear_relations=[]
        ))
        mock_parser_factory.return_value = mock_parser
        
        # Mock KG to return existing node
        mock_kg.get_file_nodes_batch = Mock(return_value={
            "file.py": [existing_node]
        })
        
        task = make_task(
            task_type="reparse",
            file_contents={
                "file.py": FileContent(path="file.py", content="def func(): return 'new code'"),
            },
            file_changes=[]
        )
        
        orchestrator = Orchestrator(task)
        orchestrator.reparse()
        
        # Verify that existing fields were preserved
        assert len(orchestrator.nodes) > 0
        reparsed_node = orchestrator.nodes[0]
        
        # Summary should be preserved
        assert reparsed_node.summary == existing_summary
        
        # Embedding should be preserved
        assert reparsed_node.text_embedding == [0.1, 0.2, 0.3]
        
        # Centroid should be preserved
        assert reparsed_node.centroid == [0.5, 0.6]
        
        # Metadata should be preserved
        assert reparsed_node.metadata.get("original_key") == "original_value"

    @patch('src.pipeline.orchestrator.Settings')
    @patch('src.pipeline.orchestrator.FileChecker')
    @patch('src.pipeline.orchestrator.get_parser_for_language')
    def test_reparse_updates_code_snippet_and_hash(
        self, mock_parser_factory, mock_checker_class, mock_settings_class
    ):
        """Reparse: code_snippet and code_hash are refreshed."""
        # Setup mocks
        mock_kg = MagicMock()
        mock_settings = Mock()
        mock_settings.repository = Mock(identifier="test_repo_123")
        mock_settings.get_knowledge_graph = Mock(return_value=mock_kg)
        mock_settings.get_llm = Mock(return_value=MagicMock())
        mock_settings.get_embed_model = Mock(return_value=MagicMock())
        mock_settings.get_code_embed_model = Mock(return_value=MagicMock())
        mock_settings_class.return_value = mock_settings
        
        # Mock FileChecker
        mock_checker = Mock()
        mock_checker.is_irrelevent = Mock(return_value=False)
        mock_checker.is_dependency_file = Mock(return_value=False)
        mock_checker.get_file_language = Mock(return_value="python")
        mock_checker_class.return_value = mock_checker
        
        # Existing node with old code
        existing_node = make_node(
            "repo://test_repo_123/file.py#FUNCTION:func",
            NodeKind.FUNCTION,
            name="func",
            code_snippet="def func(): return 'old'",
            code_hash="old_hash"
        )
        
        # New node with updated code
        from src.components.parser.base import ParserResult
        mock_parser = Mock()
        new_node = make_node(
            "repo://test_repo_123/file.py#FUNCTION:func",
            NodeKind.FUNCTION,
            name="func",
            code_snippet="def func(): return 'new'",
            code_hash="new_hash"
        )
        mock_parser.parse = Mock(return_value=ParserResult(
            nodes=[new_node],
            relations=[],
            unclear_relations=[]
        ))
        mock_parser_factory.return_value = mock_parser
        
        # Mock KG
        mock_kg.get_file_nodes_batch = Mock(return_value={
            "file.py": [existing_node]
        })
        
        task = make_task(
            task_type="reparse",
            file_contents={
                "file.py": FileContent(path="file.py", content="def func(): return 'new'"),
            },
            file_changes=[]
        )
        
        orchestrator = Orchestrator(task)
        orchestrator.reparse()
        
        # Verify code was updated
        assert len(orchestrator.nodes) > 0
        reparsed_node = orchestrator.nodes[0]
        assert "new" in reparsed_node.code_snippet
        assert reparsed_node.code_hash == "new_hash"

    @patch('src.pipeline.orchestrator.Settings')
    @patch('src.pipeline.orchestrator.FileChecker')
    @patch('src.pipeline.orchestrator.get_parser_for_language')
    @patch('src.pipeline.orchestrator.Writer')
    def test_reparse_calls_add_nodes_once(
        self, mock_writer_class, mock_parser_factory, mock_checker_class, mock_settings_class
    ):
        """Reparse: add_nodes() called once with merged list."""
        # Setup mocks
        mock_kg = MagicMock()
        mock_settings = Mock()
        mock_settings.repository = Mock(identifier="test_repo_123")
        mock_settings.get_knowledge_graph = Mock(return_value=mock_kg)
        mock_settings.get_llm = Mock(return_value=MagicMock())
        mock_settings.get_embed_model = Mock(return_value=MagicMock())
        mock_settings.get_code_embed_model = Mock(return_value=MagicMock())
        mock_settings_class.return_value = mock_settings
        
        # Mock FileChecker
        mock_checker = Mock()
        mock_checker.is_irrelevent = Mock(return_value=False)
        mock_checker.is_dependency_file = Mock(return_value=False)
        mock_checker.get_file_language = Mock(return_value="python")
        mock_checker_class.return_value = mock_checker
        
        # Mock Writer (kg_writer)
        mock_writer = MagicMock()
        mock_writer_class.return_value = mock_writer
        
        # Mock parser
        from src.components.parser.base import ParserResult
        mock_parser = Mock()
        mock_node = Mock(
            uri="repo://test_repo_123/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            code_snippet="def func(): pass"
        )
        mock_node.name = "func"
        mock_parser.parse = Mock(return_value=ParserResult(
            nodes=[mock_node],
            relations=[],
            unclear_relations=[]
        ))
        mock_parser_factory.return_value = mock_parser
        
        # Mock KG
        mock_kg.get_file_nodes_batch = Mock(return_value={"file.py": []})
        
        task = make_task(
            task_type="reparse",
            file_contents={
                "file.py": FileContent(path="file.py", content="def func(): pass"),
            },
            file_changes=[]
        )
        
        orchestrator = Orchestrator(task)
        orchestrator.reparse()
        
        # Verify add_nodes was called once
        orchestrator.kg_writer.add_nodes.assert_called_once()
        call_args = orchestrator.kg_writer.add_nodes.call_args[0][0]
        assert len(call_args) > 0, "Should pass nodes to add_nodes"

    @patch('src.pipeline.orchestrator.Settings')
    @patch('src.pipeline.orchestrator.FileChecker')
    def test_reparse_ignores_irrelevant_files(
        self, mock_checker_class, mock_settings_class
    ):
        """Reparse: irrelevant files are skipped during check_files."""
        # Setup mocks
        mock_kg = MagicMock()
        mock_settings = Mock()
        mock_settings.repository = Mock(identifier="test_repo_123")
        mock_settings.get_knowledge_graph = Mock(return_value=mock_kg)
        mock_settings.get_llm = Mock(return_value=MagicMock())
        mock_settings.get_embed_model = Mock(return_value=MagicMock())
        mock_settings.get_code_embed_model = Mock(return_value=MagicMock())
        mock_settings_class.return_value = mock_settings
        
        # Mock FileChecker to mark some files as irrelevant
        mock_checker = Mock()
        mock_checker.is_irrelevent = Mock(side_effect=lambda path: path.endswith('.md'))
        mock_checker.is_dependency_file = Mock(return_value=False)
        mock_checker.get_file_language = Mock(side_effect=lambda path: 
            "python" if path.endswith('.py') else None
        )
        mock_checker_class.return_value = mock_checker
        
        # Mock KG
        mock_kg.get_file_nodes_batch = Mock(return_value={})
        
        task = make_task(
            task_type="reparse",
            file_contents={
                "code.py": FileContent(path="code.py", content="def func(): pass"),
                "README.md": FileContent(path="README.md", content="# Project"),
            },
            file_changes=[]
        )
        
        orchestrator = Orchestrator(task)
        
        # Run reparse which internally calls check_files
        with patch('src.pipeline.orchestrator.get_parser_for_language') as mock_parser_factory:
            from src.components.parser.base import ParserResult
            mock_parser = Mock()
            mock_parser.parse = Mock(return_value=ParserResult(nodes=[], relations=[], unclear_relations=[]))
            mock_parser_factory.return_value = mock_parser
            
            orchestrator.reparse()
        
        # Only code.py should be in code_files
        assert len(orchestrator.code_files) == 1
        assert orchestrator.code_files[0].path == "code.py"
