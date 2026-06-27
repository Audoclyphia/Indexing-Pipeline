"""
Integration tests for Orchestrator - update task.
"""
import pytest
from unittest.mock import MagicMock, Mock, patch, call

# Note: heavy external imports (neo4j, langchain_neo4j, pika, tree-sitter grammars)
# are mocked centrally in tests/integration/conftest.py before collection.

from src.pipeline.orchestrator import Orchestrator
from src.schemas.entities.task import DocumentationTask, FileContent, FileChange
from src.schemas.node import Node, NodeKind, SemanticSummary
from tests.conftest import make_task, make_node


class TestOrchestratorUpdate:
    """Orchestrator integration tests for update task."""

    @patch('src.pipeline.orchestrator.Settings')
    @patch('src.pipeline.orchestrator.FileChecker')
    @patch('src.pipeline.orchestrator.get_parser_for_language')
    @patch('src.pipeline.orchestrator.Writer')
    def test_kg_write_update_calls_correct_methods(
        self, mock_writer_class, mock_parser_factory, mock_checker_class, mock_settings_class
    ):
        """kg_write() for update: calls delete_files, delete_relations_with_nodes, add_nodes, add_relations."""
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
        mock_writer.get_file_nodes_batch = Mock(return_value={})
        mock_writer.get_all_nodes_uri = Mock(return_value=[])
        mock_writer_class.return_value = mock_writer
        
        # Mock parser
        from src.components.parser.base import ParserResult
        mock_parser = Mock()
        mock_node = Mock(
            uri="repo://test_repo_123/test.py#FUNCTION:new_func",
            kind=NodeKind.FUNCTION,
            code_snippet="def new_func(): pass"
        )
        mock_node.name = "new_func"
        mock_parser.parse = Mock(return_value=ParserResult(
            nodes=[mock_node],
            relations=[],
            unclear_relations=[]
        ))
        mock_parser_factory.return_value = mock_parser
        
        task = make_task(
            task_type="update",
            file_contents={
                "test.py": FileContent(path="test.py", content="def new_func(): pass"),
            },
            file_changes=[
                FileChange(filename="test.py", status="ADDED"),
                FileChange(filename="deleted.py", status="DELETED"),
            ]
        )
        
        orchestrator = Orchestrator(task)
        orchestrator.seprate_files()
        orchestrator.check_files()
        orchestrator.parsing_code_files()
        orchestrator.kg_write()
        
        # Verify the correct methods were called
        assert orchestrator.kg_writer.delete_files.called, "Should call delete_files"
        assert orchestrator.kg_writer.delete_relations_with_nodes.called, "Should call delete_relations_with_nodes"
        assert orchestrator.kg_writer.add_nodes.called, "Should call add_nodes"
        assert orchestrator.kg_writer.add_relations.called, "Should call add_relations"

    @patch('src.pipeline.orchestrator.Settings')
    @patch('src.pipeline.orchestrator.Writer')
    def test_get_deleted_nodes_delegates_to_kg_writer(self, mock_writer_class, mock_settings_class):
        """get_deleted_nodes() delegates to kg_writer.get_file_nodes_batch."""
        # Setup mocks
        mock_kg = MagicMock()
        mock_settings = Mock()
        mock_settings.repository = Mock(identifier="test_repo_123")
        mock_settings.get_knowledge_graph = Mock(return_value=mock_kg)
        mock_settings.get_llm = Mock(return_value=MagicMock())
        mock_settings.get_embed_model = Mock(return_value=MagicMock())
        mock_settings.get_code_embed_model = Mock(return_value=MagicMock())
        mock_settings_class.return_value = mock_settings
        
        deleted_node = make_node(
            "repo://test_repo_123/deleted.py#CLASS:OldClass",
            NodeKind.CLASS,
            name="OldClass"
        )
        
        # Mock Writer (kg_writer)
        mock_writer = MagicMock()
        mock_writer.get_file_nodes_batch = Mock(return_value={
            "deleted.py": [deleted_node]
        })
        mock_writer_class.return_value = mock_writer
        
        task = make_task(
            task_type="update",
            file_contents={},
            file_changes=[
                FileChange(filename="deleted.py", status="DELETED"),
            ]
        )
        
        orchestrator = Orchestrator(task)
        orchestrator.seprate_files()
        
        # Verify get_file_nodes_batch was called with deleted file paths
        orchestrator.kg_writer.get_file_nodes_batch.assert_called_once()
        call_args = orchestrator.kg_writer.get_file_nodes_batch.call_args[0][0]
        assert "deleted.py" in call_args
        
        # Verify deleted nodes were populated
        assert len(orchestrator.deleted_nodes) == 1
        assert orchestrator.deleted_nodes[0].name == "OldClass"

    @patch('src.pipeline.orchestrator.Settings')
    @patch('src.pipeline.orchestrator.FileChecker')
    @patch('src.pipeline.orchestrator.get_parser_for_language')
    @patch('src.pipeline.orchestrator.DiffAnalysis')
    def test_modified_file_flow_with_diff_analysis(
        self, mock_diff_class, mock_parser_factory, mock_checker_class, mock_settings_class
    ):
        """Modified file: old nodes fetched from KG, DiffAnalysis runs, modified_nodes populated."""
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
        
        # Create old and new nodes
        old_node = make_node(
            "repo://test_repo_123/modified.py#FUNCTION:old_func",
            NodeKind.FUNCTION,
            name="old_func",
            code_hash="old_hash"
        )
        
        modified_node = make_node(
            "repo://test_repo_123/modified.py#FUNCTION:old_func",
            NodeKind.FUNCTION,
            name="old_func",
            code_hash="new_hash"
        )
        
        new_node = make_node(
            "repo://test_repo_123/modified.py#FUNCTION:new_func",
            NodeKind.FUNCTION,
            name="new_func"
        )
        
        # Mock parser
        from src.components.parser.base import ParserResult
        mock_parser = Mock()
        mock_parser.parse = Mock(return_value=ParserResult(
            nodes=[modified_node, new_node],
            relations=[],
            unclear_relations=[]
        ))
        mock_parser_factory.return_value = mock_parser
        
        # Mock KG to return old nodes
        mock_kg.get_file_nodes_batch = Mock(return_value={
            "modified.py": [old_node]
        })
        mock_kg.get_all_nodes_uri = Mock(return_value=[])
        mock_kg.get_node_details = Mock(return_value=old_node)
        
        # Mock DiffAnalysis
        mock_diff = Mock()
        mock_diff.check_diff = Mock(return_value=(
            [new_node],      # added
            [modified_node], # modified
            []               # deleted
        ))
        mock_diff_class.return_value = mock_diff
        
        task = make_task(
            task_type="update",
            file_contents={
                "modified.py": FileContent(path="modified.py", content="def old_func(): pass\ndef new_func(): pass"),
            },
            file_changes=[
                FileChange(filename="modified.py", status="MODIFIED"),
            ]
        )
        
        orchestrator = Orchestrator(task)
        orchestrator.seprate_files()
        orchestrator.check_files()
        orchestrator.parsing_code_files()
        
        # Verify DiffAnalysis was called
        assert mock_diff.check_diff.called, "DiffAnalysis should be called for modified files"
        
        # Verify modified_nodes was populated
        assert len(orchestrator.modified_nodes) > 0, "Should have modified nodes"
        
        # Verify get_file_nodes_batch was called to get old nodes
        mock_kg.get_file_nodes_batch.assert_called()

    @patch('src.pipeline.orchestrator.Settings')
    @patch('src.pipeline.orchestrator.FileChecker')
    def test_update_with_added_modified_deleted_files(
        self, mock_checker_class, mock_settings_class
    ):
        """Update task handles ADDED, MODIFIED, and DELETED files correctly."""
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
        
        # Mock KG
        mock_kg.get_file_nodes_batch = Mock(return_value={})
        
        task = make_task(
            task_type="update",
            file_contents={
                "new.py": FileContent(path="new.py", content="def new(): pass"),
                "modified.py": FileContent(path="modified.py", content="def modified(): pass"),
            },
            file_changes=[
                FileChange(filename="new.py", status="ADDED"),
                FileChange(filename="modified.py", status="MODIFIED"),
                FileChange(filename="deleted.py", status="DELETED"),
            ]
        )
        
        orchestrator = Orchestrator(task)
        orchestrator.seprate_files()
        
        # Verify file separation
        assert len(orchestrator.added_files) == 1
        assert len(orchestrator.modified_files) == 1
        assert len(orchestrator.deleted_files) == 1
        
        assert orchestrator.added_files[0].path == "new.py"
        assert orchestrator.modified_files[0].path == "modified.py"
        assert orchestrator.deleted_files[0].path == "deleted.py"

    @patch('src.pipeline.orchestrator.Settings')
    def test_renamed_file_treated_as_added(self, mock_settings_class):
        """RENAMED files are treated as ADDED in update task."""
        # Setup mocks
        mock_kg = MagicMock()
        mock_settings = Mock()
        mock_settings.repository = Mock(identifier="test_repo_123")
        mock_settings.get_knowledge_graph = Mock(return_value=mock_kg)
        mock_settings.get_llm = Mock(return_value=MagicMock())
        mock_settings.get_embed_model = Mock(return_value=MagicMock())
        mock_settings.get_code_embed_model = Mock(return_value=MagicMock())
        mock_settings_class.return_value = mock_settings
        
        # Mock KG
        mock_kg.get_file_nodes_batch = Mock(return_value={})
        
        task = make_task(
            task_type="update",
            file_contents={
                "new_name.py": FileContent(path="new_name.py", content="def func(): pass"),
            },
            file_changes=[
                FileChange(filename="new_name.py", status="RENAMED", previous_filename="old_name.py"),
            ]
        )
        
        orchestrator = Orchestrator(task)
        orchestrator.seprate_files()
        
        # RENAMED should be in added_files
        assert len(orchestrator.added_files) == 1
        assert orchestrator.added_files[0].path == "new_name.py"
        assert orchestrator.added_files[0].status == "ADDED"
