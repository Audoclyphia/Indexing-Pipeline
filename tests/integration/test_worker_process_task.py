"""
Integration tests for Worker process_task() function.
"""
import pytest
from unittest.mock import MagicMock, Mock, patch

# Note: heavy external imports (neo4j, langchain_neo4j, pika, tree-sitter grammars)
# are mocked centrally in tests/integration/conftest.py before collection.

from src.worker import process_task, process_delete_task
from src.schemas.entities.task import DocumentationTask, FileContent, FileChange
from src.schemas.enums.task_type import TaskStatus, TaskType
from tests.conftest import make_task


class TestWorkerProcessTask:
    """Worker process_task() integration tests."""

    @patch('src.worker.Orchestrator')
    def test_process_initialize_task_returns_completed(self, mock_orchestrator_class):
        """Valid initialize task → returns {status: COMPLETED, result: IndexingResult}."""
        # Mock Orchestrator
        mock_orchestrator = Mock()
        mock_orchestrator.repo_id = "test_repo_123"
        mock_orchestrator.added_nodes = ["node1", "node2"]
        mock_orchestrator.modified_nodes = []
        mock_orchestrator.deleted_nodes = []
        mock_orchestrator.code_files = []
        mock_orchestrator.run = Mock()
        mock_orchestrator_class.return_value = mock_orchestrator
        
        task = make_task(
            task_type="initialize",
            task_id="task_123",
            file_contents={
                "main.py": FileContent(path="main.py", content="def main(): pass"),
            },
            file_changes=[
                FileChange(filename="main.py", status="ADDED"),
            ]
        )
        
        result = process_task(task)
        
        # Verify result structure
        assert result is not None
        assert result["status"] == TaskStatus.COMPLETED
        assert result["task_id"] == "task_123"
        assert "result" in result
        
        # Verify IndexingResult
        indexing_result = result["result"]
        assert indexing_result.repo_id == "test_repo_123"
        assert len(indexing_result.added) == 2
        
        # Verify orchestrator was called
        mock_orchestrator.run.assert_called_once()

    @patch('src.worker.Neo4jKnowledgeGraph')
    def test_process_delete_task_with_repo_id(self, mock_kg_class):
        """Valid delete task → calls kg.delete_repo and returns COMPLETED."""
        # Mock knowledge graph
        mock_kg = Mock()
        mock_kg.delete_repo = Mock()
        mock_kg_class.return_value = mock_kg
        
        task = make_task(
            task_type="delete",
            task_id="task_456",
            delete_repo_id="repo_to_delete",
            project_id="project_123",
            delete_project=False
        )
        
        result = process_delete_task(task)
        
        # Verify result
        assert result is not None
        assert result["status"] == TaskStatus.COMPLETED
        assert result["task_id"] == "task_456"
        assert "Delete completed" in result["message"]
        
        # Verify delete_repo was called
        mock_kg.delete_repo.assert_called_once_with("repo_to_delete", project_id="project_123")

    @patch('src.worker.Neo4jKnowledgeGraph')
    def test_process_delete_task_without_repo_id_raises_error(self, mock_kg_class):
        """Delete task with no repo_id and delete_project=False → raises ValueError."""
        mock_kg = Mock()
        mock_kg_class.return_value = mock_kg
        
        task = make_task(
            task_type="delete",
            task_id="task_789",
            delete_repo_id=None,
            project_id="project_123",
            delete_project=False
        )
        
        # Should raise ValueError
        with pytest.raises(ValueError, match="Delete task missing repo_id"):
            process_delete_task(task)

    @patch('src.worker.Neo4jKnowledgeGraph')
    def test_process_delete_project_task(self, mock_kg_class):
        """Delete project task → calls kg.delete_project and returns COMPLETED."""
        # Mock knowledge graph
        mock_kg = Mock()
        mock_kg.delete_project = Mock()
        mock_kg_class.return_value = mock_kg
        
        task = make_task(
            task_type="delete",
            task_id="task_project",
            delete_repo_id=None,
            project_id="project_to_delete",
            delete_project=True
        )
        
        result = process_delete_task(task)
        
        # Verify result
        assert result is not None
        assert result["status"] == TaskStatus.COMPLETED
        assert "Delete completed" in result["message"]
        
        # Verify delete_project was called
        mock_kg.delete_project.assert_called_once_with("project_to_delete")

    @patch('src.worker.Neo4jKnowledgeGraph')
    def test_process_delete_project_without_project_id_raises_error(self, mock_kg_class):
        """Delete project task without project_id → raises ValueError."""
        mock_kg = Mock()
        mock_kg_class.return_value = mock_kg
        
        task = make_task(
            task_type="delete",
            task_id="task_error",
            delete_repo_id=None,
            project_id=None,
            delete_project=True
        )
        
        # Should raise ValueError
        with pytest.raises(ValueError, match="Delete project task requires project_id"):
            process_delete_task(task)

    @patch('src.worker.Orchestrator')
    def test_process_update_task_returns_completed(self, mock_orchestrator_class):
        """Valid update task → returns COMPLETED status."""
        # Mock Orchestrator
        mock_orchestrator = Mock()
        mock_orchestrator.repo_id = "test_repo_456"
        mock_orchestrator.added_nodes = ["new_node"]
        mock_orchestrator.modified_nodes = [Mock(uri="modified_node")]
        mock_orchestrator.deleted_nodes = [Mock(uri="deleted_node")]
        mock_orchestrator.code_files = []
        mock_orchestrator.run = Mock()
        mock_orchestrator_class.return_value = mock_orchestrator
        
        task = make_task(
            task_type="update",
            task_id="task_update",
            file_contents={
                "modified.py": FileContent(path="modified.py", content="def modified(): pass"),
            },
            file_changes=[
                FileChange(filename="modified.py", status="MODIFIED"),
            ]
        )
        
        result = process_task(task)
        
        # Verify result
        assert result is not None
        assert result["status"] == TaskStatus.COMPLETED
        assert result["task_id"] == "task_update"
        
        # Verify IndexingResult contains changes
        indexing_result = result["result"]
        assert len(indexing_result.added) == 1
        assert len(indexing_result.modified) == 1
        assert len(indexing_result.deleted) == 1

    @patch('src.worker.Orchestrator')
    def test_process_reparse_task_returns_completed(self, mock_orchestrator_class):
        """Valid reparse task → returns COMPLETED status."""
        # Mock Orchestrator
        mock_orchestrator = Mock()
        mock_orchestrator.repo_id = "test_repo_789"
        mock_orchestrator.added_nodes = []
        mock_orchestrator.modified_nodes = []
        mock_orchestrator.deleted_nodes = []
        mock_orchestrator.code_files = []
        mock_orchestrator.run = Mock()
        mock_orchestrator_class.return_value = mock_orchestrator
        
        task = make_task(
            task_type="reparse",
            task_id="task_reparse",
            file_contents={
                "file.py": FileContent(path="file.py", content="def func(): pass"),
            },
            file_changes=[]
        )
        
        result = process_task(task)
        
        # Verify result
        assert result is not None
        assert result["status"] == TaskStatus.COMPLETED
        assert result["task_id"] == "task_reparse"

    @patch('src.worker.Orchestrator')
    def test_process_task_exception_returns_failed(self, mock_orchestrator_class):
        """Exception inside Orchestrator → returns {status: FAILED, error: ...}."""
        # Mock Orchestrator to raise exception
        mock_orchestrator = Mock()
        mock_orchestrator.run = Mock(side_effect=RuntimeError("Parsing failed"))
        mock_orchestrator_class.return_value = mock_orchestrator
        
        task = make_task(
            task_type="initialize",
            task_id="task_error",
            file_contents={
                "bad.py": FileContent(path="bad.py", content="invalid code"),
            },
            file_changes=[
                FileChange(filename="bad.py", status="ADDED"),
            ]
        )
        
        result = process_task(task)
        
        # Verify error result
        assert result is not None
        assert result["status"] == TaskStatus.FAILED
        assert result["task_id"] == "task_error"
        assert "error" in result
        assert "Parsing failed" in result["error"]

    @patch('src.worker.Orchestrator')
    def test_process_task_logs_repository_info(self, mock_orchestrator_class, caplog):
        """process_task logs repository information."""
        # Mock Orchestrator
        mock_orchestrator = Mock()
        mock_orchestrator.repo_id = "test_repo"
        mock_orchestrator.added_nodes = []
        mock_orchestrator.modified_nodes = []
        mock_orchestrator.deleted_nodes = []
        mock_orchestrator.code_files = []
        mock_orchestrator.run = Mock()
        mock_orchestrator_class.return_value = mock_orchestrator
        
        task = make_task(
            task_type="initialize",
            task_id="task_log",
            file_contents={},
            file_changes=[]
        )
        
        with caplog.at_level("INFO"):
            result = process_task(task)
        
        # Verify logging occurred
        assert any("task_log" in record.message for record in caplog.records)
        assert any("initialize" in record.message.lower() for record in caplog.records)

    @patch('src.worker.Orchestrator')
    def test_process_task_creates_indexing_result_with_correct_fields(self, mock_orchestrator_class):
        """process_task creates IndexingResult with all required fields."""
        # Mock Orchestrator
        mock_code_file = Mock(path="file.py", language="python")
        mock_orchestrator = Mock()
        mock_orchestrator.repo_id = "test_repo"
        mock_orchestrator.project_id = "test_project"
        mock_orchestrator.added_nodes = ["node1", "node2"]
        mock_orchestrator.modified_nodes = [Mock(uri="mod1")]
        mock_orchestrator.deleted_nodes = [Mock(uri="del1")]
        mock_orchestrator.code_files = [mock_code_file]
        mock_orchestrator.run = Mock()
        mock_orchestrator_class.return_value = mock_orchestrator
        
        task = make_task(
            task_type="initialize",
            task_id="task_result",
            project_id="test_project",
            file_contents={},
            file_changes=[]
        )
        
        result = process_task(task)
        
        # Verify IndexingResult structure
        indexing_result = result["result"]
        assert indexing_result.project_id == "test_project"
        assert indexing_result.repo_id == "test_repo"
        assert isinstance(indexing_result.added, list)
        assert isinstance(indexing_result.modified, list)
        assert isinstance(indexing_result.deleted, list)
        assert isinstance(indexing_result.code_files, list)
        assert len(indexing_result.code_files) == 1

    @patch('src.worker.Orchestrator')
    def test_process_multiple_tasks_independently(self, mock_orchestrator_class):
        """Multiple tasks can be processed independently."""
        # Create different orchestrator instances for each task
        def create_orchestrator(task):
            mock_orch = Mock()
            mock_orch.repo_id = f"repo_{task.task_id}"
            mock_orch.added_nodes = []
            mock_orch.modified_nodes = []
            mock_orch.deleted_nodes = []
            mock_orch.code_files = []
            mock_orch.run = Mock()
            return mock_orch
        
        mock_orchestrator_class.side_effect = create_orchestrator
        
        task1 = make_task(task_type="initialize", task_id="task_1", file_contents={}, file_changes=[])
        task2 = make_task(task_type="update", task_id="task_2", file_contents={}, file_changes=[])
        
        result1 = process_task(task1)
        result2 = process_task(task2)
        
        # Verify both tasks completed independently
        assert result1["task_id"] == "task_1"
        assert result2["task_id"] == "task_2"
        assert result1["result"].repo_id == "repo_task_1"
        assert result2["result"].repo_id == "repo_task_2"

    @patch('src.worker.Neo4jKnowledgeGraph')
    def test_delete_task_with_both_repo_and_project(self, mock_kg_class):
        """Delete task can handle both repo_id and project_id."""
        mock_kg = Mock()
        mock_kg.delete_repo = Mock()
        mock_kg_class.return_value = mock_kg
        
        task = make_task(
            task_type="delete",
            task_id="task_both",
            delete_repo_id="repo_123",
            project_id="project_456",
            delete_project=False
        )
        
        result = process_delete_task(task)
        
        # Verify delete_repo was called with project_id
        mock_kg.delete_repo.assert_called_once_with("repo_123", project_id="project_456")
        assert result["status"] == TaskStatus.COMPLETED
