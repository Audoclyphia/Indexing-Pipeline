"""
Unit tests for TaskMetadata, FileChange, FileContent, and DocumentationTask.
"""
import pytest
from datetime import datetime, timezone
from uuid import UUID

from src.schemas.entities.task import (
    TaskMetadata,
    FileChange,
    FileContent,
    DocumentationTask,
    FileChangeStatus,
)
from src.schemas.enums.task_type import TaskType, TaskStatus
from src.schemas.entities.repository import Repository


class TestTaskMetadata:
    """Tests for TaskMetadata dataclass."""
    
    def test_valid_task_metadata_construction(self):
        """Test creating a valid TaskMetadata with default values."""
        metadata = TaskMetadata()
        
        assert isinstance(metadata.task_id, UUID)
        assert metadata.correlation_id is None
        assert metadata.task_type == TaskType.UNKNOWN
        assert metadata.source_service == "unknown"
        assert isinstance(metadata.created_at, datetime)
        assert metadata.scheduled_for is None
        assert metadata.priority == 5
        assert metadata.labels == {}
    
    def test_task_metadata_with_custom_values(self):
        """Test TaskMetadata with custom values."""
        now = datetime.now(timezone.utc)
        metadata = TaskMetadata(
            correlation_id="corr123",
            task_type=TaskType.INITIALIZE,
            source_service="github",
            priority=8,
            scheduled_for=now,
            labels={"env": "prod"}
        )
        
        assert metadata.correlation_id == "corr123"
        assert metadata.task_type == TaskType.INITIALIZE
        assert metadata.source_service == "github"
        assert metadata.priority == 8
        assert metadata.scheduled_for == now
        assert metadata.labels == {"env": "prod"}
    
    def test_priority_validation_in_range(self):
        """Test that valid priority values (1-10) are accepted."""
        for priority in range(1, 11):
            metadata = TaskMetadata(priority=priority)
            assert metadata.priority == priority
    
    def test_priority_validation_below_range_raises_error(self):
        """Test that priority below 1 raises ValueError."""
        with pytest.raises(ValueError, match="Priority must be between 1 and 10"):
            TaskMetadata(priority=0)
    
    def test_priority_validation_above_range_raises_error(self):
        """Test that priority above 10 raises ValueError."""
        with pytest.raises(ValueError, match="Priority must be between 1 and 10"):
            TaskMetadata(priority=11)
    
    def test_priority_validation_negative_raises_error(self):
        """Test that negative priority raises ValueError."""
        with pytest.raises(ValueError, match="Priority must be between 1 and 10"):
            TaskMetadata(priority=-5)


class TestFileChange:
    """Tests for FileChange dataclass."""
    
    def test_valid_file_change_construction(self):
        """Test creating a valid FileChange."""
        change = FileChange(
            filename="test.py",
            status=FileChangeStatus.MODIFIED,
            additions=10,
            deletions=5,
            patch="@@ -1,3 +1,5 @@"
        )
        
        assert change.filename == "test.py"
        assert change.status == FileChangeStatus.MODIFIED
        assert change.additions == 10
        assert change.deletions == 5
        assert change.patch == "@@ -1,3 +1,5 @@"
        assert change.previous_filename is None
    
    def test_file_change_with_defaults(self):
        """Test FileChange with default values."""
        change = FileChange(
            filename="new_file.py",
            status=FileChangeStatus.ADDED
        )
        
        assert change.filename == "new_file.py"
        assert change.status == FileChangeStatus.ADDED
        assert change.additions == 0
        assert change.deletions == 0
        assert change.patch is None
        assert change.previous_filename is None
    
    def test_file_change_string_to_enum_conversion(self):
        """Test that status string is converted to FileChangeStatus enum."""
        change = FileChange(
            filename="test.py",
            status="MODIFIED"
        )
        
        assert isinstance(change.status, FileChangeStatus)
        assert change.status == FileChangeStatus.MODIFIED
    
    def test_file_change_enum_remains_enum(self):
        """Test that enum status remains as enum."""
        change = FileChange(
            filename="test.py",
            status=FileChangeStatus.ADDED
        )
        
        assert isinstance(change.status, FileChangeStatus)
        assert change.status == FileChangeStatus.ADDED
    
    def test_file_change_negative_additions_raises_error(self):
        """Test that negative additions raise ValueError."""
        with pytest.raises(ValueError, match="additions and deletions cannot be negative"):
            FileChange(
                filename="test.py",
                status=FileChangeStatus.MODIFIED,
                additions=-5
            )
    
    def test_file_change_negative_deletions_raises_error(self):
        """Test that negative deletions raise ValueError."""
        with pytest.raises(ValueError, match="additions and deletions cannot be negative"):
            FileChange(
                filename="test.py",
                status=FileChangeStatus.MODIFIED,
                deletions=-10
            )
    
    def test_file_change_renamed_without_previous_filename_raises_error(self):
        """Test that RENAMED status without previous_filename raises ValueError."""
        with pytest.raises(ValueError, match="previous_filename required for RENAMED status"):
            FileChange(
                filename="new_name.py",
                status=FileChangeStatus.RENAMED
            )
    
    def test_file_change_renamed_with_previous_filename_succeeds(self):
        """Test that RENAMED status with previous_filename succeeds."""
        change = FileChange(
            filename="new_name.py",
            status=FileChangeStatus.RENAMED,
            previous_filename="old_name.py"
        )
        
        assert change.status == FileChangeStatus.RENAMED
        assert change.filename == "new_name.py"
        assert change.previous_filename == "old_name.py"
    
    def test_file_change_deleted_status(self):
        """Test FileChange with DELETED status."""
        change = FileChange(
            filename="deleted_file.py",
            status=FileChangeStatus.DELETED
        )
        
        assert change.status == FileChangeStatus.DELETED
        assert change.filename == "deleted_file.py"


class TestFileContent:
    """Tests for FileContent dataclass."""
    
    def test_valid_file_content_construction(self):
        """Test creating a valid FileContent."""
        content = FileContent(
            path="src/test.py",
            content="def test(): pass",
            name="test.py",
            encoding="utf-8",
            size=16,
            sha="abc123"
        )
        
        assert content.path == "src/test.py"
        assert content.content == "def test(): pass"
        assert content.name == "test.py"
        assert content.encoding == "utf-8"
        assert content.size == 16
        assert content.sha == "abc123"
    
    def test_file_content_auto_size_calculation(self):
        """Test that size is auto-calculated from content."""
        content_text = "def test(): pass"
        content = FileContent(
            path="test.py",
            content=content_text
        )
        
        expected_size = len(content_text.encode("utf-8"))
        assert content.size == expected_size
    
    def test_file_content_auto_name_from_path(self):
        """Test that name is auto-extracted from path."""
        content = FileContent(
            path="src/utils/helper.js",
            content="console.log('test');"
        )
        
        assert content.name == "helper.js"
    
    def test_file_content_auto_name_with_deep_path(self):
        """Test auto-extraction from deeply nested path."""
        content = FileContent(
            path="src/components/auth/login/form.tsx",
            content="export default Form;"
        )
        
        assert content.name == "form.tsx"
    
    def test_file_content_manual_name_overrides_auto(self):
        """Test that manually provided name is not overridden."""
        content = FileContent(
            path="src/test.py",
            content="pass",
            name="custom_name.py"
        )
        
        assert content.name == "custom_name.py"
    
    def test_file_content_manual_size_not_overridden(self):
        """Test that manually provided size is not overridden."""
        content = FileContent(
            path="test.py",
            content="test content",
            size=999
        )
        
        assert content.size == 999
    
    def test_file_content_empty_content(self):
        """Test FileContent with empty content."""
        content = FileContent(
            path="empty.txt",
            content=""
        )
        
        assert content.content == ""
        assert content.size == 0
    
    def test_file_content_with_different_encoding(self):
        """Test FileContent with non-UTF-8 encoding."""
        content = FileContent(
            path="test.txt",
            content="test",
            encoding="ascii"
        )
        
        assert content.encoding == "ascii"
        assert content.size == 4


class TestDocumentationTask:
    """Tests for DocumentationTask dataclass."""
    
    def test_valid_documentation_task_construction(self):
        """Test creating a valid DocumentationTask."""
        metadata = TaskMetadata(task_type=TaskType.INITIALIZE, priority=7)
        repo = Repository(
            name="repo",
            owner="test",
            full_name="test/repo",
            clone_url="https://github.com/test/repo.git",
            html_url="https://github.com/test/repo",
            default_branch="main"
        )
        
        task = DocumentationTask(
            metadata=metadata,
            repository=repo,
            installation_id="install123",
            project_id="project456"
        )
        
        assert task.metadata == metadata
        assert task.repository == repo
        assert task.installation_id == "install123"
        assert task.project_id == "project456"
        assert task.delete_repo_id is None
        assert task.delete_project is False
        assert task.file_changes == []
        assert task.file_contents == {}
        assert task.status == TaskStatus.PENDING
    
    def test_task_id_property_returns_metadata_task_id(self):
        """Test that task_id property returns metadata.task_id."""
        metadata = TaskMetadata()
        repo = Repository(
            name="repo",
            owner="test",
            full_name="test/repo",
            clone_url="https://github.com/test/repo.git",
            html_url="https://github.com/test/repo",
            default_branch="main"
        )
        
        task = DocumentationTask(
            metadata=metadata,
            repository=repo,
            installation_id="install123"
        )
        
        assert task.task_id == metadata.task_id
        assert isinstance(task.task_id, UUID)
    
    def test_documentation_task_with_file_changes(self):
        """Test DocumentationTask with file changes."""
        metadata = TaskMetadata(task_type=TaskType.UPDATE)
        repo = Repository(
            name="repo",
            owner="test",
            full_name="test/repo",
            clone_url="https://github.com/test/repo.git",
            html_url="https://github.com/test/repo",
            default_branch="main"
        )
        
        file_change = FileChange(
            filename="test.py",
            status=FileChangeStatus.MODIFIED,
            additions=5,
            deletions=2
        )
        
        task = DocumentationTask(
            metadata=metadata,
            repository=repo,
            installation_id="install123",
            file_changes=[file_change]
        )
        
        assert len(task.file_changes) == 1
        assert task.file_changes[0].filename == "test.py"
    
    def test_documentation_task_with_file_contents(self):
        """Test DocumentationTask with file contents."""
        metadata = TaskMetadata(task_type=TaskType.REPARSE)
        repo = Repository(
            name="repo",
            owner="test",
            full_name="test/repo",
            clone_url="https://github.com/test/repo.git",
            html_url="https://github.com/test/repo",
            default_branch="main"
        )
        
        file_content = FileContent(
            path="src/main.py",
            content="def main(): pass"
        )
        
        task = DocumentationTask(
            metadata=metadata,
            repository=repo,
            installation_id="install123",
            file_contents={"src/main.py": file_content}
        )
        
        assert "src/main.py" in task.file_contents
        assert task.file_contents["src/main.py"].content == "def main(): pass"
    
    def test_documentation_task_delete_repo_id(self):
        """Test DocumentationTask with delete_repo_id."""
        metadata = TaskMetadata(task_type=TaskType.DELETE)
        repo = Repository(
            name="repo",
            owner="test",
            full_name="test/repo",
            clone_url="https://github.com/test/repo.git",
            html_url="https://github.com/test/repo",
            default_branch="main"
        )
        
        task = DocumentationTask(
            metadata=metadata,
            repository=repo,
            installation_id="install123",
            delete_repo_id="old_repo_id"
        )
        
        assert task.delete_repo_id == "old_repo_id"
    
    def test_documentation_task_delete_project(self):
        """Test DocumentationTask with delete_project flag."""
        metadata = TaskMetadata(task_type=TaskType.DELETE)
        repo = Repository(
            name="repo",
            owner="test",
            full_name="test/repo",
            clone_url="https://github.com/test/repo.git",
            html_url="https://github.com/test/repo",
            default_branch="main"
        )
        
        task = DocumentationTask(
            metadata=metadata,
            repository=repo,
            installation_id="install123",
            delete_project=True,
            project_id="project_to_delete"
        )
        
        assert task.delete_project is True
        assert task.project_id == "project_to_delete"
