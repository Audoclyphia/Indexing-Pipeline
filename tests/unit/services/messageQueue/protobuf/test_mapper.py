"""
Unit tests for ProtobufMapper.

Tests conversion between protobuf messages and domain entities including
timestamps, enum mappings, repositories, tasks, and full round-trip conversions.
"""
import json
import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime, timezone
from uuid import uuid4

from google.protobuf.timestamp_pb2 import Timestamp

from src.services.messageQueue.protobuf.mapper import ProtobufMapper
from src.services.messageQueue.protobuf.generated import documentation_service_pb2 as pb
from src.schemas.entities.task import (
    DocumentationTask,
    TaskMetadata,
    FileChange,
    FileContent,
    FileChangeStatus,
)
from src.schemas.entities.repository import Repository
from src.schemas.entities.file import File
from src.schemas.entities.indexing_result import IndexingResult
from src.schemas.enums.task_type import TaskType, TaskStatus
from src.schemas.node import Node, NodeKind, SemanticSummary


# ───────────────────────── Fixtures ─────────────────────────

@pytest.fixture
def mapper():
    """Create ProtobufMapper instance."""
    return ProtobufMapper()


@pytest.fixture
def sample_datetime():
    """Create a sample datetime for testing."""
    return datetime(2024, 1, 15, 10, 30, 45, tzinfo=timezone.utc)


@pytest.fixture
def sample_repository():
    """Create a sample Repository for testing."""
    return Repository(
        name="test-repo",
        owner="test-owner",
        full_name="test-owner/test-repo",
        clone_url="https://github.com/test-owner/test-repo.git",
        html_url="https://github.com/test-owner/test-repo",
        default_branch="main",
        description="Test repository",
        language="Python",
        topics=["test", "python"],
        is_private=False,
        size=1000,
        forks_count=5,
        stargazers_count=10,
        watchers_count=3,
        open_issues_count=2,
    )


@pytest.fixture
def sample_node():
    """Create a sample Node for testing."""
    return Node(
        uri="repo://test/file.py#CLASS:TestClass",
        project_id="proj-123",
        repo_id="test-repo",
        name="TestClass",
        kind=NodeKind.CLASS,
        file_path="file.py",
        language="python",
        code_snippet="class TestClass: pass",
        summary=SemanticSummary(
            purpose="Test class",
            feature_domain="Testing",
            complexity_score=3,
        ),
        metadata={"test": "value"},
    )


# ───────────────────────── Timestamp Tests ─────────────────────────

class TestTimestampConversion:
    def test_datetime_to_timestamp(self, mapper, sample_datetime):
        """Convert datetime to protobuf Timestamp."""
        ts = mapper.datetime_to_timestamp(sample_datetime)
        
        assert isinstance(ts, Timestamp)
        assert ts.seconds == int(sample_datetime.timestamp())

    def test_timestamp_to_datetime(self, mapper, sample_datetime):
        """Convert protobuf Timestamp to datetime."""
        ts = Timestamp()
        ts.FromDatetime(sample_datetime)
        
        result = mapper.timestamp_to_datetime(ts)
        
        assert isinstance(result, datetime)
        # Compare timestamps within 1 second tolerance due to microsecond precision
        assert abs((result - sample_datetime).total_seconds()) < 1

    def test_timestamp_to_datetime_zero_timestamp(self, mapper):
        """Zero timestamp returns current datetime."""
        ts = Timestamp()
        ts.seconds = 0
        ts.nanos = 0
        
        result = mapper.timestamp_to_datetime(ts)
        
        assert isinstance(result, datetime)
        assert result.tzinfo == timezone.utc

    def test_round_trip_timestamp_conversion(self, mapper, sample_datetime):
        """Round trip datetime -> timestamp -> datetime."""
        ts = mapper.datetime_to_timestamp(sample_datetime)
        result = mapper.timestamp_to_datetime(ts)
        
        assert abs((result - sample_datetime).total_seconds()) < 1


# ───────────────────────── Enum Mapping Tests ─────────────────────────

class TestEnumMappings:
    def test_pb_task_type_to_domain_initialize(self, mapper):
        """Convert protobuf INITIALIZE to domain TaskType."""
        result = mapper.pb_task_type_to_domain(pb.TaskType.INITIALIZE)
        assert result == TaskType.INITIALIZE

    def test_pb_task_type_to_domain_update(self, mapper):
        """Convert protobuf UPDATE to domain TaskType."""
        result = mapper.pb_task_type_to_domain(pb.TaskType.UPDATE)
        assert result == TaskType.UPDATE

    def test_pb_task_type_to_domain_delete(self, mapper):
        """Convert protobuf DELETE to domain TaskType."""
        result = mapper.pb_task_type_to_domain(pb.TaskType.DELETE)
        assert result == TaskType.DELETE

    def test_pb_task_type_to_domain_unknown(self, mapper):
        """Convert protobuf UNKNOWN to domain TaskType."""
        result = mapper.pb_task_type_to_domain(pb.TaskType.UNKNOWN_TASK)
        assert result == TaskType.UNKNOWN

    def test_domain_task_type_to_pb_initialize(self, mapper):
        """Convert domain TaskType.INITIALIZE to protobuf."""
        result = mapper.domain_task_type_to_pb(TaskType.INITIALIZE)
        assert result == pb.TaskType.INITIALIZE

    def test_domain_task_type_to_pb_partial_maps_to_update(self, mapper):
        """Domain TaskType.PARTIAL maps to protobuf UPDATE."""
        result = mapper.domain_task_type_to_pb(TaskType.PARTIAL)
        assert result == pb.TaskType.UPDATE

    def test_pb_file_status_to_domain(self, mapper):
        """Convert all protobuf file statuses to domain."""
        assert mapper.pb_file_status_to_domain(pb.FileChange.ChangeStatus.ADDED) == FileChangeStatus.ADDED
        assert mapper.pb_file_status_to_domain(pb.FileChange.ChangeStatus.MODIFIED) == FileChangeStatus.MODIFIED
        assert mapper.pb_file_status_to_domain(pb.FileChange.ChangeStatus.DELETED) == FileChangeStatus.DELETED
        assert mapper.pb_file_status_to_domain(pb.FileChange.ChangeStatus.RENAMED) == FileChangeStatus.RENAMED

    def test_domain_node_kind_to_pb(self, mapper):
        """Convert domain NodeKind to protobuf."""
        assert mapper.domain_node_kind_to_pb(NodeKind.REPOSITORY) == pb.NodeKind.REPOSITORY
        assert mapper.domain_node_kind_to_pb(NodeKind.FILE) == pb.NodeKind.FILE
        assert mapper.domain_node_kind_to_pb(NodeKind.CLASS) == pb.NodeKind.CLASS
        assert mapper.domain_node_kind_to_pb(NodeKind.FUNCTION) == pb.NodeKind.FUNCTION

    def test_domain_node_kind_to_pb_string_input(self, mapper):
        """Handle string input for node kind."""
        result = mapper.domain_node_kind_to_pb("CLASS")
        assert result == pb.NodeKind.CLASS

    def test_domain_task_status_to_pb(self, mapper):
        """Convert domain TaskStatus to protobuf MultiAgentTask status."""
        assert mapper.domain_task_status_to_pb(TaskStatus.COMPLETED) == pb.MultiAgentTask.TaskStatus.SUCCESS
        assert mapper.domain_task_status_to_pb(TaskStatus.FAILED) == pb.MultiAgentTask.TaskStatus.FAILED
        assert mapper.domain_task_status_to_pb(TaskStatus.CANCELLED) == pb.MultiAgentTask.TaskStatus.CANCELLED

    def test_domain_change_status_to_pb(self, mapper):
        """Convert domain FileChangeStatus to protobuf ChangeStatus."""
        assert mapper.domain_change_status_to_pb(FileChangeStatus.ADDED) == pb.ChangeStatus.ADDED
        assert mapper.domain_change_status_to_pb(FileChangeStatus.MODIFIED) == pb.ChangeStatus.MODIFIED
        assert mapper.domain_change_status_to_pb("DELETED") == pb.ChangeStatus.DELETED


# ───────────────────────── Repository Tests ─────────────────────────

class TestRepositoryConversion:
    def test_repository_from_pb(self, mapper):
        """Convert protobuf Repository to domain."""
        pb_repo = pb.Repository()
        pb_repo.name = "test-repo"
        pb_repo.owner = "owner"
        pb_repo.full_name = "owner/test-repo"
        pb_repo.clone_url = "https://github.com/owner/test-repo.git"
        pb_repo.html_url = "https://github.com/owner/test-repo"
        pb_repo.default_branch = "main"
        pb_repo.description = "Test"
        pb_repo.language = "Python"
        pb_repo.topics.extend(["test"])
        pb_repo.is_private = False
        pb_repo.size = 100
        
        result = mapper.repository_from_pb(pb_repo)
        
        assert result.name == "test-repo"
        assert result.owner == "owner"
        assert result.full_name == "owner/test-repo"
        assert result.description == "Test"
        assert result.language == "Python"
        assert "test" in result.topics

    def test_repository_to_pb(self, mapper, sample_repository):
        """Convert domain Repository to protobuf."""
        pb_repo = mapper.repository_to_pb(sample_repository)
        
        assert pb_repo.name == sample_repository.name
        assert pb_repo.owner == sample_repository.owner
        assert pb_repo.full_name == sample_repository.full_name
        assert pb_repo.description == sample_repository.description
        assert pb_repo.size == sample_repository.size

    def test_repository_from_delete_with_full_name(self, mapper):
        """Build minimal repository from delete task with full name."""
        result = mapper.repository_from_delete("owner/repo", "proj-123")
        
        assert result.name == "repo"
        assert result.owner == "owner"
        assert result.full_name == "owner/repo"

    def test_repository_from_delete_without_full_name(self, mapper):
        """Build minimal repository from delete task with only project ID."""
        result = mapper.repository_from_delete("", "proj-123")
        
        assert result.full_name == "project://proj-123"
        assert result.owner == "unknown"

    def test_round_trip_repository_conversion(self, mapper, sample_repository):
        """Round trip: domain -> pb -> domain."""
        pb_repo = mapper.repository_to_pb(sample_repository)
        result = mapper.repository_from_pb(pb_repo)
        
        assert result.name == sample_repository.name
        assert result.owner == sample_repository.owner
        assert result.full_name == sample_repository.full_name


# ───────────────────────── Node Tests ─────────────────────────

class TestNodeConversion:
    def test_node_to_pb(self, mapper, sample_node):
        """Convert domain Node to protobuf."""
        pb_node = mapper.node_to_pb(sample_node)
        
        assert pb_node.uri == sample_node.uri
        assert pb_node.name == sample_node.name
        assert pb_node.repo_id == sample_node.repo_id
        assert pb_node.file_path == sample_node.file_path
        assert pb_node.semantic_summary.purpose == "Test class"
        assert pb_node.semantic_summary.feature_domain == "Testing"
        assert "test" in pb_node.metadata

    def test_node_to_pb_without_summary(self, mapper):
        """Convert Node without summary to protobuf."""
        node = Node(
            uri="test:uri",
            repo_id="repo",
            name="Test",
            kind=NodeKind.FILE,
            file_path="test.py",
            summary=None,
        )
        
        pb_node = mapper.node_to_pb(node)
        
        assert pb_node.uri == "test:uri"
        assert pb_node.semantic_summary.purpose == ""

    def test_node_to_pb_without_metadata(self, mapper):
        """Convert Node with empty metadata to protobuf."""
        node = Node(
            uri="test:uri",
            repo_id="repo",
            name="Test",
            kind=NodeKind.FILE,
            file_path="test.py",
            metadata={},
        )
        
        pb_node = mapper.node_to_pb(node)
        
        # Empty dict serializes to empty string when checked as falsy
        assert pb_node.metadata == "" or pb_node.metadata == "{}"


# ───────────────────────── File Tests ─────────────────────────

class TestFileConversion:
    def test_code_file_to_pb(self, mapper):
        """Convert domain File to protobuf CodeFile."""
        file = File(
            path="test.py",
            content="print('hello')",
            language="python",
            status=FileChangeStatus.MODIFIED,
        )
        
        pb_file = mapper.code_file_to_pb(file)
        
        assert pb_file.path == "test.py"
        assert pb_file.content == "print('hello')"
        assert pb_file.language == "python"
        assert pb_file.state == pb.ChangeStatus.MODIFIED

    def test_file_change_from_pb(self, mapper):
        """Convert protobuf FileChange to domain."""
        pb_change = pb.FileChange()
        pb_change.filename = "test.py"
        pb_change.status = pb.FileChange.ChangeStatus.MODIFIED
        pb_change.additions = 10
        pb_change.deletions = 5
        pb_change.patch = "diff content"
        
        result = mapper.file_change_from_pb(pb_change)
        
        assert result.filename == "test.py"
        assert result.status == FileChangeStatus.MODIFIED
        assert result.additions == 10
        assert result.deletions == 5

    def test_file_content_from_pb(self, mapper):
        """Convert protobuf FileContent to domain."""
        pb_content = pb.FileContent()
        pb_content.path = "test.py"
        pb_content.content = "code content"
        pb_content.name = "test.py"
        pb_content.size = 100
        
        result = mapper.file_content_from_pb(pb_content)
        
        assert result.path == "test.py"
        assert result.content == "code content"
        assert result.size == 100


# ───────────────────────── Task Metadata Tests ─────────────────────────

class TestTaskMetadataConversion:
    def test_task_metadata_from_pb(self, mapper):
        """Convert protobuf TaskMetadata to domain."""
        pb_meta = pb.TaskMetadata()
        task_id = str(uuid4())
        pb_meta.task_id = task_id
        pb_meta.correlation_id = "corr-123"
        pb_meta.task_type = pb.TaskType.INITIALIZE
        pb_meta.source_service = "test-service"
        pb_meta.created_at.FromDatetime(datetime(2024, 1, 1, 12, 0, 0, tzinfo=timezone.utc))
        pb_meta.priority = 3
        pb_meta.labels["env"] = "test"
        
        result = mapper.task_metadata_from_pb(pb_meta)
        
        assert str(result.task_id) == task_id
        assert result.correlation_id == "corr-123"
        assert result.task_type == TaskType.INITIALIZE
        assert result.source_service == "test-service"
        assert result.priority == 3
        assert result.labels["env"] == "test"

    def test_task_metadata_from_pb_with_defaults(self, mapper):
        """Convert protobuf TaskMetadata with missing optional fields."""
        pb_meta = pb.TaskMetadata()
        pb_meta.task_id = str(uuid4())
        pb_meta.task_type = pb.TaskType.UPDATE
        pb_meta.created_at.FromDatetime(datetime.now(timezone.utc))
        
        result = mapper.task_metadata_from_pb(pb_meta)
        
        assert result.source_service == "unknown"
        assert result.priority == 5


# ───────────────────────── Task Conversion Tests ─────────────────────────

class TestTaskConversion:
    def test_task_from_initialize(self, mapper):
        """Convert InitializeTask protobuf to domain."""
        pb_task = pb.InitializeTask()
        pb_task.metadata.task_id = str(uuid4())
        pb_task.metadata.task_type = pb.TaskType.INITIALIZE
        pb_task.metadata.source_service = "test"
        pb_task.metadata.created_at.FromDatetime(datetime.now(timezone.utc))
        
        pb_task.repository.name = "repo"
        pb_task.repository.owner = "owner"
        pb_task.repository.full_name = "owner/repo"
        pb_task.repository.clone_url = "https://github.com/owner/repo.git"
        pb_task.repository.html_url = "https://github.com/owner/repo"
        pb_task.repository.default_branch = "main"
        
        pb_task.installation.id = "inst-123"
        
        result = mapper.task_from_initialize(pb_task)
        
        assert isinstance(result, DocumentationTask)
        assert result.repository.name == "repo"
        assert result.installation_id == "inst-123"
        assert len(result.file_changes) == 0

    def test_task_from_update(self, mapper):
        """Convert UpdateTask protobuf to domain."""
        pb_task = pb.UpdateTask()
        pb_task.metadata.task_id = str(uuid4())
        pb_task.metadata.task_type = pb.TaskType.UPDATE
        pb_task.metadata.source_service = "test"
        pb_task.metadata.created_at.FromDatetime(datetime.now(timezone.utc))
        
        pb_task.repository.name = "repo"
        pb_task.repository.owner = "owner"
        pb_task.repository.full_name = "owner/repo"
        pb_task.repository.clone_url = "https://github.com/owner/repo.git"
        pb_task.repository.html_url = "https://github.com/owner/repo"
        pb_task.repository.default_branch = "main"
        
        # Add file change
        fc = pb_task.changed_files.add()
        fc.filename = "test.py"
        fc.status = pb.FileChange.ChangeStatus.MODIFIED
        fc.additions = 5
        fc.deletions = 2
        
        # Add commit
        commit = pb_task.commits.add()
        commit.message = "Update test.py"
        
        result = mapper.task_from_update(pb_task)
        
        assert isinstance(result, DocumentationTask)
        assert len(result.file_changes) == 1
        assert result.file_changes[0].filename == "test.py"
        assert "Update test.py" in result.commit_message

    def test_task_from_delete_repo(self, mapper):
        """Convert DeleteTask with repo target to domain."""
        pb_task = pb.DeleteTask()
        pb_task.metadata.task_id = str(uuid4())
        pb_task.metadata.task_type = pb.TaskType.DELETE
        pb_task.metadata.source_service = "test"
        pb_task.metadata.created_at.FromDatetime(datetime.now(timezone.utc))
        
        pb_task.project_id = "proj-123"
        pb_task.repo.repo_id = "owner/repo"
        
        result = mapper.task_from_delete(pb_task)
        
        assert isinstance(result, DocumentationTask)
        assert result.delete_repo_id == "owner/repo"
        assert result.project_id == "proj-123"

    def test_task_from_delete_project(self, mapper):
        """Convert DeleteTask with project target to domain."""
        pb_task = pb.DeleteTask()
        pb_task.metadata.task_id = str(uuid4())
        pb_task.metadata.task_type = pb.TaskType.DELETE
        pb_task.metadata.source_service = "test"
        pb_task.metadata.created_at.FromDatetime(datetime.now(timezone.utc))
        
        pb_task.project_id = "proj-123"
        pb_task.project.delete_project = True
        
        result = mapper.task_from_delete(pb_task)
        
        assert isinstance(result, DocumentationTask)
        assert result.delete_project is True

    def test_task_from_wrapper_initialize(self, mapper):
        """Convert TaskWrapper with initialize task."""
        wrapper = pb.TaskWrapper()
        wrapper.project_id = "proj-123"
        
        init_task = wrapper.initialize_task
        init_task.metadata.task_id = str(uuid4())
        init_task.metadata.task_type = pb.TaskType.INITIALIZE
        init_task.metadata.source_service = "test"
        init_task.metadata.created_at.FromDatetime(datetime.now(timezone.utc))
        
        init_task.repository.name = "repo"
        init_task.repository.owner = "owner"
        init_task.repository.full_name = "owner/repo"
        init_task.repository.clone_url = "https://github.com/owner/repo.git"
        init_task.repository.html_url = "https://github.com/owner/repo"
        init_task.repository.default_branch = "main"
        
        result = mapper.task_from_wrapper(wrapper)
        
        assert isinstance(result, DocumentationTask)
        assert result.project_id == "proj-123"
        assert result.repository.name == "repo"

    def test_task_from_wrapper_raises_on_unsupported(self, mapper):
        """TaskWrapper with unsupported task type raises error."""
        wrapper = pb.TaskWrapper()
        wrapper.project_init_task.project_id = "proj-123"
        
        with pytest.raises(ValueError, match="not supported"):
            mapper.task_from_wrapper(wrapper)


# ───────────────────────── MultiAgentTask Tests ─────────────────────────

class TestMultiAgentTaskCreation:
    def test_create_multi_agent_task_basic(self, mapper, sample_repository):
        """Create basic MultiAgentTask from DocumentationTask."""
        task_id = uuid4()
        metadata = TaskMetadata(
            task_id=task_id,
            correlation_id="corr-123",
            task_type=TaskType.UPDATE,
            source_service="test",
            created_at=datetime.now(timezone.utc),
            priority=5,
        )
        
        task = DocumentationTask(
            metadata=metadata,
            repository=sample_repository,
            installation_id="inst-123",
            file_changes=[],
            file_contents={},
            status=TaskStatus.PENDING,
        )
        
        result = mapper.create_multi_agent_task(task, TaskStatus.COMPLETED)
        
        assert result.task_id == str(task_id)
        assert result.status == pb.MultiAgentTask.TaskStatus.SUCCESS
        assert result.installation_id == "inst-123"

    def test_create_multi_agent_task_with_commits(self, mapper, sample_repository):
        """Create MultiAgentTask with commit info."""
        metadata = TaskMetadata(
            task_id=uuid4(),
            task_type=TaskType.UPDATE,
            source_service="test",
            created_at=datetime.now(timezone.utc),
        )
        
        task = DocumentationTask(
            metadata=metadata,
            repository=sample_repository,
            installation_id="inst-123",
            file_changes=[],
            file_contents={},
            status=TaskStatus.PENDING,
        )
        
        result = mapper.create_multi_agent_task(
            task,
            TaskStatus.COMPLETED,
            commit_sha=["abc123"],
            commit_message=["Update docs"],
            pull_request_url="https://github.com/pr/1",
        )
        
        assert "abc123" in result.commit_sha
        assert "Update docs" in result.commit_message
        assert result.pull_request_url == "https://github.com/pr/1"

    def test_create_multi_agent_task_with_indexing_result(self, mapper, sample_repository, sample_node):
        """Create MultiAgentTask with IndexingResult."""
        metadata = TaskMetadata(
            task_id=uuid4(),
            task_type=TaskType.UPDATE,
            source_service="test",
            created_at=datetime.now(timezone.utc),
        )
        
        task = DocumentationTask(
            metadata=metadata,
            repository=sample_repository,
            installation_id="inst-123",
            file_changes=[],
            file_contents={},
            status=TaskStatus.PENDING,
        )
        
        indexing_result = IndexingResult(
            repo_id="test-repo",
            added=[sample_node],
            modified=[sample_node],
            deleted=[sample_node],
            code_files=[],
        )
        
        result = mapper.create_multi_agent_task(
            task,
            TaskStatus.COMPLETED,
            indexing_result=indexing_result,
        )
        
        assert result.repo_id == "test-repo"
        assert len(result.added) == 1
        assert len(result.modified) == 1
        assert len(result.deleted) == 1

    def test_create_multi_agent_task_with_errors(self, mapper, sample_repository):
        """Create MultiAgentTask with errors."""
        metadata = TaskMetadata(
            task_id=uuid4(),
            task_type=TaskType.UPDATE,
            source_service="test",
            created_at=datetime.now(timezone.utc),
        )
        
        task = DocumentationTask(
            metadata=metadata,
            repository=sample_repository,
            installation_id="inst-123",
            file_changes=[],
            file_contents={},
            status=TaskStatus.PENDING,
        )
        
        errors = [
            {
                "code": "PARSE_ERROR",
                "message": "Failed to parse file",
                "stack_trace": "line 1\nline 2",
                "context": {"file": "test.py"},
            }
        ]
        
        result = mapper.create_multi_agent_task(
            task,
            TaskStatus.FAILED,
            errors=errors,
        )
        
        assert result.status == pb.MultiAgentTask.TaskStatus.FAILED
        assert len(result.errors) == 1
        assert result.errors[0].code == "PARSE_ERROR"
        assert result.errors[0].message == "Failed to parse file"
        assert "line 1" in result.errors[0].stack_trace
        assert result.errors[0].context["file"] == "test.py"
