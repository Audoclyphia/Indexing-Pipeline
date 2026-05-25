"""
Protobuf <-> Domain Entity Mapper

Handles conversion between protobuf messages and Python domain entities.
"""

from typing import Dict, Any, List
from src.schemas.entities.indexing_result import IndexingResult
from datetime import datetime, timezone
from uuid import UUID
import logging
import json

from google.protobuf.timestamp_pb2 import Timestamp
from .generated import documentation_service_pb2 as pb
from ....schemas.entities.task import (
    DocumentationTask,
    TaskMetadata,
    FileChange,
    FileContent,
    FileChangeStatus
)
from ....schemas.entities.file import File
from ....schemas.entities.repository import Repository
from ....schemas.enums.task_type import TaskType, TaskStatus
from ....schemas.node import Node


logger = logging.getLogger(__name__)


class ProtobufMapper:
    """Maps between protobuf messages and domain entities."""
    
    # ==================== Timestamp Helpers ====================
    
    @staticmethod
    def timestamp_to_datetime(ts: Timestamp) -> datetime:
        """Convert protobuf Timestamp to Python datetime."""
        if ts.seconds == 0 and ts.nanos == 0:
            return datetime.now(timezone.utc)
        return datetime.fromtimestamp(ts.seconds + ts.nanos / 1e9, tz=timezone.utc)
    
    @staticmethod
    def datetime_to_timestamp(dt: datetime) -> Timestamp:
        """Convert Python datetime to protobuf Timestamp."""
        ts = Timestamp()
        ts.FromDatetime(dt)
        return ts
    
    # ==================== Enum Mappings ====================
    
    @staticmethod
    def pb_task_type_to_domain(pb_type: pb.TaskType) -> TaskType:
        """Convert protobuf TaskType to domain TaskType."""
        mapping = {
            pb.TaskType.UNKNOWN_TASK: TaskType.UNKNOWN,
            pb.TaskType.INITIALIZE: TaskType.INITIALIZE,
            pb.TaskType.UPDATE: TaskType.UPDATE,
            pb.TaskType.REGENERATE: TaskType.REGENERATE,
            pb.TaskType.VALIDATE: TaskType.UNKNOWN,  # Map to closest
            pb.TaskType.REPARSE: TaskType.REPARSE,
            pb.TaskType.DELETE: TaskType.DELETE,
        }
        return mapping.get(pb_type, TaskType.UNKNOWN)
    
    @staticmethod
    def domain_task_type_to_pb(domain_type: TaskType) -> pb.TaskType:
        """Convert domain TaskType to protobuf TaskType."""
        mapping = {
            TaskType.UNKNOWN: pb.TaskType.UNKNOWN_TASK,
            TaskType.INITIALIZE: pb.TaskType.INITIALIZE,
            TaskType.UPDATE: pb.TaskType.UPDATE,
            TaskType.REGENERATE: pb.TaskType.REGENERATE,
            TaskType.REPARSE: pb.TaskType.REPARSE,
            TaskType.DELETE: pb.TaskType.DELETE,
            TaskType.PARTIAL: pb.TaskType.UPDATE,  # Map to closest
        }
        return mapping.get(domain_type, pb.TaskType.UNKNOWN_TASK)
    
    @staticmethod
    def pb_file_status_to_domain(pb_status: pb.FileChange.ChangeStatus) -> FileChangeStatus:
        """Convert protobuf ChangeStatus to domain FileChangeStatus."""
        mapping = {
            pb.FileChange.ChangeStatus.ADDED: FileChangeStatus.ADDED,
            pb.FileChange.ChangeStatus.MODIFIED: FileChangeStatus.MODIFIED,
            pb.FileChange.ChangeStatus.DELETED: FileChangeStatus.DELETED,
            pb.FileChange.ChangeStatus.RENAMED: FileChangeStatus.RENAMED,
        }
        return mapping.get(pb_status, FileChangeStatus.MODIFIED)
    
    @staticmethod
    def domain_node_kind_to_pb(kind) -> pb.NodeKind:
        """Convert domain NodeKind string to protobuf NodeKind."""
        mapping = {
            "REPOSITORY": pb.NodeKind.REPOSITORY,
            "FILE": pb.NodeKind.FILE,
            "MODULE": pb.NodeKind.MODULE,
            "CLASS": pb.NodeKind.CLASS,
            "INTERFACE": pb.NodeKind.INTERFACE,
            "FUNCTION": pb.NodeKind.FUNCTION,
            "ENDPOINT": pb.NodeKind.ENDPOINT,
            "CLUSTER": pb.NodeKind.CLUSTER,
        }
        kind_str = kind.value if hasattr(kind, 'value') else str(kind)
        if isinstance(kind_str, str) and "." in kind_str:
            kind_str = kind_str.split(".")[-1]
        return mapping.get(str(kind_str).upper(), pb.NodeKind.FILE)

    @classmethod
    def node_to_pb(cls, node: Node) -> pb.Node:
        """Convert domain Node to protobuf Node."""
        pb_node = pb.Node()
        pb_node.uri = node.uri
        pb_node.project_id = node.project_id
        pb_node.repo_id = node.repo_id
        pb_node.name = node.name
        pb_node.kind = cls.domain_node_kind_to_pb(node.kind)
        pb_node.file_path = node.file_path
        if node.language:
            pb_node.language = node.language
        if node.code_snippet:
            pb_node.code_snippet = node.code_snippet
        if node.summary:
            pb_node.semantic_summary.purpose = node.summary.purpose
            pb_node.semantic_summary.feature_domain = node.summary.feature_domain
            if node.summary.complexity_score is not None:
                pb_node.semantic_summary.complexity_score = node.summary.complexity_score
        if node.metadata:
            pb_node.metadata = json.dumps(node.metadata)
        return pb_node

    @staticmethod
    def domain_task_status_to_pb(status: TaskStatus) -> pb.MultiAgentTask.TaskStatus:
        """Convert domain TaskStatus to MultiAgentTask protobuf TaskStatus."""
        mapping = {
            TaskStatus.COMPLETED: pb.MultiAgentTask.TaskStatus.SUCCESS,
            TaskStatus.PARTIAL_SUCCESS: pb.MultiAgentTask.TaskStatus.PARTIAL_SUCCESS,
            TaskStatus.FAILED: pb.MultiAgentTask.TaskStatus.FAILED,
            TaskStatus.CANCELLED: pb.MultiAgentTask.TaskStatus.CANCELLED,
            TaskStatus.TIMEOUT: pb.MultiAgentTask.TaskStatus.TIMEOUT,
            TaskStatus.PENDING: pb.MultiAgentTask.TaskStatus.SUCCESS,
            TaskStatus.IN_PROGRESS: pb.MultiAgentTask.TaskStatus.SUCCESS,
        }
        return mapping.get(status, pb.MultiAgentTask.TaskStatus.FAILED)

    @staticmethod
    def domain_change_status_to_pb(status: Any) -> pb.ChangeStatus:
        """Convert domain/file status to protobuf ChangeStatus."""
        mapping = {
            FileChangeStatus.ADDED: pb.ChangeStatus.ADDED,
            FileChangeStatus.MODIFIED: pb.ChangeStatus.MODIFIED,
            FileChangeStatus.DELETED: pb.ChangeStatus.DELETED,
            FileChangeStatus.RENAMED: pb.ChangeStatus.RENAMED,
            "ADDED": pb.ChangeStatus.ADDED,
            "MODIFIED": pb.ChangeStatus.MODIFIED,
            "DELETED": pb.ChangeStatus.DELETED,
            "RENAMED": pb.ChangeStatus.RENAMED,
        }

        if isinstance(status, str):
            status = status.upper()

        return mapping.get(status, pb.ChangeStatus.MODIFIED)

    @classmethod
    def code_file_to_pb(cls, code_file: File) -> pb.CodeFile:
        """Convert domain File to protobuf CodeFile."""
        pb_file = pb.CodeFile()
        pb_file.path = code_file.path or ""
        pb_file.content = code_file.content or ""
        pb_file.language = str(code_file.language or "")
        pb_file.state = cls.domain_change_status_to_pb(code_file.status)
        return pb_file
    
    # ==================== From Protobuf ====================
    
    @classmethod
    def repository_from_pb(cls, pb_repo: pb.Repository) -> Repository:
        """Convert protobuf Repository to domain Repository."""
        return Repository(
            name=pb_repo.name,
            owner=pb_repo.owner,
            full_name=pb_repo.full_name,
            clone_url=pb_repo.clone_url,
            html_url=pb_repo.html_url,
            default_branch=pb_repo.default_branch,
            description=pb_repo.description if pb_repo.HasField('description') else None,
            language=pb_repo.language if pb_repo.HasField('language') else None,
            topics=list(pb_repo.topics),
            is_private=pb_repo.is_private,
            size=pb_repo.size,
            forks_count=pb_repo.forks_count,
            stargazers_count=pb_repo.stargazers_count,
            watchers_count=pb_repo.watchers_count,
            open_issues_count=pb_repo.open_issues_count,
        )

    @staticmethod
    def repository_from_delete(repo_full_name: str, project_id: str) -> Repository:
        """Build a minimal repository object for delete tasks."""
        full_name = repo_full_name or (f"project://{project_id}" if project_id else "project://unknown")
        owner = ""
        name = ""

        if repo_full_name and "/" in repo_full_name:
            owner, name = repo_full_name.split("/", 1)
        elif repo_full_name:
            name = repo_full_name

        return Repository(
            name=name or full_name,
            owner=owner or "unknown",
            full_name=full_name,
            clone_url="",
            html_url="",
            default_branch="main",
            description=None,
            language=None,
            topics=[],
            is_private=False,
            size=0,
            forks_count=0,
            stargazers_count=0,
            watchers_count=0,
            open_issues_count=0,
        )
    
    @classmethod
    def task_metadata_from_pb(cls, pb_meta: pb.TaskMetadata) -> TaskMetadata:
        """Convert protobuf TaskMetadata to domain TaskMetadata."""
        return TaskMetadata(
            task_id=UUID(pb_meta.task_id) if pb_meta.task_id else None,
            correlation_id=pb_meta.correlation_id or None,
            task_type=cls.pb_task_type_to_domain(pb_meta.task_type),
            source_service=pb_meta.source_service or "unknown",
            created_at=cls.timestamp_to_datetime(pb_meta.created_at),
            scheduled_for=cls.timestamp_to_datetime(pb_meta.scheduled_for) if pb_meta.HasField('scheduled_for') else None,
            priority=pb_meta.priority if pb_meta.priority else 5,
            labels=dict(pb_meta.labels),
        )
    
    @classmethod
    def file_change_from_pb(cls, pb_change: pb.FileChange) -> FileChange:
        """Convert protobuf FileChange to domain FileChange."""
        return FileChange(
            filename=pb_change.filename,
            status=cls.pb_file_status_to_domain(pb_change.status),
            additions=pb_change.additions,
            deletions=pb_change.deletions,
            patch=pb_change.patch or None,
            previous_filename=pb_change.previous_filename if pb_change.HasField('previous_filename') else None,
        )
    
    @classmethod
    def file_content_from_pb(cls, pb_content: pb.FileContent) -> FileContent:
        """Convert protobuf FileContent to domain FileContent."""
        return FileContent(
            path=pb_content.path,
            content=pb_content.content,
            name=pb_content.name or "",
            encoding=pb_content.encoding or "utf-8",
            size=pb_content.size,
            sha=pb_content.sha or None,
        )
    
    @classmethod
    def task_from_initialize(cls, pb_task: pb.InitializeTask) -> DocumentationTask:
        """Convert InitializeTask protobuf to domain DocumentationTask."""
        metadata = cls.task_metadata_from_pb(pb_task.metadata)
        repository = cls.repository_from_pb(pb_task.repository)
        
        # Extract file contents from key_files and sample_files
        file_contents = {}
        for fc in pb_task.key_files:
            file_contents[fc.path] = cls.file_content_from_pb(fc)
        for fc in pb_task.sample_files:
            file_contents[fc.path] = cls.file_content_from_pb(fc)
        
        return DocumentationTask(
            metadata=metadata,
            repository=repository,
            installation_id=pb_task.installation.id if pb_task.HasField('installation') else "",
            file_changes=[],  # Initialize tasks don't have file changes
            file_contents=file_contents,
            status=TaskStatus.PENDING,
        )
    
    @classmethod
    def task_from_update(cls, pb_task: pb.UpdateTask) -> DocumentationTask:
        """Convert UpdateTask protobuf to domain DocumentationTask."""
        metadata = cls.task_metadata_from_pb(pb_task.metadata)
        repository = cls.repository_from_pb(pb_task.repository)
        
        # Extract file changes
        file_changes = [cls.file_change_from_pb(fc) for fc in pb_task.changed_files]
        
        # Extract file contents
        file_contents = {
            path: cls.file_content_from_pb(fc) 
            for path, fc in pb_task.file_contents.items()
        }
        
        commit_messages = [commit.message for commit in pb_task.commits]
        logger.info(f"Commit messages: {commit_messages}")
        
        return DocumentationTask(
            metadata=metadata,
            repository=repository,
            installation_id=pb_task.installation.id if pb_task.HasField('installation') else "",
            file_changes=file_changes,
            file_contents=file_contents,
            status=TaskStatus.PENDING,
            commit_message=commit_messages,
        )

    @classmethod
    def task_from_delete(cls, pb_task: pb.DeleteTask) -> DocumentationTask:
        """Convert DeleteTask protobuf to domain DocumentationTask."""
        metadata = cls.task_metadata_from_pb(pb_task.metadata)
        target = pb_task.WhichOneof("target")

        repo_full_name = ""
        delete_project = False
        if target == "repo":
            repo_full_name = pb_task.repo.repo_id
        elif target == "project":
            delete_project = pb_task.project.delete_project
        else:
            raise ValueError("DeleteTask is missing a target")

        repository = cls.repository_from_delete(repo_full_name, pb_task.project_id)

        return DocumentationTask(
            metadata=metadata,
            repository=repository,
            installation_id="",
            project_id=pb_task.project_id,
            delete_repo_id=repo_full_name or None,
            delete_project=bool(delete_project),
            file_changes=[],
            file_contents={},
            status=TaskStatus.PENDING,
        )
    
    @classmethod
    def task_from_wrapper(cls, wrapper: pb.TaskWrapper) -> DocumentationTask:
        """Convert TaskWrapper protobuf to domain DocumentationTask."""
        task_field = wrapper.WhichOneof('task')
        
        if task_field == 'initialize_task':
            task = cls.task_from_initialize(wrapper.initialize_task)
        elif task_field == 'update_task':
            task = cls.task_from_update(wrapper.update_task)
        elif task_field == 'delete_task':
            task = cls.task_from_delete(wrapper.delete_task)
        elif task_field == 'project_init_task':
            raise ValueError("project_init_task is not supported by the indexing worker")
        elif task_field == 'multi_agent_task':
            pb_task = wrapper.multi_agent_task
            metadata = TaskMetadata(
                task_id=UUID(pb_task.task_id) if pb_task.task_id else None,
                correlation_id=None,
                task_type=TaskType.UPDATE,
                source_service="multi_agent_retry",
                created_at=cls.timestamp_to_datetime(pb_task.started_at) if pb_task.HasField('started_at') else datetime.now(timezone.utc),
                priority=5,
                labels={},
            )
            repository = cls.repository_from_pb(pb_task.repository)
            file_contents = {}
            for fc in pb_task.files:
                file_contents[fc.path] = FileContent(
                    path=fc.path,
                    content=fc.content,
                    name=fc.path.split("/")[-1] if "/" in fc.path else fc.path,
                    encoding="utf-8",
                    size=len(fc.content.encode('utf-8')) if fc.content else 0,
                    sha=None
                )
            task = DocumentationTask(
                metadata=metadata,
                repository=repository,
                installation_id=pb_task.installation_id,
                file_changes=[],
                file_contents=file_contents,
                status=TaskStatus.PENDING,
                commit_message=list(pb_task.commit_message),
            )
        else:
            raise ValueError(f"Unknown task type in wrapper: {task_field}")
        task.project_id = wrapper.project_id
        logger.info(f"Project ID: {task.project_id}")
        return task
    
    # ==================== To Protobuf ====================
    
    @classmethod
    def repository_to_pb(cls, repo: Repository) -> pb.Repository:
        """Convert domain Repository to protobuf Repository."""
        pb_repo = pb.Repository()
        pb_repo.name = repo.name
        pb_repo.owner = repo.owner
        pb_repo.full_name = repo.full_name
        pb_repo.clone_url = repo.clone_url
        pb_repo.html_url = repo.html_url
        pb_repo.default_branch = repo.default_branch
        if repo.description:
            pb_repo.description = repo.description
        if repo.language:
            pb_repo.language = repo.language
        pb_repo.topics.extend(repo.topics)
        pb_repo.is_private = repo.is_private
        pb_repo.size = repo.size
        pb_repo.forks_count = repo.forks_count
        pb_repo.stargazers_count = repo.stargazers_count
        pb_repo.watchers_count = repo.watchers_count
        pb_repo.open_issues_count = repo.open_issues_count
        return pb_repo
    
    @classmethod
    def create_multi_agent_task(
        cls,
        task: DocumentationTask,
        status: TaskStatus,
        commit_sha: List[str] = None,
        commit_message: List[str] = None,
        indexing_result: IndexingResult = None,
        pull_request_url: str = None,
        errors: List[Dict[str, Any]] = None
    ) -> pb.MultiAgentTask:
        """Create a MultiAgentTask protobuf message."""
        multi_agent_task = pb.MultiAgentTask()
        
        # Task identifiers
        multi_agent_task.task_id = str(task.metadata.task_id)
        multi_agent_task.task_type = cls.domain_task_type_to_pb(task.metadata.task_type)
        multi_agent_task.status = cls.domain_task_status_to_pb(status)
        multi_agent_task.repo_id = task.repository.identifier
        
        # Repository context
        multi_agent_task.repository.CopyFrom(cls.repository_to_pb(task.repository))
        multi_agent_task.installation_id = task.installation_id or ""
        
        # Git info
        if commit_sha:
            multi_agent_task.commit_sha.extend(commit_sha)
        if pull_request_url:
            multi_agent_task.pull_request_url = pull_request_url
        if commit_message:
            multi_agent_task.commit_message.extend(commit_message)
           
        if indexing_result:
            if indexing_result.repo_id:
                multi_agent_task.repo_id = indexing_result.repo_id

            if indexing_result.added:
                for added_item in indexing_result.added:
                    if isinstance(added_item, Node):
                        multi_agent_task.added.append(added_item.uri)
                    else:
                        multi_agent_task.added.append(str(added_item))

            if indexing_result.modified:
                multi_agent_task.modified.extend([cls.node_to_pb(n) for n in indexing_result.modified])

            if indexing_result.deleted:
                multi_agent_task.deleted.extend([cls.node_to_pb(n) for n in indexing_result.deleted])

            if indexing_result.code_files:
                multi_agent_task.files.extend([
                    cls.code_file_to_pb(code_file) for code_file in indexing_result.code_files
                ])

        if errors:
            for err in errors:
                pb_error = multi_agent_task.errors.add()
                pb_error.code = str(err.get('code', 'UNKNOWN_ERROR'))
                pb_error.message = str(err.get('message', 'Unknown error'))

                stack_trace = err.get('stack_trace')
                if stack_trace:
                    pb_error.stack_trace = str(stack_trace)

                context = err.get('context')
                if isinstance(context, dict):
                    pb_error.context.update({str(k): str(v) for k, v in context.items()})

        # Timestamps
        multi_agent_task.started_at.CopyFrom(cls.datetime_to_timestamp(task.metadata.created_at))
        multi_agent_task.completed_at.CopyFrom(cls.datetime_to_timestamp(datetime.now(timezone.utc)))
        
        return multi_agent_task


# Singleton instance for convenience
mapper = ProtobufMapper()
