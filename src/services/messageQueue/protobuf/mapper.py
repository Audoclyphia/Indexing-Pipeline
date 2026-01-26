"""
Protobuf <-> Domain Entity Mapper

Handles conversion between protobuf messages and Python domain entities.
"""

from typing import Dict, Any, List, Optional
from datetime import datetime, timezone
from uuid import UUID
import logging

from google.protobuf.timestamp_pb2 import Timestamp
from google.protobuf.message import Message

from .generated import documentation_service_pb2 as pb
from ....schemas.entities.task import (
    DocumentationTask,
    TaskMetadata,
    FileChange,
    FileContent,
    FileChangeStatus
)
from ....schemas.entities.repository import Repository
from ....schemas.enums.task_type import TaskType, TaskStatus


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
    def domain_task_status_to_pb(status: TaskStatus) -> pb.TaskResult.TaskStatus:
        """Convert domain TaskStatus to protobuf TaskStatus."""
        mapping = {
            TaskStatus.COMPLETED: pb.TaskResult.TaskStatus.SUCCESS,
            TaskStatus.FAILED: pb.TaskResult.TaskStatus.FAILED,
            TaskStatus.CANCELLED: pb.TaskResult.TaskStatus.CANCELLED,
            TaskStatus.PENDING: pb.TaskResult.TaskStatus.SUCCESS,  # Map to closest
            TaskStatus.IN_PROGRESS: pb.TaskResult.TaskStatus.SUCCESS,
        }
        return mapping.get(status, pb.TaskResult.TaskStatus.FAILED)
    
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
    
    @classmethod
    def task_metadata_from_pb(cls, pb_meta: pb.TaskMetadata) -> TaskMetadata:
        """Convert protobuf TaskMetadata to domain TaskMetadata."""
        return TaskMetadata(
            task_id=UUID(pb_meta.task_id) if pb_meta.task_id else None,
            correlation_id=pb_meta.correlation_id or None,
            task_type=cls.pb_task_type_to_domain(pb_meta.task_type),
            source_service=pb_meta.source_service or "unknown",
            created_at=cls.timestamp_to_datetime(pb_meta.created_at),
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
        
        # Extract config
        config = cls._config_from_pb(pb_task.config) if pb_task.HasField('config') else {}
        
        return DocumentationTask(
            metadata=metadata,
            repository=repository,
            installation_id=pb_task.installation.id if pb_task.HasField('installation') else "",
            file_changes=[],  # Initialize tasks don't have file changes
            file_contents=file_contents,
            config=config,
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
        
        # Extract config
        config = cls._config_from_pb(pb_task.config) if pb_task.HasField('config') else {}
        
        return DocumentationTask(
            metadata=metadata,
            repository=repository,
            installation_id=pb_task.installation.id if pb_task.HasField('installation') else "",
            file_changes=file_changes,
            file_contents=file_contents,
            config=config,
            status=TaskStatus.PENDING,
        )
    
    @classmethod
    def task_from_wrapper(cls, wrapper: pb.TaskWrapper) -> DocumentationTask:
        """Convert TaskWrapper protobuf to domain DocumentationTask."""
        task_field = wrapper.WhichOneof('task')
        
        if task_field == 'initialize_task':
            return cls.task_from_initialize(wrapper.initialize_task)
        elif task_field == 'update_task':
            return cls.task_from_update(wrapper.update_task)
        else:
            raise ValueError(f"Unknown task type in wrapper: {task_field}")
    
    @classmethod
    def _config_from_pb(cls, pb_config: pb.DocumentationConfig) -> Dict[str, Any]:
        """Extract configuration from protobuf."""
        return {
            'include_examples': pb_config.include_examples,
            'include_diagrams': pb_config.include_diagrams,
            'generate_api_docs': pb_config.generate_api_docs,
            'generate_readme': pb_config.generate_readme,
            'generate_contributing': pb_config.generate_contributing,
            'generate_changelog': pb_config.generate_changelog,
            'tone': pb_config.tone or 'technical',
            'language': pb_config.language or 'en',
            'target_branch': pb_config.target_branch,
            'create_pull_request': pb_config.create_pull_request,
            'model_name': pb_config.model_name,
            'temperature': pb_config.temperature,
            'max_tokens': pb_config.max_tokens,
        }
    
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
    def create_task_result(
        cls,
        task: DocumentationTask,
        status: TaskStatus,
        generated_files: List[Dict[str, Any]] = None,
        errors: List[Dict[str, Any]] = None,
        warnings: List[str] = None,
        stats: Dict[str, Any] = None,
        commit_sha: str = None,
        pull_request_url: str = None,
    ) -> pb.TaskResult:
        """Create a TaskResult protobuf message."""
        result = pb.TaskResult()
        
        # Task identifiers
        result.task_id = str(task.metadata.task_id)
        result.correlation_id = task.metadata.correlation_id or ""
        result.status = cls.domain_task_status_to_pb(status)
        
        # Repository context
        result.repository.CopyFrom(cls.repository_to_pb(task.repository))
        result.installation_id = task.installation_id
        
        # Generated files
        if generated_files:
            for file_data in generated_files:
                doc_file = result.generated_files.add()
                doc_file.path = file_data.get('path', '')
                doc_file.content = file_data.get('content', '')
                doc_file.is_main_readme = file_data.get('is_main_readme', False)
                if 'warnings' in file_data:
                    doc_file.warnings.extend(file_data['warnings'])
        
        # Errors
        if errors:
            for err in errors:
                error_detail = result.errors.add()
                error_detail.code = err.get('code', 'UNKNOWN')
                error_detail.message = err.get('message', '')
                if 'stack_trace' in err:
                    error_detail.stack_trace = err['stack_trace']
        
        # Warnings
        if warnings:
            result.warnings.extend(warnings)
        
        # Stats
        if stats:
            result.stats.total_files = stats.get('total_files', 0)
            result.stats.total_tokens = stats.get('total_tokens', 0)
            result.stats.api_calls = stats.get('api_calls', 0)
            result.stats.processing_time_seconds = stats.get('processing_time', 0.0)
        
        # Git info
        if commit_sha:
            result.commit_sha = commit_sha
        if pull_request_url:
            result.pull_request_url = pull_request_url
        
        # Timestamps
        result.started_at.CopyFrom(cls.datetime_to_timestamp(task.metadata.created_at))
        result.completed_at.CopyFrom(cls.datetime_to_timestamp(datetime.now(timezone.utc)))
        
        return result


# Singleton instance for convenience
mapper = ProtobufMapper()
