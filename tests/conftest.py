"""
Global pytest fixtures shared across all test levels.
"""
import pytest
from unittest.mock import MagicMock, Mock
from typing import List, Dict, Any
from datetime import datetime

from src.schemas.node import Node, NodeKind, SemanticSummary
from src.schemas.relation import Relation
from src.core.config import Settings


@pytest.fixture
def mock_settings():
    """A Settings object with all external services replaced by mocks."""
    from src.schemas.entities.repository import Repository
    
    settings = Settings()
    # Set a mock repository
    settings.repository = Repository(
        name="test_repo",
        owner="test_owner",
        full_name="test_owner/test_repo",
        clone_url="https://github.com/test_owner/test_repo.git",
        html_url="https://github.com/test_owner/test_repo",
        default_branch="main"
    )
    # Override instances to prevent real connections
    settings._llm_instance = None
    settings._embed_model_instance = None
    settings._code_embed_model_instance = None
    settings._knowledge_graph_instance = None
    return settings


@pytest.fixture
def mock_kg():
    """A MagicMock implementing KnowledgeGraphBase."""
    kg = MagicMock()
    kg.add_node = MagicMock(return_value=None)
    kg.add_relation = MagicMock(return_value=None)
    kg.build_graph = MagicMock(return_value=None)
    kg.delete_file_and_contents = MagicMock(return_value=None)
    kg.delete_outgoing_relations = MagicMock(return_value=None)
    kg.delete_repo = MagicMock(return_value=None)
    kg.get_all_nodes_uri = MagicMock(return_value=[])
    kg.get_file_nodes_batch = MagicMock(return_value={})
    kg.close = MagicMock(return_value=None)
    return kg


@pytest.fixture
def mock_llm():
    """A MagicMock implementing LLMBase."""
    llm = MagicMock()
    llm.call = MagicMock(return_value="Mock LLM response")
    llm.flush_stats = MagicMock(return_value={
        "call_count": 0,
        "total_tokens": 0,
        "latency_ms": 0.0,
        "success_count": 0,
        "failure_count": 0,
        "error_details": []
    })
    return llm


@pytest.fixture
def mock_embed_model():
    """A MagicMock returning fixed-length float lists."""
    model = MagicMock()
    model.encode = MagicMock(return_value=[0.1] * 768)
    return model


@pytest.fixture
def mock_code_embed_model():
    """A MagicMock for code embeddings returning fixed-length float lists."""
    model = MagicMock()
    model.encode = MagicMock(return_value=[0.2] * 768)
    return model


def make_node(
    uri: str,
    kind: NodeKind,
    name: str = "test_node",
    repo_id: str = "test_repo",
    file_path: str = "test/file.py",
    start_line: int = 1,
    end_line: int = 10,
    code_snippet: str = "def test(): pass",
    code_hash: str = "abc123",
    summary: SemanticSummary = None,
    text_embedding: List[float] = None,
    code_embedding: List[float] = None,
    metadata: Dict[str, Any] = None
) -> Node:
    """Factory helper to build Node objects."""
    if summary is None:
        summary = SemanticSummary(
            purpose="Test purpose",
            functionality="Test functionality",
            relationships="Test relationships",
            implementation_details="Test implementation",
            feature_domain="Test domain",
            cross_repo_candidate=False,
            cross_repo_signals=[]
        )
    
    if metadata is None:
        metadata = {}
    
    return Node(
        uri=uri,
        repo_id=repo_id,
        kind=kind,
        name=name,
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        code_snippet=code_snippet,
        code_hash=code_hash,
        summary=summary,
        text_embedding=text_embedding,
        code_embedding=code_embedding,
        metadata=metadata
    )


def make_task(
    task_type: str = "initialize",
    task_id=None,
    repository=None,
    installation_id: str = "12345",
    project_id: str = "test_project",
    priority: int = 5,
    **kwargs
):
    """Factory helper to build DocumentationTask objects.

    Mirrors the real schema: TaskMetadata holds task_id/task_type/priority, while
    DocumentationTask holds repository/installation_id/project_id (NOT repo_id).
    """
    from src.schemas.entities.task import DocumentationTask, TaskMetadata
    from src.schemas.entities.repository import Repository
    from src.schemas.enums.task_type import TaskType

    if repository is None:
        repository = Repository(
            name="test_repo", owner="test_owner", full_name="test_owner/test_repo",
            clone_url="https://github.com/test_owner/test_repo.git",
            html_url="https://github.com/test_owner/test_repo", default_branch="main",
        )

    metadata = TaskMetadata(
        task_id=task_id,
        task_type=TaskType(task_type) if task_type else TaskType.UNKNOWN,
        priority=priority,
    )

    task = DocumentationTask(
        metadata=metadata,
        repository=repository,
        installation_id=installation_id,
        project_id=project_id,
        **kwargs
    )

    return task


# Export factory functions for direct import
__all__ = [
    'mock_settings',
    'mock_kg',
    'mock_llm',
    'mock_embed_model',
    'mock_code_embed_model',
    'make_node',
    'make_task'
]
