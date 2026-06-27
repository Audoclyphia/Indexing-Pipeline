"""
Unit tests for Writer with a mocked KnowledgeGraphBase.

The Writer wraps the knowledge graph; we inject a MagicMock KG via the config
and assert on the KG calls. A real Repository is used so repo_id resolves.
"""
import pytest
from unittest.mock import MagicMock

from src.components.graph_writer.writer import Writer
from src.core.config import Settings
from src.schemas.entities.repository import Repository
from src.schemas.entities.file import File
from src.schemas.node import Node, NodeKind
from src.schemas.relation import Relation


REPO_FULL = "test_owner/test_repo"


@pytest.fixture
def writer():
    """A Writer whose underlying KG is a MagicMock."""
    config = Settings()
    config.repository = Repository(
        name="test_repo", owner="test_owner", full_name=REPO_FULL,
        clone_url="x", html_url="x", default_branch="main",
    )
    mock_kg = MagicMock()
    # Settings is a pydantic model; bypass __setattr__ to override the method.
    object.__setattr__(config, "get_knowledge_graph", lambda: mock_kg)
    w = Writer(config=config, project_id="proj-1")
    return w, mock_kg


def _node(uri, kind, name="n"):
    return Node(
        uri=uri, repo_id=REPO_FULL, kind=kind, name=name,
        file_path="src/main.py", code_snippet="x",
    )


class TestBuildGraph:
    def test_build_graph_calls_kg_in_order(self, writer):
        w, kg = writer
        nodes = [_node("repo://r/src/main.py#MODULE:main", NodeKind.MODULE)]
        rels = [Relation(src="repo://r/src/main.py#MODULE:main",
                         dst="repo://r/src/main.py#FUNCTION:fn", type="CONTAINS")]
        deps = [_node("repo://r/requirements.txt#FILE:requirements.txt", NodeKind.FILE)]

        w.build_graph(nodes, rels, deps)

        # build_graph called first with a REPOSITORY node
        kg.build_graph.assert_called_once()
        repo_node = kg.build_graph.call_args[0][0]
        assert repo_node.kind == NodeKind.REPOSITORY
        assert repo_node.uri == f"repo://{REPO_FULL}"
        assert repo_node.project_id == "proj-1"

        # nodes added via add_node
        assert kg.add_node.call_count >= len(nodes)
        # relations added via add_relation
        assert kg.add_relation.call_count >= 1


class TestAddNodes:
    def test_contains_relation_for_module_and_file_only(self, writer):
        w, kg = writer
        nodes = [
            _node("repo://r/a.py#MODULE:a", NodeKind.MODULE),
            _node("repo://r/b.py#FILE:b", NodeKind.FILE),
            _node("repo://r/c.py#FUNCTION:c", NodeKind.FUNCTION),
            _node("repo://r/d.py#CLASS:d", NodeKind.CLASS),
        ]
        w.add_nodes(nodes)

        # every node added
        assert kg.add_node.call_count == 4
        # CONTAINS relations only for MODULE and FILE
        contains_uris = [
            call.args[0].dst for call in kg.add_relation.call_args_list
            if call.args[0].type == "CONTAINS"
        ]
        assert "repo://r/a.py#MODULE:a" in contains_uris
        assert "repo://r/b.py#FILE:b" in contains_uris
        assert "repo://r/c.py#FUNCTION:c" not in contains_uris
        assert "repo://r/d.py#CLASS:d" not in contains_uris

    def test_project_id_set_on_every_node(self, writer):
        w, kg = writer
        nodes = [
            _node("repo://r/a.py#MODULE:a", NodeKind.MODULE),
            _node("repo://r/c.py#FUNCTION:c", NodeKind.FUNCTION),
        ]
        w.add_nodes(nodes)
        for node in nodes:
            assert node.project_id == "proj-1"


class TestAddDependencies:
    def test_depends_relations_from_repository_uri(self, writer):
        w, kg = writer
        deps = [_node("repo://r/requirements.txt#FILE:requirements.txt", NodeKind.FILE)]
        w.add_dependencies(deps)

        depends = [
            call.args[0] for call in kg.add_relation.call_args_list
            if call.args[0].type == "DEPENDS"
        ]
        assert len(depends) == 1
        assert depends[0].src == f"repo://{REPO_FULL}"
        assert depends[0].dst == "repo://r/requirements.txt#FILE:requirements.txt"
        # dependency node gets project_id
        assert deps[0].project_id == "proj-1"


class TestAddRelations:
    def test_iterates_and_calls_add_relation_each(self, writer):
        w, kg = writer
        rels = [
            Relation(src="repo://r/a#CLASS:A", dst="repo://r/b#CLASS:B", type="INHERITS"),
            Relation(src="repo://r/a#CLASS:A", dst="repo://r/c#CLASS:C", type="USES"),
        ]
        w.add_relations(rels)
        assert kg.add_relation.call_count == 2


class TestDeleteFiles:
    def test_correct_file_uri_and_delete_call(self, writer):
        w, kg = writer
        files = [File(path="src/utils/helper.py", content="")]
        w.delete_files(files)

        kg.delete_file_and_contents.assert_called_once()
        file_uri = kg.delete_file_and_contents.call_args[0][0]
        assert file_uri == f"repo://{REPO_FULL}/src/utils/helper.py#FILE:helper.py"


class TestDeleteRelationsWithNodes:
    def test_extracts_uris_and_deletes_outgoing(self, writer):
        w, kg = writer
        nodes = [
            _node("repo://r/a.py#FUNCTION:a", NodeKind.FUNCTION),
            _node("repo://r/b.py#FUNCTION:b", NodeKind.FUNCTION),
        ]
        w.delete_relations_with_nodes(nodes)
        kg.delete_outgoing_relations.assert_called_once_with([
            "repo://r/a.py#FUNCTION:a",
            "repo://r/b.py#FUNCTION:b",
        ])
