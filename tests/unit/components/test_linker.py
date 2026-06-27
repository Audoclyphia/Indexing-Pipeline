"""
Unit tests for Linker.link().

The Linker resolves UnClearRelations into concrete Relations by matching
the relation's (dist, name) against a pool of node URIs.
"""
import pytest

from src.components.parser.linker import Linker
from src.schemas.node import Node, NodeKind
from src.schemas.relation import UnClearRelation


def _node(uri, kind, name):
    """Build a minimal Node for the URI pool."""
    return Node(
        uri=uri, repo_id="test_repo", kind=kind, name=name,
        file_path="src/" + name + ".py", code_snippet="x = 1",
    )


class TestLinker:
    def setup_method(self):
        self.linker = Linker()

    def test_dist_and_name_match_returns_relation(self):
        """An UnClearRelation whose dist + name match a URI produces a Relation."""
        nodes = [_node("repo://test_repo/utils/helper.py#FUNCTION:helper", NodeKind.FUNCTION, "helper")]
        unclear = [UnClearRelation(
            src="repo://test_repo/main.py#FUNCTION:main",
            node_name="helper", dist="utils.helper", type="USES", line_num=3,
        )]
        relations = self.linker.link(nodes, unclear, URIs=[])
        assert len(relations) == 1
        assert relations[0].dst == "repo://test_repo/utils/helper.py#FUNCTION:helper"
        assert relations[0].type == "USES"
        assert relations[0].props == {"line_num": 3}

    def test_class_prioritized_over_file(self):
        """When both CLASS and FILE match, CLASS is selected (front of matches)."""
        nodes = [
            _node("repo://test_repo/models/user.py#FILE:user", NodeKind.FILE, "user"),
            _node("repo://test_repo/models/user.py#CLASS:User", NodeKind.CLASS, "User"),
        ]
        unclear = [UnClearRelation(
            src="repo://test_repo/main.py#FUNCTION:main",
            node_name="User", dist="models.user", type="USES",
        )]
        relations = self.linker.link(nodes, unclear, URIs=[])
        assert len(relations) == 1
        assert relations[0].dst.endswith("#CLASS:User")

    def test_interface_prioritized_over_file(self):
        """INTERFACE nodes are also prioritized over FILE."""
        nodes = [
            _node("repo://test_repo/svc/repo.py#FILE:repo", NodeKind.FILE, "repo"),
            _node("repo://test_repo/svc/repo.py#INTERFACE:Repo", NodeKind.INTERFACE, "Repo"),
        ]
        unclear = [UnClearRelation(
            src="repo://test_repo/main.py#FUNCTION:main",
            node_name="Repo", dist="svc.repo", type="USES",
        )]
        relations = self.linker.link(nodes, unclear, URIs=[])
        assert relations[0].dst.endswith("#INTERFACE:Repo")

    def test_no_match_no_relation(self):
        """When no URI matches, no relation is produced."""
        nodes = [_node("repo://test_repo/utils/helper.py#FUNCTION:helper", NodeKind.FUNCTION, "helper")]
        unclear = [UnClearRelation(
            src="repo://test_repo/main.py#FUNCTION:main",
            node_name="nonexistent", dist="does.not.exist", type="USES",
        )]
        assert self.linker.link(nodes, unclear, URIs=[]) == []

    def test_self_reference_skipped(self):
        """A URI equal to the relation's src is skipped (no self-loop)."""
        src_uri = "repo://test_repo/main.py#FUNCTION:main"
        nodes = [_node(src_uri, NodeKind.FUNCTION, "main")]
        unclear = [UnClearRelation(
            src=src_uri, node_name="main", dist="main", type="USES",
        )]
        assert self.linker.link(nodes, unclear, URIs=[]) == []

    def test_dots_in_dist_converted_to_slashes(self):
        """Dots in dist are converted to forward slashes before matching."""
        nodes = [_node("repo://test_repo/a/b/c.py#FUNCTION:fn", NodeKind.FUNCTION, "fn")]
        unclear = [UnClearRelation(
            src="repo://test_repo/main.py#FUNCTION:main",
            node_name="fn", dist="a.b.c", type="USES",
        )]
        relations = self.linker.link(nodes, unclear, URIs=[])
        assert len(relations) == 1
        assert relations[0].dst.endswith("a/b/c.py#FUNCTION:fn")

    def test_name_mismatch_no_relation(self):
        """dist matches but name differs -> no relation."""
        nodes = [_node("repo://test_repo/utils/helper.py#FUNCTION:helper", NodeKind.FUNCTION, "helper")]
        unclear = [UnClearRelation(
            src="repo://test_repo/main.py#FUNCTION:main",
            node_name="other", dist="utils.helper", type="USES",
        )]
        assert self.linker.link(nodes, unclear, URIs=[]) == []

    def test_uris_pool_extended_with_node_uris(self):
        """The caller-passed URIs list is extended with node URIs in place."""
        nodes = [_node("repo://test_repo/utils/helper.py#FUNCTION:helper", NodeKind.FUNCTION, "helper")]
        uris = ["repo://test_repo/existing.py#FUNCTION:old"]
        self.linker.link(nodes, [], URIs=uris)
        assert "repo://test_repo/utils/helper.py#FUNCTION:helper" in uris

    def test_none_line_num_omitted_from_props(self):
        """When line_num is None, props is an empty dict."""
        nodes = [_node("repo://test_repo/utils/helper.py#FUNCTION:helper", NodeKind.FUNCTION, "helper")]
        unclear = [UnClearRelation(
            src="repo://test_repo/main.py#FUNCTION:main",
            node_name="helper", dist="utils.helper", type="USES", line_num=None,
        )]
        relations = self.linker.link(nodes, unclear, URIs=[])
        assert relations[0].props == {}

    def test_multiple_relations_resolved(self):
        """Multiple unclear relations each resolve independently."""
        nodes = [
            _node("repo://test_repo/a.py#FUNCTION:fnA", NodeKind.FUNCTION, "fnA"),
            _node("repo://test_repo/b.py#FUNCTION:fnB", NodeKind.FUNCTION, "fnB"),
        ]
        unclear = [
            UnClearRelation(src="repo://test_repo/main.py#FUNCTION:main",
                            node_name="fnA", dist="a", type="USES"),
            UnClearRelation(src="repo://test_repo/main.py#FUNCTION:main",
                            node_name="fnB", dist="b", type="CALLS"),
        ]
        relations = self.linker.link(nodes, unclear, URIs=[])
        assert len(relations) == 2
