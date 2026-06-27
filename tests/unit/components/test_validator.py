"""
Unit tests for Validator.
"""
import pytest

from src.components.parser.validator import Validator
from src.schemas.node import Node, NodeKind
from src.schemas.relation import Relation


def _valid_node(uri=None, name="fn", kind=NodeKind.FUNCTION, code_snippet="x = 1"):
    return Node(
        uri=uri or "repo://test_repo/src/main.py#FUNCTION:fn",
        repo_id="test_repo", kind=kind, name=name,
        file_path="src/main.py", code_snippet=code_snippet,
    )


class TestValidateNode:
    def setup_method(self):
        self.v = Validator()

    def test_valid_node_passes(self):
        ok, msg = self.v.validate_node(_valid_node())
        assert ok is True

    def test_invalid_uri_pattern_fails(self):
        node = _valid_node(uri="not-a-valid-uri")
        ok, msg = self.v.validate_node(node)
        assert ok is False
        assert "URI" in msg

    def test_none_name_fails(self):
        node = _valid_node()
        node.name = None
        ok, msg = self.v.validate_node(node)
        assert ok is False
        assert "name" in msg.lower()

    def test_missing_code_snippet_for_function_fails(self):
        node = _valid_node(code_snippet=None)
        ok, msg = self.v.validate_node(node)
        assert ok is False
        assert "snippet" in msg.lower()

    def test_repository_exempt_from_code_snippet(self):
        node = _valid_node(
            uri="repo://test_repo/_#REPOSITORY:repo",
            kind=NodeKind.REPOSITORY, name="repo", code_snippet=None,
        )
        ok, _ = self.v.validate_node(node)
        assert ok is True

    def test_module_exempt_from_code_snippet(self):
        node = _valid_node(
            uri="repo://test_repo/src/main.py#MODULE:main",
            kind=NodeKind.MODULE, name="main", code_snippet=None,
        )
        ok, _ = self.v.validate_node(node)
        assert ok is True

    def test_cluster_exempt_from_code_snippet(self):
        node = _valid_node(
            uri="repo://test_repo/_#CLUSTER:c1",
            kind=NodeKind.CLUSTER, name="c1", code_snippet=None,
        )
        ok, _ = self.v.validate_node(node)
        assert ok is True


class TestValidateRelation:
    def setup_method(self):
        self.v = Validator()
        self.uris = [
            "repo://test_repo/a.py#CLASS:A",
            "repo://test_repo/b.py#CLASS:B",
            "repo://test_repo/c.py#INTERFACE:C",
            "repo://test_repo/d.py#FUNCTION:D",
        ]

    def _rel(self, src, dst, type_="USES"):
        return Relation(src=src, dst=dst, type=type_)

    def test_empty_src_fails(self):
        ok, _ = self.v.validate_relation(self._rel("", self.uris[1]), self.uris)
        assert ok is False

    def test_empty_dst_fails(self):
        ok, _ = self.v.validate_relation(self._rel(self.uris[0], ""), self.uris)
        assert ok is False

    def test_src_not_in_uris_fails(self):
        ok, _ = self.v.validate_relation(
            self._rel("repo://test_repo/missing.py#CLASS:X", self.uris[1]), self.uris)
        assert ok is False

    def test_src_equals_dst_fails(self):
        ok, _ = self.v.validate_relation(self._rel(self.uris[0], self.uris[0]), self.uris)
        assert ok is False

    def test_valid_relation_passes(self):
        ok, _ = self.v.validate_relation(self._rel(self.uris[0], self.uris[1]), self.uris)
        assert ok is True

    def test_inherits_between_classes_passes(self):
        ok, _ = self.v.validate_relation(
            self._rel(self.uris[0], self.uris[1], "INHERITS"), self.uris)
        assert ok is True

    def test_inherits_from_function_fails(self):
        ok, _ = self.v.validate_relation(
            self._rel(self.uris[0], self.uris[3], "INHERITS"), self.uris)
        assert ok is False

    def test_implements_class_to_interface_passes(self):
        ok, _ = self.v.validate_relation(
            self._rel(self.uris[0], self.uris[2], "IMPLEMENTS"), self.uris)
        assert ok is True

    def test_implements_wrong_kinds_fails(self):
        # CLASS -> CLASS is not CLASS -> INTERFACE
        ok, _ = self.v.validate_relation(
            self._rel(self.uris[0], self.uris[1], "IMPLEMENTS"), self.uris)
        assert ok is False


class TestRemoveDuplicates:
    def setup_method(self):
        self.v = Validator()

    def test_remove_duplicate_relations(self):
        a = _valid_node(uri="repo://r/a.py#FUNCTION:a")
        b = _valid_node(uri="repo://r/b.py#FUNCTION:b")
        rels = [
            Relation(src=a.uri, dst=b.uri, type="USES", props={"line_num": 1}),
            Relation(src=a.uri, dst=b.uri, type="USES", props={"line_num": 1}),  # dup
            Relation(src=a.uri, dst=b.uri, type="USES", props={"line_num": 2}),  # diff line
        ]
        unique = self.v.remove_duplicate_relations(rels)
        assert len(unique) == 2

    def test_remove_duplicate_nodes(self):
        nodes = [
            _valid_node(uri="repo://r/a.py#FUNCTION:a"),
            _valid_node(uri="repo://r/a.py#FUNCTION:a"),  # dup uri
            _valid_node(uri="repo://r/b.py#FUNCTION:b"),
        ]
        unique = self.v.remove_duplicate_nodes(nodes)
        assert len(unique) == 2


class TestValidateEndToEnd:
    def setup_method(self):
        self.v = Validator()

    def test_only_valid_items_returned(self):
        good = _valid_node(uri="repo://r/a.py#FUNCTION:good")
        bad = _valid_node(uri="bad-uri")  # invalid URI
        # dst must be a known node URI so the relation passes the membership check
        relations = [Relation(src=good.uri, dst=good.uri, type="USES")]
        # src == dst will fail validation, so use two distinct valid nodes
        other = _valid_node(uri="repo://r/c.py#FUNCTION:other")
        relations = [Relation(src=good.uri, dst=other.uri, type="USES")]
        valid_nodes, valid_relations, errors = self.v.validate([good, bad, other], relations, URIs=[])
        valid_uris = {n.uri for n in valid_nodes}
        assert good.uri in valid_uris
        assert other.uri in valid_uris
        assert bad.uri not in valid_uris
        assert len(valid_relations) == 1
        assert len(errors) >= 1
