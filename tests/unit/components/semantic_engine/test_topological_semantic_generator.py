"""
Unit tests for TopologicalSemanticGenerator (topological_semantic_generator.py).

The engine groups nodes using CONTAINS and other relations, traverses in
topological order (children before parents, handling cycles), and builds
token-bounded batches.
"""
import json
import pytest
from unittest.mock import MagicMock, patch

from src.components.semantic_engine.topological_semantic_generator import (
    TopologicalSemanticGenerator,
)
from src.schemas.node import Node, NodeKind, SemanticSummary
from src.schemas.relation import Relation


# ───────────────────────── helpers ─────────────────────────

def _node(name, uri=None, kind=NodeKind.CLASS, code_snippet="class X: pass"):
    return Node(
        uri=uri or f"repo://r/f.py#{kind.value}:{name}",
        repo_id="r", kind=kind, name=name, file_path="f.py",
        code_snippet=code_snippet,
    )


def _relation(src, dst, rtype="CONTAINS"):
    return Relation(src=src, dst=dst, type=rtype)


def _summary_json(**overrides):
    base = {
        "purpose": "Orchestrates user data processing",
        "feature_domain": "User Management",
        "complexity_score": 4,
        "outbound_calls": [],
        "inbound_contracts": [],
        "is_cross_repo_candidate": "F",
    }
    base.update(overrides)
    return base


def _apply_validator_config(cfg):
    """SemanticValidator.__init__ reads these even when validation is disabled."""
    cfg.semantic_validation_faithfulness_threshold = 0.75
    cfg.semantic_validation_truthfulness_threshold = 0.75
    cfg.semantic_validation_rubric_threshold = 0.7
    cfg.semantic_validation_max_retries = 1
    cfg.semantic_validation_max_nodes_per_call = 10
    cfg.semantic_validation_fail_open = True
    cfg.semantic_validation_max_code_chars = 5000
    cfg.semantic_validation_max_workers = 3
    cfg.semantic_validation_rubric_path = ""


@pytest.fixture
def llm():
    mock = MagicMock()
    mock.call.return_value = "{}"
    mock.repo_id = "r"
    mock._count_tokens.return_value = 10
    return mock


@pytest.fixture
def patch_settings(llm):
    with patch("src.components.semantic_engine.topological_semantic_generator.Settings") as MockSettings:
        cfg = MagicMock()
        cfg.get_llm.return_value = llm
        _apply_validator_config(cfg)
        MockSettings.return_value = cfg
        yield cfg


# ─────────────────── _summary_purpose ───────────────────

class TestSummaryPurpose:
    def test_semantic_summary(self):
        s = SemanticSummary(
            purpose="Authenticates users", feature_domain="Auth",
            complexity_score=3, is_cross_repo_candidate="F",
        )
        assert TopologicalSemanticGenerator._summary_purpose(s) == "Authenticates users"

    def test_dict(self):
        assert TopologicalSemanticGenerator._summary_purpose({"purpose": "Handles billing"}) == "Handles billing"

    def test_dict_missing_purpose(self):
        assert TopologicalSemanticGenerator._summary_purpose({"other": 1}) == ""

    def test_none(self):
        assert TopologicalSemanticGenerator._summary_purpose(None) == ""

    def test_string(self):
        assert TopologicalSemanticGenerator._summary_purpose("just a string") == "just a string"


# ─────────────────── _build_graph ───────────────────

class TestBuildGraph:
    def test_contains_relations_grouped(self, patch_settings):
        engine = TopologicalSemanticGenerator()
        file = _node("f.py", kind=NodeKind.FILE)
        child = _node("MyClass", kind=NodeKind.CLASS)
        node_map = {file.uri: file, child.uri: child}
        relations = [_relation(file.uri, child.uri, "CONTAINS")]
        graph = engine._build_graph(relations, node_map)

        assert child.uri in graph[file.uri]["CONTAINS"]
        assert graph[file.uri]["OTHER"] == []

    def test_non_contains_relations_grouped_as_other(self, patch_settings):
        engine = TopologicalSemanticGenerator()
        a = _node("a")
        b = _node("b")
        node_map = {a.uri: a, b.uri: b}
        relations = [_relation(a.uri, b.uri, "USES")]
        graph = engine._build_graph(relations, node_map)

        assert b.uri in graph[a.uri]["OTHER"]
        assert graph[a.uri]["CONTAINS"] == []

    def test_out_of_map_relations_ignored(self, patch_settings):
        engine = TopologicalSemanticGenerator()
        a = _node("a")
        node_map = {a.uri: a}
        relations = [_relation(a.uri, "repo://r/ghost#CLASS:X", "CONTAINS")]
        graph = engine._build_graph(relations, node_map)
        assert graph[a.uri]["CONTAINS"] == []

    def test_empty_relations(self, patch_settings):
        engine = TopologicalSemanticGenerator()
        a = _node("a")
        node_map = {a.uri: a}
        graph = engine._build_graph([], node_map)
        assert graph[a.uri] == {"CONTAINS": [], "OTHER": []}


# ─────────────────── _build_batches ───────────────────

class TestBuildBatches:
    def test_all_nodes_assigned(self, patch_settings):
        engine = TopologicalSemanticGenerator()
        nodes = [_node("a"), _node("b"), _node("c")]
        node_map = {n.uri: n for n in nodes}
        token_cache = {n.uri: 10 for n in nodes}
        file_nodes = [n.uri for n in nodes if n.kind == NodeKind.FILE]
        graph = {n.uri: {"CONTAINS": [], "OTHER": []} for n in nodes}
        batches = engine._build_batches(node_map, token_cache, file_nodes, graph)
        flat = [n.uri for batch in batches for n in batch]
        assert sorted(flat) == sorted(node_map.keys())

    def test_file_node_children_appear_before_parent(self, patch_settings):
        """CONTAINS children should be added before parent in batch (traversed first)."""
        engine = TopologicalSemanticGenerator()
        file = _node("f.py", kind=NodeKind.FILE)
        cls = _node("MyClass", kind=NodeKind.CLASS)
        node_map = {file.uri: file, cls.uri: cls}
        token_cache = {file.uri: 10, cls.uri: 10}
        graph = {
            file.uri: {"CONTAINS": [cls.uri], "OTHER": []},
            cls.uri: {"CONTAINS": [], "OTHER": []},
        }
        batches = engine._build_batches(node_map, token_cache, [file.uri], graph)
        # Both should be in the same batch; child before parent
        flat = [n.uri for batch in batches for n in batch]
        assert flat == [cls.uri, file.uri]

    def test_cycle_detection_no_infinite_loop(self, patch_settings):
        """Circular CONTAINS relations should not cause infinite recursion."""
        engine = TopologicalSemanticGenerator()
        a = _node("a", kind=NodeKind.FILE)
        b = _node("b", kind=NodeKind.FILE)
        node_map = {a.uri: a, b.uri: b}
        token_cache = {a.uri: 10, b.uri: 10}
        # mutual CONTAINS — a cycle
        graph = {
            a.uri: {"CONTAINS": [b.uri], "OTHER": []},
            b.uri: {"CONTAINS": [a.uri], "OTHER": []},
        }
        batches = engine._build_batches(node_map, token_cache, [a.uri], graph)
        flat = [n.uri for batch in batches for n in batch]
        assert sorted(flat) == [a.uri, b.uri]

    def test_token_overflow_splits_batches(self, patch_settings):
        """A node that would overflow starts a new batch."""
        engine = TopologicalSemanticGenerator()
        engine.threshold = 10000  # Explicitly set threshold for this test
        a = _node("a", kind=NodeKind.FILE)
        b = _node("b")
        node_map = {a.uri: a, b.uri: b}
        # b fills most of threshold; a alone would exceed when added
        token_cache = {a.uri: 9000, b.uri: 2000}
        graph = {
            a.uri: {"CONTAINS": [b.uri], "OTHER": []},
            b.uri: {"CONTAINS": [], "OTHER": []},
        }
        batches = engine._build_batches(node_map, token_cache, [a.uri], graph)
        # Traversal order: a (FILE root) → traverse children first → b added → a added.
        # b=2000 + a=9000 = 11000 > 10000 → flush b, then a alone.
        assert len(batches) == 2
        uris_by_batch = [[n.uri for n in batch] for batch in batches]
        all_uris = set()
        for batch_uris in uris_by_batch:
            all_uris.update(batch_uris)
        assert all_uris == {a.uri, b.uri}

    def test_huge_single_node_gets_own_batch(self, patch_settings):
        engine = TopologicalSemanticGenerator()
        big = _node("big", kind=NodeKind.FILE)
        node_map = {big.uri: big}
        token_cache = {big.uri: 100_000}
        graph = {big.uri: {"CONTAINS": [], "OTHER": []}}
        batches = engine._build_batches(node_map, token_cache, [big.uri], graph)
        assert len(batches) == 1
        assert batches[0][0].uri == big.uri

    def test_max_nodes_limits_batch(self, patch_settings):
        engine = TopologicalSemanticGenerator()
        engine.max_nodes = 2
        nodes = [_node(f"n{i}", kind=NodeKind.FILE) for i in range(5)]
        node_map = {n.uri: n for n in nodes}
        token_cache = {n.uri: 10 for n in nodes}
        graph = {n.uri: {"CONTAINS": [], "OTHER": []} for n in nodes}
        file_nodes = [n.uri for n in nodes]
        batches = engine._build_batches(node_map, token_cache, file_nodes, graph)
        for batch in batches:
            assert len(batch) <= 2

    def test_existing_semantics_nodes_skipped(self, patch_settings):
        """Nodes with pre-existing summaries are skipped in batching."""
        engine = TopologicalSemanticGenerator()
        engine.existing_semantics = {"repo://r/f.py#CLASS:known": SemanticSummary(
            purpose="known", feature_domain="X", complexity_score=1,
            is_cross_repo_candidate="F",
        )}
        known = _node("known")
        unknown = _node("unknown", kind=NodeKind.FILE)
        node_map = {known.uri: known, unknown.uri: unknown}
        token_cache = {known.uri: 10, unknown.uri: 10}
        graph = {n.uri: {"CONTAINS": [], "OTHER": []} for n in [known, unknown]}
        batches = engine._build_batches(node_map, token_cache, [unknown.uri], graph)
        flat = [n.uri for batch in batches for n in batch]
        assert unknown.uri in flat
        assert known.uri not in flat

    def test_unreachable_nodes_included(self, patch_settings):
        """Nodes not reachable from any file root are still batched."""
        engine = TopologicalSemanticGenerator()
        file_node = _node("f.py", kind=NodeKind.FILE)
        orphan = _node("orphan")
        node_map = {file_node.uri: file_node, orphan.uri: orphan}
        token_cache = {file_node.uri: 10, orphan.uri: 10}
        graph = {n.uri: {"CONTAINS": [], "OTHER": []} for n in [file_node, orphan]}
        # Only file_node is a file root; orphan has no edges
        batches = engine._build_batches(node_map, token_cache, [file_node.uri], graph)
        flat = [n.uri for batch in batches for n in batch]
        assert orphan.uri in flat


# ─────────────────── generate_batch ───────────────────

class TestGenerateBatch:
    def test_parses_numeric_keyed_response(self, patch_settings, llm):
        engine = TopologicalSemanticGenerator()
        llm.call.return_value = json.dumps({"0": _summary_json()})
        nodes = [_node("a")]
        results = engine.generate_batch(nodes, relations=[])
        assert len(results) == 1
        assert list(results.values())[0].feature_domain == "User Management"

    def test_out_of_range_index_ignored(self, patch_settings, llm):
        engine = TopologicalSemanticGenerator()
        llm.call.return_value = json.dumps({
            "0": _summary_json(),
            "99": _summary_json(purpose="phantom"),
        })
        results = engine.generate_batch([_node("a")], relations=[])
        assert len(results) == 1

    def test_non_numeric_key_triggers_retry_then_empty(self, patch_settings, llm):
        engine = TopologicalSemanticGenerator()
        llm.call.return_value = json.dumps({"x": _summary_json()})
        results = engine.generate_batch([_node("a")], relations=[])
        assert results == {}

    def test_all_bad_json_returns_empty(self, patch_settings, llm):
        engine = TopologicalSemanticGenerator()
        llm.call.return_value = "no json at all"
        results = engine.generate_batch([_node("a")], relations=[])
        assert results == {}

    def test_in_batch_relation_appears_in_prompt(self, patch_settings, llm):
        engine = TopologicalSemanticGenerator()
        llm.call.return_value = json.dumps({
            "0": _summary_json(), "1": _summary_json(),
        })
        nodes = [_node("a"), _node("b")]
        rels = [_relation(nodes[0].uri, nodes[1].uri, "USES")]
        engine.generate_batch(nodes, relations=rels)
        prompt = llm.call.call_args[0][0]
        assert "IS_USES_BY" in prompt

    def test_external_semantic_in_prompt(self, patch_settings, llm):
        engine = TopologicalSemanticGenerator()
        llm.call.return_value = json.dumps({"0": _summary_json()})
        ext_uri = "repo://r/f.py#CLASS:External"
        existing = {ext_uri: SemanticSummary(
            purpose="Sends HTTP requests to payment API",
            feature_domain="Payments", complexity_score=5,
            is_cross_repo_candidate="T",
        )}
        in_node = _node("a")
        rels = [_relation(in_node.uri, ext_uri, "USES")]
        results = engine.generate_batch([in_node], relations=rels, existing_semantics=existing)
        assert len(results) == 1
        prompt = llm.call.call_args[0][0]
        assert "Sends HTTP requests" in prompt

    def test_existing_semantic_dict_passes_through(self, patch_settings, llm):
        """_summary_purpose handles dict-like existing semantics."""
        engine = TopologicalSemanticGenerator()
        llm.call.return_value = json.dumps({"0": _summary_json()})
        ext_uri = "repo://r/f.py#CLASS:Ext"
        existing = {ext_uri: {"purpose": "Dict-based purpose text"}}
        in_node = _node("a")
        rels = [_relation(in_node.uri, ext_uri, "CONTAINS")]
        engine.generate_batch([in_node], relations=rels, existing_semantics=existing)
        prompt = llm.call.call_args[0][0]
        assert "Dict-based purpose text" in prompt

    def test_normalize_helpers_called_on_output(self, patch_settings, llm):
        engine = TopologicalSemanticGenerator()
        llm.call.return_value = json.dumps({
            "0": _summary_json(complexity_score=None, is_cross_repo_candidate="YES")
        })
        results = engine.generate_batch([_node("a")], relations=[])
        summary = list(results.values())[0]
        assert summary.is_cross_repo_candidate == "T"


# ─────────────────── generate_semantics (end-to-end) ───────────────────

class TestGenerateSemantics:
    def test_empty_input(self, patch_settings):
        engine = TopologicalSemanticGenerator()
        assert engine.generate_semantics([]) == {}

    def test_no_code_returns_empty(self, patch_settings):
        engine = TopologicalSemanticGenerator()
        assert engine.generate_semantics([_node("a", code_snippet="")]) == {}

    def test_full_flow(self, patch_settings, llm):
        llm.call.return_value = json.dumps({"0": _summary_json()})
        engine = TopologicalSemanticGenerator()
        nodes = [_node("a", kind=NodeKind.FILE)]
        results = engine.generate_semantics(nodes)
        assert set(results.keys()) == {n.uri for n in nodes}

    def test_existing_semantics_propagate(self, patch_settings, llm):
        llm.call.return_value = json.dumps({"0": _summary_json()})
        engine = TopologicalSemanticGenerator()
        engine.max_nodes = 1
        engine.existing_semantics = {
            "repo://r/f.py#FILE:done": SemanticSummary(
                purpose="already done", feature_domain="X",
                complexity_score=1, is_cross_repo_candidate="F",
            )
        }
        file_node = _node("f.py", kind=NodeKind.FILE)
        new_node = _node("new_node")
        done_node = _node("done")
        done_node.uri = "repo://r/f.py#FILE:done"
        done_node.code_snippet = ""  # no code = won't be processed

        nodes = [file_node, new_node]
        results = engine.generate_semantics(nodes)
        assert new_node.uri in results
        # existing semantics should be updated with new results
