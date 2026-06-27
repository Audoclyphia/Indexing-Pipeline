"""
Unit tests for SmartBatchSemanticEngine (smart_batch_generator.py).

The engine groups related nodes into batches using an adjacency graph built from
INHERITS/USES/IMPLEMENTS relations, then asks the LLM for one summary per batch.
The validator (SemanticValidator) runs after each batch; we disable it through a
disabled config to focus on batching logic, then re-enable with a stub to cover
the validation hook.
"""
import json
import pytest
from unittest.mock import MagicMock, patch

from src.components.semantic_engine.smart_batch_generator import SmartBatchSemanticEngine
from src.schemas.node import Node, NodeKind, SemanticSummary
from src.schemas.relation import Relation


# ───────────────────────── helpers ─────────────────────────

def _node(name, uri=None, kind=NodeKind.CLASS, code_snippet="class X: pass"):
    return Node(
        uri=uri or f"repo://r/f.py#{kind.value}:{name}",
        repo_id="r", kind=kind, name=name, file_path="f.py",
        code_snippet=code_snippet,
    )


def _relation(src, dst, rtype="USES"):
    return Relation(src=src, dst=dst, type=rtype)


def _summary_json(**overrides):
    base = {
        "purpose": "Handles user authentication and token issuance",
        "feature_domain": "Auth",
        "complexity_score": 3,
        "outbound_calls": [],
        "inbound_contracts": [],
        "is_cross_repo_candidate": "F",
    }
    base.update(overrides)
    return base


@pytest.fixture
def llm():
    mock = MagicMock()
    mock.call.return_value = "{}"
    mock.repo_id = "r"
    mock._count_tokens.return_value = 10
    return mock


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
def patch_settings(llm):
    """Patch Settings so get_llm returns our mock AND validation is disabled."""
    with patch("src.components.semantic_engine.smart_batch_generator.Settings") as MockSettings:
        cfg = MagicMock()
        cfg.get_llm.return_value = llm
        cfg.semantic_validation_enabled = False
        _apply_validator_config(cfg)
        MockSettings.return_value = cfg
        yield cfg


@pytest.fixture
def patch_settings_validating(llm):
    """Settings with validation enabled; the validator is stubbed to passthrough."""
    with patch("src.components.semantic_engine.smart_batch_generator.Settings") as MockSettings:
        cfg = MagicMock()
        cfg.get_llm.return_value = llm
        cfg.semantic_validation_enabled = True
        _apply_validator_config(cfg)
        MockSettings.return_value = cfg
        with patch(
            "src.components.semantic_engine.validator.SemanticValidator.validate_batch",
            side_effect=lambda nodes, summaries, relations, existing_semantics: summaries,
        ):
            yield cfg


# ─────────────────── adjacency / batching ───────────────────

class TestBuildAdjacency:
    def test_only_allowed_relation_types_linked(self, patch_settings):
        engine = SmartBatchSemanticEngine()
        nodes = [_node("a"), _node("b"), _node("c")]
        node_map = {n.uri: n for n in nodes}
        relations = [
            _relation(nodes[0].uri, nodes[1].uri, "USES"),      # allowed
            _relation(nodes[1].uri, nodes[2].uri, "CALLS"),     # not allowed
        ]
        adj = engine._build_adjacency(relations, node_map)
        assert adj[nodes[0].uri] == {nodes[1].uri: 1}
        assert adj[nodes[1].uri] == {nodes[0].uri: 1}
        # node c (CALLS) is not linked
        assert adj[nodes[2].uri] == {}

    def test_relation_outside_node_map_ignored(self, patch_settings):
        engine = SmartBatchSemanticEngine()
        nodes = [_node("a")]
        node_map = {n.uri: n for n in nodes}
        relations = [_relation(nodes[0].uri, "repo://r/f.py#CLASS:ghost", "INHERITS")]
        adj = engine._build_adjacency(relations, node_map)
        assert adj[nodes[0].uri] == {}


class TestBuildBatches:
    def test_all_nodes_assigned(self, patch_settings):
        engine = SmartBatchSemanticEngine()
        nodes = [_node("a"), _node("b"), _node("c")]
        node_map = {n.uri: n for n in nodes}
        token_cache = {n.uri: 10 for n in nodes}
        adj = {n.uri: {} for n in nodes}
        batches = engine._build_batches(nodes, node_map, token_cache, adj)
        flat = [n.uri for batch in batches for n in batch]
        assert sorted(flat) == sorted(node_map.keys())

    def test_huge_node_gets_own_batch(self, patch_settings):
        engine = SmartBatchSemanticEngine()
        big = _node("big")
        nodes = [big, _node("small")]
        node_map = {n.uri: n for n in nodes}
        token_cache = {big.uri: 10_000_000, nodes[1].uri: 10}
        adj = {n.uri: {} for n in nodes}
        batches = engine._build_batches(nodes, node_map, token_cache, adj)
        # the huge node should be alone in its own batch
        big_batch = [b for b in batches if big in b]
        assert len(big_batch) == 1 and len(big_batch[0]) == 1

    def test_related_nodes_grouped(self, patch_settings):
        engine = SmartBatchSemanticEngine()
        nodes = [_node("a"), _node("b")]
        node_map = {n.uri: n for n in nodes}
        token_cache = {n.uri: 10 for n in nodes}
        adj = {nodes[0].uri: {nodes[1].uri: 1}, nodes[1].uri: {nodes[0].uri: 1}}
        batches = engine._build_batches(nodes, node_map, token_cache, adj)
        # two related nodes land in the same batch
        assert len(batches) == 1
        assert len(batches[0]) == 2


# ─────────────────── generate_batch ───────────────────

class TestGenerateBatch:
    def test_parses_numeric_keyed_response(self, patch_settings):
        engine = SmartBatchSemanticEngine()
        engine.llm.call.return_value = json.dumps({"0": _summary_json()})
        results = engine.generate_batch([_node("a")], relations=[])
        assert len(results) == 1
        assert list(results.values())[0].feature_domain == "Auth"

    def test_out_of_range_index_ignored(self, patch_settings):
        engine = SmartBatchSemanticEngine()
        # index 5 doesn't exist in a single-node batch
        engine.llm.call.return_value = json.dumps({
            "0": _summary_json(),
            "5": _summary_json(purpose="phantom"),
        })
        results = engine.generate_batch([_node("a")], relations=[])
        assert len(results) == 1

    def test_non_numeric_key_ignored(self, patch_settings):
        engine = SmartBatchSemanticEngine()
        engine.llm.call.return_value = json.dumps({
            "x": _summary_json(),   # non-numeric key triggers retry -> empty after 3
        })
        results = engine.generate_batch([_node("a")], relations=[])
        assert results == {}

    def test_all_bad_json_returns_empty(self, patch_settings):
        engine = SmartBatchSemanticEngine()
        engine.llm.call.return_value = "no json"
        assert engine.generate_batch([_node("a")], relations=[]) == {}

    def test_relations_within_batch_added_to_related_map(self, patch_settings):
        engine = SmartBatchSemanticEngine()
        engine.llm.call.return_value = json.dumps({
            "0": _summary_json(), "1": _summary_json(),
        })
        nodes = [_node("a"), _node("b")]
        rels = [_relation(nodes[0].uri, nodes[1].uri, "USES")]
        results = engine.generate_batch(nodes, relations=rels)
        assert len(results) == 2
        # verify the prompt payload carried the relation info
        prompt = engine.llm.call.call_args[0][0]
        assert "IS_USES_BY" in prompt

    def test_relation_to_external_existing_summary(self, patch_settings):
        engine = SmartBatchSemanticEngine()
        engine.llm.call.return_value = json.dumps({"0": _summary_json()})
        external_uri = "repo://r/f.py#CLASS:external"
        existing = {external_uri: SemanticSummary(
            purpose="External service description here", feature_domain="X"
        )}
        in_node = _node("a")
        rels = [_relation(in_node.uri, external_uri, "USES")]
        results = engine.generate_batch([in_node], relations=rels, existing_semantics=existing)
        assert len(results) == 1
        prompt = engine.llm.call.call_args[0][0]
        assert "External service description here" in prompt


# ─────────────────── generate_semantics (end-to-end) ───────────────────

class TestGenerateSemantics:
    def test_empty_input(self, patch_settings):
        engine = SmartBatchSemanticEngine()
        assert engine.generate_semantics([]) == {}

    def test_no_code_nodes_returns_empty(self, patch_settings):
        engine = SmartBatchSemanticEngine()
        nodes = [_node("a", code_snippet="")]
        assert engine.generate_semantics(nodes) == {}

    def test_full_flow_produces_summaries(self, patch_settings_validating, llm):
        llm.call.return_value = json.dumps({"0": _summary_json(), "1": _summary_json()})
        engine = SmartBatchSemanticEngine()
        nodes = [_node("a"), _node("b")]
        results = engine.generate_semantics(nodes)
        assert set(results.keys()) == {n.uri for n in nodes}

    def test_existing_semantics_propagate_across_batches(self, patch_settings_validating, llm):
        # two batches (max_nodes=1); second batch sees first batch's summary as context
        llm.call.return_value = json.dumps({"0": _summary_json()})
        engine = SmartBatchSemanticEngine()
        engine.max_nodes = 1
        nodes = [_node("a"), _node("b")]
        results = engine.generate_semantics(nodes)
        assert len(results) == 2
