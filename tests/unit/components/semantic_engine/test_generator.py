"""
Unit tests for the base SemanticEngine (generator.py) and BatchSemanticEngine
(batch_generator.py).

Both engines route every prompt through ``config.get_llm().call(...)`` and parse
the returned JSON into SemanticSummary objects. We mock the LLM so no network call
is made, and assert on prompt construction, JSON extraction, batching, and
normalisation helpers.
"""
import json
import pytest
from unittest.mock import MagicMock, patch

from src.components.semantic_engine.generator import SemanticEngine
from src.components.semantic_engine.batch_generator import BatchSemanticEngine
from src.schemas.node import Node, NodeKind, SemanticSummary


# ───────────────────────── helpers ─────────────────────────

def _node(name="foo", uri=None, kind=NodeKind.FUNCTION, code_snippet="def foo(): return 1"):
    return Node(
        uri=uri or f"repo://r/f.py#{kind.value}:{name}",
        repo_id="r",
        kind=kind,
        name=name,
        file_path="f.py",
        code_snippet=code_snippet,
    )


def _mock_llm(response: str):
    """An LLM mock whose `.call` returns `response` and `_count_tokens` is small."""
    llm = MagicMock()
    llm.call.return_value = response
    llm.repo_id = "r"
    llm._count_tokens.return_value = 10
    return llm


def _summary_json(**overrides):
    base = {
        "purpose": "Adds two numbers and returns the sum",
        "feature_domain": "Math",
        "complexity_score": 2,
        "outbound_calls": [],
        "inbound_contracts": [],
        "is_cross_repo_candidate": "F",
    }
    base.update(overrides)
    return base


@pytest.fixture
def patch_llm():
    """Yield a function that patches Settings.get_llm to return a configured mock."""
    created = {}

    def _set(response: str):
        mock = _mock_llm(response)
        created["mock"] = mock
        return mock

    with patch("src.core.config.Settings.get_llm", return_value=None) as m:
        m.side_effect = lambda: created.get("mock")
        yield _set


# ─────────────────── normalisation helpers ───────────────────

class TestNormalizeCrossRepoCandidate:
    def test_true_values_map_to_T(self):
        for v in [True, "T", "TRUE", "YES", "Y", "1"]:
            assert SemanticEngine._normalize_cross_repo_candidate(v) == "T"

    def test_false_values_map_to_F(self):
        for v in [False, "F", "FALSE", "NO", "N", "0"]:
            assert SemanticEngine._normalize_cross_repo_candidate(v) == "F"

    def test_none_maps_to_F(self):
        assert SemanticEngine._normalize_cross_repo_candidate(None) == "F"

    def test_unknown_maps_to_F(self):
        assert SemanticEngine._normalize_cross_repo_candidate("maybe") == "F"

    def test_endpoint_kind_forces_T(self):
        # ENDPOINT kind forces T regardless of a non-bool string value
        assert SemanticEngine._normalize_cross_repo_candidate("F", NodeKind.ENDPOINT) == "T"


class TestNormalizeStringList:
    def test_none_returns_empty(self):
        assert SemanticEngine._normalize_string_list(None) == []

    def test_string_wraps_in_list(self):
        assert SemanticEngine._normalize_string_list("  hello  ") == ["hello"]

    def test_empty_string_returns_empty(self):
        assert SemanticEngine._normalize_string_list("   ") == []

    def test_list_strips_and_drops_empty(self):
        assert SemanticEngine._normalize_string_list([" a ", "", "b"]) == ["a", "b"]

    def test_tuple_and_set(self):
        assert sorted(SemanticEngine._normalize_string_list(("x", "y"))) == ["x", "y"]

    def test_scalar_wrapped(self):
        assert SemanticEngine._normalize_string_list(42) == ["42"]


# ─────────────────── JSON extraction ───────────────────

class TestExtractJson:
    def setup_method(self):
        self.engine = SemanticEngine.__new__(SemanticEngine)

    def test_plain_json_returned(self):
        text = '{"a": 1}'
        assert self.engine._extract_json(text) == '{"a": 1}'

    def test_json_in_markdown_codeblock(self):
        text = 'Here:\n```json\n{"a": 1}\n```\nDone.'
        assert self.engine._extract_json(text) == '{"a": 1}'

    def test_json_in_plain_codeblock(self):
        text = '```\n{"a": 1}\n```'
        assert self.engine._extract_json(text) == '{"a": 1}'

    def test_json_embedded_in_prose(self):
        text = 'Result: {"a": 1, "b": 2} trailing'
        assert self.engine._extract_json(text) == '{"a": 1, "b": 2}'

    def test_no_json_returns_original(self):
        text = '  no json here  '
        assert self.engine._extract_json(text) == 'no json here'


# ─────────────────── SemanticEngine.generate / generate_semantics ───────────────────

class TestSemanticEngineGenerate:
    def test_generate_calls_llm_and_parses(self, patch_llm):
        patch_llm(json.dumps(_summary_json()))
        engine = SemanticEngine()

        node = _node()
        summary = engine.generate(node)

        assert isinstance(summary, SemanticSummary)
        assert summary.purpose == "Adds two numbers and returns the sum"
        assert summary.complexity_score == 2

    def test_generate_raises_on_invalid_json(self, patch_llm):
        patch_llm("not json at all")
        engine = SemanticEngine()
        with pytest.raises(Exception):
            engine.generate(_node())

    def test_generate_semantics_skips_empty_code(self, patch_llm):
        patch_llm(json.dumps(_summary_json()))
        engine = SemanticEngine()
        node = _node(code_snippet="")

        results = engine.generate_semantics([node])
        assert results == {}

    def test_generate_semantics_collects_per_node(self, patch_llm):
        patch_llm(json.dumps(_summary_json()))
        engine = SemanticEngine()
        nodes = [_node(name="a"), _node(name="b")]

        results = engine.generate_semantics(nodes)
        assert set(results.keys()) == {n.uri for n in nodes}

    def test_generate_semantics_swallows_validation_errors(self, patch_llm):
        # One node returns valid JSON, the other invalid -> invalid is skipped, no raise
        responses = iter([json.dumps(_summary_json()), "broken"])

        def _make():
            llm = MagicMock()
            llm.call.side_effect = lambda p: next(responses)
            return llm

        with patch("src.core.config.Settings.get_llm", side_effect=_make):
            engine = SemanticEngine()
            nodes = [_node(name="a"), _node(name="b")]
            results = engine.generate_semantics(nodes)
            # only the first node (valid) is present
            assert nodes[0].uri in results
            assert nodes[1].uri not in results


# ─────────────────── BatchSemanticEngine ───────────────────

class TestBatchSemanticEngine:
    def test_init_reads_env_thresholds(self, patch_llm, monkeypatch):
        monkeypatch.setenv("SEMANTIC_NODE_BATCH_MAX_INPUT_TOKENS", "5000")
        monkeypatch.setenv("BATCH_MAX_NODES", "3")
        patch_llm("ok")
        engine = BatchSemanticEngine()
        assert engine.threshold == 5000
        assert engine.max_nodes == 3

    def test_generate_batch_parses_response(self, patch_llm):
        # keyed by numeric index as the engine expects
        response = json.dumps({
            "0": _summary_json(purpose="Purpose for node zero"),
            "1": _summary_json(purpose="Purpose for node one"),
        })
        patch_llm(response)
        engine = BatchSemanticEngine()

        nodes = [_node(name="a"), _node(name="b")]
        results = engine.generate_batch(nodes)

        assert set(results.keys()) == {n.uri for n in nodes}
        assert results[nodes[0].uri].purpose == "Purpose for node zero"

    def test_generate_batch_returns_empty_when_json_fails_all_attempts(self, patch_llm):
        patch_llm("definitely not json")
        engine = BatchSemanticEngine()
        results = engine.generate_batch([_node()])
        assert results == {}

    def test_generate_batch_retries_until_valid_json(self, patch_llm):
        # two bad responses then a good one
        responses = iter(["bad", "still bad", json.dumps({"0": _summary_json()})])

        def _make():
            llm = MagicMock()
            llm.call.side_effect = lambda p: next(responses)
            llm.repo_id = "r"
            llm._count_tokens.return_value = 10
            return llm

        with patch("src.core.config.Settings.get_llm", side_effect=_make):
            engine = BatchSemanticEngine()
            results = engine.generate_batch([_node()])
            assert len(results) == 1
            assert engine.llm.call.call_count == 3

    def test_generate_semantics_batches_by_token_threshold(self, patch_llm, monkeypatch):
        # max_nodes=1 forces one node per batch; tokens kept under threshold.
        monkeypatch.setenv("SEMANTIC_NODE_BATCH_MAX_INPUT_TOKENS", "2000")
        monkeypatch.setenv("BATCH_MAX_NODES", "1")
        patch_llm(json.dumps({"0": _summary_json()}))
        engine = BatchSemanticEngine()

        nodes = [_node(name="a"), _node(name="b"), _node(name="c")]
        results = engine.generate_semantics(nodes)
        # three nodes, one per batch -> llm called three times
        assert set(results.keys()) == {n.uri for n in nodes}
        assert engine.llm.call.call_count == 3

    def test_generate_semantics_skips_empty_code_nodes(self, patch_llm):
        patch_llm(json.dumps({"0": _summary_json()}))
        engine = BatchSemanticEngine()
        # first node has empty code -> skipped, second has code
        nodes = [_node(name="empty", code_snippet=""), _node(name="real")]
        results = engine.generate_semantics(nodes)
        assert nodes[1].uri in results
        assert nodes[0].uri not in results

    def test_generate_semantics_empty_input(self, patch_llm):
        patch_llm("noop")
        engine = BatchSemanticEngine()
        assert engine.generate_semantics([]) == {}

    def test_normalize_helpers_used_in_build(self, patch_llm):
        """complexity None and cross_repo_candidate truthy strings are normalised."""
        response = json.dumps({
            "0": _summary_json(complexity_score=None, is_cross_repo_candidate="YES")
        })
        patch_llm(response)
        engine = BatchSemanticEngine()
        results = engine.generate_batch([_node()])
        summary = list(results.values())[0]
        assert summary.is_cross_repo_candidate == "T"
