"""
Unit tests for CrossRepoLinker.

Tests cross-repository linking including candidate node fetching, embedding-based
similarity filtering, LLM validation, and full pipeline execution.
"""
import json
import pytest
from unittest.mock import MagicMock, patch, call
from typing import List, Dict, Any

from src.components.cross_repo_linker.cross_repo_linker import CrossRepoLinker
from src.schemas.node import Node, NodeKind, SemanticSummary
from src.schemas.relation import Relation


# ───────────────────────── Fixtures ─────────────────────────

@pytest.fixture
def mock_config():
    """Create mock configuration."""
    config = MagicMock()
    config.get_knowledge_graph = MagicMock()
    config.get_llm = MagicMock()
    config.get_embed_model = MagicMock()
    return config


@pytest.fixture
def mock_kg():
    """Create mock knowledge graph."""
    kg = MagicMock()
    kg.get_cross_repo_candidates = MagicMock(return_value=[])
    return kg


@pytest.fixture
def mock_llm():
    """Create mock LLM service."""
    llm = MagicMock()
    llm.call = MagicMock(return_value='{"relations": []}')
    return llm


@pytest.fixture
def mock_embed_model():
    """Create mock embedding model."""
    embed = MagicMock()
    embed.encode = MagicMock(return_value=[0.1, 0.2, 0.3])
    return embed


@pytest.fixture
def linker(mock_config, mock_kg, mock_llm, mock_embed_model):
    """Create CrossRepoLinker with mocked dependencies."""
    mock_config.get_knowledge_graph.return_value = mock_kg
    mock_config.get_llm.return_value = mock_llm
    mock_config.get_embed_model.return_value = mock_embed_model
    
    with patch.dict('os.environ', {
        'BATCH_MAX_NODES': '80',
        'CROSS_REPO_EMBEDDING_SIMILARITY_THRESHOLD': '0.70',
        'CROSS_REPO_MAX_CANDIDATE_PAIRS_PER_REPO_PAIR': '0',
        'CROSS_REPO_MIN_CONFIDENCE': '0.25'
    }):
        return CrossRepoLinker(mock_config, ["repo-a", "repo-b"])


@pytest.fixture
def sample_node_with_outbound():
    """Create a node with outbound calls."""
    return Node(
        uri="repo://owner/repo-a/file.py#CLASS:ServiceClient",
        repo_id="repo-a",
        project_id="proj-1",
        name="ServiceClient",
        kind=NodeKind.CLASS,
        file_path="file.py",
        summary=SemanticSummary(
            purpose="HTTP client for external service",
            outbound_calls=["POST /api/users", "GET /api/users/{id}"],
            inbound_contracts=[],
        ),
    )


@pytest.fixture
def sample_node_with_inbound():
    """Create a node with inbound contracts."""
    return Node(
        uri="repo://owner/repo-b/api.py#ENDPOINT:UserEndpoint",
        repo_id="repo-b",
        project_id="proj-1",
        name="UserEndpoint",
        kind=NodeKind.ENDPOINT,
        file_path="api.py",
        summary=SemanticSummary(
            purpose="User management API endpoint",
            outbound_calls=[],
            inbound_contracts=["POST /api/users", "GET /api/users/{id}"],
        ),
        metadata={"url": "/api/users"},
    )


# ───────────────────────── Initialization Tests ─────────────────────────

class TestInitialization:
    def test_init_with_repo_ids(self, mock_config, mock_kg, mock_llm, mock_embed_model):
        """Initialize with repository IDs."""
        mock_config.get_knowledge_graph.return_value = mock_kg
        mock_config.get_llm.return_value = mock_llm
        mock_config.get_embed_model.return_value = mock_embed_model
        
        linker = CrossRepoLinker(mock_config, ["repo-a", "repo-b", "repo-c"])
        
        assert linker.repo_ids == ["repo-a", "repo-b", "repo-c"]
        assert linker.kg == mock_kg
        assert linker.llm == mock_llm
        assert linker.embed_model == mock_embed_model

    def test_init_loads_environment_config(self, mock_config, mock_kg, mock_llm, mock_embed_model):
        """Initialize with environment configuration."""
        mock_config.get_knowledge_graph.return_value = mock_kg
        mock_config.get_llm.return_value = mock_llm
        mock_config.get_embed_model.return_value = mock_embed_model
        
        with patch.dict('os.environ', {
            'BATCH_MAX_NODES': '100',
            'CROSS_REPO_EMBEDDING_SIMILARITY_THRESHOLD': '0.80',
            'CROSS_REPO_MAX_CANDIDATE_PAIRS_PER_REPO_PAIR': '50',
            'CROSS_REPO_MIN_CONFIDENCE': '0.30'
        }):
            linker = CrossRepoLinker(mock_config, ["repo-a"])
            
            assert linker.batch_size == 100
            assert linker.embedding_similarity_threshold == 0.80
            assert linker.max_candidate_pairs_per_repo_pair == 50
            assert linker.min_confidence == 0.30


# ───────────────────────── Candidate Fetching Tests ─────────────────────────

class TestCandidateFetching:
    def test_fetch_candidate_nodes(self, linker, mock_kg, sample_node_with_outbound):
        """Fetch candidate nodes from knowledge graph."""
        mock_kg.get_cross_repo_candidates.return_value = [sample_node_with_outbound]
        
        result = linker._fetch_candidate_nodes("repo-a")
        
        assert len(result) == 1
        assert result[0].uri == sample_node_with_outbound.uri
        mock_kg.get_cross_repo_candidates.assert_called_once_with(repo_id="repo-a")

    def test_fetch_candidate_nodes_empty(self, linker, mock_kg):
        """Fetch candidate nodes returns empty list."""
        mock_kg.get_cross_repo_candidates.return_value = []
        
        result = linker._fetch_candidate_nodes("repo-a")
        
        assert result == []


# ───────────────────────── Signal Detection Tests ─────────────────────────

class TestSignalDetection:
    def test_has_outbound_true(self, sample_node_with_outbound):
        """Node has outbound calls."""
        assert CrossRepoLinker._has_outbound(sample_node_with_outbound) is True

    def test_has_outbound_false(self, sample_node_with_inbound):
        """Node without outbound calls."""
        assert CrossRepoLinker._has_outbound(sample_node_with_inbound) is False

    def test_has_outbound_no_summary(self):
        """Node without summary has no outbound."""
        node = Node(
            uri="test:uri",
            repo_id="repo",
            name="Test",
            kind=NodeKind.FILE,
            file_path="test.py",
            summary=None,
        )
        assert CrossRepoLinker._has_outbound(node) is False

    def test_has_inbound_true(self, sample_node_with_inbound):
        """Node has inbound contracts."""
        assert CrossRepoLinker._has_inbound(sample_node_with_inbound) is True

    def test_has_inbound_false(self, sample_node_with_outbound):
        """Node without inbound contracts."""
        assert CrossRepoLinker._has_inbound(sample_node_with_outbound) is False

    def test_linkable_nodes(self, linker, sample_node_with_outbound, sample_node_with_inbound):
        """Filter linkable nodes with signals."""
        node_no_signals = Node(
            uri="test:uri",
            repo_id="repo",
            name="Test",
            kind=NodeKind.FILE,
            file_path="test.py",
            summary=SemanticSummary(purpose="Test", outbound_calls=[], inbound_contracts=[]),
        )
        
        nodes = [sample_node_with_outbound, sample_node_with_inbound, node_no_signals]
        result = linker._linkable_nodes(nodes)
        
        assert len(result) == 2
        assert node_no_signals not in result


# ───────────────────────── Chunking Tests ─────────────────────────

class TestChunking:
    def test_chunk_items(self):
        """Chunk items into batches."""
        items = list(range(10))
        result = CrossRepoLinker._chunk_items(items, 3)
        
        assert len(result) == 4
        assert result[0] == [0, 1, 2]
        assert result[1] == [3, 4, 5]
        assert result[2] == [6, 7, 8]
        assert result[3] == [9]

    def test_chunk_items_zero_size(self):
        """Chunk with zero size returns single batch."""
        items = list(range(10))
        result = CrossRepoLinker._chunk_items(items, 0)
        
        assert len(result) == 1
        assert result[0] == items

    def test_chunk_items_negative_size(self):
        """Chunk with negative size returns single batch."""
        items = list(range(10))
        result = CrossRepoLinker._chunk_items(items, -1)
        
        assert len(result) == 1


# ───────────────────────── Embedding Tests ─────────────────────────

class TestEmbedding:
    def test_embed_signal_texts(self, linker, mock_embed_model):
        """Embed signal texts using embedding model."""
        texts = ["POST /api/users", "GET /api/users"]
        mock_embed_model.encode.side_effect = lambda t: [0.1, 0.2] if "POST" in t else [0.3, 0.4]
        
        result = linker._embed_signal_texts(texts)
        
        assert len(result) == 2
        assert result["POST /api/users"] == [0.1, 0.2]
        assert result["GET /api/users"] == [0.3, 0.4]
        assert mock_embed_model.encode.call_count == 2

    def test_embed_signal_texts_deduplicates(self, linker, mock_embed_model):
        """Embedding deduplicates identical texts."""
        texts = ["POST /api/users", "POST /api/users", "GET /api/data"]
        mock_embed_model.encode.return_value = [0.1, 0.2]
        
        result = linker._embed_signal_texts(texts)
        
        # Should only call encode once per unique text
        assert len(result) == 2
        assert mock_embed_model.encode.call_count == 2

    def test_cosine_similarity_identical_vectors(self):
        """Cosine similarity of identical vectors is 1.0."""
        a = [1.0, 2.0, 3.0]
        b = [1.0, 2.0, 3.0]
        
        result = CrossRepoLinker._cosine_similarity(a, b)
        
        assert abs(result - 1.0) < 0.001

    def test_cosine_similarity_orthogonal_vectors(self):
        """Cosine similarity of orthogonal vectors is 0.0."""
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        
        result = CrossRepoLinker._cosine_similarity(a, b)
        
        assert abs(result) < 0.001

    def test_cosine_similarity_opposite_vectors(self):
        """Cosine similarity of opposite vectors is -1.0."""
        a = [1.0, 0.0]
        b = [-1.0, 0.0]
        
        result = CrossRepoLinker._cosine_similarity(a, b)
        
        assert abs(result - (-1.0)) < 0.001

    def test_cosine_similarity_empty_vectors(self):
        """Cosine similarity of empty vectors is 0.0."""
        result = CrossRepoLinker._cosine_similarity([], [])
        assert result == 0.0

    def test_cosine_similarity_mismatched_dimensions(self):
        """Cosine similarity of mismatched dimensions is 0.0."""
        a = [1.0, 2.0]
        b = [1.0, 2.0, 3.0]
        
        result = CrossRepoLinker._cosine_similarity(a, b)
        assert result == 0.0

    def test_cosine_similarity_zero_vectors(self):
        """Cosine similarity of zero vectors is 0.0."""
        a = [0.0, 0.0, 0.0]
        b = [0.0, 0.0, 0.0]
        
        result = CrossRepoLinker._cosine_similarity(a, b)
        assert result == 0.0


# ───────────────────────── Candidate Building Tests ─────────────────────────

class TestCandidateBuilding:
    def test_build_embedding_candidates_basic(self, linker, mock_embed_model,
                                               sample_node_with_outbound, sample_node_with_inbound):
        """Build embedding candidates from outbound and inbound nodes."""
        # Mock embeddings with high similarity
        def encode_side_effect(text):
            if "POST /api/users" in text:
                return [0.9, 0.1]
            elif "GET /api/users" in text:
                return [0.8, 0.2]
            return [0.5, 0.5]
        
        mock_embed_model.encode.side_effect = encode_side_effect
        
        result = linker._build_embedding_candidates([sample_node_with_outbound], [sample_node_with_inbound])
        
        assert len(result) > 0
        assert result[0]["src_node"] == sample_node_with_outbound
        assert result[0]["dst_node"] == sample_node_with_inbound
        assert "embedding_similarity" in result[0]

    def test_build_embedding_candidates_below_threshold(self, linker, mock_embed_model):
        """Candidates below threshold are filtered out."""
        linker.embedding_similarity_threshold = 0.90  # Set high threshold
        
        src_node = Node(
            uri="repo://a/f.py#C:A",
            repo_id="repo-a",
            project_id="proj",
            name="A",
            kind=NodeKind.CLASS,
            file_path="f.py",
            summary=SemanticSummary(purpose="", outbound_calls=["call1"], inbound_contracts=[]),
        )
        
        dst_node = Node(
            uri="repo://b/f.py#C:B",
            repo_id="repo-b",
            project_id="proj",
            name="B",
            kind=NodeKind.CLASS,
            file_path="f.py",
            summary=SemanticSummary(purpose="", outbound_calls=[], inbound_contracts=["call2"]),
        )
        
        # Mock low similarity embeddings
        mock_embed_model.encode.side_effect = lambda t: [0.1, 0.0] if t == "call1" else [0.0, 0.1]
        
        result = linker._build_embedding_candidates([src_node], [dst_node])
        
        assert len(result) == 0

    def test_build_embedding_candidates_same_repo_filtered(self, linker, mock_embed_model):
        """Candidates from the same repo are filtered out."""
        node_a = Node(
            uri="repo://a/f.py#C:A",
            repo_id="same-repo",
            project_id="proj",
            name="A",
            kind=NodeKind.CLASS,
            file_path="f.py",
            summary=SemanticSummary(purpose="", outbound_calls=["call1"], inbound_contracts=[]),
        )
        
        node_b = Node(
            uri="repo://a/f.py#C:B",
            repo_id="same-repo",
            project_id="proj",
            name="B",
            kind=NodeKind.CLASS,
            file_path="f.py",
            summary=SemanticSummary(purpose="", outbound_calls=[], inbound_contracts=["call1"]),
        )
        
        mock_embed_model.encode.return_value = [0.9, 0.1]
        
        result = linker._build_embedding_candidates([node_a], [node_b])
        
        assert len(result) == 0

    def test_build_embedding_candidates_max_pairs_limit(self, linker, mock_embed_model):
        """Max candidate pairs per repo pair is enforced."""
        linker.max_candidate_pairs_per_repo_pair = 2
        
        # Create multiple nodes with different repos
        src_nodes = []
        dst_nodes = []
        for i in range(5):
            src_nodes.append(Node(
                uri=f"repo://a/f.py#C:Src{i}",
                repo_id="repo-a",
                project_id="proj",
                name=f"Src{i}",
                kind=NodeKind.CLASS,
                file_path="f.py",
                summary=SemanticSummary(purpose="", outbound_calls=[f"call{i}"], inbound_contracts=[]),
            ))
            dst_nodes.append(Node(
                uri=f"repo://b/f.py#C:Dst{i}",
                repo_id="repo-b",
                project_id="proj",
                name=f"Dst{i}",
                kind=NodeKind.CLASS,
                file_path="f.py",
                summary=SemanticSummary(purpose="", outbound_calls=[], inbound_contracts=[f"call{i}"]),
            ))
        
        mock_embed_model.encode.return_value = [0.9, 0.1]
        
        result = linker._build_embedding_candidates(src_nodes, dst_nodes)
        
        assert len(result) == 2  # Limited to max_candidate_pairs


# ───────────────────────── JSON Extraction Tests ─────────────────────────

class TestJSONExtraction:
    def test_extract_json_markdown_fence(self):
        """Extract JSON from markdown code fence."""
        text = '```json\n{"key": "value"}\n```'
        result = CrossRepoLinker._extract_json(text)
        assert result == '{"key": "value"}'

    def test_extract_json_without_language(self):
        """Extract JSON from code fence without language."""
        text = '```\n{"key": "value"}\n```'
        result = CrossRepoLinker._extract_json(text)
        assert result == '{"key": "value"}'

    def test_extract_json_plain_text(self):
        """Extract JSON from plain text."""
        text = 'Some text {"key": "value"} more text'
        result = CrossRepoLinker._extract_json(text)
        assert result == '{"key": "value"}'

    def test_extract_json_already_clean(self):
        """Extract from already clean JSON."""
        text = '{"key": "value"}'
        result = CrossRepoLinker._extract_json(text)
        assert result == '{"key": "value"}'

    def test_extract_repo(self):
        """Extract owner/repo from URI."""
        uri = "repo://owner/repo-name/path/file.py#CLASS:MyClass"
        result = CrossRepoLinker._extract_repo(uri)
        assert result == "owner/repo-name"

    def test_extract_repo_short_uri(self):
        """Extract from short URI."""
        uri = "repo://owner/repo"
        result = CrossRepoLinker._extract_repo(uri)
        assert result == "owner/repo"

    def test_extract_repo_invalid_uri(self):
        """Handle invalid URI."""
        uri = "invalid-uri"
        result = CrossRepoLinker._extract_repo(uri)
        assert result == uri


# ───────────────────────── Prompt Building Tests ─────────────────────────

class TestPromptBuilding:
    def test_build_candidate_pair_prompt(self, linker, sample_node_with_outbound, sample_node_with_inbound):
        """Build LLM prompt for candidate pairs."""
        candidate_pairs = [
            {
                "src_node": sample_node_with_outbound,
                "dst_node": sample_node_with_inbound,
                "embedding_similarity": 0.85,
                "matched_outbound_signal": "POST /api/users",
                "matched_inbound_contract": "POST /api/users",
            }
        ]
        
        result = linker._build_candidate_pair_prompt("repo-a", "repo-b", candidate_pairs)
        
        assert "repo-a" in result
        assert "repo-b" in result
        assert "POST /api/users" in result
        assert "0.85" in result
        assert "ServiceClient" in result
        assert "UserEndpoint" in result

    def test_build_candidate_pair_prompt_includes_schema(self, linker, sample_node_with_outbound, sample_node_with_inbound):
        """Prompt includes JSON schema hint."""
        candidate_pairs = [
            {
                "src_node": sample_node_with_outbound,
                "dst_node": sample_node_with_inbound,
                "embedding_similarity": 0.90,
                "matched_outbound_signal": "POST /api/users",
                "matched_inbound_contract": "POST /api/users",
            }
        ]
        
        result = linker._build_candidate_pair_prompt("repo-a", "repo-b", candidate_pairs)
        
        assert "relations" in result
        assert "confidence" in result
        assert "evidence_type" in result


# ───────────────────────── LLM Response Parsing Tests ─────────────────────────

class TestLLMResponseParsing:
    def test_parse_node_set_response_valid(self, linker, sample_node_with_outbound, sample_node_with_inbound):
        """Parse valid LLM response."""
        node_lookup = {
            sample_node_with_outbound.uri: sample_node_with_outbound,
            sample_node_with_inbound.uri: sample_node_with_inbound,
        }
        
        raw_response = json.dumps({
            "relations": [
                {
                    "src_uri": sample_node_with_outbound.uri,
                    "dst_uri": sample_node_with_inbound.uri,
                    "confidence": 0.85,
                    "evidence_type": "explicit_http_call",
                    "reasoning": "Client calls user API endpoint",
                }
            ]
        })
        
        result = linker._parse_node_set_response(raw_response, node_lookup)
        
        assert len(result) == 1
        assert result[0].src == sample_node_with_outbound.uri
        assert result[0].dst == sample_node_with_inbound.uri
        assert result[0].type == "EXTERNAL_REPO_CALL"
        assert result[0].props["confidence"] == 0.85

    def test_parse_node_set_response_filters_same_repo(self, linker):
        """Filter out relations within the same repo."""
        node_a = Node(
            uri="repo://owner/same-repo/a.py#C:A",
            repo_id="same-repo",
            project_id="proj",
            name="A",
            kind=NodeKind.CLASS,
            file_path="a.py",
            summary=SemanticSummary(purpose="", outbound_calls=["call"], inbound_contracts=[]),
        )
        node_b = Node(
            uri="repo://owner/same-repo/b.py#C:B",
            repo_id="same-repo",
            project_id="proj",
            name="B",
            kind=NodeKind.CLASS,
            file_path="b.py",
            summary=SemanticSummary(purpose="", outbound_calls=[], inbound_contracts=["call"]),
        )
        
        node_lookup = {node_a.uri: node_a, node_b.uri: node_b}
        
        raw_response = json.dumps({
            "relations": [{
                "src_uri": node_a.uri,
                "dst_uri": node_b.uri,
                "confidence": 0.85,
                "evidence_type": "test",
                "reasoning": "test",
            }]
        })
        
        result = linker._parse_node_set_response(raw_response, node_lookup)
        
        assert len(result) == 0  # Filtered out

    def test_parse_node_set_response_filters_low_confidence(self, linker, sample_node_with_outbound, sample_node_with_inbound):
        """Filter out low-confidence relations."""
        linker.min_confidence = 0.50
        
        node_lookup = {
            sample_node_with_outbound.uri: sample_node_with_outbound,
            sample_node_with_inbound.uri: sample_node_with_inbound,
        }
        
        raw_response = json.dumps({
            "relations": [{
                "src_uri": sample_node_with_outbound.uri,
                "dst_uri": sample_node_with_inbound.uri,
                "confidence": 0.30,  # Below threshold
                "evidence_type": "test",
                "reasoning": "test",
            }]
        })
        
        result = linker._parse_node_set_response(raw_response, node_lookup)
        
        assert len(result) == 0

    def test_parse_node_set_response_invalid_json(self, linker):
        """Handle invalid JSON response."""
        with pytest.raises(json.JSONDecodeError):
            linker._parse_node_set_response("not json", {})

    def test_parse_node_set_response_missing_nodes(self, linker):
        """Skip relations with missing nodes in lookup."""
        node_lookup = {}
        
        raw_response = json.dumps({
            "relations": [{
                "src_uri": "unknown:uri",
                "dst_uri": "another:unknown",
                "confidence": 0.85,
                "evidence_type": "test",
                "reasoning": "test",
            }]
        })
        
        result = linker._parse_node_set_response(raw_response, node_lookup)
        
        assert len(result) == 0


# ───────────────────────── LLM Inference Tests ─────────────────────────

class TestLLMInference:
    def test_infer_relations_success(self, linker, mock_llm, sample_node_with_outbound, sample_node_with_inbound):
        """Successfully infer relations from LLM."""
        candidate_pairs = [
            {
                "src_node": sample_node_with_outbound,
                "dst_node": sample_node_with_inbound,
                "embedding_similarity": 0.85,
                "matched_outbound_signal": "POST /api/users",
                "matched_inbound_contract": "POST /api/users",
            }
        ]
        
        mock_llm.call.return_value = json.dumps({
            "relations": [{
                "src_uri": sample_node_with_outbound.uri,
                "dst_uri": sample_node_with_inbound.uri,
                "confidence": 0.90,
                "evidence_type": "explicit_http_call",
                "reasoning": "Direct HTTP call",
            }]
        })
        
        result = linker.infer_relations_from_candidate_pairs("repo-a", "repo-b", candidate_pairs)
        
        assert len(result) == 1
        assert result[0].src == sample_node_with_outbound.uri
        assert result[0].dst == sample_node_with_inbound.uri
        mock_llm.call.assert_called_once()

    def test_infer_relations_retries_on_failure(self, linker, mock_llm, sample_node_with_outbound, sample_node_with_inbound):
        """Retry LLM call on JSON parse error."""
        candidate_pairs = [
            {
                "src_node": sample_node_with_outbound,
                "dst_node": sample_node_with_inbound,
                "embedding_similarity": 0.85,
                "matched_outbound_signal": "POST /api/users",
                "matched_inbound_contract": "POST /api/users",
            }
        ]
        
        # First two calls fail, third succeeds
        mock_llm.call.side_effect = [
            "invalid json",
            "also invalid",
            json.dumps({"relations": []}),
        ]
        
        result = linker.infer_relations_from_candidate_pairs("repo-a", "repo-b", candidate_pairs)
        
        assert mock_llm.call.call_count == 3
        assert len(result) == 0

    def test_infer_relations_returns_empty_after_retries(self, linker, mock_llm, sample_node_with_outbound, sample_node_with_inbound):
        """Return empty list after all retries fail."""
        candidate_pairs = [
            {
                "src_node": sample_node_with_outbound,
                "dst_node": sample_node_with_inbound,
                "embedding_similarity": 0.85,
                "matched_outbound_signal": "POST /api/users",
                "matched_inbound_contract": "POST /api/users",
            }
        ]
        
        mock_llm.call.return_value = "invalid json forever"
        
        result = linker.infer_relations_from_candidate_pairs("repo-a", "repo-b", candidate_pairs)
        
        assert mock_llm.call.call_count == 3
        assert len(result) == 0


# ───────────────────────── Full Pipeline Tests ─────────────────────────

class TestFullPipeline:
    def test_repo_linking_with_two_repos(self, linker, mock_kg, mock_llm, mock_embed_model,
                                         sample_node_with_outbound, sample_node_with_inbound):
        """Full pipeline with two repositories."""
        mock_kg.get_cross_repo_candidates.side_effect = lambda repo_id: (
            [sample_node_with_outbound] if repo_id == "repo-a" else [sample_node_with_inbound]
        )
        
        mock_embed_model.encode.return_value = [0.9, 0.1]
        
        mock_llm.call.return_value = json.dumps({
            "relations": [{
                "src_uri": sample_node_with_outbound.uri,
                "dst_uri": sample_node_with_inbound.uri,
                "confidence": 0.85,
                "evidence_type": "explicit_http_call",
                "reasoning": "Direct API call",
            }]
        })
        
        result = linker.repo_linking()
        
        assert len(result) == 1
        assert result[0].src == sample_node_with_outbound.uri
        assert result[0].dst == sample_node_with_inbound.uri

    def test_repo_linking_with_target_repo(self, linker, mock_kg, mock_llm, mock_embed_model,
                                           sample_node_with_outbound, sample_node_with_inbound):
        """Full pipeline with target repo specified."""
        mock_kg.get_cross_repo_candidates.side_effect = lambda repo_id: (
            [sample_node_with_outbound] if repo_id == "repo-a" else [sample_node_with_inbound]
        )
        
        mock_embed_model.encode.return_value = [0.9, 0.1]
        
        mock_llm.call.return_value = json.dumps({
            "relations": [{
                "src_uri": sample_node_with_outbound.uri,
                "dst_uri": sample_node_with_inbound.uri,
                "confidence": 0.85,
                "evidence_type": "explicit_http_call",
                "reasoning": "Direct API call",
            }]
        })
        
        result = linker.repo_linking(target_repo="repo-a")
        
        assert len(result) == 1

    def test_repo_linking_single_repo_skips(self, mock_config, mock_kg, mock_llm, mock_embed_model):
        """Skip linking with less than 2 repos."""
        mock_config.get_knowledge_graph.return_value = mock_kg
        mock_config.get_llm.return_value = mock_llm
        mock_config.get_embed_model.return_value = mock_embed_model
        
        linker = CrossRepoLinker(mock_config, ["repo-a"])
        
        result = linker.repo_linking()
        
        assert len(result) == 0
        mock_kg.get_cross_repo_candidates.assert_not_called()

    def test_repo_linking_no_candidates_skips(self, linker, mock_kg):
        """Skip linking when no candidates found."""
        mock_kg.get_cross_repo_candidates.return_value = []
        
        result = linker.repo_linking()
        
        assert len(result) == 0

    def test_repo_linking_deduplicates_relations(self, linker, mock_kg, mock_llm, mock_embed_model,
                                                 sample_node_with_outbound, sample_node_with_inbound):
        """Deduplicate identical relations."""
        mock_kg.get_cross_repo_candidates.side_effect = lambda repo_id: (
            [sample_node_with_outbound] if repo_id == "repo-a" else [sample_node_with_inbound]
        )
        
        mock_embed_model.encode.return_value = [0.9, 0.1]
        
        # Return duplicate relations
        mock_llm.call.return_value = json.dumps({
            "relations": [
                {
                    "src_uri": sample_node_with_outbound.uri,
                    "dst_uri": sample_node_with_inbound.uri,
                    "confidence": 0.85,
                    "evidence_type": "explicit_http_call",
                    "reasoning": "Call 1",
                },
                {
                    "src_uri": sample_node_with_outbound.uri,
                    "dst_uri": sample_node_with_inbound.uri,
                    "confidence": 0.90,  # Different confidence
                    "evidence_type": "explicit_http_call",
                    "reasoning": "Call 2",
                }
            ]
        })
        
        result = linker.repo_linking()
        
        # Should deduplicate by (src, dst, type) tuple
        assert len(result) == 1

    def test_repo_linking_batches_candidates(self, linker, mock_kg, mock_llm, mock_embed_model):
        """Batch processing of candidate pairs."""
        linker.batch_size = 2
        
        # Create multiple nodes to force batching
        src_nodes = []
        dst_nodes = []
        for i in range(5):
            src_nodes.append(Node(
                uri=f"repo://a/f.py#C:Src{i}",
                repo_id="repo-a",
                project_id="proj",
                name=f"Src{i}",
                kind=NodeKind.CLASS,
                file_path="f.py",
                summary=SemanticSummary(purpose="", outbound_calls=[f"call{i}"], inbound_contracts=[]),
            ))
            dst_nodes.append(Node(
                uri=f"repo://b/f.py#C:Dst{i}",
                repo_id="repo-b",
                project_id="proj",
                name=f"Dst{i}",
                kind=NodeKind.CLASS,
                file_path="f.py",
                summary=SemanticSummary(purpose="", outbound_calls=[], inbound_contracts=[f"call{i}"]),
            ))
        
        mock_kg.get_cross_repo_candidates.side_effect = lambda repo_id: (
            src_nodes if repo_id == "repo-a" else dst_nodes
        )
        
        mock_embed_model.encode.return_value = [0.9, 0.1]
        
        mock_llm.call.return_value = json.dumps({"relations": []})
        
        result = linker.repo_linking()
        
        # Should call LLM multiple times due to batching
        assert mock_llm.call.call_count >= 2

    def test_repo_linking_no_linkable_nodes(self, linker, mock_kg):
        """Skip when nodes have no linking signals."""
        node_no_signals = Node(
            uri="repo://a/f.py#C:A",
            repo_id="repo-a",
            project_id="proj",
            name="A",
            kind=NodeKind.CLASS,
            file_path="f.py",
            summary=SemanticSummary(purpose="", outbound_calls=[], inbound_contracts=[]),
        )
        
        mock_kg.get_cross_repo_candidates.return_value = [node_no_signals]
        
        result = linker.repo_linking()
        
        assert len(result) == 0


# ───────────────────────── Edge Cases ─────────────────────────

class TestEdgeCases:
    def test_empty_repo_ids(self, mock_config, mock_kg, mock_llm, mock_embed_model):
        """Handle empty repo IDs list."""
        mock_config.get_knowledge_graph.return_value = mock_kg
        mock_config.get_llm.return_value = mock_llm
        mock_config.get_embed_model.return_value = mock_embed_model
        
        linker = CrossRepoLinker(mock_config, [])
        result = linker.repo_linking()
        
        assert len(result) == 0

    def test_node_without_summary(self, linker):
        """Handle nodes without summary."""
        node = Node(
            uri="test:uri",
            repo_id="repo",
            project_id="proj",
            name="Test",
            kind=NodeKind.FILE,
            file_path="test.py",
            summary=None,
        )
        
        assert not linker._has_outbound(node)
        assert not linker._has_inbound(node)

    def test_parse_malformed_llm_response(self, linker):
        """Handle malformed LLM response structure - returns empty list."""
        raw_response = json.dumps({"wrong_key": "wrong_value"})
        
        # The response doesn't have 'relations' key, defaults to empty list
        result = linker._parse_node_set_response(raw_response, {})
        assert len(result) == 0
        
    def test_parse_llm_response_relations_not_list(self, linker):
        """Raise ValueError when relations is not a list."""
        raw_response = json.dumps({"relations": "not_a_list"})
        
        with pytest.raises(ValueError, match="must include 'relations' as a list"):
            linker._parse_node_set_response(raw_response, {})

    def test_confidence_boundary_conditions(self, linker, sample_node_with_outbound, sample_node_with_inbound):
        """Test confidence at boundary values."""
        linker.min_confidence = 0.25
        
        node_lookup = {
            sample_node_with_outbound.uri: sample_node_with_outbound,
            sample_node_with_inbound.uri: sample_node_with_inbound,
        }
        
        # Exactly at threshold
        raw_response = json.dumps({
            "relations": [{
                "src_uri": sample_node_with_outbound.uri,
                "dst_uri": sample_node_with_inbound.uri,
                "confidence": 0.25,
                "evidence_type": "test",
                "reasoning": "test",
            }]
        })
        
        result = linker._parse_node_set_response(raw_response, node_lookup)
        assert len(result) == 1
        
        # Just below threshold
        raw_response = json.dumps({
            "relations": [{
                "src_uri": sample_node_with_outbound.uri,
                "dst_uri": sample_node_with_inbound.uri,
                "confidence": 0.24,
                "evidence_type": "test",
                "reasoning": "test",
            }]
        })
        
        result = linker._parse_node_set_response(raw_response, node_lookup)
        assert len(result) == 0
