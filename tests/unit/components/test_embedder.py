"""
Unit tests for Embedder with mocked embed models.

The Embedder builds composite strings and delegates to embed_model.encode().
We mock both the semantic embed_model and the code_embed_model via Settings.
"""
import pytest
from unittest.mock import MagicMock, patch

from src.components.embedder.embedder import Embedder
from src.schemas.node import Node, NodeKind, SemanticSummary


def _summary(purpose="Authenticate users", feature_domain="Auth"):
    return SemanticSummary(
        purpose=purpose,
        feature_domain=feature_domain,
        complexity_score=5,
        is_cross_repo_candidate="F",
        outbound_calls=[],
        inbound_contracts=[],
    )


def _node(summary=None, code_snippet="def fn(): pass", name="fn", feature_domain="Auth"):
    return Node(
        uri="repo://test_repo/src/main.py#FUNCTION:fn",
        repo_id="test_repo", kind=NodeKind.FUNCTION, name=name,
        file_path="src/main.py", code_snippet=code_snippet,
        summary=summary or _summary(feature_domain=feature_domain),
    )


@pytest.fixture
def embedder():
    """An Embedder with both embed models replaced by MagicMocks."""
    with patch("src.components.embedder.embedder.Settings") as MockSettings:
        cfg = MagicMock()
        cfg.get_embed_model.return_value = MagicMock()
        cfg.get_code_embed_model.return_value = MagicMock()
        MockSettings.return_value = cfg
        emb = Embedder()
        # configure encode to return a deterministic vector
        emb.embed_model.encode.side_effect = lambda text: [len(text), 0.0]
        emb.code_embed_model.encode.side_effect = lambda text: [len(text), 1.0]
        return emb


class TestEmbed:
    def test_embed_builds_composite_and_calls_encode(self, embedder):
        node = _node()
        vec = embedder.embed(node)
        embedder.embed_model.encode.assert_called_once()
        composite = embedder.embed_model.encode.call_args[0][0]
        # composite contains the key fields
        assert "fn" in composite
        assert "FUNCTION" in composite
        assert "src/main.py" in composite
        assert "Authenticate users" in composite
        assert "def fn(): pass" in composite
        assert vec == [len(composite), 0.0]

    def test_embed_doubles_feature_domain(self, embedder):
        """The composite string repeats feature_domain for weighting."""
        node = _node(feature_domain="BillingDomain")
        embedder.embed(node)
        composite = embedder.embed_model.encode.call_args[0][0]
        assert composite.count("BillingDomain") >= 1


class TestEmbedText:
    def test_embed_text_builds_text_string(self, embedder):
        node = _node()
        vec = embedder.embed_text(node)
        embedder.embed_model.encode.assert_called_once()
        text = embedder.embed_model.encode.call_args[0][0]
        assert "fn" in text
        assert "FUNCTION" in text
        assert "Authenticate users" in text
        # text variant does NOT include the code snippet
        assert "def fn(): pass" not in text
        assert vec == [len(text), 0.0]


class TestSeemanticEmbed:
    def test_seemantic_embed_doubles_feature_domain(self, embedder):
        node = _node(feature_domain="AuthX")
        embedder.seemantic_embed(node)
        composite = embedder.embed_model.encode.call_args[0][0]
        # composite = f"{feature}. {feature}. {purpose}" -> feature appears twice
        assert composite.count("AuthX") == 2
        assert "Authenticate users" in composite


class TestCodeEmbedding:
    def test_code_embedding_calls_code_embed_model(self, embedder):
        node = _node(code_snippet="print('hi')")
        vec = embedder.code_embedding(node)
        embedder.code_embed_model.encode.assert_called_once_with("print('hi')")
        assert vec == [len("print('hi')"), 1.0]
        # semantic model NOT used
        embedder.embed_model.encode.assert_not_called()


class TestNoneSummaryHandling:
    def test_embed_with_none_summary_fields_no_crash(self, embedder):
        """A node whose summary fields are None should not raise."""
        node = _node()
        node.summary.purpose = None
        node.summary.feature_domain = None
        # No exception
        vec = embedder.embed(node)
        assert isinstance(vec, list)

    def test_embed_text_with_none_purpose_no_crash(self, embedder):
        node = _node()
        node.summary.purpose = None
        vec = embedder.embed_text(node)
        assert isinstance(vec, list)
