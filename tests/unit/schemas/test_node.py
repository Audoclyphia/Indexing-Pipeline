"""
Unit tests for Node, NodeKind, and SemanticSummary Pydantic models.
"""
import pytest
from pydantic import ValidationError

from src.schemas.node import Node, NodeKind, SemanticSummary


class TestNodeKind:
    """Tests for NodeKind enum."""
    
    def test_valid_node_kinds(self):
        """Test all valid NodeKind values."""
        assert NodeKind.REPOSITORY == "REPOSITORY"
        assert NodeKind.FILE == "FILE"
        assert NodeKind.MODULE == "MODULE"
        assert NodeKind.CLASS == "CLASS"
        assert NodeKind.INTERFACE == "INTERFACE"
        assert NodeKind.FUNCTION == "FUNCTION"
        assert NodeKind.ENDPOINT == "ENDPOINT"
        assert NodeKind.CLUSTER == "CLUSTER"
    
    def test_invalid_node_kind_raises_error(self):
        """Test that invalid NodeKind raises ValueError."""
        with pytest.raises(ValueError):
            NodeKind("INVALID_KIND")


class TestSemanticSummary:
    """Tests for SemanticSummary model."""
    
    def test_valid_semantic_summary_construction(self):
        """Test creating a valid SemanticSummary with all required fields."""
        summary = SemanticSummary(
            purpose="Process user authentication",
            feature_domain="Authentication",
            complexity_score=7,
            is_cross_repo_candidate="T",
            outbound_calls=["HTTP POST /api/login"],
            inbound_contracts=["HTTP endpoint POST /login"]
        )
        
        assert summary.purpose == "Process user authentication"
        assert summary.feature_domain == "Authentication"
        assert summary.complexity_score == 7
        assert summary.is_cross_repo_candidate == "T"
        assert summary.outbound_calls == ["HTTP POST /api/login"]
        assert summary.inbound_contracts == ["HTTP endpoint POST /login"]
    
    def test_semantic_summary_with_defaults(self):
        """Test SemanticSummary with default values."""
        summary = SemanticSummary(purpose="Test purpose")
        
        assert summary.purpose == "Test purpose"
        assert summary.feature_domain == ""
        assert summary.complexity_score is None
        assert summary.is_cross_repo_candidate == "F"
        assert summary.outbound_calls == []
        assert summary.inbound_contracts == []
    
    # Tests for normalize_cross_repo_candidate
    
    def test_normalize_cross_repo_candidate_bool_true(self):
        """Test normalization with boolean True."""
        summary = SemanticSummary(
            purpose="Test",
            is_cross_repo_candidate=True
        )
        assert summary.is_cross_repo_candidate == "T"
    
    def test_normalize_cross_repo_candidate_bool_false(self):
        """Test normalization with boolean False."""
        summary = SemanticSummary(
            purpose="Test",
            is_cross_repo_candidate=False
        )
        assert summary.is_cross_repo_candidate == "F"
    
    def test_normalize_cross_repo_candidate_string_variants(self):
        """Test normalization with various string representations of True."""
        true_variants = ["T", "TRUE", "true", "yes", "YES", "Y", "y", "1"]
        
        for variant in true_variants:
            summary = SemanticSummary(
                purpose="Test",
                is_cross_repo_candidate=variant
            )
            assert summary.is_cross_repo_candidate == "T", f"Failed for variant: {variant}"
    
    def test_normalize_cross_repo_candidate_false_string_variants(self):
        """Test normalization with various string representations of False."""
        false_variants = ["F", "FALSE", "false", "no", "NO", "N", "n", "0"]
        
        for variant in false_variants:
            summary = SemanticSummary(
                purpose="Test",
                is_cross_repo_candidate=variant
            )
            assert summary.is_cross_repo_candidate == "F", f"Failed for variant: {variant}"
    
    def test_normalize_cross_repo_candidate_none(self):
        """Test normalization with None value."""
        summary = SemanticSummary(
            purpose="Test",
            is_cross_repo_candidate=None
        )
        assert summary.is_cross_repo_candidate == "F"
    
    def test_normalize_cross_repo_candidate_int_zero(self):
        """Test normalization with integer 0."""
        summary = SemanticSummary(
            purpose="Test",
            is_cross_repo_candidate=0
        )
        assert summary.is_cross_repo_candidate == "F"
    
    def test_normalize_cross_repo_candidate_int_one(self):
        """Test normalization with integer 1."""
        summary = SemanticSummary(
            purpose="Test",
            is_cross_repo_candidate=1
        )
        assert summary.is_cross_repo_candidate == "T"
    
    def test_normalize_cross_repo_candidate_invalid_defaults_to_false(self):
        """Test that invalid values default to F."""
        summary = SemanticSummary(
            purpose="Test",
            is_cross_repo_candidate="INVALID"
        )
        assert summary.is_cross_repo_candidate == "F"
    
    # Tests for normalize_signal_list
    
    def test_normalize_signal_list_with_list(self):
        """Test normalization with a list input."""
        summary = SemanticSummary(
            purpose="Test",
            outbound_calls=["call1", "call2", "call3"]
        )
        assert summary.outbound_calls == ["call1", "call2", "call3"]
    
    def test_normalize_signal_list_with_string(self):
        """Test normalization with a string input."""
        summary = SemanticSummary(
            purpose="Test",
            outbound_calls="single call"
        )
        assert summary.outbound_calls == ["single call"]
    
    def test_normalize_signal_list_with_empty_string(self):
        """Test normalization with an empty string."""
        summary = SemanticSummary(
            purpose="Test",
            outbound_calls=""
        )
        assert summary.outbound_calls == []
    
    def test_normalize_signal_list_with_none(self):
        """Test normalization with None value."""
        summary = SemanticSummary(
            purpose="Test",
            outbound_calls=None
        )
        assert summary.outbound_calls == []
    
    def test_normalize_signal_list_with_set(self):
        """Test normalization with a set input."""
        summary = SemanticSummary(
            purpose="Test",
            inbound_contracts={"contract1", "contract2"}
        )
        assert len(summary.inbound_contracts) == 2
        assert "contract1" in summary.inbound_contracts
        assert "contract2" in summary.inbound_contracts
    
    def test_normalize_signal_list_with_tuple(self):
        """Test normalization with a tuple input."""
        summary = SemanticSummary(
            purpose="Test",
            inbound_contracts=("contract1", "contract2")
        )
        assert summary.inbound_contracts == ["contract1", "contract2"]
    
    def test_normalize_signal_list_filters_empty_strings(self):
        """Test that empty strings are filtered out from lists."""
        summary = SemanticSummary(
            purpose="Test",
            outbound_calls=["call1", "", "  ", "call2"]
        )
        assert summary.outbound_calls == ["call1", "call2"]
    
    def test_normalize_signal_list_strips_whitespace(self):
        """Test that whitespace is stripped from list items."""
        summary = SemanticSummary(
            purpose="Test",
            outbound_calls=["  call1  ", "call2\n"]
        )
        assert summary.outbound_calls == ["call1", "call2"]


class TestNode:
    """Tests for Node model."""
    
    def test_valid_node_construction_with_all_fields(self):
        """Test creating a valid Node with all required fields."""
        summary = SemanticSummary(
            purpose="Test function",
            feature_domain="Testing"
        )
        
        node = Node(
            uri="repo://test_repo/test.py#FUNCTION:test_func",
            repo_id="test_repo",
            kind=NodeKind.FUNCTION,
            name="test_func",
            file_path="test.py",
            language="python",
            code_snippet="def test_func(): pass",
            code_hash="abc123",
            summary=summary,
            text_embedding=[0.1] * 768,
            metadata={"line_count": 10}
        )
        
        assert node.uri == "repo://test_repo/test.py#FUNCTION:test_func"
        assert node.repo_id == "test_repo"
        assert node.kind == NodeKind.FUNCTION
        assert node.name == "test_func"
        assert node.file_path == "test.py"
        assert node.language == "python"
        assert node.code_snippet == "def test_func(): pass"
        assert node.code_hash == "abc123"
        assert node.summary == summary
        assert len(node.text_embedding) == 768
        assert node.metadata["line_count"] == 10
    
    def test_node_with_minimal_required_fields(self):
        """Test Node with only required fields."""
        node = Node(
            uri="repo://test_repo/test.py#MODULE",
            repo_id="test_repo",
            kind=NodeKind.MODULE,
            name="test",
            file_path="test.py"
        )
        
        assert node.uri == "repo://test_repo/test.py#MODULE"
        assert node.repo_id == "test_repo"
        assert node.kind == NodeKind.MODULE
        assert node.name == "test"
        assert node.file_path == "test.py"
        assert node.project_id == ""
        assert node.language is None
        assert node.code_snippet is None
        assert node.code_hash is None
        assert node.summary is None
        assert node.text_embedding is None
        assert node.centroid is None
        assert node.metadata == {}
    
    def test_node_missing_required_field_raises_error(self):
        """Test that missing required fields raise ValidationError."""
        with pytest.raises(ValidationError):
            Node(
                # Missing uri
                repo_id="test_repo",
                kind=NodeKind.FUNCTION,
                name="test_func",
                file_path="test.py"
            )
    
    def test_node_invalid_kind_raises_error(self):
        """Test that invalid NodeKind raises ValidationError."""
        with pytest.raises(ValidationError):
            Node(
                uri="repo://test_repo/test.py#INVALID:test",
                repo_id="test_repo",
                kind="INVALID_KIND",
                name="test",
                file_path="test.py"
            )
    
    def test_node_with_none_name_raises_error(self):
        """Test that None name raises ValidationError."""
        with pytest.raises(ValidationError):
            Node(
                uri="repo://test_repo/test.py#MODULE",
                repo_id="test_repo",
                kind=NodeKind.MODULE,
                name=None,
                file_path="test.py"
            )
    
    def test_node_optional_fields_default_correctly(self):
        """Test that optional fields default to correct values."""
        node = Node(
            uri="repo://test_repo/test.py#CLASS:TestClass",
            repo_id="test_repo",
            kind=NodeKind.CLASS,
            name="TestClass",
            file_path="test.py"
        )
        
        assert node.summary is None
        assert node.text_embedding is None
        assert node.centroid is None
        assert node.metadata == {}
        assert node.project_id == ""
        assert node.language is None
        assert node.code_snippet is None
        assert node.code_hash is None
    
    def test_node_with_cluster_centroid(self):
        """Test Node with CLUSTER kind and centroid."""
        node = Node(
            uri="repo://test_repo/clusters#CLUSTER:cluster_1",
            repo_id="test_repo",
            kind=NodeKind.CLUSTER,
            name="cluster_1",
            file_path="",
            centroid=[0.5] * 768
        )
        
        assert node.kind == NodeKind.CLUSTER
        assert len(node.centroid) == 768
        assert node.centroid[0] == 0.5
    
    def test_node_metadata_is_mutable(self):
        """Test that node metadata can be modified."""
        node = Node(
            uri="repo://test_repo/test.py#FUNCTION:func",
            repo_id="test_repo",
            kind=NodeKind.FUNCTION,
            name="func",
            file_path="test.py"
        )
        
        node.metadata["custom_key"] = "custom_value"
        assert node.metadata["custom_key"] == "custom_value"
