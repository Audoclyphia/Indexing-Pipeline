"""
Unit tests for Relation and UnClearRelation dataclasses.
"""
import pytest

from src.schemas.relation import Relation, UnClearRelation


class TestRelation:
    """Tests for Relation dataclass."""
    
    def test_valid_relation_construction(self):
        """Test creating a valid Relation with all fields."""
        relation = Relation(
            src="repo://test_repo/file1.py#FUNCTION:func1",
            dst="repo://test_repo/file2.py#CLASS:Class2",
            type="USES",
            props={"line_number": 42, "confidence": 0.95}
        )
        
        assert relation.src == "repo://test_repo/file1.py#FUNCTION:func1"
        assert relation.dst == "repo://test_repo/file2.py#CLASS:Class2"
        assert relation.type == "USES"
        assert relation.props == {"line_number": 42, "confidence": 0.95}
    
    def test_relation_with_default_props(self):
        """Test Relation with default empty props dict."""
        relation = Relation(
            src="repo://test_repo/src.py#CLASS:Source",
            dst="repo://test_repo/dst.py#CLASS:Target",
            type="INHERITS"
        )
        
        assert relation.src == "repo://test_repo/src.py#CLASS:Source"
        assert relation.dst == "repo://test_repo/dst.py#CLASS:Target"
        assert relation.type == "INHERITS"
        assert relation.props == {}
    
    def test_relation_with_different_types(self):
        """Test Relation with various relation types."""
        relation_types = ["USES", "INHERITS", "IMPLEMENTS", "CALLS", "DEPENDS", "CONTAINS"]
        
        for rel_type in relation_types:
            relation = Relation(
                src="repo://test/a.py#CLASS:A",
                dst="repo://test/b.py#CLASS:B",
                type=rel_type
            )
            assert relation.type == rel_type
    
    def test_relation_props_is_mutable(self):
        """Test that props dictionary can be modified."""
        relation = Relation(
            src="repo://test/a.py#FUNCTION:a",
            dst="repo://test/b.py#FUNCTION:b",
            type="CALLS"
        )
        
        relation.props["metadata"] = "value"
        assert relation.props["metadata"] == "value"
    
    def test_relation_with_empty_strings(self):
        """Test Relation with empty strings (edge case)."""
        relation = Relation(
            src="",
            dst="",
            type=""
        )
        
        assert relation.src == ""
        assert relation.dst == ""
        assert relation.type == ""


class TestUnClearRelation:
    """Tests for UnClearRelation dataclass."""
    
    def test_valid_unclear_relation_construction(self):
        """Test creating a valid UnClearRelation with all fields."""
        unclear = UnClearRelation(
            src="repo://test_repo/main.py#FUNCTION:main",
            node_name="helper_function",
            dist="utils.helper",
            type="USES",
            line_num=15
        )
        
        assert unclear.src == "repo://test_repo/main.py#FUNCTION:main"
        assert unclear.node_name == "helper_function"
        assert unclear.dist == "utils.helper"
        assert unclear.type == "USES"
        assert unclear.line_num == 15
    
    def test_unclear_relation_with_default_line_num(self):
        """Test UnClearRelation with default None line_num."""
        unclear = UnClearRelation(
            src="repo://test/src.py#CLASS:Source",
            node_name="Target",
            dist="package.module",
            type="IMPORTS"
        )
        
        assert unclear.src == "repo://test/src.py#CLASS:Source"
        assert unclear.node_name == "Target"
        assert unclear.dist == "package.module"
        assert unclear.type == "IMPORTS"
        assert unclear.line_num is None
    
    def test_unclear_relation_with_zero_line_num(self):
        """Test UnClearRelation with line_num of 0."""
        unclear = UnClearRelation(
            src="repo://test/file.py#MODULE",
            node_name="import_name",
            dist="module",
            type="IMPORTS",
            line_num=0
        )
        
        assert unclear.line_num == 0
    
    def test_unclear_relation_with_nested_dist(self):
        """Test UnClearRelation with deeply nested dist."""
        unclear = UnClearRelation(
            src="repo://test/main.py#FUNCTION:process",
            node_name="DatabaseConnection",
            dist="app.database.connection.pool",
            type="USES"
        )
        
        assert unclear.dist == "app.database.connection.pool"
    
    def test_unclear_relation_various_types(self):
        """Test UnClearRelation with various relation types."""
        types = ["USES", "IMPORTS", "CALLS", "REFERENCES"]
        
        for rel_type in types:
            unclear = UnClearRelation(
                src="repo://test/a.py#FUNCTION:a",
                node_name="b",
                dist="module.b",
                type=rel_type
            )
            assert unclear.type == rel_type
    
    def test_unclear_relation_with_relative_import(self):
        """Test UnClearRelation representing a relative import."""
        unclear = UnClearRelation(
            src="repo://test/src/module.py#MODULE",
            node_name="sibling_module",
            dist="..sibling",
            type="IMPORTS",
            line_num=1
        )
        
        assert unclear.dist == "..sibling"
        assert unclear.node_name == "sibling_module"
