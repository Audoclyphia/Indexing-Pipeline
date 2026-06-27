"""
Unit tests for ParserBase helper methods.
Tests are conducted via a minimal concrete subclass.
"""
import pytest
from src.components.parser.base import ParserBase, ParserResult
from src.core.config import Settings
from src.schemas.entities.repository import Repository


class MinimalParser(ParserBase):
    """Minimal concrete subclass for testing ParserBase helper methods."""
    
    def parse(self, file_path: str, content: str, name: str) -> ParserResult:
        """Minimal implementation - not used in these tests."""
        return ParserResult(nodes=[], relations=[], unclear_relations=[])


class TestParserBase:
    """Tests for ParserBase helper methods."""
    
    @pytest.fixture
    def parser(self):
        """Create a MinimalParser instance with test configuration."""
        settings = Settings()
        settings.repository = Repository(
            name="test_repo",
            owner="test_owner",
            full_name="test_owner/test_repo",
            clone_url="https://github.com/test_owner/test_repo.git",
            html_url="https://github.com/test_owner/test_repo",
            default_branch="main"
        )
        return MinimalParser(config=settings)
    
    # Tests for _make_stable_uri()
    
    def test_make_stable_uri_produces_correct_format(self, parser):
        """Test _make_stable_uri() produces repo://<repo_id>/<file_path>#<kind>:<name>."""
        uri = parser._make_stable_uri(
            file_path="src/main.py",
            kind="FUNCTION",
            name="process_data"
        )
        
        assert uri == "repo://test_owner/test_repo/src/main.py#FUNCTION:process_data"
    
    def test_make_stable_uri_with_class(self, parser):
        """Test _make_stable_uri() for CLASS kind."""
        uri = parser._make_stable_uri(
            file_path="src/models/user.py",
            kind="CLASS",
            name="User"
        )
        
        assert uri == "repo://test_owner/test_repo/src/models/user.py#CLASS:User"
    
    def test_make_stable_uri_with_module(self, parser):
        """Test _make_stable_uri() for MODULE kind."""
        uri = parser._make_stable_uri(
            file_path="src/utils",
            kind="MODULE",
            name="utils"
        )
        
        assert uri == "repo://test_owner/test_repo/src/utils#MODULE:utils"
    
    def test_make_stable_uri_converts_backslashes_to_forward_slashes(self, parser):
        """Test that backslashes in file_path are converted to forward slashes."""
        uri = parser._make_stable_uri(
            file_path="src\\components\\parser.py",
            kind="FUNCTION",
            name="parse"
        )
        
        # Backslashes should be converted to forward slashes
        assert uri == "repo://test_owner/test_repo/src/components/parser.py#FUNCTION:parse"
        assert "\\" not in uri
    
    def test_make_stable_uri_with_nested_windows_path(self, parser):
        """Test backslash conversion in deeply nested Windows paths."""
        uri = parser._make_stable_uri(
            file_path="src\\deep\\nested\\path\\file.py",
            kind="CLASS",
            name="MyClass"
        )
        
        assert uri == "repo://test_owner/test_repo/src/deep/nested/path/file.py#CLASS:MyClass"
        assert "\\" not in uri
    
    def test_make_stable_uri_with_mixed_slashes(self, parser):
        """Test handling of mixed forward and backslashes."""
        uri = parser._make_stable_uri(
            file_path="src/components\\parser\\base.py",
            kind="FUNCTION",
            name="helper"
        )
        
        assert uri == "repo://test_owner/test_repo/src/components/parser/base.py#FUNCTION:helper"
        assert "\\" not in uri
    
    def test_make_stable_uri_with_special_characters_in_name(self, parser):
        """Test URI generation with special characters in name."""
        uri = parser._make_stable_uri(
            file_path="src/test.py",
            kind="FUNCTION",
            name="__init__"
        )
        
        assert uri == "repo://test_owner/test_repo/src/test.py#FUNCTION:__init__"
    
    def test_make_stable_uri_with_method_including_class_name(self, parser):
        """Test URI generation for method with class name prefix."""
        uri = parser._make_stable_uri(
            file_path="src/models.py",
            kind="FUNCTION",
            name="User.authenticate"
        )
        
        assert uri == "repo://test_owner/test_repo/src/models.py#FUNCTION:User.authenticate"
    
    # Tests for compute_code_hash()
    
    def test_compute_code_hash_returns_md5_hex_string(self, parser):
        """Test compute_code_hash() returns a valid MD5 hex string."""
        code = "def test(): pass"
        hash_value = parser.compute_code_hash(code)
        
        # MD5 hex string is always 32 characters
        assert len(hash_value) == 32
        # Should be valid hexadecimal
        assert all(c in '0123456789abcdef' for c in hash_value)
    
    def test_compute_code_hash_consistent_for_same_input(self, parser):
        """Test compute_code_hash() returns consistent hash for same input."""
        code = "def example_function():\n    return 42"
        
        hash1 = parser.compute_code_hash(code)
        hash2 = parser.compute_code_hash(code)
        
        assert hash1 == hash2
    
    def test_compute_code_hash_different_for_different_inputs(self, parser):
        """Test compute_code_hash() returns different hash for different inputs."""
        code1 = "def function1(): pass"
        code2 = "def function2(): pass"
        
        hash1 = parser.compute_code_hash(code1)
        hash2 = parser.compute_code_hash(code2)
        
        assert hash1 != hash2
    
    def test_compute_code_hash_sensitive_to_whitespace(self, parser):
        """Test that compute_code_hash() is sensitive to whitespace changes."""
        code1 = "def test():\n    pass"
        code2 = "def test():  pass"
        
        hash1 = parser.compute_code_hash(code1)
        hash2 = parser.compute_code_hash(code2)
        
        # Different whitespace should produce different hashes
        assert hash1 != hash2
    
    def test_compute_code_hash_with_empty_string(self, parser):
        """Test compute_code_hash() with empty string."""
        hash_value = parser.compute_code_hash("")
        
        # Empty string should still produce a valid MD5 hash
        assert len(hash_value) == 32
        assert all(c in '0123456789abcdef' for c in hash_value)
    
    def test_compute_code_hash_with_unicode_content(self, parser):
        """Test compute_code_hash() with Unicode characters."""
        code = "def greet():\n    return '你好世界'"
        hash_value = parser.compute_code_hash(code)
        
        assert len(hash_value) == 32
        assert all(c in '0123456789abcdef' for c in hash_value)
    
    def test_compute_code_hash_with_large_code_block(self, parser):
        """Test compute_code_hash() with a large code block."""
        code = "\n".join([f"def function_{i}():\n    pass" for i in range(100)])
        hash_value = parser.compute_code_hash(code)
        
        assert len(hash_value) == 32
        assert all(c in '0123456789abcdef' for c in hash_value)
    
    def test_compute_code_hash_deterministic(self, parser):
        """Test that hash is deterministic across multiple calls."""
        code = "class MyClass:\n    def method(self):\n        return 'test'"
        
        hashes = [parser.compute_code_hash(code) for _ in range(5)]
        
        # All hashes should be identical
        assert len(set(hashes)) == 1
