"""
Unit tests for DiffAnalysis component.
"""
import pytest
from conftest import make_node

from src.components.diff_analysis.diff_analysis import DiffAnalysis
from src.schemas.node import Node, NodeKind


class TestDiffAnalysis:
    """Tests for DiffAnalysis class."""
    
    @pytest.fixture
    def diff_analysis(self):
        """Create a DiffAnalysis instance."""
        return DiffAnalysis()
    
    # Tests for check_diff()
    
    def test_check_diff_new_node_added(self, diff_analysis):
        """Test that a new node (not in old set) is classified as added."""
        modified_files_paths = ["test.py"]
        
        new_node = make_node(
            uri="repo://test_repo/test.py#FUNCTION:new_func",
            kind=NodeKind.FUNCTION,
            name="new_func",
            code_hash="hash1"
        )
        
        modified_files_nodes = {"test.py": [new_node]}
        old_nodes = {"test.py": []}
        
        added, modified, deleted = diff_analysis.check_diff(
            modified_files_paths, modified_files_nodes, old_nodes
        )
        
        assert len(added) == 1
        assert added[0].uri == new_node.uri
        assert len(modified) == 0
        assert len(deleted) == 0
    
    def test_check_diff_node_unchanged(self, diff_analysis):
        """Test that node with same URI and same code_hash is unchanged (not in any list)."""
        modified_files_paths = ["test.py"]
        
        node = make_node(
            uri="repo://test_repo/test.py#FUNCTION:unchanged",
            kind=NodeKind.FUNCTION,
            name="unchanged",
            code_hash="same_hash"
        )
        
        modified_files_nodes = {"test.py": [node]}
        old_nodes = {"test.py": [node]}
        
        added, modified, deleted = diff_analysis.check_diff(
            modified_files_paths, modified_files_nodes, old_nodes
        )
        
        assert len(added) == 0
        assert len(modified) == 0
        assert len(deleted) == 0
    
    def test_check_diff_node_modified(self, diff_analysis):
        """Test that node with same URI but different code_hash is classified as modified."""
        modified_files_paths = ["test.py"]
        
        old_node = make_node(
            uri="repo://test_repo/test.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="old_hash"
        )
        
        new_node = make_node(
            uri="repo://test_repo/test.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="new_hash"
        )
        
        modified_files_nodes = {"test.py": [new_node]}
        old_nodes = {"test.py": [old_node]}
        
        added, modified, deleted = diff_analysis.check_diff(
            modified_files_paths, modified_files_nodes, old_nodes
        )
        
        assert len(added) == 0
        assert len(modified) == 1
        assert modified[0].uri == new_node.uri
        assert modified[0].code_hash == "new_hash"
        assert len(deleted) == 0
    
    def test_check_diff_node_deleted(self, diff_analysis):
        """Test that node in old set but missing in new set is classified as deleted."""
        modified_files_paths = ["test.py"]
        
        old_node = make_node(
            uri="repo://test_repo/test.py#FUNCTION:deleted_func",
            kind=NodeKind.FUNCTION,
            name="deleted_func",
            code_hash="hash1"
        )
        
        modified_files_nodes = {"test.py": []}
        old_nodes = {"test.py": [old_node]}
        
        added, modified, deleted = diff_analysis.check_diff(
            modified_files_paths, modified_files_nodes, old_nodes
        )
        
        assert len(added) == 0
        assert len(modified) == 0
        assert len(deleted) == 1
        assert deleted[0].uri == old_node.uri
    
    def test_check_diff_module_kind_excluded_from_added(self, diff_analysis):
        """Test that MODULE-kind new node is excluded from added list (special rule)."""
        modified_files_paths = ["test.py"]
        
        module_node = make_node(
            uri="repo://test_repo/test.py#MODULE",
            kind=NodeKind.MODULE,
            name="test",
            code_hash="hash1"
        )
        
        modified_files_nodes = {"test.py": [module_node]}
        old_nodes = {"test.py": []}
        
        added, modified, deleted = diff_analysis.check_diff(
            modified_files_paths, modified_files_nodes, old_nodes
        )
        
        assert len(added) == 0  # MODULE nodes not added to added list
        assert len(modified) == 0
        assert len(deleted) == 0
    
    def test_check_diff_multiple_files(self, diff_analysis):
        """Test check_diff with multiple files."""
        modified_files_paths = ["file1.py", "file2.py"]
        
        added_node = make_node(
            uri="repo://test_repo/file1.py#FUNCTION:new_func",
            kind=NodeKind.FUNCTION,
            name="new_func",
            code_hash="hash1"
        )
        
        deleted_node = make_node(
            uri="repo://test_repo/file2.py#FUNCTION:old_func",
            kind=NodeKind.FUNCTION,
            name="old_func",
            code_hash="hash2"
        )
        
        modified_files_nodes = {
            "file1.py": [added_node],
            "file2.py": []
        }
        old_nodes = {
            "file1.py": [],
            "file2.py": [deleted_node]
        }
        
        added, modified, deleted = diff_analysis.check_diff(
            modified_files_paths, modified_files_nodes, old_nodes
        )
        
        assert len(added) == 1
        assert added[0].uri == added_node.uri
        assert len(modified) == 0
        assert len(deleted) == 1
        assert deleted[0].uri == deleted_node.uri
    
    def test_check_diff_file_not_in_old_nodes(self, diff_analysis):
        """Test check_diff when file doesn't exist in old_nodes."""
        modified_files_paths = ["new_file.py"]
        
        new_node = make_node(
            uri="repo://test_repo/new_file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="hash1"
        )
        
        modified_files_nodes = {"new_file.py": [new_node]}
        old_nodes = {}  # File doesn't exist in old nodes
        
        added, modified, deleted = diff_analysis.check_diff(
            modified_files_paths, modified_files_nodes, old_nodes
        )
        
        assert len(added) == 1
        assert added[0].uri == new_node.uri
        assert len(modified) == 0
        assert len(deleted) == 0
    
    # Tests for _is_equal()
    
    def test_is_equal_identical_nodes(self, diff_analysis):
        """Test _is_equal returns True for identical nodes."""
        node1 = make_node(
            uri="repo://test/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="hash123",
            metadata={"custom": "value"}
        )
        
        node2 = make_node(
            uri="repo://test/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="hash123",
            metadata={"custom": "value"}
        )
        
        assert diff_analysis._is_equal(node1, node2) is True
    
    def test_is_equal_different_uri(self, diff_analysis):
        """Test _is_equal returns False for different URIs."""
        node1 = make_node(
            uri="repo://test/file.py#FUNCTION:func1",
            kind=NodeKind.FUNCTION,
            name="func1",
            code_hash="hash123"
        )
        
        node2 = make_node(
            uri="repo://test/file.py#FUNCTION:func2",
            kind=NodeKind.FUNCTION,
            name="func2",
            code_hash="hash123"
        )
        
        assert diff_analysis._is_equal(node1, node2) is False
    
    def test_is_equal_different_code_hash(self, diff_analysis):
        """Test _is_equal returns False for different code_hash."""
        node1 = make_node(
            uri="repo://test/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="hash1"
        )
        
        node2 = make_node(
            uri="repo://test/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="hash2"
        )
        
        assert diff_analysis._is_equal(node1, node2) is False
    
    def test_is_equal_different_name(self, diff_analysis):
        """Test _is_equal returns False for different names."""
        node1 = make_node(
            uri="repo://test/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func1",
            code_hash="hash123"
        )
        
        node2 = make_node(
            uri="repo://test/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func2",
            code_hash="hash123"
        )
        
        assert diff_analysis._is_equal(node1, node2) is False
    
    def test_is_equal_different_kind(self, diff_analysis):
        """Test _is_equal returns False for different kinds."""
        node1 = make_node(
            uri="repo://test/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="hash123"
        )
        
        node2 = make_node(
            uri="repo://test/file.py#CLASS:func",
            kind=NodeKind.CLASS,
            name="func",
            code_hash="hash123"
        )
        
        assert diff_analysis._is_equal(node1, node2) is False
    
    def test_is_equal_ignores_start_line_metadata(self, diff_analysis):
        """Test _is_equal ignores start_line in metadata."""
        node1 = make_node(
            uri="repo://test/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="hash123",
            metadata={"start_line": 10}
        )
        
        node2 = make_node(
            uri="repo://test/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="hash123",
            metadata={"start_line": 15}
        )
        
        assert diff_analysis._is_equal(node1, node2) is True
    
    def test_is_equal_ignores_end_line_metadata(self, diff_analysis):
        """Test _is_equal ignores end_line in metadata."""
        node1 = make_node(
            uri="repo://test/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="hash123",
            metadata={"end_line": 20}
        )
        
        node2 = make_node(
            uri="repo://test/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="hash123",
            metadata={"end_line": 25}
        )
        
        assert diff_analysis._is_equal(node1, node2) is True
    
    def test_is_equal_ignores_semantic_validation_metadata(self, diff_analysis):
        """Test _is_equal ignores semantic_validation metadata key."""
        node1 = make_node(
            uri="repo://test/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="hash123",
            metadata={"semantic_validation": "passed"}
        )
        
        node2 = make_node(
            uri="repo://test/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="hash123",
            metadata={"semantic_validation": "failed"}
        )
        
        assert diff_analysis._is_equal(node1, node2) is True
    
    def test_is_equal_detects_difference_in_non_ignored_metadata(self, diff_analysis):
        """Test _is_equal detects difference in non-ignored metadata keys."""
        node1 = make_node(
            uri="repo://test/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="hash123",
            metadata={"custom_key": "value1"}
        )
        
        node2 = make_node(
            uri="repo://test/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="hash123",
            metadata={"custom_key": "value2"}
        )
        
        assert diff_analysis._is_equal(node1, node2) is False
    
    def test_is_equal_with_mixed_metadata(self, diff_analysis):
        """Test _is_equal with both ignored and non-ignored metadata."""
        node1 = make_node(
            uri="repo://test/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="hash123",
            metadata={
                "start_line": 10,
                "end_line": 20,
                "semantic_validation": "passed",
                "custom": "same_value"
            }
        )
        
        node2 = make_node(
            uri="repo://test/file.py#FUNCTION:func",
            kind=NodeKind.FUNCTION,
            name="func",
            code_hash="hash123",
            metadata={
                "start_line": 15,
                "end_line": 25,
                "semantic_validation": "failed",
                "custom": "same_value"
            }
        )
        
        assert diff_analysis._is_equal(node1, node2) is True
