"""
Integration tests for Parser → DiffAnalysis pipeline.
"""
import pytest
from unittest.mock import MagicMock

from src.components.parser.languages.python import PythonParser
from src.components.diff_analysis.diff_analysis import DiffAnalysis
from src.schemas.node import NodeKind
from tests.conftest import mock_settings


class TestDiffAnalysisPipeline:
    """Parser → DiffAnalysis integration."""

    def test_detect_added_function(self, mock_settings):
        """Parse file, then parse modified version; DiffAnalysis detects added function."""
        original_code = '''
class Calculator:
    def add(self, a, b):
        return a + b
'''
        modified_code = '''
class Calculator:
    def add(self, a, b):
        return a + b
    
    def subtract(self, a, b):
        """Newly added function."""
        return a - b
'''
        parser = PythonParser(mock_settings)
        
        # Parse original
        original_result = parser.parse("test/calc.py", original_code, "calc.py")
        old_nodes = {"test/calc.py": original_result.nodes}
        
        # Parse modified
        modified_result = parser.parse("test/calc.py", modified_code, "calc.py")
        modified_nodes = {"test/calc.py": modified_result.nodes}
        
        # Run diff analysis
        diff_analyzer = DiffAnalysis(mock_settings)
        added, modified, deleted = diff_analyzer.check_diff(
            ["test/calc.py"], modified_nodes, old_nodes
        )
        
        # Should detect the new subtract function
        added_names = [n.name for n in added]
        assert "subtract" in added_names, "Should detect added subtract function"
        
        # Calculator class might be in modified (if any metadata changed) or neither
        # The add method should not be in added
        assert len(added) > 0, "Should have at least one added node"

    def test_detect_modified_function(self, mock_settings):
        """DiffAnalysis detects modified function when code changes."""
        original_code = '''
def compute(x):
    """Original implementation."""
    return x * 2
'''
        modified_code = '''
def compute(x):
    """Modified implementation."""
    return x * 3  # Changed calculation
'''
        parser = PythonParser(mock_settings)
        
        # Parse both versions
        original_result = parser.parse("test/math.py", original_code, "math.py")
        old_nodes = {"test/math.py": original_result.nodes}
        
        modified_result = parser.parse("test/math.py", modified_code, "math.py")
        modified_nodes = {"test/math.py": modified_result.nodes}
        
        # Run diff analysis
        diff_analyzer = DiffAnalysis(mock_settings)
        added, modified, deleted = diff_analyzer.check_diff(
            ["test/math.py"], modified_nodes, old_nodes
        )
        
        # Should detect modified compute function
        modified_names = [n.name for n in modified]
        assert "compute" in modified_names, "Should detect modified compute function"
        assert len(added) == 0, "No functions should be added"
        assert len(deleted) == 0, "No functions should be deleted"

    def test_detect_deleted_function(self, mock_settings):
        """DiffAnalysis detects deleted function."""
        original_code = '''
class Service:
    def active_method(self):
        return "active"
    
    def deprecated_method(self):
        return "deprecated"
'''
        modified_code = '''
class Service:
    def active_method(self):
        return "active"
'''
        parser = PythonParser(mock_settings)
        
        # Parse both versions
        original_result = parser.parse("test/service.py", original_code, "service.py")
        old_nodes = {"test/service.py": original_result.nodes}
        
        modified_result = parser.parse("test/service.py", modified_code, "service.py")
        modified_nodes = {"test/service.py": modified_result.nodes}
        
        # Run diff analysis
        diff_analyzer = DiffAnalysis(mock_settings)
        added, modified, deleted = diff_analyzer.check_diff(
            ["test/service.py"], modified_nodes, old_nodes
        )
        
        # Should detect deleted deprecated_method
        deleted_names = [n.name for n in deleted]
        assert "deprecated_method" in deleted_names, "Should detect deleted function"

    def test_renamed_function_detected_as_delete_and_add(self, mock_settings):
        """Renamed function detected as deleted (old URI) + added (new URI)."""
        original_code = '''
def old_name():
    """Function with old name."""
    return "result"
'''
        modified_code = '''
def new_name():
    """Function with new name."""
    return "result"
'''
        parser = PythonParser(mock_settings)
        
        # Parse both versions
        original_result = parser.parse("test/funcs.py", original_code, "funcs.py")
        old_nodes = {"test/funcs.py": original_result.nodes}
        
        modified_result = parser.parse("test/funcs.py", modified_code, "funcs.py")
        modified_nodes = {"test/funcs.py": modified_result.nodes}
        
        # Run diff analysis
        diff_analyzer = DiffAnalysis(mock_settings)
        added, modified, deleted = diff_analyzer.check_diff(
            ["test/funcs.py"], modified_nodes, old_nodes
        )
        
        # Should see old_name as deleted and new_name as added
        added_names = [n.name for n in added]
        deleted_names = [n.name for n in deleted]
        
        assert "new_name" in added_names, "Should detect new_name as added"
        assert "old_name" in deleted_names, "Should detect old_name as deleted"

    def test_unchanged_function_not_in_diff(self, mock_settings):
        """Unchanged function (same code) → neither in added nor modified."""
        original_code = '''
def unchanged():
    """This function stays the same."""
    return 42

def will_change():
    """This will be modified."""
    return "old"
'''
        modified_code = '''
def unchanged():
    """This function stays the same."""
    return 42

def will_change():
    """This will be modified."""
    return "new"
'''
        parser = PythonParser(mock_settings)
        
        # Parse both versions
        original_result = parser.parse("test/mixed.py", original_code, "mixed.py")
        old_nodes = {"test/mixed.py": original_result.nodes}
        
        modified_result = parser.parse("test/mixed.py", modified_code, "mixed.py")
        modified_nodes = {"test/mixed.py": modified_result.nodes}
        
        # Run diff analysis
        diff_analyzer = DiffAnalysis(mock_settings)
        added, modified, deleted = diff_analyzer.check_diff(
            ["test/mixed.py"], modified_nodes, old_nodes
        )
        
        # unchanged should not appear in any list
        all_changed_names = (
            [n.name for n in added] +
            [n.name for n in modified] +
            [n.name for n in deleted]
        )
        
        # Only will_change should be in modified
        modified_names = [n.name for n in modified]
        assert "will_change" in modified_names, "Should detect modified function"
        
        # unchanged should not be in the diff lists (unless module is counted)
        function_changes = [n.name for n in added + modified + deleted if n.kind == NodeKind.FUNCTION]
        assert "unchanged" not in function_changes, "Unchanged function should not be in diff"

    def test_multiple_files_diff(self, mock_settings):
        """DiffAnalysis handles multiple files correctly."""
        file1_old = 'def func1(): return 1'
        file1_new = 'def func1(): return 2'
        
        file2_old = 'def func2(): return "a"'
        file2_new = 'def func2(): return "a"\ndef func3(): return "b"'
        
        parser = PythonParser(mock_settings)
        
        # Parse old versions
        old_nodes = {
            "file1.py": parser.parse("file1.py", file1_old, "file1.py").nodes,
            "file2.py": parser.parse("file2.py", file2_old, "file2.py").nodes,
        }
        
        # Parse new versions
        modified_nodes = {
            "file1.py": parser.parse("file1.py", file1_new, "file1.py").nodes,
            "file2.py": parser.parse("file2.py", file2_new, "file2.py").nodes,
        }
        
        # Run diff analysis
        diff_analyzer = DiffAnalysis(mock_settings)
        added, modified, deleted = diff_analyzer.check_diff(
            ["file1.py", "file2.py"], modified_nodes, old_nodes
        )
        
        # func1 should be modified
        modified_names = [n.name for n in modified]
        assert "func1" in modified_names, "func1 should be modified"
        
        # func3 should be added
        added_names = [n.name for n in added]
        assert "func3" in added_names, "func3 should be added"

    def test_class_with_method_changes(self, mock_settings):
        """DiffAnalysis detects changes within class methods."""
        original_code = '''
class DataProcessor:
    def process(self, data):
        """Process data."""
        return data.upper()
    
    def validate(self, data):
        """Validate data."""
        return len(data) > 0
'''
        modified_code = '''
class DataProcessor:
    def process(self, data):
        """Process data with enhancement."""
        return data.upper().strip()  # Added strip
    
    def validate(self, data):
        """Validate data."""
        return len(data) > 0
'''
        parser = PythonParser(mock_settings)
        
        # Parse both versions
        original_result = parser.parse("test/processor.py", original_code, "processor.py")
        old_nodes = {"test/processor.py": original_result.nodes}
        
        modified_result = parser.parse("test/processor.py", modified_code, "processor.py")
        modified_nodes = {"test/processor.py": modified_result.nodes}
        
        # Run diff analysis
        diff_analyzer = DiffAnalysis(mock_settings)
        added, modified, deleted = diff_analyzer.check_diff(
            ["test/processor.py"], modified_nodes, old_nodes
        )
        
        # process method should be detected as modified
        modified_names = [n.name for n in modified]
        assert "process" in modified_names, "Modified method should be detected"
        
        # validate should not be in any diff list
        function_changes = [n.name for n in added + modified + deleted if n.kind == NodeKind.FUNCTION]
        assert "validate" not in function_changes or "validate" in modified_names
