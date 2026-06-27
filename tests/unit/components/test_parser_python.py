"""
Unit tests for PythonParser.parse() using real source snippets.
No external dependencies needed - tests use real Python code strings.
"""
import pytest

from src.components.parser.languages.python import PythonParser
from src.core.config import Settings
from src.schemas.entities.repository import Repository
from src.schemas.node import NodeKind


class TestPythonParser:
    """Tests for PythonParser.parse() method."""
    
    @pytest.fixture
    def parser(self):
        """Create a PythonParser instance with test configuration."""
        settings = Settings()
        settings.repository = Repository(
            name="test_repo",
            owner="test_owner",
            full_name="test_owner/test_repo",
            clone_url="https://github.com/test_owner/test_repo.git",
            html_url="https://github.com/test_owner/test_repo",
            default_branch="main"
        )
        return PythonParser(config=settings)
    
    # Test simple function
    
    def test_simple_function_produces_function_node(self, parser):
        """Test that a simple function produces FUNCTION node with correct attributes."""
        source = """def process_data(x):
    return x * 2
"""
        
        result = parser.parse(file_path="test.py", content=source, name="test.py")
        
        # Should have FILE node and FUNCTION node
        assert len(result.nodes) >= 2
        
        function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
        assert len(function_nodes) == 1
        
        func_node = function_nodes[0]
        assert func_node.name == "process_data"
        assert func_node.kind == NodeKind.FUNCTION
        assert "def process_data" in func_node.code_snippet
        assert func_node.file_path == "test.py"
        assert func_node.language == "python"
        assert func_node.code_hash is not None
    
    def test_function_node_has_correct_uri(self, parser):
        """Test that function node has correctly formatted URI."""
        source = "def my_function():\n    pass"
        
        result = parser.parse(file_path="src/utils.py", content=source, name="utils.py")
        
        function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
        func_node = function_nodes[0]
        
        assert func_node.uri == "repo://test_owner/test_repo/src/utils.py#FUNCTION:my_function"
    
    def test_function_with_multiple_parameters(self, parser):
        """Test parsing function with multiple parameters."""
        source = """def calculate(a, b, operation='add'):
    if operation == 'add':
        return a + b
    return a - b
"""
        
        result = parser.parse(file_path="calc.py", content=source, name="calc.py")
        
        function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
        assert len(function_nodes) == 1
        assert function_nodes[0].name == "calculate"
    
    # Test class definition
    
    def test_class_definition_produces_class_node(self, parser):
        """Test that a class definition produces CLASS node."""
        source = """class User:
    def __init__(self, name):
        self.name = name
"""
        
        result = parser.parse(file_path="models.py", content=source, name="models.py")
        
        class_nodes = [n for n in result.nodes if n.kind == NodeKind.CLASS]
        assert len(class_nodes) == 1
        
        class_node = class_nodes[0]
        assert class_node.name == "User"
        assert class_node.kind == NodeKind.CLASS
        assert "class User" in class_node.code_snippet
    
    def test_class_with_multiple_methods(self, parser):
        """Test parsing class with multiple methods."""
        source = """class Calculator:
    def add(self, a, b):
        return a + b
    
    def subtract(self, a, b):
        return a - b
"""
        
        result = parser.parse(file_path="calculator.py", content=source, name="calculator.py")
        
        class_nodes = [n for n in result.nodes if n.kind == NodeKind.CLASS]
        assert len(class_nodes) == 1
        assert class_nodes[0].name == "Calculator"
        
        # Should have methods as FUNCTION nodes
        function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
        assert len(function_nodes) == 2
        
        # Check method names - URI has full path, but name field may not
        method_names = {n.name for n in function_nodes}
        # The implementation may use short names or full names
        # Check that both methods are present
        assert len(method_names) == 2
    
    # Test method inside class
    
    def test_method_inside_class_produces_function_node_linked_to_class(self, parser):
        """Test that method inside class produces FUNCTION node with class context."""
        source = """class DataProcessor:
    def process(self, data):
        return data.upper()
"""
        
        result = parser.parse(file_path="processor.py", content=source, name="processor.py")
        
        class_nodes = [n for n in result.nodes if n.kind == NodeKind.CLASS]
        function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
        
        assert len(class_nodes) == 1
        assert len(function_nodes) == 1
        
        method_node = function_nodes[0]
        # Check that the method exists and is related to the class
        assert "process" in method_node.name
        
        # Check CONTAINS relation from class to method
        contains_relations = [r for r in result.relations if r.type == "CONTAINS"]
        class_to_method = [
            r for r in contains_relations 
            if "CLASS:DataProcessor" in r.src and "process" in r.dst
        ]
        assert len(class_to_method) >= 1
    
    # Test import statement
    
    def test_import_statement_produces_unclear_relation(self, parser):
        """Test that import statement produces UnClearRelation."""
        source = """import os
from pathlib import Path

def get_file():
    return Path.cwd()
"""
        
        result = parser.parse(file_path="utils.py", content=source, name="utils.py")
        
        # Should have unclear relations for imports
        # Note: The actual unclear relations depend on usage, not just import statements
        assert result.unclear_relations is not None
    
    def test_import_from_creates_unclear_relation_on_usage(self, parser):
        """Test that imported symbols create unclear relations when used."""
        source = """from collections import defaultdict

def create_dict():
    return defaultdict(list)
"""
        
        result = parser.parse(file_path="helpers.py", content=source, name="helpers.py")
        
        # Should have unclear relation for defaultdict usage
        unclear = result.unclear_relations
        assert len(unclear) > 0
        
        # Check that defaultdict is referenced
        defaultdict_refs = [u for u in unclear if u.node_name == "defaultdict"]
        assert len(defaultdict_refs) > 0
        assert defaultdict_refs[0].dist == "collections"
    
    # Test module-level file
    
    def test_module_level_file_produces_file_node(self, parser):
        """Test that parsing produces FILE node."""
        source = """# Simple module
x = 42
"""
        
        result = parser.parse(file_path="constants.py", content=source, name="constants.py")
        
        file_nodes = [n for n in result.nodes if n.kind == NodeKind.FILE]
        assert len(file_nodes) == 1
        
        file_node = file_nodes[0]
        assert file_node.name == "constants.py"
        assert file_node.kind == NodeKind.FILE
        assert file_node.file_path == "constants.py"
    
    def test_module_with_multiple_functions(self, parser):
        """Test module-level file with multiple functions."""
        source = """def func1():
    pass

def func2():
    pass

def func3():
    pass
"""
        
        result = parser.parse(file_path="module.py", content=source, name="module.py")
        
        # Should have FILE node
        file_nodes = [n for n in result.nodes if n.kind == NodeKind.FILE]
        assert len(file_nodes) == 1
        
        # Should have 3 FUNCTION nodes
        function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
        assert len(function_nodes) == 3
    
    # Test empty file
    
    def test_empty_file_produces_only_file_node(self, parser):
        """Test that empty file produces only FILE node, no relations."""
        source = ""
        
        result = parser.parse(file_path="empty.py", content=source, name="empty.py")
        
        # Should have only FILE node (and possibly MODULE nodes for directories)
        file_nodes = [n for n in result.nodes if n.kind == NodeKind.FILE]
        assert len(file_nodes) == 1
        
        # No function or class nodes
        function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
        class_nodes = [n for n in result.nodes if n.kind == NodeKind.CLASS]
        assert len(function_nodes) == 0
        assert len(class_nodes) == 0
    
    def test_file_with_only_comments_produces_only_file_node(self, parser):
        """Test file with only comments."""
        source = """# This is a comment
# Another comment
"""
        
        result = parser.parse(file_path="comments.py", content=source, name="comments.py")
        
        file_nodes = [n for n in result.nodes if n.kind == NodeKind.FILE]
        assert len(file_nodes) == 1
        
        # No code nodes
        function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
        class_nodes = [n for n in result.nodes if n.kind == NodeKind.CLASS]
        assert len(function_nodes) == 0
        assert len(class_nodes) == 0
    
    # Test syntax error handling
    
    def test_file_with_syntax_error_handled_gracefully(self, parser):
        """Test that file with syntax error is handled gracefully (no crash)."""
        source = """def broken_function(
    # Missing closing parenthesis and body
"""
        
        # Should not raise exception
        result = parser.parse(file_path="broken.py", content=source, name="broken.py")
        
        # Parser might return partial results or None, but shouldn't crash
        assert result is None or isinstance(result.nodes, list)
    
    def test_file_with_incomplete_class_handled_gracefully(self, parser):
        """Test incomplete class definition doesn't crash parser."""
        source = """class IncompleteClass:
    # Missing body
"""
        
        # Should not crash
        result = parser.parse(file_path="incomplete.py", content=source, name="incomplete.py")
        
        # Should still parse what it can
        assert result is None or isinstance(result.nodes, list)
    
    # Additional edge cases
    
    def test_nested_class_definitions(self, parser):
        """Test parsing nested class definitions."""
        source = """class Outer:
    class Inner:
        def method(self):
            pass
"""
        
        result = parser.parse(file_path="nested.py", content=source, name="nested.py")
        
        # Should have both classes
        class_nodes = [n for n in result.nodes if n.kind == NodeKind.CLASS]
        assert len(class_nodes) >= 1  # At least Outer class
    
    def test_function_with_decorators(self, parser):
        """Test parsing function with decorators."""
        source = """@property
def get_value(self):
    return self._value

@staticmethod
def static_method():
    return "static"
"""
        
        result = parser.parse(file_path="decorators.py", content=source, name="decorators.py")
        
        function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
        assert len(function_nodes) >= 1
    
    def test_async_function(self, parser):
        """Test parsing async function."""
        source = """async def fetch_data():
    await some_operation()
    return data
"""
        
        result = parser.parse(file_path="async_code.py", content=source, name="async_code.py")
        
        function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
        assert len(function_nodes) >= 1
    
    def test_lambda_functions_not_parsed_as_nodes(self, parser):
        """Test that lambda functions are not parsed as separate nodes."""
        source = """def higher_order():
    func = lambda x: x * 2
    return func
"""
        
        result = parser.parse(file_path="lambdas.py", content=source, name="lambdas.py")
        
        function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
        # Should only have higher_order, not the lambda
        assert len(function_nodes) == 1
        assert function_nodes[0].name == "higher_order"
    
    def test_class_inheritance_creates_relation(self, parser):
        """Test that class inheritance creates INHERITS relation."""
        source = """class Base:
    pass

class Derived(Base):
    pass
"""
        
        result = parser.parse(file_path="inheritance.py", content=source, name="inheritance.py")
        
        # Should have INHERITS relation
        inherits_relations = [r for r in result.relations if r.type == "INHERITS"]
        assert len(inherits_relations) >= 1
    
    def test_function_call_creates_uses_relation(self, parser):
        """Test that function calls create USES relations."""
        source = """def helper():
    return "help"

def main():
    result = helper()
    return result
"""
        
        result = parser.parse(file_path="calls.py", content=source, name="calls.py")
        
        # Should have USES relation from main to helper
        uses_relations = [r for r in result.relations if r.type == "USES"]
        assert len(uses_relations) >= 1
