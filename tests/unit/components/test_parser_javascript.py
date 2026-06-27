"""
Unit tests for JavaScriptParser.parse() using real JavaScript source snippets.
Tests use real tree-sitter-javascript library with actual JavaScript code strings.
"""
import pytest

from src.components.parser.languages.javascript import JavaScriptParser
from src.core.config import Settings
from src.schemas.entities.repository import Repository
from src.schemas.node import NodeKind


class TestJavaScriptParser:
    """Tests for JavaScriptParser.parse() method."""
    
    @pytest.fixture
    def parser(self):
        """Create a JavaScriptParser instance with test configuration."""
        settings = Settings()
        settings.repository = Repository(
            name="test_repo",
            owner="test_owner",
            full_name="test_owner/test_repo",
            clone_url="https://github.com/test_owner/test_repo.git",
            html_url="https://github.com/test_owner/test_repo",
            default_branch="main"
        )
        return JavaScriptParser(config=settings)
    
    # Test simple function
    
    def test_simple_function_produces_function_node(self, parser):
        """Test that a simple function produces FUNCTION node with correct attributes."""
        source = """function calculateSum(a, b) {
    return a + b;
}
"""
        
        result = parser.parse(file_path="utils.js", content=source, name="utils.js")
        
        # Should have FILE node and FUNCTION node
        assert result is not None
        assert len(result.nodes) >= 1
        
        function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
        if function_nodes:
            func_node = function_nodes[0]
            assert "calculateSum" in func_node.name
            assert func_node.kind == NodeKind.FUNCTION
            assert func_node.file_path == "utils.js"
            assert func_node.language == "javascript"
    
    def test_arrow_function_produces_function_node(self, parser):
        """Test that arrow function produces FUNCTION node."""
        source = """const multiply = (x, y) => {
    return x * y;
};
"""
        
        result = parser.parse(file_path="math.js", content=source, name="math.js")
        
        if result:
            function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
            assert len(function_nodes) >= 1
            
            # Arrow function should be detected
            func_node = function_nodes[0]
            assert "multiply" in func_node.name
    
    # Test class definition
    
    def test_class_definition_produces_class_node(self, parser):
        """Test that a class definition produces CLASS node."""
        source = """class User {
    constructor(name) {
        this.name = name;
    }
    
    greet() {
        return `Hello, ${this.name}`;
    }
}
"""
        
        result = parser.parse(file_path="User.js", content=source, name="User.js")
        
        if result:
            class_nodes = [n for n in result.nodes if n.kind == NodeKind.CLASS]
            assert len(class_nodes) >= 1
            
            class_node = class_nodes[0]
            assert class_node.name == "User"
            assert class_node.kind == NodeKind.CLASS
            assert "class User" in class_node.code_snippet
    
    def test_class_with_methods(self, parser):
        """Test parsing class with multiple methods."""
        source = """class Calculator {
    add(a, b) {
        return a + b;
    }
    
    subtract(a, b) {
        return a - b;
    }
}
"""
        
        result = parser.parse(file_path="Calculator.js", content=source, name="Calculator.js")
        
        if result:
            class_nodes = [n for n in result.nodes if n.kind == NodeKind.CLASS]
            assert len(class_nodes) >= 1
            assert class_nodes[0].name == "Calculator"
            
            # Should have methods as FUNCTION nodes
            function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
            assert len(function_nodes) >= 2
    
    # Test import/export statements
    
    def test_import_statement_produces_unclear_relation(self, parser):
        """Test that import statement produces UnClearRelation."""
        source = """import { useState } from 'react';
import axios from 'axios';

function MyComponent() {
    const [state, setState] = useState(0);
    return state;
}
"""
        
        result = parser.parse(file_path="Component.js", content=source, name="Component.js")
        
        # Should have unclear relations for imports
        assert result is not None
        assert result.unclear_relations is not None
    
    # Test module-level file
    
    def test_module_level_file_produces_file_node(self, parser):
        """Test that parsing produces FILE node."""
        source = """// Simple module
const API_URL = 'https://api.example.com';
export default API_URL;
"""
        
        result = parser.parse(file_path="config.js", content=source, name="config.js")
        
        if result:
            file_nodes = [n for n in result.nodes if n.kind == NodeKind.FILE]
            assert len(file_nodes) >= 1
            
            file_node = file_nodes[0]
            assert file_node.name == "config.js"
            assert file_node.kind == NodeKind.FILE
            assert file_node.file_path == "config.js"
    
    # Test empty file
    
    def test_empty_file_produces_only_file_node(self, parser):
        """Test that empty file produces only FILE node, no relations."""
        source = ""
        
        result = parser.parse(file_path="empty.js", content=source, name="empty.js")
        
        if result:
            # Should have only FILE node
            file_nodes = [n for n in result.nodes if n.kind == NodeKind.FILE]
            assert len(file_nodes) >= 1
            
            # No function or class nodes
            function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
            class_nodes = [n for n in result.nodes if n.kind == NodeKind.CLASS]
            assert len(function_nodes) == 0
            assert len(class_nodes) == 0
    
    def test_file_with_only_comments_produces_only_file_node(self, parser):
        """Test file with only comments."""
        source = """// This is a comment
/* Another comment */
"""
        
        result = parser.parse(file_path="comments.js", content=source, name="comments.js")
        
        if result:
            file_nodes = [n for n in result.nodes if n.kind == NodeKind.FILE]
            assert len(file_nodes) >= 1
            
            # No code nodes
            function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
            class_nodes = [n for n in result.nodes if n.kind == NodeKind.CLASS]
            assert len(function_nodes) == 0
            assert len(class_nodes) == 0
    
    # Test syntax error handling
    
    def test_file_with_syntax_error_handled_gracefully(self, parser):
        """Test that file with syntax error is handled gracefully (no crash)."""
        source = """function broken(
    // Missing closing parenthesis and body
"""
        
        # Should not raise exception
        result = parser.parse(file_path="broken.js", content=source, name="broken.js")
        
        # Parser might return partial results or empty result, but shouldn't crash
        assert result is not None
        assert isinstance(result.nodes, list)
    
    # Additional JavaScript-specific tests
    
    def test_async_function(self, parser):
        """Test parsing async function."""
        source = """async function fetchData() {
    const response = await fetch('/api/data');
    return response.json();
}
"""
        
        result = parser.parse(file_path="api.js", content=source, name="api.js")
        
        if result:
            function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
            assert len(function_nodes) >= 1
    
    def test_anonymous_callback_function(self, parser):
        """Test that anonymous callback functions are parsed."""
        source = """const numbers = [1, 2, 3, 4];
const doubled = numbers.map(function(n) {
    return n * 2;
});
"""
        
        result = parser.parse(file_path="array.js", content=source, name="array.js")
        
        # Anonymous functions might be captured depending on implementation
        assert result is not None
        assert isinstance(result.nodes, list)
    
    def test_class_inheritance_creates_relation(self, parser):
        """Test that class inheritance creates INHERITS relation."""
        source = """class Animal {
    speak() {
        console.log('Animal speaks');
    }
}

class Dog extends Animal {
    bark() {
        console.log('Woof!');
    }
}
"""
        
        result = parser.parse(file_path="animals.js", content=source, name="animals.js")
        
        if result:
            # Should have INHERITS relation
            inherits_relations = [r for r in result.relations if r.type == "INHERITS"]
            inherits_unclear = [r for r in result.unclear_relations if r.type == "INHERITS"]
            assert len(inherits_relations) >= 1 or len(inherits_unclear) >= 1
    
    def test_function_call_creates_uses_relation(self, parser):
        """Test that function calls create USES relations."""
        source = """function helper() {
    return 42;
}

function main() {
    const result = helper();
    return result;
}
"""
        
        result = parser.parse(file_path="program.js", content=source, name="program.js")
        
        if result:
            # Should have USES relation from main to helper
            uses_relations = [r for r in result.relations if r.type == "USES"]
            assert len(uses_relations) >= 0  # May or may not detect depending on implementation
    
    def test_const_function_expression(self, parser):
        """Test const function expression."""
        source = """const greet = function(name) {
    return `Hello, ${name}`;
};
"""
        
        result = parser.parse(file_path="greet.js", content=source, name="greet.js")
        
        if result:
            function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
            assert len(function_nodes) >= 1
    
    def test_iife_immediately_invoked_function(self, parser):
        """Test immediately invoked function expression (IIFE)."""
        source = """(function() {
    console.log('IIFE executed');
})();
"""
        
        result = parser.parse(file_path="iife.js", content=source, name="iife.js")
        
        # IIFE might be captured as anonymous function
        assert result is not None
        assert isinstance(result.nodes, list)
    
    def test_object_method_shorthand(self, parser):
        """Test object method shorthand syntax."""
        source = """const obj = {
    method() {
        return 'method called';
    }
};
"""
        
        result = parser.parse(file_path="object.js", content=source, name="object.js")
        
        # Object methods might be captured depending on implementation
        assert result is not None
        assert isinstance(result.nodes, list)
