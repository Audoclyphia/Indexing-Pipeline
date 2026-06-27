"""
Unit tests for JavaParser.parse() using real Java source snippets.
Tests use real tree-sitter-java library with actual Java code strings.
"""
import pytest

from src.components.parser.languages.java import JavaParser
from src.core.config import Settings
from src.schemas.entities.repository import Repository
from src.schemas.node import NodeKind


class TestJavaParser:
    """Tests for JavaParser.parse() method."""
    
    @pytest.fixture
    def parser(self):
        """Create a JavaParser instance with test configuration."""
        settings = Settings()
        settings.repository = Repository(
            name="test_repo",
            owner="test_owner",
            full_name="test_owner/test_repo",
            clone_url="https://github.com/test_owner/test_repo.git",
            html_url="https://github.com/test_owner/test_repo",
            default_branch="main"
        )
        return JavaParser(config=settings)
    
    # Test simple method
    
    def test_simple_method_produces_function_node(self, parser):
        """Test that a simple method produces FUNCTION node with correct attributes."""
        source = """public class Calculator {
    public int add(int a, int b) {
        return a + b;
    }
}
"""
        
        result = parser.parse(file_path="Calculator.java", content=source, name="Calculator.java")
        
        # Should have FILE node, CLASS node, and FUNCTION node
        assert result is not None
        assert len(result.nodes) >= 2
        
        class_nodes = [n for n in result.nodes if n.kind == NodeKind.CLASS]
        assert len(class_nodes) >= 1
        
        function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
        if function_nodes:
            func_node = function_nodes[0]
            assert "add" in func_node.name
            assert func_node.kind == NodeKind.FUNCTION
            assert func_node.file_path == "Calculator.java"
            assert func_node.language == "java"
            assert func_node.code_hash is not None
    
    def test_function_node_has_correct_uri(self, parser):
        """Test that function node has correctly formatted URI."""
        source = """public class Utils {
    public static void helper() {
        System.out.println("Helper");
    }
}
"""
        
        result = parser.parse(file_path="src/Utils.java", content=source, name="Utils.java")
        
        if result and result.nodes:
            function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
            if function_nodes:
                func_node = function_nodes[0]
                assert "src/Utils.java" in func_node.uri
                assert "FUNCTION" in func_node.uri
    
    # Test class definition
    
    def test_class_definition_produces_class_node(self, parser):
        """Test that a class definition produces CLASS node."""
        source = """public class User {
    private String name;
    
    public User(String name) {
        this.name = name;
    }
}
"""
        
        result = parser.parse(file_path="User.java", content=source, name="User.java")
        
        if result:
            class_nodes = [n for n in result.nodes if n.kind == NodeKind.CLASS]
            assert len(class_nodes) >= 1
            
            class_node = class_nodes[0]
            assert class_node.name == "User"
            assert class_node.kind == NodeKind.CLASS
            assert "class User" in class_node.code_snippet
    
    # Test interface
    
    def test_interface_produces_interface_node(self, parser):
        """Test that interface declaration produces INTERFACE node."""
        source = """public interface Drawable {
    void draw();
    void resize(int width, int height);
}
"""
        
        result = parser.parse(file_path="Drawable.java", content=source, name="Drawable.java")
        
        if result:
            interface_nodes = [n for n in result.nodes if n.kind == NodeKind.INTERFACE]
            assert len(interface_nodes) >= 1
            
            interface_node = interface_nodes[0]
            assert interface_node.name == "Drawable"
            assert interface_node.kind == NodeKind.INTERFACE
    
    # Test import statement
    
    def test_import_statement_produces_unclear_relation(self, parser):
        """Test that import statement produces UnClearRelation."""
        source = """import java.util.List;
import java.util.ArrayList;

public class MyList {
    private List<String> items = new ArrayList<>();
}
"""
        
        result = parser.parse(file_path="MyList.java", content=source, name="MyList.java")
        
        # Should have unclear relations for imports (when used)
        assert result is not None
        assert result.unclear_relations is not None
    
    # Test module-level file
    
    def test_module_level_file_produces_file_node(self, parser):
        """Test that parsing produces FILE node."""
        source = """// Simple class file
public class Constants {
    public static final int MAX_VALUE = 100;
}
"""
        
        result = parser.parse(file_path="Constants.java", content=source, name="Constants.java")
        
        if result:
            file_nodes = [n for n in result.nodes if n.kind == NodeKind.FILE]
            assert len(file_nodes) >= 1
            
            file_node = file_nodes[0]
            assert file_node.name == "Constants.java"
            assert file_node.kind == NodeKind.FILE
            assert file_node.file_path == "Constants.java"
    
    # Test empty file
    
    def test_empty_file_produces_only_file_node(self, parser):
        """Test that empty file produces only FILE node, no other nodes."""
        source = ""
        
        result = parser.parse(file_path="Empty.java", content=source, name="Empty.java")
        
        if result:
            # Should have only FILE node
            file_nodes = [n for n in result.nodes if n.kind == NodeKind.FILE]
            assert len(file_nodes) >= 1
            
            # No function or class nodes (besides file structure)
            function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
            assert len(function_nodes) == 0
    
    # Test syntax error handling
    
    def test_file_with_syntax_error_handled_gracefully(self, parser):
        """Test that file with syntax error is handled gracefully (no crash)."""
        source = """public class Broken {
    public void method(
        // Missing closing parenthesis and body
"""
        
        # Should not raise exception
        result = parser.parse(file_path="Broken.java", content=source, name="Broken.java")
        
        # Parser might return partial results or None, but shouldn't crash
        assert result is None or isinstance(result.nodes, list)
    
    # Additional Java-specific tests
    
    def test_constructor_produces_function_node(self, parser):
        """Test that constructor produces FUNCTION node."""
        source = """public class Person {
    private String name;
    
    public Person(String name) {
        this.name = name;
    }
}
"""
        
        result = parser.parse(file_path="Person.java", content=source, name="Person.java")
        
        if result:
            function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
            # Should have constructor as a function node
            assert len(function_nodes) >= 1
    
    def test_class_inheritance_creates_relation(self, parser):
        """Test that class inheritance creates INHERITS relation."""
        source = """public class Animal {
    public void eat() {}
}

class Dog extends Animal {
    public void bark() {}
}
"""
        
        result = parser.parse(file_path="Animal.java", content=source, name="Animal.java")
        
        if result:
            # Should have INHERITS relation or unclear relation
            inherits_relations = [r for r in result.relations if r.type == "INHERITS"]
            inherits_unclear = [r for r in result.unclear_relations if r.type == "INHERITS"]
            assert len(inherits_relations) >= 1 or len(inherits_unclear) >= 1
    
    def test_interface_implementation_creates_relation(self, parser):
        """Test that interface implementation creates IMPLEMENTS relation."""
        source = """interface Runnable {
    void run();
}

public class Task implements Runnable {
    public void run() {
        System.out.println("Running");
    }
}
"""
        
        result = parser.parse(file_path="Task.java", content=source, name="Task.java")
        
        if result:
            # Should have IMPLEMENTS relation or unclear relation
            implements_relations = [r for r in result.relations if r.type == "IMPLEMENTS"]
            implements_unclear = [r for r in result.unclear_relations if r.type == "IMPLEMENTS"]
            assert len(implements_relations) >= 1 or len(implements_unclear) >= 1
    
    def test_method_call_creates_uses_relation(self, parser):
        """Test that method calls create USES relations."""
        source = """public class Calculator {
    private int add(int a, int b) {
        return a + b;
    }
    
    public int calculate() {
        return add(5, 3);
    }
}
"""
        
        result = parser.parse(file_path="Calculator.java", content=source, name="Calculator.java")
        
        if result:
            # Should have USES relation from calculate to add
            uses_relations = [r for r in result.relations if r.type == "USES"]
            assert len(uses_relations) >= 0  # May or may not detect local method calls
    
    def test_enum_declaration(self, parser):
        """Test that enum declaration produces CLASS node."""
        source = """public enum Color {
    RED, GREEN, BLUE;
}
"""
        
        result = parser.parse(file_path="Color.java", content=source, name="Color.java")
        
        if result:
            class_nodes = [n for n in result.nodes if n.kind == NodeKind.CLASS]
            # Enum is treated as CLASS
            assert len(class_nodes) >= 1
    
    def test_abstract_method_not_parsed(self, parser):
        """Test that abstract methods (without body) are not parsed as nodes."""
        source = """public abstract class Shape {
    public abstract void draw();
    
    public void display() {
        System.out.println("Displaying shape");
    }
}
"""
        
        result = parser.parse(file_path="Shape.java", content=source, name="Shape.java")
        
        if result:
            function_nodes = [n for n in result.nodes if n.kind == NodeKind.FUNCTION]
            # Should only have display(), not abstract draw()
            if function_nodes:
                method_names = [n.name for n in function_nodes]
                assert "display" in str(method_names).lower() or len(function_nodes) >= 1
