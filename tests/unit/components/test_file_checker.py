"""
Unit tests for FileChecker component.
"""
import pytest

from src.components.file_checker.checker import FileChecker
from src.core.config import Settings


class TestFileChecker:
    """Tests for FileChecker class."""
    
    @pytest.fixture
    def file_checker(self):
        """Create a FileChecker instance with default settings."""
        return FileChecker()
    
    @pytest.fixture
    def custom_file_checker(self):
        """Create a FileChecker with custom settings."""
        settings = Settings()
        settings.irrelevant_directories = ["custom_ignored", ".cache"]
        settings.dependency_file_names = ["custom_deps.txt"]
        settings.supported_languages = {
            "python": ["py"],
            "rust": ["rs"]
        }
        return FileChecker(config=settings)
    
    # Tests for is_irrelevent()
    
    def test_is_irrelevent_returns_true_for_pycache(self, file_checker):
        """Test that __pycache__ paths are marked as irrelevant."""
        assert file_checker.is_irrelevent("src/__pycache__/module.pyc") is True
        assert file_checker.is_irrelevent("__pycache__/file.py") is True
        assert file_checker.is_irrelevent("path/to/__pycache__/cache.py") is True
    
    def test_is_irrelevent_returns_true_for_venv(self, file_checker):
        """Test that .venv and venv paths are marked as irrelevant."""
        assert file_checker.is_irrelevent(".venv/lib/python3.9/site-packages/module.py") is True
        assert file_checker.is_irrelevent("venv/scripts/activate") is True
    
    def test_is_irrelevent_returns_true_for_git(self, file_checker):
        """Test that .git paths are marked as irrelevant."""
        assert file_checker.is_irrelevent(".git/config") is True
        assert file_checker.is_irrelevent("project/.git/hooks/pre-commit") is True
    
    def test_is_irrelevent_returns_false_for_regular_code_files(self, file_checker):
        """Test that regular code files are not marked as irrelevant."""
        assert file_checker.is_irrelevent("src/main.py") is False
        assert file_checker.is_irrelevent("src/utils/helper.js") is False
        assert file_checker.is_irrelevent("tests/test_module.py") is False
        assert file_checker.is_irrelevent("README.md") is False
    
    def test_is_irrelevent_case_sensitive(self, file_checker):
        """Test that is_irrelevent is case-sensitive."""
        # Assuming default config uses lowercase
        assert file_checker.is_irrelevent("__pycache__/file.py") is True
        assert file_checker.is_irrelevent("__PYCACHE__/file.py") is False
    
    def test_is_irrelevent_with_custom_directories(self, custom_file_checker):
        """Test is_irrelevent with custom irrelevant directories."""
        assert custom_file_checker.is_irrelevent("custom_ignored/file.py") is True
        assert custom_file_checker.is_irrelevent(".cache/data.json") is True
        assert custom_file_checker.is_irrelevent("src/main.py") is False
    
    # Tests for is_dependency_file()
    
    def test_is_dependency_file_returns_true_for_requirements_txt(self, file_checker):
        """Test that requirements.txt is identified as dependency file."""
        assert file_checker.is_dependency_file("requirements.txt") is True
        assert file_checker.is_dependency_file("path/to/requirements.txt") is True
    
    def test_is_dependency_file_returns_true_for_package_json(self, file_checker):
        """Test that package.json is identified as dependency file."""
        assert file_checker.is_dependency_file("package.json") is True
        assert file_checker.is_dependency_file("frontend/package.json") is True
    
    def test_is_dependency_file_returns_true_for_pom_xml(self, file_checker):
        """Test that pom.xml is identified as dependency file."""
        assert file_checker.is_dependency_file("pom.xml") is True
        assert file_checker.is_dependency_file("backend/pom.xml") is True
    
    def test_is_dependency_file_returns_true_for_various_files(self, file_checker):
        """Test various dependency file types."""
        dependency_files = [
            "Pipfile",
            "pyproject.toml",
            "package-lock.json",
            "yarn.lock",
            "pnpm-lock.yaml",
            "Dockerfile",
            "docker-compose.yml",
            "docker-compose.yaml",
            "Makefile"
        ]
        
        for dep_file in dependency_files:
            assert file_checker.is_dependency_file(dep_file) is True, f"Failed for {dep_file}"
    
    def test_is_dependency_file_returns_false_for_regular_files(self, file_checker):
        """Test that regular code files are not dependency files."""
        assert file_checker.is_dependency_file("src/main.py") is False
        assert file_checker.is_dependency_file("utils/helper.js") is False
        assert file_checker.is_dependency_file("README.md") is False
        assert file_checker.is_dependency_file("test.java") is False
    
    def test_is_dependency_file_partial_match(self, file_checker):
        """Test that partial matches work (e.g., requirements.txt in any path)."""
        assert file_checker.is_dependency_file("backend/requirements.txt") is True
        assert file_checker.is_dependency_file("src/package.json") is True
    
    def test_is_dependency_file_with_custom_files(self, custom_file_checker):
        """Test is_dependency_file with custom dependency files."""
        assert custom_file_checker.is_dependency_file("custom_deps.txt") is True
        assert custom_file_checker.is_dependency_file("requirements.txt") is False
    
    # Tests for get_file_language()
    
    def test_get_file_language_python(self, file_checker):
        """Test that .py files are identified as python."""
        assert file_checker.get_file_language("src/main.py") == "python"
        assert file_checker.get_file_language("test.py") == "python"
    
    def test_get_file_language_java(self, file_checker):
        """Test that .java files are identified as java."""
        assert file_checker.get_file_language("Main.java") == "java"
        assert file_checker.get_file_language("src/com/example/Main.java") == "java"
    
    def test_get_file_language_javascript(self, file_checker):
        """Test that JavaScript file extensions are identified correctly."""
        assert file_checker.get_file_language("app.js") == "javascript"
        assert file_checker.get_file_language("Component.jsx") == "javascript"
        assert file_checker.get_file_language("module.mjs") == "javascript"
        assert file_checker.get_file_language("config.cjs") == "javascript"
    
    def test_get_file_language_cpp(self, file_checker):
        """Test that C++ file extensions are identified correctly."""
        assert file_checker.get_file_language("main.cpp") == "cpp"
        assert file_checker.get_file_language("utils.cc") == "cpp"
        assert file_checker.get_file_language("program.cxx") == "cpp"
        assert file_checker.get_file_language("header.h") == "cpp"
        assert file_checker.get_file_language("header.hpp") == "cpp"
    
    def test_get_file_language_html(self, file_checker):
        """Test that .html files are identified as html."""
        assert file_checker.get_file_language("index.html") == "html"
        assert file_checker.get_file_language("templates/base.html") == "html"
    
    def test_get_file_language_returns_none_for_unknown_extension(self, file_checker):
        """Test that unknown file extensions return None."""
        assert file_checker.get_file_language("README.md") is None
        assert file_checker.get_file_language("data.csv") is None
        assert file_checker.get_file_language("config.yaml") is None
        assert file_checker.get_file_language("script.sh") is None
    
    def test_get_file_language_with_multiple_dots(self, file_checker):
        """Test file language detection with multiple dots in filename."""
        # Should use the last extension
        assert file_checker.get_file_language("app.min.js") == "javascript"
        assert file_checker.get_file_language("module.test.py") == "python"
        assert file_checker.get_file_language("component.spec.jsx") == "javascript"
    
    def test_get_file_language_no_extension(self, file_checker):
        """Test file with no extension returns None."""
        assert file_checker.get_file_language("Makefile") is None
        assert file_checker.get_file_language("Dockerfile") is None
        assert file_checker.get_file_language("README") is None
    
    def test_get_file_language_with_custom_languages(self, custom_file_checker):
        """Test get_file_language with custom language configuration."""
        assert custom_file_checker.get_file_language("main.py") == "python"
        assert custom_file_checker.get_file_language("program.rs") == "rust"
        assert custom_file_checker.get_file_language("app.js") is None  # Not in custom config
    
    # Integration tests
    
    def test_file_checker_initialization_with_no_config(self):
        """Test FileChecker can be initialized without config parameter."""
        checker = FileChecker()
        
        assert checker.config is not None
        assert isinstance(checker.config, Settings)
        assert checker.supported_languages is not None
        assert checker.dependency_file_names is not None
        assert checker.irrelevent_directories is not None
    
    def test_file_checker_initialization_with_config(self):
        """Test FileChecker initialization with provided config."""
        settings = Settings()
        checker = FileChecker(config=settings)
        
        assert checker.config is settings
        assert checker.supported_languages == settings.supported_languages
        assert checker.dependency_file_names == settings.dependency_file_names
        assert checker.irrelevent_directories == settings.irrelevant_directories
