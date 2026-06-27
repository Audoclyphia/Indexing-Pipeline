"""
Unit tests for get_parser_for_language().

NOTE: We intentionally do NOT mock the tree-sitter language modules here.
Mocking `sys.modules['tree_sitter_java']` (etc.) permanently poisons the
session and breaks test_parser_java/javascript/cpp.py, which rely on the
real modules. The factory imports the parser classes eagerly, so we just
call it directly and assert on the returned class/instance.
"""
import pytest

from src.components.parser.base import ParserBase
from src.components.parser.factory import get_parser_for_language
from src.components.parser.languages.python import PythonParser
from src.components.parser.languages.java import JavaParser
from src.components.parser.languages.javascript import JavaScriptParser
from src.components.parser.languages.cpp import CppParser
from src.components.parser.languages.html import HTMLParser
from src.core.config import Settings
from src.schemas.entities.repository import Repository


@pytest.fixture(scope="module")
def config():
    """A Settings with a repository set (ParserBase needs config.repository)."""
    cfg = Settings()
    cfg.repository = Repository(
        name="r", owner="o", full_name="o/r",
        clone_url="x", html_url="x", default_branch="main",
    )
    return cfg


class TestGetParserForLanguage:
    """Tests for get_parser_for_language()."""

    @pytest.mark.parametrize("language,expected_cls", [
        ("python", PythonParser),
        ("Python", PythonParser),       # case-insensitive
        ("PYTHON", PythonParser),
        ("java", JavaParser),
        ("javascript", JavaScriptParser),
        ("JavaScript", JavaScriptParser),
        ("cpp", CppParser),
        ("html", HTMLParser),
    ])
    def test_returns_correct_parser_class(self, language, expected_cls, config):
        """Each supported language maps to its parser class (case-insensitive)."""
        parser = get_parser_for_language(language, config)
        assert isinstance(parser, expected_cls)
        assert isinstance(parser, ParserBase)

    def test_returns_parser_instance(self, config):
        """Parser is constructed with a config and is a ParserBase."""
        parser = get_parser_for_language("python", config)
        assert isinstance(parser, PythonParser)

    def test_unknown_language_raises_value_error(self):
        """An unregistered language raises ValueError."""
        with pytest.raises(ValueError, match="No parser registered for language"):
            get_parser_for_language("rust")

    def test_empty_string_raises_value_error(self):
        """Empty string is not a registered language."""
        with pytest.raises(ValueError):
            get_parser_for_language("")

    def test_none_raises_value_error(self):
        """None is normalized to '' and raises ValueError."""
        with pytest.raises(ValueError):
            get_parser_for_language(None)
