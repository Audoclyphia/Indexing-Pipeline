from src.components.parser.base import ParserBase
from src.components.parser.languages.python import PythonParser
from src.components.parser.languages.java import JavaParser
from src.components.parser.languages.javascript import JavaScriptParser
from src.components.parser.languages.cpp import CppParser
from src.components.parser.languages.html import HTMLParser
from src.core.config import Settings

_EXT_TO_LANG = {
    ".py": "python",
    ".java": "java",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".h": "cpp",
    ".hpp": "cpp",
    ".html": "html"
}


def get_parser_for_language(lang: str, config: Settings = None) -> ParserBase:
    lang = (lang or "").lower()
    if lang == "python":
        return PythonParser(config)
    elif lang == "java":
        return JavaParser(config)
    elif lang == "javascript":
        return JavaScriptParser(config)
    elif lang == "cpp":
        return CppParser(config)
    elif lang == "html":
        return HTMLParser(config)
    raise ValueError(f"No parser registered for language: {lang}")