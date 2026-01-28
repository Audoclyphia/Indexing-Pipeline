from src.components.parser.base import ParserBase
from src.components.parser.languages.python import PythonParser
from src.core.config import Settings

_EXT_TO_LANG = {
    ".py": "python",
    # add more mappings as needed: ".js": "javascript", ".java": "java", ...
}


def get_parser_for_language(lang: str, config: Settings = None) -> ParserBase:
    lang = (lang or "").lower()
    if lang == "python":
        return PythonParser(config)
    raise ValueError(f"No parser registered for language: {lang}")