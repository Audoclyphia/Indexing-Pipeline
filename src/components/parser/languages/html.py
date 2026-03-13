from src.schemas.node import Node, NodeKind
from src.schemas.relation import Relation
from src.schemas.relation import UnClearRelation
from src.components.parser.base import ParserBase, ParserResult
import re
from tree_sitter import Language, Parser
import tree_sitter_javascript as tsjavascript
from typing import List, Dict, Tuple
from src.core.config import Settings


class HTMLParser(ParserBase):
    
    def __init__(self, config: Settings):
        super().__init__(config)

    def parse(self, file_path: str, content: str, name: str) -> ParserResult:
        try:
            node = Node(uri=self._make_stable_uri(file_path, kind="FILE", name=name), repo_id=self.repo_id, name=name, kind=NodeKind.FILE, file_path=file_path, code_snippet=content, code_hash=self.compute_code_hash(content))
            return ParserResult(nodes=[node], relations=[], unclear_relations=[])
        except Exception as e:
            # self.logger.error(f"Error parsing HTML file {file_path}: {e}")
            return ParserResult(nodes=[], relations=[], unclear_relations=[])