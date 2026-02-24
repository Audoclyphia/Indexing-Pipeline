from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from src.schemas.node import Node
from src.schemas.relation import Relation
from src.schemas.relation import UnClearRelation
from src.core.config import Settings

import hashlib

@dataclass
class ParserResult:
    nodes: List[Node]
    relations: List[Relation]
    unclear_relations: List[UnClearRelation]


class ParserBase(ABC):
    """
    Parser interface: given a file path and its content produce nodes and relations.
    Implementations should produce stable_uri values that can be used to persist and re-link.
    """
    def __init__(self, config: Settings = None):
        self.config = config if config else Settings()
        # repository may be None in some contexts; fall back to 'unknown'
        repo = getattr(self.config, 'repository', None)
        self.repo_id = repo.full_name if (repo and getattr(repo, 'full_name', None)) else "unknown"

    @abstractmethod
    def parse(self, file_path: str, content: str, name: str) -> ParserResult:
        raise NotImplementedError

    def _make_stable_uri(self, file_path: str, kind: str, name: str) -> str:
        # Ensure file_path uses forward slashes for URI consistency
        file_path = file_path.replace('\\', '/')
        return f"repo://{self.repo_id}/{file_path}#{kind}:{name}"
    
    def compute_code_hash(self, code: str) -> str:
        return hashlib.md5(code.encode('utf-8')).hexdigest()
