from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from src.schemas.node import Node
from src.schemas.relation import Relation
from src.schemas.relation import UnClearRelation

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

    @abstractmethod
    def parse(self, file_path: str, content: str) -> ParserResult:
        raise NotImplementedError

    def _make_stable_uri(self, file_path: str, kind: str, name: str) -> str:
        # Deterministic stable URI used across re-indexes.
        # Keep simple: <file_path>#<kind>:<name>
        return f"{file_path}#{kind}:{name}"