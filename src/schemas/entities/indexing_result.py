from dataclasses import dataclass, field
from typing import Optional, List
from src.schemas.node import Node

@dataclass
class IndexingResult:
    project_id: Optional[str] = field(default="")
    
    repo_id: str = field(default="")
    
    added: List[Node] = field(default_factory=list)
    
    modified: List[Node] = field(default_factory=list)
    
    deleted: List[Node] = field(default_factory=list)