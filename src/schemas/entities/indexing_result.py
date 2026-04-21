from dataclasses import dataclass, field
from typing import Optional, List
from src.schemas.node import Node
from src.schemas.entities.file import File

@dataclass
class IndexingResult:
    project_id: str = field(default="")
    
    repo_id: str = field(default="")
    
    added: List[Node] = field(default_factory=list)
    
    modified: List[Node] = field(default_factory=list)
    
    deleted: List[Node] = field(default_factory=list)

    code_files: List[File] = field(default_factory=list)