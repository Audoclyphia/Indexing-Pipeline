from dataclasses import dataclass, field
from typing import Dict, Any

@dataclass
class Relation:
    src: str  # stable_uri
    dst: str  # stable_uri
    type: str  # e.g., "CALLS", "INHERITS"
    props: Dict[str, Any] = field(default_factory=dict)