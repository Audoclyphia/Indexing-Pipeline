"""
Test fixture builders that produce objects matching your pipeline schemas.
Maps to: src/schemas/node.py, src/schemas/relation.py, src/schemas/entities/task.py
"""

from src.schemas.node import Node, NodeKind, SemanticSummary
from src.schemas.relation import Relation


class NodeFactory:
    """Build test Node instances matching the pipeline's Pydantic schema."""

    _counter = 0

    @classmethod
    def create(
        cls,
        name: str = None,
        code: str = "def example(): pass",
        kind: NodeKind = NodeKind.FUNCTION,
        file_path: str = "test/example.py",
        language: str = "python",
    ) -> Node:
        cls._counter += 1
        name = name or f"test_func_{cls._counter}"
        return Node(
            uri=f"repo://mcp-test-repo/{file_path}#{kind.value}:{name}",
            name=name,
            kind=kind,
            file_path=file_path,
            language=language,
            code_snippet=code,
        )

    @classmethod
    def create_with_summary(cls, **kwargs) -> Node:
        node = cls.create(**kwargs)
        node.summary = SemanticSummary(
            purpose=f"Test purpose for {node.name}",
            side_effects=None,
            complexity_score="Low",
            technical_tags=["test"],
            extracted_claims=[],
        )
        return node

    @classmethod
    def create_class(cls, name: str = "TestClass", code: str = "class TestClass:\n    pass") -> Node:
        return cls.create(name=name, code=code, kind=NodeKind.CLASS)

    @classmethod
    def create_file(cls, path: str = "test/file.py", content: str = "") -> Node:
        name = path.split("/")[-1]
        return cls.create(name=name, code=content, kind=NodeKind.FILE, file_path=path)


class RelationFactory:
    """Build test Relation instances matching src/schemas/relation.py."""

    @staticmethod
    def create(
        src_uri: str,
        dst_uri: str,
        rel_type: str = "USES",
    ) -> Relation:
        return Relation(src=src_uri, dst=dst_uri, type=rel_type)

    @classmethod
    def contains(cls, parent: Node, child: Node) -> Relation:
        return cls.create(parent.uri, child.uri, "CONTAINS")

    @classmethod
    def uses(cls, src: Node, dst: Node) -> Relation:
        return cls.create(src.uri, dst.uri, "USES")