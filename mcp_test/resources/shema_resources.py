"""
MCP Resources — expose pipeline schemas as context for AI clients.
"""

import json


def register(mcp):
    @mcp.resource("pipeline://schema/node")
    def node_schema() -> str:
        from src.schemas.node import Node
        return json.dumps(Node.model_json_schema(), indent=2)

    @mcp.resource("pipeline://schema/semantic-summary")
    def summary_schema() -> str:
        from src.schemas.node import SemanticSummary
        return json.dumps(SemanticSummary.model_json_schema(), indent=2)

    @mcp.resource("pipeline://schema/relation")
    def relation_schema() -> str:
        from src.schemas.relation import Relation
        return json.dumps(Relation.model_json_schema(), indent=2)

    @mcp.resource("pipeline://schema/node-kinds")
    def node_kinds() -> str:
        from src.schemas.node import NodeKind
        return json.dumps([k.value for k in NodeKind])

    @mcp.resource("pipeline://schema/relation-types")
    def relation_types() -> str:
        from src.services.knowledge_graph.neo4j import Neo4jKnowledgeGraph
        return json.dumps(sorted(Neo4jKnowledgeGraph.ALLOWED_REL_TYPES))

    @mcp.resource("pipeline://config/supported-languages")
    def supported_languages() -> str:
        from src.core.config import Settings
        s = Settings()
        return json.dumps(s.supported_languages)