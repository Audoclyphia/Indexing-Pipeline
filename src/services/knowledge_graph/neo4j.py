import os
from .base import KnowledgeGraphBase

# from langchain_community.graphs import Neo4jGraph 
from langchain_neo4j import Neo4jGraph
from neo4j import GraphDatabase

from src.schemas.node import Node, NodeKind, SemanticSummary
from src.schemas.relation import Relation
from typing import List, Dict, Any, Optional
import json
import re

class Neo4jKnowledgeGraph(KnowledgeGraphBase):
    ALLOWED_REL_TYPES = {
        "CONTAINS",
        "USES",
        "DEPENDS",
        "INHERITS",
        "BELONGS_TO",
        "IMPLEMENTS",
    }

    _RELTYPE_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")

    def __init__(
        self,
        uri: str = None,
        username: str = None,
        password: str = None,
        database: str = None,
        ensure_schema: bool = True,
        embedding_dimensions: Optional[int] = 768,
        embedding_similarity: str = "cosine",
    ):
        self.uri = uri or os.getenv("NEO4J_URI")
        self.username = username or os.getenv("NEO4J_USERNAME")
        self.password = password or os.getenv("NEO4J_PASSWORD")
        self.database = database or os.getenv("NEO4J_DATABASE")
        self.embedding_dimensions = embedding_dimensions
        self.embedding_similarity = embedding_similarity

        if not all([self.uri, self.username, self.password, self.database]):
            raise ValueError("Neo4j requires uri, username, password, and database to be set.")

        self.kg = Neo4jGraph(
            url=self.uri,
            username=self.username,
            password=self.password,
            database=self.database,
        )

        if ensure_schema:
            self._ensure_schema()

    def _ensure_schema(self) -> None:
        # Constraints / indexes (safe IF NOT EXISTS)
        self.kg.query(
            """
            CREATE CONSTRAINT kg_node_uri_unique IF NOT EXISTS
            FOR (n:KGNode)
            REQUIRE n.uri IS UNIQUE
            """
        )

        self.kg.query(
            """
            CREATE INDEX kg_node_kind IF NOT EXISTS
            FOR (n:KGNode)
            ON (n.kind)
            """
        )

        self.kg.query(
            """
            CREATE INDEX kg_node_file_path IF NOT EXISTS
            FOR (n:KGNode)
            ON (n.file_path)
            """
        )


        if self.embedding_dimensions is not None:
            # code_embedding
            self._create_vector_index(
                index_name="kg_code_embedding_vector_idx",
                label="KGNode",
                property_name="code_embedding",
                dimensions=self.embedding_dimensions,
                similarity=self.embedding_similarity,
            )

            # text_embedding
            self._create_vector_index(
                index_name="kg_text_embedding_vector_idx",
                label="KGNode",
                property_name="text_embedding",
                dimensions=self.embedding_dimensions,
                similarity=self.embedding_similarity,
            )

    def _create_vector_index(
        self,
        index_name: str,
        label: str,
        property_name: str,
        dimensions: int,
        similarity: str = "cosine",
    ) -> None:
        # Note: indexConfig values generally can’t be parameterized reliably across versions.
        cypher = f"""
        CREATE VECTOR INDEX {index_name} IF NOT EXISTS
        FOR (n:{label})
        ON (n.{property_name})
        OPTIONS {{
          indexConfig: {{
            `vector.dimensions`: {int(dimensions)},
            `vector.similarity_function`: '{similarity}'
          }}
        }}
        """
        try:
            self.kg.query(cypher)
        except Exception:
            pass

    def _node_to_params(self, node: Node) -> Dict[str, Any]:
        summary = node.summary

        return {
            "uri": node.uri,
            "name": node.name,
            "kind": node.kind.value if isinstance(node.kind, NodeKind) else str(node.kind),
            "file_path": node.file_path,
            "language": node.language,
            "code_snippet": node.code_snippet,
            "code_hash": node.code_hash,

            # Flattened summary
            "summary_purpose": summary.purpose if summary else None,
            "summary_feature_domain": summary.feature_domain if summary else None,
            # "summary_side_effects": summary.side_effects if summary else None,
            # "summary_complexity_score": summary.complexity_score if summary else None,
            # "summary_technical_tags": summary.technical_tags if summary else [],
            # "summary_extracted_claims": summary.extracted_claims if summary else [],

            # Embeddings
            "code_embedding": node.code_embedding,
            "text_embedding": node.text_embedding,
            "graph_embedding": node.graph_embedding,
            "centroid": node.centroid,

            # Metadata as JSON
            "metadata_json": json.dumps(node.metadata or {}, ensure_ascii=False),
        }

    def _props_to_node(self, props: Dict[str, Any]) -> Node:
        # props are neo4j node properties (flat)
        metadata = {}
        metadata_json = props.get("metadata_json")
        if isinstance(metadata_json, str) and metadata_json:
            try:
                metadata = json.loads(metadata_json)
            except Exception:
                metadata = {}

        summary_purpose = props.get("summary_purpose")
        summary = None
        if summary_purpose is not None:
            summary = SemanticSummary(
                purpose=summary_purpose,
                feature_domain=props.get("summary_feature_domain"),
                # side_effects=props.get("summary_side_effects"),
                # complexity_score=props.get("summary_complexity_score"),
                # technical_tags=props.get("summary_technical_tags") or [],
                # extracted_claims=props.get("summary_extracted_claims") or [],
            )

        kind_val = props.get("kind")
        try:
            kind = NodeKind(kind_val) if kind_val is not None else NodeKind.MODULE
        except Exception:
            kind = NodeKind.MODULE

        return Node(
            uri=props["uri"],
            name=props.get("name") or "",
            kind=kind,
            file_path=props.get("file_path") or "",
            language=props.get("language"),
            code_snippet=props.get("code_snippet"),
            code_hash=props.get("code_hash"),
            summary=summary,
            code_embedding=props.get("code_embedding"),
            text_embedding=props.get("text_embedding"),
            graph_embedding=props.get("graph_embedding"),
            centroid=props.get("centroid"),
            metadata=metadata,
        )
    
    def _validate_rel_type(self, rel_type: str) -> str:
        if not rel_type or not isinstance(rel_type, str):
            raise ValueError("relation_type must be a non-empty string")

        rel_type = rel_type.strip().upper()

        if not self._RELTYPE_RE.match(rel_type):
            raise ValueError(f"Invalid relation type format: {rel_type}")

        if self.ALLOWED_REL_TYPES and rel_type not in self.ALLOWED_REL_TYPES:
            raise ValueError(f"Relation type not allowed: {rel_type}")

        return rel_type

    def add_node(self, node: Node) -> None:
        params = self._node_to_params(node)

        cypher = """
        MERGE (n:KGNode {uri: $uri})
        ON CREATE SET
          n.created_at = datetime()
        SET
          n.updated_at = datetime(),
          n.name = $name,
          n.kind = $kind,
          n.file_path = $file_path,
          n.language = $language,
          n.code_snippet = $code_snippet,
          n.code_hash = $code_hash,

          n.summary_purpose = $summary_purpose,
          n.summary_feature_domain = $summary_feature_domain,

          n.code_embedding = $code_embedding,
          n.text_embedding = $text_embedding,
          n.graph_embedding = $graph_embedding,
          n.centroid = $centroid,

          n.metadata_json = $metadata_json
        RETURN n
        """
        self.kg.query(cypher, params)
    
    def get_related_nodes(self, node_uri, relation_type) -> List[Node]:
        if relation_type:
            rel_type = self._validate_rel_type(relation_type)
            cypher = f"""
            MATCH (src:KGNode {{uri: $uri}})-[r:{rel_type}]->(dst:KGNode)
            RETURN properties(dst) AS dst_props
            """
        else:
            cypher = """
            MATCH (src:KGNode {uri: $uri})-[r]->(dst:KGNode)
            RETURN properties(dst) AS dst_props
            """
        rows = self.kg.query(cypher, {"uri": node_uri}) or []
        return [self._props_to_node(row["dst_props"]) for row in rows]

    
    def get_related_nodes_batch(self, node_uris: List[str], relation_types: List[str] = None) -> Dict[str, List[Node]]:
        """Get related nodes for multiple URIs in a single query."""
        if not node_uris:
            return {}
        
        if relation_types:
            validated = [self._validate_rel_type(rt) for rt in relation_types]
            rel_pattern = "|".join(validated)
            cypher = f"""
            UNWIND $uris AS uri
            MATCH (src:KGNode {{uri: uri}})-[r:{rel_pattern}]-(dst:KGNode)
            WHERE dst.uri <> uri
            RETURN uri, properties(dst) AS dst_props
            """
        else:
            cypher = """
            UNWIND $uris AS uri
            MATCH (src:KGNode {uri: uri})-[r]-(dst:KGNode)
            WHERE dst.uri <> uri
            RETURN uri, properties(dst) AS dst_props
            """
        
        rows = self.kg.query(cypher, {"uris": node_uris}) or []
        
        result = {uri: [] for uri in node_uris}
        seen = {uri: set() for uri in node_uris}
        for row in rows:
            uri = row["uri"]
            dst_uri = row["dst_props"].get("uri")
            if dst_uri and dst_uri not in seen[uri]:
                seen[uri].add(dst_uri)
                result[uri].append(self._props_to_node(row["dst_props"]))
        
        return result
    
    def add_relation(self, relation: Relation):
        rel_type = self._validate_rel_type(relation.type)

        # Ensure relation.props is a dict of primitive/list values
        props = relation.props or {}

        cypher = f"""
        MATCH (a:KGNode {{uri: $src}})
        MATCH (b:KGNode {{uri: $dst}})
        MERGE (a)-[r:{rel_type}]->(b)
        ON CREATE SET r.created_at = datetime()
        SET
          r.updated_at = datetime(),
          r += $props
        RETURN properties(b) AS dst_props
        """
        rows = self.kg.query(cypher, {"src": relation.src, "dst": relation.dst, "props": props}) or []
    
    def build_graph(self, repository_node: Node):
        """
        Minimal implementation:
          - ensures schema (already done in __init__ unless ensure_schema=False)
          - upserts the repository node
        """
        self.add_node(repository_node)
    
    def delete_node(self, node_uri: str):
        cypher = """
        MATCH (n:KGNode {uri: $uri})
        DETACH DELETE n
        """
        self.kg.query(cypher, {"uri": node_uri})

    
    def delete_relation(self, relation: Relation):
        rel_type = self._validate_rel_type(relation.type)

        cypher = f"""
        MATCH (a:KGNode {{uri: $src}})-[r:{rel_type}]->(b:KGNode {{uri: $dst}})
        DELETE r
        """
        self.kg.query(cypher, {"src": relation.src, "dst": relation.dst})
    
    
    def get_all_nodes_uri(self, repo_name: str = None) -> List[str]:
        if repo_name:
            cypher = """
            MATCH (n:KGNode)
            WHERE n.uri CONTAINS $repo_name
            RETURN n.uri
            """
        else:
            cypher = """
            MATCH (n:KGNode)
            RETURN n.uri
            """
        rows = self.kg.query(cypher, {"repo_name": repo_name})
        return [row["n.uri"] for row in rows]

    def get_all_nodes(self, repo_name: str = None) -> List[Node]:
        if repo_name:
            cypher = """
            MATCH (n:KGNode)
            WHERE n.uri CONTAINS $repo_name
            RETURN properties(n) as node
            """
        else:
            cypher = """
            MATCH (n:KGNode)
            RETURN properties(n) as node
            """
        rows = self.kg.query(cypher, {"repo_name": repo_name}) or []
        return [self._props_to_node(row["node"]) for row in rows]
    
    def delete_file_and_contents(self, file_uri: str):
        """Delete a file node and all nodes it contains (via CONTAINS relationship)."""
        cypher = """
        MATCH (file:KGNode {uri: $file_uri})
        OPTIONAL MATCH (file)-[:CONTAINS*]->(child:KGNode)
        DETACH DELETE child, file
        """
        self.kg.query(cypher, {"file_uri": file_uri})
    
    def delete_outgoing_relations(self, node_uris: List[str]):
        """Delete all outgoing relationships from the given nodes."""
        if not node_uris:
            return
        
        cypher = """
        UNWIND $uris AS uri
        MATCH (n:KGNode {uri: uri})-[r]->()
        DELETE r
        """
        self.kg.query(cypher, {"uris": node_uris})

    def query(self, cypher: str, params: Dict[str, Any] = None):
        return self.kg.query(cypher, params)

    def get_all_relations(self, repo_name = None) -> List[Relation]:
        if repo_name:
            cypher = """
            MATCH (a:KGNode)-[r]->(b:KGNode)
            WHERE a.uri CONTAINS $repo_name AND b.uri CONTAINS $repo_name
            RETURN a.uri AS src, type(r) AS type, b.uri AS dst
            """
        else:
            cypher = """
            MATCH (a:KGNode)-[r]->(b:KGNode)
            RETURN a.uri AS src, type(r) AS type, b.uri AS dst
            """
        rows = self.kg.query(cypher, {"repo_name": repo_name}) or []
        return [Relation(src=row["src"], type=row["type"], dst=row["dst"]) for row in rows]