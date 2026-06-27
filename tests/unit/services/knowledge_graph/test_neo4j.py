"""
Unit tests for Neo4jKnowledgeGraph.

Tests node/relation CRUD operations, batch operations, querying,
schema management, and data conversion.
"""
import json
import pytest
from unittest.mock import MagicMock, patch, call

from src.services.knowledge_graph.neo4j import Neo4jKnowledgeGraph
from src.schemas.node import Node, NodeKind, SemanticSummary
from src.schemas.relation import Relation


# ───────────────────────── Fixtures ─────────────────────────

@pytest.fixture
def mock_neo4j_graph():
    """Mock Neo4jGraph (langchain wrapper)."""
    with patch('src.services.knowledge_graph.neo4j.Neo4jGraph') as MockGraph:
        mock_graph = MagicMock()
        mock_graph.query.return_value = []
        MockGraph.return_value = mock_graph
        yield mock_graph


@pytest.fixture
def kg(mock_neo4j_graph):
    """Create Neo4jKnowledgeGraph instance with mocked dependencies."""
    return Neo4jKnowledgeGraph(
        uri="neo4j://localhost",
        username="neo4j",
        password="password",
        database="test",
        repo_id="test-repo",
        ensure_schema=False,  # Skip schema creation in tests
    )


@pytest.fixture
def sample_node():
    """Create a sample node for testing."""
    return Node(
        uri="repo://test/file.py#CLASS:MyClass",
        repo_id="test-repo",
        project_id="test-project",
        name="MyClass",
        kind=NodeKind.CLASS,
        file_path="file.py",
        language="python",
        code_snippet="class MyClass: pass",
        code_hash="abc123",
        summary=SemanticSummary(
            purpose="Handles user authentication",
            feature_domain="Auth",
            complexity_score=3,
            is_cross_repo_candidate="T",
            outbound_calls=["POST /api/login"],
            inbound_contracts=["HTTP GET /auth"],
        ),
        text_embedding=[0.1, 0.2, 0.3],
        metadata={"test_key": "test_value"},
    )


@pytest.fixture
def sample_relation():
    """Create a sample relation for testing."""
    return Relation(
        src="repo://test/file.py#CLASS:A",
        dst="repo://test/file.py#CLASS:B",
        type="USES",
        props={"line_num": 10},
    )


# ───────────────────────── Initialization Tests ─────────────────────────

class TestInitialization:
    def test_init_with_all_params(self, mock_neo4j_graph):
        """Initialize with all parameters."""
        kg = Neo4jKnowledgeGraph(
            uri="neo4j://test",
            username="user",
            password="pass",
            database="db",
            repo_id="repo",
            ensure_schema=False,
        )
        
        assert kg.uri == "neo4j://test"
        assert kg.username == "user"
        assert kg.password == "pass"
        assert kg.database == "db"
        assert kg.repo_id == "repo"

    def test_init_from_env_vars(self, mock_neo4j_graph, monkeypatch):
        """Initialize from environment variables."""
        monkeypatch.setenv("NEO4J_URI", "neo4j://env")
        monkeypatch.setenv("NEO4J_USERNAME", "env_user")
        monkeypatch.setenv("NEO4J_PASSWORD", "env_pass")
        monkeypatch.setenv("NEO4J_DATABASE", "env_db")
        
        kg = Neo4jKnowledgeGraph(ensure_schema=False)
        
        assert kg.uri == "neo4j://env"
        assert kg.username == "env_user"
        assert kg.password == "env_pass"
        assert kg.database == "env_db"

    def test_init_raises_error_when_missing_credentials(self):
        """Should raise ValueError when credentials are missing."""
        with patch.dict('os.environ', {}, clear=True):
            with pytest.raises(ValueError, match="Neo4j requires"):
                Neo4jKnowledgeGraph(
                    uri=None,
                    username=None,
                    password=None,
                    database=None,
                    ensure_schema=False,
                )

    def test_init_with_ensure_schema(self, mock_neo4j_graph):
        """Schema should be created when ensure_schema=True."""
        with patch.object(Neo4jKnowledgeGraph, '_ensure_schema') as mock_ensure:
            kg = Neo4jKnowledgeGraph(
                uri="neo4j://test",
                username="user",
                password="pass",
                database="db",
                ensure_schema=True,
            )
            mock_ensure.assert_called_once()


# ───────────────────────── Schema Management Tests ─────────────────────────

class TestSchemaManagement:
    def test_ensure_schema_creates_constraints(self, mock_neo4j_graph):
        """Should create necessary constraints and indexes."""
        kg = Neo4jKnowledgeGraph(
            uri="neo4j://test",
            username="user",
            password="pass",
            database="db",
            ensure_schema=True,
        )
        
        # Check that schema queries were called
        assert mock_neo4j_graph.query.call_count >= 5

    def test_create_vector_index(self, kg, mock_neo4j_graph):
        """Should create vector index for embeddings."""
        kg._create_vector_index(
            index_name="test_vector_idx",
            label="KGNode",
            property_name="embedding",
            dimensions=768,
            similarity="cosine",
        )
        
        # Should have called query to create index
        assert mock_neo4j_graph.query.called


# ───────────────────────── Node Conversion Tests ─────────────────────────

class TestNodeConversion:
    def test_node_to_params(self, kg, sample_node):
        """Convert Node to Neo4j parameters."""
        params = kg._node_to_params(sample_node)
        
        assert params["uri"] == sample_node.uri
        assert params["repo_id"] == sample_node.repo_id
        assert params["project_id"] == sample_node.project_id
        assert params["name"] == sample_node.name
        assert params["kind"] == "CLASS"
        assert params["file_path"] == sample_node.file_path
        assert params["summary_purpose"] == "Handles user authentication"
        assert params["summary_feature_domain"] == "Auth"
        assert params["summary_complexity_score"] == 3
        assert params["summary_is_cross_repo_candidate"] == "T"
        assert params["text_embedding"] == [0.1, 0.2, 0.3]
        assert "test_key" in json.loads(params["metadata_json"])

    def test_node_to_params_without_summary(self, kg):
        """Convert Node without summary."""
        node = Node(
            uri="repo://test/file.py#CLASS:A",
            repo_id="test",
            name="A",
            kind=NodeKind.CLASS,
            file_path="file.py",
            summary=None,
        )
        
        params = kg._node_to_params(node)
        
        assert params["summary_purpose"] is None
        assert params["summary_feature_domain"] is None

    def test_props_to_node(self, kg):
        """Convert Neo4j properties to Node."""
        props = {
            "uri": "repo://test/file.py#CLASS:A",
            "repo_id": "test",
            "project_id": "proj",
            "name": "A",
            "kind": "CLASS",
            "file_path": "file.py",
            "language": "python",
            "code_snippet": "class A: pass",
            "code_hash": "hash123",
            "summary_purpose": "Test purpose",
            "summary_feature_domain": "Test",
            "summary_complexity_score": 2,
            "summary_is_cross_repo_candidate": "F",
            "summary_outbound_calls": ["call1"],
            "summary_inbound_contracts": ["contract1"],
            "text_embedding": [0.1, 0.2],
            "centroid": [0.3, 0.4],
            "metadata_json": '{"key": "value"}',
        }
        
        node = kg._props_to_node(props)
        
        assert node.uri == props["uri"]
        assert node.name == "A"
        assert node.kind == NodeKind.CLASS
        assert node.summary.purpose == "Test purpose"
        assert node.summary.complexity_score == 2
        assert node.metadata == {"key": "value"}

    def test_props_to_node_without_summary(self, kg):
        """Convert properties without summary."""
        props = {
            "uri": "repo://test/file.py#CLASS:A",
            "repo_id": "test-repo",
            "name": "A",
            "kind": "CLASS",
            "summary_purpose": None,
        }
        
        node = kg._props_to_node(props)
        
        assert node.summary is None

    def test_props_to_node_invalid_kind_defaults_to_module(self, kg):
        """Invalid kind should default to MODULE."""
        props = {
            "uri": "test:uri",
            "repo_id": "test-repo",
            "name": "test",
            "kind": "INVALID_KIND",
        }
        
        node = kg._props_to_node(props)
        
        assert node.kind == NodeKind.MODULE


# ───────────────────────── Relation Validation Tests ─────────────────────────

class TestRelationValidation:
    def test_validate_rel_type_valid(self, kg):
        """Valid relation types should pass."""
        valid_types = ["CONTAINS", "USES", "DEPENDS", "INHERITS", "BELONGS_TO"]
        
        for rel_type in valid_types:
            result = kg._validate_rel_type(rel_type)
            assert result == rel_type

    def test_validate_rel_type_case_insensitive(self, kg):
        """Relation types should be converted to uppercase."""
        result = kg._validate_rel_type("contains")
        assert result == "CONTAINS"

    def test_validate_rel_type_invalid_format(self, kg):
        """Invalid format should raise error."""
        with pytest.raises(ValueError, match="Invalid relation type format"):
            kg._validate_rel_type("invalid-type")

    def test_validate_rel_type_not_allowed(self, kg):
        """Disallowed relation type should raise error."""
        with pytest.raises(ValueError, match="Relation type not allowed"):
            kg._validate_rel_type("FORBIDDEN_TYPE")

    def test_validate_rel_type_empty(self, kg):
        """Empty relation type should raise error."""
        with pytest.raises(ValueError, match="must be a non-empty string"):
            kg._validate_rel_type("")


# ───────────────────────── Node CRUD Tests ─────────────────────────

class TestNodeCRUD:
    def test_add_node(self, kg, mock_neo4j_graph, sample_node):
        """Add a node to the knowledge graph."""
        kg.add_node(sample_node)
        
        # Should have called query with MERGE statement
        assert mock_neo4j_graph.query.called
        call_args = mock_neo4j_graph.query.call_args
        cypher = call_args[0][0]
        params = call_args[0][1]
        
        assert "MERGE" in cypher
        assert "KGNode" in cypher
        assert params["uri"] == sample_node.uri

    def test_get_node_details(self, kg, mock_neo4j_graph, sample_node):
        """Retrieve node details by URI."""
        mock_neo4j_graph.query.return_value = [{
            "node": {
                "uri": sample_node.uri,
                "repo_id": sample_node.repo_id,
                "name": sample_node.name,
                "kind": "CLASS",
                "summary_purpose": "Test",
                "summary_feature_domain": "Test",
            }
        }]
        
        node = kg.get_node_details(sample_node.uri)
        
        assert node is not None
        assert node.uri == sample_node.uri
        mock_neo4j_graph.query.assert_called_once()

    def test_get_node_details_not_found(self, kg, mock_neo4j_graph):
        """Return None when node not found."""
        mock_neo4j_graph.query.return_value = []
        
        node = kg.get_node_details("nonexistent:uri")
        
        assert node is None

    def test_delete_node(self, kg, mock_neo4j_graph):
        """Delete a node by URI."""
        kg.delete_node("test:uri")
        
        assert mock_neo4j_graph.query.called
        cypher = mock_neo4j_graph.query.call_args[0][0]
        assert "DETACH DELETE" in cypher

    def test_get_all_nodes_uri(self, kg, mock_neo4j_graph):
        """Get all node URIs."""
        mock_neo4j_graph.query.return_value = [
            {"n.uri": "uri:1"},
            {"n.uri": "uri:2"},
        ]
        
        uris = kg.get_all_nodes_uri(repo_id="test-repo")
        
        assert len(uris) == 2
        assert "uri:1" in uris
        assert "uri:2" in uris

    def test_get_all_nodes(self, kg, mock_neo4j_graph):
        """Get all nodes."""
        mock_neo4j_graph.query.return_value = [
            {"node": {"uri": "uri:1", "repo_id": "test-repo", "name": "A", "kind": "CLASS"}},
            {"node": {"uri": "uri:2", "repo_id": "test-repo", "name": "B", "kind": "FUNCTION"}},
        ]
        
        nodes = kg.get_all_nodes(repo_id="test-repo")
        
        assert len(nodes) == 2
        assert all(isinstance(n, Node) for n in nodes)


# ───────────────────────── Relation CRUD Tests ─────────────────────────

class TestRelationCRUD:
    def test_add_relation(self, kg, mock_neo4j_graph, sample_relation):
        """Add a relation to the knowledge graph."""
        kg.add_relation(sample_relation)
        
        assert mock_neo4j_graph.query.called
        cypher = mock_neo4j_graph.query.call_args[0][0]
        params = mock_neo4j_graph.query.call_args[0][1]
        
        assert "MERGE" in cypher
        assert "USES" in cypher
        assert params["src"] == sample_relation.src
        assert params["dst"] == sample_relation.dst

    def test_delete_relation(self, kg, mock_neo4j_graph, sample_relation):
        """Delete a relation."""
        kg.delete_relation(sample_relation)
        
        assert mock_neo4j_graph.query.called
        cypher = mock_neo4j_graph.query.call_args[0][0]
        assert "DELETE r" in cypher

    def test_get_all_relations(self, kg, mock_neo4j_graph):
        """Get all relations."""
        mock_neo4j_graph.query.return_value = [
            {"src": "uri:a", "type": "USES", "dst": "uri:b"},
            {"src": "uri:b", "type": "CONTAINS", "dst": "uri:c"},
        ]
        
        relations = kg.get_all_relations(repo_id="test-repo")
        
        assert len(relations) == 2
        assert all(isinstance(r, Relation) for r in relations)
        assert relations[0].type == "USES"
        assert relations[1].type == "CONTAINS"


# ───────────────────────── Batch Operations Tests ─────────────────────────

class TestBatchOperations:
    def test_get_related_nodes_batch(self, kg, mock_neo4j_graph):
        """Get related nodes for multiple URIs."""
        mock_neo4j_graph.query.return_value = [
            {"uri": "uri:a", "dst_props": {"uri": "uri:b", "repo_id": "test-repo", "name": "B", "kind": "CLASS"}},
            {"uri": "uri:a", "dst_props": {"uri": "uri:c", "repo_id": "test-repo", "name": "C", "kind": "FUNCTION"}},
            {"uri": "uri:d", "dst_props": {"uri": "uri:e", "repo_id": "test-repo", "name": "E", "kind": "CLASS"}},
        ]
        
        result = kg.get_related_nodes_batch(
            node_uris=["uri:a", "uri:d"],
            relation_types=["USES"],
        )
        
        assert "uri:a" in result
        assert "uri:d" in result
        assert len(result["uri:a"]) == 2
        assert len(result["uri:d"]) == 1

    def test_get_file_nodes_batch(self, kg, mock_neo4j_graph):
        """Get nodes for multiple file paths."""
        mock_neo4j_graph.query.return_value = [
            {"file_path": "file1.py", "nodes": [
                {"uri": "uri:1", "repo_id": "test-repo", "name": "A", "kind": "CLASS"},
                {"uri": "uri:2", "repo_id": "test-repo", "name": "B", "kind": "FUNCTION"},
            ]},
            {"file_path": "file2.py", "nodes": [
                {"uri": "uri:3", "repo_id": "test-repo", "name": "C", "kind": "CLASS"},
            ]},
        ]
        
        result = kg.get_file_nodes_batch(["file1.py", "file2.py"])
        
        assert "file1.py" in result
        assert "file2.py" in result
        assert len(result["file1.py"]) == 2
        assert len(result["file2.py"]) == 1

    def test_get_subtree_batch(self, kg, mock_neo4j_graph):
        """Get subtrees for multiple root URIs."""
        mock_neo4j_graph.query.return_value = [
            {
                "root_uri": "uri:root1",
                "root": {"uri": "uri:root1", "repo_id": "test-repo", "name": "Root1", "kind": "FILE"},
                "descendants": [
                    {"uri": "uri:child1", "repo_id": "test-repo", "name": "Child1", "kind": "CLASS"},
                ],
            },
            {
                "root_uri": "uri:root2",
                "root": {"uri": "uri:root2", "repo_id": "test-repo", "name": "Root2", "kind": "FILE"},
                "descendants": [
                    {"uri": "uri:child2", "repo_id": "test-repo", "name": "Child2", "kind": "FUNCTION"},
                ],
            },
        ]
        
        result = kg.get_subtree_batch(["uri:root1", "uri:root2"])
        
        assert "uri:root1" in result
        assert "uri:root2" in result
        assert len(result["uri:root1"]) == 2  # root + 1 descendant
        assert len(result["uri:root2"]) == 2


# ───────────────────────── Special Query Tests ─────────────────────────

class TestSpecialQueries:
    def test_get_summary_edges(self, kg, mock_neo4j_graph):
        """Get edges between nodes with summaries."""
        mock_neo4j_graph.query.return_value = [
            {"src": "uri:a", "dst": "uri:b"},
            {"src": "uri:b", "dst": "uri:c"},
        ]
        
        edges = kg.get_summary_edges(repo_id="test-repo")
        
        assert len(edges) == 2
        assert edges[0]["src"] == "uri:a"
        assert edges[0]["dst"] == "uri:b"

    def test_get_node_display_details(self, kg, mock_neo4j_graph):
        """Get display details for multiple nodes."""
        mock_neo4j_graph.query.return_value = [
            {
                "uri": "uri:a",
                "label": "ClassA",
                "description": "Handles auth",
                "type": "CLASS",
            },
        ]
        
        details = kg.get_node_display_details(["uri:a"])
        
        assert len(details) == 1
        assert details[0]["uri"] == "uri:a"
        assert details[0]["label"] == "ClassA"

    def test_get_node_embeddings(self, kg, mock_neo4j_graph):
        """Get embeddings for multiple nodes."""
        mock_neo4j_graph.query.return_value = [
            {"emb": [0.1, 0.2, 0.3]},
            {"emb": [0.4, 0.5, 0.6]},
        ]
        
        embeddings = kg.get_node_embeddings(["uri:a", "uri:b"])
        
        assert len(embeddings) == 2
        assert embeddings[0] == [0.1, 0.2, 0.3]

    def test_get_cross_repo_candidates(self, kg, mock_neo4j_graph):
        """Get nodes marked as cross-repo candidates."""
        mock_neo4j_graph.query.return_value = [
            {"node": {
                "uri": "uri:a",
                "repo_id": "test-repo",
                "name": "A",
                "kind": "CLASS",
                "summary_is_cross_repo_candidate": "T",
            }},
        ]
        
        candidates = kg.get_cross_repo_candidates(repo_id="test-repo")
        
        assert len(candidates) == 1
        assert candidates[0].uri == "uri:a"

    def test_get_all_repo_ids(self, kg, mock_neo4j_graph):
        """Get all repository IDs for a project."""
        mock_neo4j_graph.query.return_value = [
            {"repo_id": "repo1"},
            {"repo_id": "repo2"},
        ]
        
        repo_ids = kg.get_all_repo_ids(project_id="test-project")
        
        assert len(repo_ids) == 2
        assert "repo1" in repo_ids
        assert "repo2" in repo_ids


# ───────────────────────── Deletion Tests ─────────────────────────

class TestDeletionOperations:
    def test_delete_file_and_contents(self, kg, mock_neo4j_graph):
        """Delete file node and all contained nodes."""
        kg.delete_file_and_contents("file:uri")
        
        assert mock_neo4j_graph.query.called
        cypher = mock_neo4j_graph.query.call_args[0][0]
        assert "CONTAINS" in cypher
        assert "DETACH DELETE" in cypher

    def test_delete_outgoing_relations(self, kg, mock_neo4j_graph):
        """Delete all outgoing relations from nodes."""
        kg.delete_outgoing_relations(["uri:a", "uri:b"])
        
        assert mock_neo4j_graph.query.called
        cypher = mock_neo4j_graph.query.call_args[0][0]
        assert "DELETE r" in cypher

    def test_delete_repo(self, kg, mock_neo4j_graph):
        """Delete all nodes for a repository."""
        kg.delete_repo(repo_id="test-repo", project_id="test-project")
        
        assert mock_neo4j_graph.query.called
        cypher = mock_neo4j_graph.query.call_args[0][0]
        params = mock_neo4j_graph.query.call_args[0][1]
        
        assert "DETACH DELETE" in cypher
        assert params["repo_id"] == "test-repo"
        assert params["project_id"] == "test-project"

    def test_delete_project(self, kg, mock_neo4j_graph):
        """Delete all nodes for a project."""
        kg.delete_project(project_id="test-project")
        
        assert mock_neo4j_graph.query.called
        cypher = mock_neo4j_graph.query.call_args[0][0]
        assert "DETACH DELETE" in cypher


# ───────────────────────── Repo ID Resolution Tests ─────────────────────────

class TestRepoIdResolution:
    def test_resolve_repo_id_uses_instance_repo_id_when_none(self, kg):
        """Should use instance repo_id when parameter is None."""
        resolved = kg._resolve_repo_id(None)
        assert resolved == "test-repo"

    def test_resolve_repo_id_uses_parameter_when_provided(self, kg):
        """Should use parameter repo_id when provided."""
        resolved = kg._resolve_repo_id("custom-repo")
        assert resolved == "custom-repo"

    def test_operations_respect_repo_id(self, kg, mock_neo4j_graph):
        """Operations should filter by repo_id when provided."""
        mock_neo4j_graph.query.return_value = []
        
        kg.get_all_nodes_uri(repo_id="specific-repo")
        
        cypher = mock_neo4j_graph.query.call_args[0][0]
        params = mock_neo4j_graph.query.call_args[0][1]
        
        assert "repo_id" in cypher
        assert params["repo_id"] == "specific-repo"


# ───────────────────────── Graph Building Tests ─────────────────────────

class TestGraphBuilding:
    def test_build_graph_adds_repository_node(self, kg, mock_neo4j_graph):
        """build_graph should add the repository node."""
        repo_node = Node(
            uri="repo://test",
            repo_id="test-repo",
            name="test",
            kind=NodeKind.REPOSITORY,
            file_path="",
        )
        
        kg.build_graph(repo_node)
        
        # Should have called add_node (which calls query)
        assert mock_neo4j_graph.query.called

    def test_get_graph(self, kg, mock_neo4j_graph):
        """Get full graph (nodes and relations) for a repo."""
        mock_neo4j_graph.query.return_value = [
            {
                "src": "uri:a",
                "type": "USES",
                "dst": "uri:b",
                "src_props": {"uri": "uri:a", "repo_id": "test-repo", "name": "A", "kind": "CLASS"},
                "dst_props": {"uri": "uri:b", "repo_id": "test-repo", "name": "B", "kind": "FUNCTION"},
            },
        ]
        
        nodes, relations = kg.get_graph(repo_id="test-repo")
        
        assert len(nodes) == 2  # Unique nodes
        assert len(relations) == 1
        assert relations[0].type == "USES"


# ───────────────────────── Edge Cases Tests ─────────────────────────

class TestEdgeCases:
    def test_get_related_nodes_batch_empty_list(self, kg, mock_neo4j_graph):
        """Empty URI list should return empty dict."""
        result = kg.get_related_nodes_batch([])
        assert result == {}

    def test_delete_outgoing_relations_empty_list(self, kg, mock_neo4j_graph):
        """Empty URI list should not call query."""
        kg.delete_outgoing_relations([])
        mock_neo4j_graph.query.assert_not_called()

    def test_get_node_embeddings_empty_list(self, kg, mock_neo4j_graph):
        """Empty URI list should return empty list."""
        embeddings = kg.get_node_embeddings([])
        assert embeddings == []

    def test_get_node_display_details_empty_list(self, kg, mock_neo4j_graph):
        """Empty URI list should return empty list."""
        details = kg.get_node_display_details([])
        assert details == []

    def test_delete_repo_with_empty_repo_id(self, kg, mock_neo4j_graph):
        """Should not delete when repo_id is empty."""
        kg.delete_repo(repo_id="")
        mock_neo4j_graph.query.assert_not_called()

    def test_delete_project_with_empty_project_id(self, kg, mock_neo4j_graph):
        """Should not delete when project_id is empty."""
        kg.delete_project(project_id="")
        mock_neo4j_graph.query.assert_not_called()

    def test_get_related_nodes_batch_filters_duplicates(self, kg, mock_neo4j_graph):
        """Should filter duplicate related nodes."""
        mock_neo4j_graph.query.return_value = [
            {"uri": "uri:a", "dst_props": {"uri": "uri:b", "repo_id": "test-repo", "name": "B", "kind": "CLASS"}},
            {"uri": "uri:a", "dst_props": {"uri": "uri:b", "repo_id": "test-repo", "name": "B", "kind": "CLASS"}},  # Duplicate
        ]
        
        result = kg.get_related_nodes_batch(["uri:a"])
        
        # Should only have one instance of uri:b
        assert len(result["uri:a"]) == 1

    def test_get_related_nodes_filters_self_references(self, kg, mock_neo4j_graph):
        """Should exclude self-referencing relations."""
        mock_neo4j_graph.query.return_value = [
            {"uri": "uri:a", "dst_props": {"uri": "uri:a", "repo_id": "test-repo", "name": "A", "kind": "CLASS"}},  # Self-reference
        ]
        
        result = kg.get_related_nodes_batch(["uri:a"])
        
        # Cypher query should filter self-references
        cypher = mock_neo4j_graph.query.call_args[0][0]
        assert "dst.uri <> uri" in cypher
