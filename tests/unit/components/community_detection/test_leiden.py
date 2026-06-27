"""
Unit tests for LeidenCommunityDetection.

Tests graph building, community detection, resolution tuning,
small community merging, and cluster node generation.
"""
import json
import pytest
from unittest.mock import MagicMock, patch, PropertyMock
import networkx as nx
import igraph as ig

from src.components.community_detection.leiden import LeidenCommunityDetection
from src.schemas.node import Node, NodeKind, SemanticSummary
from src.schemas.relation import Relation


# ───────────────────────── Fixtures ─────────────────────────

@pytest.fixture
def mock_config():
    """Mock configuration with mocked KG and LLM."""
    config = MagicMock()
    
    # Mock Knowledge Graph
    kg = MagicMock()
    kg.get_summary_edges.return_value = []
    kg.get_node_display_details.return_value = []
    kg.get_node_embeddings.return_value = []
    config.get_knowledge_graph.return_value = kg
    
    # Mock LLM
    llm = MagicMock()
    llm.call.return_value = '{"0": "Test summary"}'
    config.get_llm.return_value = llm
    
    # Mock repository
    config.repository = MagicMock()
    config.repository.identifier = "test-repo"
    
    return config


@pytest.fixture
def sample_nodes():
    """Create sample nodes with summaries for testing."""
    return [
        Node(
            uri="repo://test/file.py#CLASS:A",
            repo_id="test",
            name="ClassA",
            kind=NodeKind.CLASS,
            file_path="file.py",
            code_snippet="class A: pass",
            summary=SemanticSummary(
                purpose="Handles authentication",
                feature_domain="Auth",
                complexity_score=3,
                is_cross_repo_candidate="F",
            ),
        ),
        Node(
            uri="repo://test/file.py#CLASS:B",
            repo_id="test",
            name="ClassB",
            kind=NodeKind.CLASS,
            file_path="file.py",
            code_snippet="class B: pass",
            summary=SemanticSummary(
                purpose="Manages user sessions",
                feature_domain="Auth",
                complexity_score=2,
                is_cross_repo_candidate="F",
            ),
        ),
        Node(
            uri="repo://test/file.py#CLASS:C",
            repo_id="test",
            name="ClassC",
            kind=NodeKind.CLASS,
            file_path="file.py",
            code_snippet="class C: pass",
            summary=SemanticSummary(
                purpose="Processes payments",
                feature_domain="Payment",
                complexity_score=4,
                is_cross_repo_candidate="T",
            ),
        ),
    ]


@pytest.fixture
def sample_relations(sample_nodes):
    """Create sample relations between nodes."""
    return [
        Relation(src=sample_nodes[0].uri, dst=sample_nodes[1].uri, type="USES"),
        Relation(src=sample_nodes[1].uri, dst=sample_nodes[2].uri, type="USES"),
    ]


# ───────────────────────── Initialization Tests ─────────────────────────

class TestInitialization:
    def test_init_with_config_only(self, mock_config):
        """Initialize with config only, graph should be empty."""
        detector = LeidenCommunityDetection(config=mock_config)
        
        assert detector.config == mock_config
        assert detector.graph.number_of_nodes() == 0
        assert detector.graph.number_of_edges() == 0
        assert detector.communities == {}
        assert detector.repo_id == "test-repo"

    def test_init_with_nodes_and_relations(self, mock_config, sample_nodes, sample_relations):
        """Initialize with nodes and relations builds graph in memory."""
        detector = LeidenCommunityDetection(
            config=mock_config,
            nodes=sample_nodes,
            relations=sample_relations,
        )
        
        assert detector.graph.number_of_nodes() == 3
        assert detector.graph.number_of_edges() == 2
        assert len(detector._node_cache) == 3

    def test_init_ignores_nodes_without_summary(self, mock_config):
        """Nodes without summary should be excluded from graph."""
        nodes = [
            Node(
                uri="repo://test/file.py#CLASS:A",
                repo_id="test",
                name="ClassA",
                kind=NodeKind.CLASS,
                file_path="file.py",
                code_snippet="class A: pass",
                summary=SemanticSummary(
                    purpose="Has summary",
                    feature_domain="Test",
                    complexity_score=1,
                    is_cross_repo_candidate="F",
                ),
            ),
            Node(
                uri="repo://test/file.py#CLASS:B",
                repo_id="test",
                name="ClassB",
                kind=NodeKind.CLASS,
                file_path="file.py",
                code_snippet="class B: pass",
                summary=None,  # No summary
            ),
        ]
        
        # Need at least one relation for graph to be built
        relations = [
            Relation(
                src=nodes[0].uri,
                dst=nodes[0].uri,  # Self-relation just to trigger graph building
                type="TEST",
            )
        ]
        
        detector = LeidenCommunityDetection(
            config=mock_config,
            nodes=nodes,
            relations=relations,
        )
        
        # Check that only nodes with summary are in the cache
        assert len(detector._node_cache) == 1
        assert nodes[0].uri in detector._node_cache
        # Also verify the graph has the node
        assert detector.graph.number_of_nodes() == 1


# ───────────────────────── Graph Loading Tests ─────────────────────────

class TestLoadGraph:
    def test_load_graph_from_kg(self, mock_config):
        """Load graph from knowledge graph store."""
        mock_config.get_knowledge_graph().get_summary_edges.return_value = [
            {"src": "uri:a", "dst": "uri:b"},
            {"src": "uri:b", "dst": "uri:c"},
        ]
        
        detector = LeidenCommunityDetection(config=mock_config)
        detector.load_graph()
        
        assert detector.graph.number_of_nodes() == 3
        assert detector.graph.number_of_edges() == 2
        mock_config.get_knowledge_graph().get_summary_edges.assert_called_once()

    def test_load_graph_empty_kg(self, mock_config):
        """Load graph when KG is empty."""
        mock_config.get_knowledge_graph().get_summary_edges.return_value = []
        
        detector = LeidenCommunityDetection(config=mock_config)
        detector.load_graph()
        
        assert detector.graph.number_of_nodes() == 0
        assert detector.graph.number_of_edges() == 0


# ───────────────────────── NetworkX to igraph Conversion Tests ─────────────────────────

class TestNxToIgraph:
    def test_converts_simple_graph(self, mock_config):
        """Convert a simple NetworkX graph to igraph."""
        detector = LeidenCommunityDetection(config=mock_config)
        
        nx_graph = nx.Graph()
        nx_graph.add_edge("a", "b")
        nx_graph.add_edge("b", "c")
        
        ig_graph, node_list = detector._nx_to_igraph(nx_graph)
        
        assert len(node_list) == 3
        assert ig_graph.vcount() == 3
        assert ig_graph.ecount() == 2
        assert not ig_graph.is_directed()

    def test_preserves_node_ordering(self, mock_config):
        """Node list should maintain consistent ordering."""
        detector = LeidenCommunityDetection(config=mock_config)
        
        nx_graph = nx.Graph()
        nodes = ["uri:1", "uri:2", "uri:3"]
        for i in range(len(nodes) - 1):
            nx_graph.add_edge(nodes[i], nodes[i + 1])
        
        _, node_list = detector._nx_to_igraph(nx_graph)
        
        assert len(node_list) == 3
        assert set(node_list) == set(nodes)

    def test_converts_empty_graph(self, mock_config):
        """Handle empty graph conversion."""
        detector = LeidenCommunityDetection(config=mock_config)
        
        nx_graph = nx.Graph()
        ig_graph, node_list = detector._nx_to_igraph(nx_graph)
        
        assert len(node_list) == 0
        assert ig_graph.vcount() == 0
        assert ig_graph.ecount() == 0


# ───────────────────────── Detection Tests ─────────────────────────

class TestDetect:
    def test_detect_empty_graph_returns_empty(self, mock_config):
        """Detect on empty graph should return empty dict."""
        detector = LeidenCommunityDetection(config=mock_config)
        
        communities = detector.detect()
        
        assert communities == {}

    @patch('src.components.community_detection.leiden.leidenalg.find_partition')
    def test_detect_with_graph(self, mock_partition, mock_config, sample_nodes, sample_relations):
        """Detect communities on a built graph."""
        # Mock partition result
        mock_partition_obj = MagicMock()
        mock_partition_obj.membership = [0, 0, 1]
        mock_partition_obj.modularity = 0.5
        mock_partition.return_value = mock_partition_obj
        
        detector = LeidenCommunityDetection(
            config=mock_config,
            nodes=sample_nodes,
            relations=sample_relations,
        )
        
        communities = detector.detect()
        
        assert len(communities) == 3
        assert mock_partition.called
        # Check that community IDs are assigned
        assert all(isinstance(v, int) for v in communities.values())

    @patch('src.components.community_detection.leiden.leidenalg.find_partition')
    def test_detect_calls_find_optimal_resolution(self, mock_partition, mock_config, sample_nodes, sample_relations):
        """Detect should find optimal resolution before partitioning."""
        mock_partition_obj = MagicMock()
        mock_partition_obj.membership = [0, 0, 0]
        mock_partition_obj.modularity = 0.5
        type(mock_partition_obj).modularity = PropertyMock(return_value=0.5)
        mock_partition.return_value = mock_partition_obj
        
        detector = LeidenCommunityDetection(
            config=mock_config,
            nodes=sample_nodes,
            relations=sample_relations,  # Need relations to create edges
        )
        
        with patch.object(detector, '_find_optimal_resolution', return_value=1.5) as mock_optimize:
            detector.detect()
            mock_optimize.assert_called_once()
            assert detector.resolution == 1.5


# ───────────────────────── Resolution Optimization Tests ─────────────────────────

class TestFindOptimalResolution:
    @patch('src.components.community_detection.leiden.leidenalg.find_partition')
    def test_sweeps_resolution_range(self, mock_partition, mock_config, sample_nodes, sample_relations):
        """Should test multiple resolution values."""
        mock_partition_obj = MagicMock()
        mock_partition_obj.membership = [0, 0, 1]
        type(mock_partition_obj).modularity = PropertyMock(return_value=0.5)
        mock_partition.return_value = mock_partition_obj
        
        detector = LeidenCommunityDetection(
            config=mock_config,
            nodes=sample_nodes,
            relations=sample_relations,
        )
        
        optimal_res = detector._find_optimal_resolution(min_res=0.5, max_res=2.0, steps=5)
        
        assert 0.5 <= optimal_res <= 2.0
        # Should have called find_partition multiple times
        assert mock_partition.call_count == 6  # steps + 1

    @patch('src.components.community_detection.leiden.leidenalg.find_partition')
    def test_returns_best_scoring_resolution(self, mock_partition, mock_config, sample_nodes, sample_relations):
        """Should return resolution with best balance score."""
        # Simulate different modularity scores for different resolutions
        mock_results = []
        for _ in range(6):
            mock_obj = MagicMock()
            mock_obj.membership = [0, 0, 1]
            type(mock_obj).modularity = PropertyMock(return_value=0.5)
            mock_results.append(mock_obj)
        
        mock_partition.side_effect = mock_results
        
        detector = LeidenCommunityDetection(
            config=mock_config,
            nodes=sample_nodes,
            relations=sample_relations,
        )
        
        optimal_res = detector._find_optimal_resolution(steps=5)
        
        assert isinstance(optimal_res, float)
        assert optimal_res > 0


# ───────────────────────── Small Community Merging Tests ─────────────────────────

class TestMergeSmallCommunities:
    def test_merges_small_communities_into_large_ones(self, mock_config):
        """Small communities should be merged into neighboring large ones."""
        detector = LeidenCommunityDetection(config=mock_config)
        detector.min_community_size = 3
        
        # Build test graph: large community (0) and small community (1)
        detector.graph.add_edges_from([
            ("a", "b"), ("b", "c"), ("c", "a"),  # Large triangle
            ("c", "d"),  # Connection to small community
        ])
        
        # Initial partition: a,b,c in community 0; d in community 1
        detector.communities = {
            "a": 0, "b": 0, "c": 0,  # Large community
            "d": 1,  # Small community (size=1 < min_size=3)
        }
        
        detector._merge_small_communities()
        
        # d should now be merged into community 0
        assert detector.communities["d"] == 0

    def test_no_merge_when_all_communities_large(self, mock_config):
        """No merging when all communities meet minimum size."""
        detector = LeidenCommunityDetection(config=mock_config)
        detector.min_community_size = 2
        
        detector.graph.add_edges_from([("a", "b"), ("c", "d")])
        detector.communities = {"a": 0, "b": 0, "c": 1, "d": 1}
        
        original_communities = detector.communities.copy()
        detector._merge_small_communities()
        
        assert detector.communities == original_communities

    def test_merges_to_largest_when_no_neighbors(self, mock_config):
        """Isolated small community merges to largest community."""
        detector = LeidenCommunityDetection(config=mock_config)
        detector.min_community_size = 3
        
        detector.graph.add_edges_from([
            ("a", "b"), ("b", "c"), ("c", "a"),  # Large community 0
            ("d", "e"), ("e", "f"), ("f", "d"),  # Large community 1
            # "g" is isolated
        ])
        detector.graph.add_node("g")
        
        detector.communities = {
            "a": 0, "b": 0, "c": 0,  # Size 3
            "d": 1, "e": 1, "f": 1,  # Size 3
            "g": 2,  # Size 1 (isolated)
        }
        
        detector._merge_small_communities()
        
        # g should be merged into one of the large communities
        assert detector.communities["g"] in [0, 1]


# ───────────────────────── Build Community Nodes Tests ─────────────────────────

class TestBuildCommunityNodes:
    def test_raises_error_when_detect_not_called(self, mock_config):
        """Should raise error if detect() hasn't been called."""
        detector = LeidenCommunityDetection(config=mock_config)
        
        with pytest.raises(ValueError, match="Run detect\\(\\) first"):
            detector.build_community_nodes()

    @patch('src.components.community_detection.leiden.leidenalg.find_partition')
    def test_creates_cluster_nodes_and_relations(self, mock_partition, mock_config, sample_nodes, sample_relations):
        """Should create cluster nodes and BELONGS_TO relations."""
        mock_partition_obj = MagicMock()
        mock_partition_obj.membership = [0, 0, 1]
        mock_partition_obj.modularity = 0.5
        mock_partition.return_value = mock_partition_obj
        
        detector = LeidenCommunityDetection(
            config=mock_config,
            nodes=sample_nodes,
            relations=sample_relations,
        )
        detector.detect()
        
        # Mock LLM response
        mock_config.get_llm().call.return_value = json.dumps({
            "0": "Authentication cluster",
            "1": "Payment cluster",
        })
        
        nodes, relations = detector.build_community_nodes(top_k=5)
        
        # Should create cluster nodes
        assert len(nodes) >= 1
        assert all(n.kind == NodeKind.CLUSTER for n in nodes)
        assert all(n.name.startswith("Cluster_") for n in nodes)
        
        # Should create BELONGS_TO relations
        assert len(relations) == 3  # One for each original node
        assert all(r.type == "BELONGS_TO" for r in relations)

    @patch('src.components.community_detection.leiden.leidenalg.find_partition')
    def test_cluster_metadata_contains_size_and_algorithm(self, mock_partition, mock_config, sample_nodes, sample_relations):
        """Cluster nodes should have metadata with size and algorithm."""
        mock_partition_obj = MagicMock()
        mock_partition_obj.membership = [0, 0, 1]
        mock_partition_obj.modularity = 0.5
        mock_partition.return_value = mock_partition_obj
        
        detector = LeidenCommunityDetection(
            config=mock_config,
            nodes=sample_nodes,
            relations=sample_relations,
        )
        detector.detect()
        
        mock_config.get_llm().call.return_value = json.dumps({
            "0": "Test cluster",
            "1": "Another cluster",
        })
        
        nodes, _ = detector.build_community_nodes()
        
        for node in nodes:
            assert "size" in node.metadata
            assert "algorithm" in node.metadata
            assert node.metadata["algorithm"] == "leiden"
            assert node.metadata["size"] > 0


# ───────────────────────── Context Building Tests ─────────────────────────

class TestBuildContext:
    def test_build_context_for_community(self, mock_config, sample_nodes, sample_relations):
        """Build context string from community members."""
        detector = LeidenCommunityDetection(
            config=mock_config,
            nodes=sample_nodes,
            relations=sample_relations,
        )
        
        member_uris = [sample_nodes[0].uri, sample_nodes[1].uri]
        context = detector._build_context(member_uris, top_k=5)
        
        assert isinstance(context, str)
        assert len(context) > 0

    def test_build_context_empty_community(self, mock_config):
        """Empty community returns simple message."""
        detector = LeidenCommunityDetection(config=mock_config)
        
        context = detector._build_context([], top_k=5)
        
        assert context == "Empty community."

    def test_build_context_uses_pagerank_for_sorting(self, mock_config, sample_nodes, sample_relations):
        """Should use PageRank to select top nodes."""
        detector = LeidenCommunityDetection(
            config=mock_config,
            nodes=sample_nodes,
            relations=sample_relations,
        )
        
        member_uris = [n.uri for n in sample_nodes]
        
        with patch('networkx.pagerank') as mock_pagerank:
            mock_pagerank.return_value = {
                sample_nodes[0].uri: 0.5,
                sample_nodes[1].uri: 0.3,
                sample_nodes[2].uri: 0.2,
            }
            
            context = detector._build_context(member_uris, top_k=2)
            
            mock_pagerank.assert_called_once()
            # Context should include the top-ranked nodes
            assert len(context) > 0


# ───────────────────────── Batch LLM Tests ─────────────────────────

class TestBatchGenerateSummaries:
    def test_generates_summaries_for_communities(self, mock_config):
        """Should generate summaries for all communities."""
        detector = LeidenCommunityDetection(config=mock_config)
        detector.batch_size = 2
        
        context_map = {
            0: "Community 0 context",
            1: "Community 1 context",
            2: "Community 2 context",
        }
        
        mock_config.get_llm().call.return_value = json.dumps({
            "0": "Summary 0",
            "1": "Summary 1",
            "2": "Summary 2",
        })
        
        summaries = detector._batch_generate_summaries(context_map)
        
        assert len(summaries) == 3
        assert summaries[0] == "Summary 0"
        assert summaries[1] == "Summary 1"
        assert summaries[2] == "Summary 2"

    def test_handles_llm_failure_gracefully(self, mock_config):
        """Should handle LLM failures and provide default summaries."""
        detector = LeidenCommunityDetection(config=mock_config)
        
        context_map = {0: "Community 0 context"}
        
        mock_config.get_llm().call.side_effect = Exception("LLM error")
        
        summaries = detector._batch_generate_summaries(context_map)
        
        # Should have a default empty summary
        assert 0 in summaries
        assert summaries[0] == ""

    def test_batches_large_community_sets(self, mock_config):
        """Should split large sets into batches."""
        detector = LeidenCommunityDetection(config=mock_config)
        detector.batch_size = 3
        
        # 7 communities should result in 3 batches (3+3+1)
        context_map = {i: f"Community {i}" for i in range(7)}
        
        mock_config.get_llm().call.return_value = json.dumps({
            str(i): f"Summary {i}" for i in range(7)
        })
        
        summaries = detector._batch_generate_summaries(context_map)
        
        assert len(summaries) == 7
        # LLM should be called 3 times (for 3 batches)
        assert mock_config.get_llm().call.call_count == 3


# ───────────────────────── Helper Method Tests ─────────────────────────

class TestHelperMethods:
    def test_make_uri(self, mock_config):
        """Test URI generation for cluster nodes."""
        detector = LeidenCommunityDetection(config=mock_config)
        
        uri = detector._make_uri(5)
        
        assert uri == "repo://test-repo#LEIDEN_CLUSTER:5"
        assert "LEIDEN_CLUSTER" in uri

    def test_parse_response_json(self, mock_config):
        """Test JSON response parsing."""
        detector = LeidenCommunityDetection(config=mock_config)
        
        raw_json = '{"0": "summary 0", "1": "summary 1"}'
        parsed = detector._parse_response(raw_json)
        
        assert parsed == {"0": "summary 0", "1": "summary 1"}

    def test_parse_response_markdown_wrapped(self, mock_config):
        """Test parsing JSON wrapped in markdown code blocks."""
        detector = LeidenCommunityDetection(config=mock_config)
        
        raw_markdown = '```json\n{"0": "summary"}\n```'
        parsed = detector._parse_response(raw_markdown)
        
        assert parsed == {"0": "summary"}

    def test_fetch_node_details_uses_cache(self, mock_config, sample_nodes, sample_relations):
        """Should use in-memory cache when available."""
        detector = LeidenCommunityDetection(
            config=mock_config,
            nodes=sample_nodes,
            relations=sample_relations,  # Need relations to populate cache properly
        )
        
        uris = [sample_nodes[0].uri, sample_nodes[1].uri]
        details = detector._fetch_node_details(uris)
        
        assert len(details) >= 1  # At least some nodes should be in cache
        assert all("uri" in d for d in details)
        # Should not call KG when cache is available
        mock_config.get_knowledge_graph().get_node_display_details.assert_not_called()

    def test_fetch_node_details_falls_back_to_kg(self, mock_config):
        """Should query KG when cache is empty."""
        detector = LeidenCommunityDetection(config=mock_config)
        detector._node_cache = {}  # Empty cache
        
        mock_config.get_knowledge_graph().get_node_display_details.return_value = [
            {"uri": "test:uri", "label": "Test", "description": "Desc", "type": "CLASS"}
        ]
        
        details = detector._fetch_node_details(["test:uri"])
        
        assert len(details) == 1
        mock_config.get_knowledge_graph().get_node_display_details.assert_called_once()

    def test_compute_centroid_averages_embeddings(self, mock_config):
        """Centroid should be average of member embeddings."""
        detector = LeidenCommunityDetection(config=mock_config)
        
        mock_config.get_knowledge_graph().get_node_embeddings.return_value = [
            [1.0, 2.0, 3.0],
            [3.0, 4.0, 5.0],
        ]
        
        centroid = detector._compute_centroid(["uri:a", "uri:b"])
        
        assert centroid == [2.0, 3.0, 4.0]

    def test_compute_centroid_handles_no_embeddings(self, mock_config):
        """Should return None when no embeddings available."""
        detector = LeidenCommunityDetection(config=mock_config)
        
        mock_config.get_knowledge_graph().get_node_embeddings.return_value = []
        
        centroid = detector._compute_centroid(["uri:a"])
        
        assert centroid is None
