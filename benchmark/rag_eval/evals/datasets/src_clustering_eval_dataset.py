"""
Clustering Algorithm Evaluation Dataset — Self-Indexed Source Repository
=========================================================================
10 queries designed to evaluate and compare three clustering algorithms
against the indexing pipeline's own source code (repo_id: AbanobEssam19/test).

Each sample is chosen to exercise a distinct feature cluster so that
recall/precision differences between algorithms are clearly visible.

Coverage map (question → primary cluster(s)):
  Q1  → Cluster_5 + Cluster_6  (clustering strategy + HDBSCAN/UMAP implementation)
  Q2  → Cluster_25 + Cluster_26 + Cluster_27 + Cluster_28 (multi-language AST parsing engine)
  Q3  → Cluster_22 (smart-batch LLM semantic summarisation)
  Q4  → Cluster_30 (pipeline orchestration)
  Q5  → Cluster_19 + Cluster_20 (GraphSAGE model + embedding enhancer pipeline)
  Q6  → Cluster_2 + Cluster_3  (benchmarking framework + observability)
  Q7  → Cluster_13 (RabbitMQ messaging & worker)
  Q8  → Cluster_7  (Louvain community detection)
  Q9  → Cluster_0 + Cluster_1 + Cluster_29 + Cluster_31 (KG interface + Neo4j implementation)
  Q10 → Cluster_17 + Cluster_21 + Cluster_23 + Cluster_24 (protobuf ↔ domain-object mappers)
"""

data_samples = [

    # ── Q1 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the system decide between full reclustering and "
            "incremental cluster assignment for new nodes?"
        ),
        "ground_truth_uris": [
            # ClusteringStrategy — decision logic
            "repo://AbanobEssam19/test/src/components/clustering/strategy.py#FILE:strategy.py",
            "repo://AbanobEssam19/test/src/components/clustering/strategy.py#CLASS:ClusteringStrategy",
            "repo://AbanobEssam19/test/src/components/clustering/strategy.py#FUNCTION:ClusteringStrategy.should_recluster",
            "repo://AbanobEssam19/test/src/components/clustering/strategy.py#FUNCTION:ClusteringStrategy.process_clustering",
            "repo://AbanobEssam19/test/src/components/clustering/strategy.py#FUNCTION:ClusteringStrategy._full_recluster",
            "repo://AbanobEssam19/test/src/components/clustering/strategy.py#FUNCTION:ClusteringStrategy._incremental_assign",
            "repo://AbanobEssam19/test/src/components/clustering/strategy.py#FUNCTION:ClusteringStrategy._get_repository_stats",
            # ClusterGenerator — HDBSCAN / UMAP implementation
            "repo://AbanobEssam19/test/src/components/clustering/algo.py#FILE:algo.py",
            "repo://AbanobEssam19/test/src/components/clustering/algo.py#CLASS:ClusterGenerator",
            "repo://AbanobEssam19/test/src/components/clustering/algo.py#FUNCTION:ClusterGenerator.cluster_nodes",
            # ClusterAssigner — incremental path
            "repo://AbanobEssam19/test/src/components/clustering/assigner.py#FILE:assigner.py",
            "repo://AbanobEssam19/test/src/components/clustering/assigner.py#CLASS:ClusterAssigner",
            "repo://AbanobEssam19/test/src/components/clustering/assigner.py#FUNCTION:ClusterAssigner.assign_nodes_to_clusters",
            "repo://AbanobEssam19/test/src/components/clustering/assigner.py#FUNCTION:ClusterAssigner._find_nearest_cluster",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:5",
            "repo://AbanobEssam19/test#CLUSTER:6",
        ],
        "grading_notes": (
            "ClusteringStrategy.should_recluster() inspects repository statistics "
            "(ratio of new/changed nodes) to choose between _full_recluster() — which "
            "runs HDBSCAN+UMAP via ClusterGenerator — and _incremental_assign() — which "
            "uses ClusterAssigner to cosine-match new nodes to the nearest existing "
            "cluster centroid."
        ),
    },

    # ── Q2 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the Python source-code parser discover classes, functions, "
            "and their relationships using AST traversal?"
        ),
        "ground_truth_uris": [
            # Python-specific parser
            "repo://AbanobEssam19/test/src/components/parser/languages/python.py#FILE:python.py",
            "repo://AbanobEssam19/test/src/components/parser/languages/python.py#CLASS:PythonParser",
            "repo://AbanobEssam19/test/src/components/parser/languages/python.py#FUNCTION:PythonParser.parse",
            "repo://AbanobEssam19/test/src/components/parser/languages/python.py#FUNCTION:PythonParser.discover_nodes",
            "repo://AbanobEssam19/test/src/components/parser/languages/python.py#FUNCTION:PythonParser._extract_logic_relations",
            "repo://AbanobEssam19/test/src/components/parser/languages/python.py#FUNCTION:PythonParser._check_is_endpoint",
            # Base parser that defines the stable-URI contract
            "repo://AbanobEssam19/test/src/components/parser/base.py#FILE:base.py",
            "repo://AbanobEssam19/test/src/components/parser/base.py#CLASS:ParserBase",
            "repo://AbanobEssam19/test/src/components/parser/base.py#CLASS:ParserResult",
            "repo://AbanobEssam19/test/src/components/parser/base.py#FUNCTION:ParserBase._make_stable_uri",
            # Factory that selects the right parser
            "repo://AbanobEssam19/test/src/components/parser/factory.py#FILE:factory.py",
            "repo://AbanobEssam19/test/src/components/parser/factory.py#FUNCTION:get_parser_for_language",
            # Linker that resolves cross-file relationships
            "repo://AbanobEssam19/test/src/components/parser/linker.py#FILE:linker.py",
            "repo://AbanobEssam19/test/src/components/parser/linker.py#CLASS:Linker",
            "repo://AbanobEssam19/test/src/components/parser/linker.py#FUNCTION:Linker.link",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:25",
            "repo://AbanobEssam19/test#CLUSTER:26",
            "repo://AbanobEssam19/test#CLUSTER:27",
            "repo://AbanobEssam19/test#CLUSTER:28",
        ],
        "grading_notes": (
            "PythonParser walks the AST to collect CLASS and FUNCTION nodes, emitting "
            "stable URIs via ParserBase._make_stable_uri(). It detects inheritance, "
            "imports, and call relationships through _extract_logic_relations(). "
            "get_parser_for_language() selects the right implementation; Linker.link() "
            "resolves unclear cross-file references afterwards."
        ),
    },

    # ── Q3 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the smart-batch semantic engine group related nodes together "
            "to minimise LLM API calls when generating code summaries?"
        ),
        "ground_truth_uris": [
            # Smart-batch engine — primary
            "repo://AbanobEssam19/test/src/components/semantic_engine/smart_batch_generator.py#FILE:smart_batch_generator.py",
            "repo://AbanobEssam19/test/src/components/semantic_engine/smart_batch_generator.py#CLASS:SmartBatchSemanticEngine",
            "repo://AbanobEssam19/test/src/components/semantic_engine/smart_batch_generator.py#FUNCTION:SmartBatchSemanticEngine.generate_semantics",
            "repo://AbanobEssam19/test/src/components/semantic_engine/smart_batch_generator.py#FUNCTION:SmartBatchSemanticEngine.generate_batch",
            "repo://AbanobEssam19/test/src/components/semantic_engine/smart_batch_generator.py#FUNCTION:SmartBatchSemanticEngine._build_batches",
            "repo://AbanobEssam19/test/src/components/semantic_engine/smart_batch_generator.py#FUNCTION:SmartBatchSemanticEngine._build_adjacency",
            "repo://AbanobEssam19/test/src/components/semantic_engine/smart_batch_generator.py#FUNCTION:SmartBatchSemanticEngine.select_seed",
            "repo://AbanobEssam19/test/src/components/semantic_engine/smart_batch_generator.py#FUNCTION:SmartBatchSemanticEngine.try_add",
            # Standard batch engine — comparison baseline
            "repo://AbanobEssam19/test/src/components/semantic_engine/batch_generator.py#FILE:batch_generator.py",
            "repo://AbanobEssam19/test/src/components/semantic_engine/batch_generator.py#CLASS:BatchSemanticEngine",
            "repo://AbanobEssam19/test/src/components/semantic_engine/batch_generator.py#FUNCTION:BatchSemanticEngine.generate_batch",
            # Single-node engine
            "repo://AbanobEssam19/test/src/components/semantic_engine/generator.py#FILE:generator.py",
            "repo://AbanobEssam19/test/src/components/semantic_engine/generator.py#CLASS:SemanticEngine",
            "repo://AbanobEssam19/test/src/components/semantic_engine/generator.py#FUNCTION:SemanticEngine.generate",
            "repo://AbanobEssam19/test/src/components/semantic_engine/generator.py#FUNCTION:SemanticEngine._extract_json",
            # Cluster node
            "repo://AbanobEssam19/test#CLUSTER:22",
        ],
        "grading_notes": (
            "SmartBatchSemanticEngine builds an adjacency graph from parsed relationships "
            "and uses a BFS/greedy strategy (select_seed + try_add) to form token-budget-aware "
            "batches of related nodes. generate_batch() sends a single LLM prompt per batch "
            "and parses structured JSON responses. BatchSemanticEngine is the simpler file-grouped "
            "baseline. SemanticEngine handles single-node summarisation."
        ),
    },

    # ── Q4 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the pipeline orchestrator coordinate all stages — "
            "file parsing, embedding, semantic summarisation, and knowledge "
            "graph storage — for a full indexing run?"
        ),
        "ground_truth_uris": [
            # Orchestrator — central controller
            "repo://AbanobEssam19/test/src/pipeline/orchestrator.py#FILE:orchestrator.py",
            "repo://AbanobEssam19/test/src/pipeline/orchestrator.py#CLASS:Orchestrator",
            "repo://AbanobEssam19/test/src/pipeline/orchestrator.py#FUNCTION:Orchestrator.run",
            "repo://AbanobEssam19/test/src/pipeline/orchestrator.py#FUNCTION:Orchestrator.parsing_code_files",
            "repo://AbanobEssam19/test/src/pipeline/orchestrator.py#FUNCTION:Orchestrator.semantic_generation",
            "repo://AbanobEssam19/test/src/pipeline/orchestrator.py#FUNCTION:Orchestrator.embedding_generation",
            "repo://AbanobEssam19/test/src/pipeline/orchestrator.py#FUNCTION:Orchestrator.kg_write",
            "repo://AbanobEssam19/test/src/pipeline/orchestrator.py#FUNCTION:Orchestrator.generate_clusters",
            "repo://AbanobEssam19/test/src/pipeline/orchestrator.py#FUNCTION:Orchestrator.generate_communities",
            "repo://AbanobEssam19/test/src/pipeline/orchestrator.py#FUNCTION:Orchestrator.check_files",
            "repo://AbanobEssam19/test/src/pipeline/orchestrator.py#FUNCTION:Orchestrator.seprate_files",
            # Pipeline context shared across stages
            "repo://AbanobEssam19/test/src/pipeline/context.py#FILE:context.py",
            # Cluster node
            "repo://AbanobEssam19/test#CLUSTER:30",
        ],
        "grading_notes": (
            "Orchestrator.run() drives the full pipeline: check_files splits changed/new/deleted "
            "files → parsing_code_files extracts nodes → semantic_generation calls the LLM "
            "for summaries → embedding_generation creates text/code vectors → kg_write persists "
            "everything → generate_clusters triggers HDBSCAN clustering → generate_communities "
            "runs Louvain. PipelineContext carries shared state between stages."
        ),
    },

    # ── Q5 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the standalone GraphSAGE embedding enhancer incorporate "
            "graph-neighbourhood structure into node embeddings outside the database?"
        ),
        "ground_truth_uris": [
            # Standalone GraphSAGE (PyTorch, runs outside Neo4j)
            "repo://AbanobEssam19/test/src/components/embedding_enhancer/graphsage.py#FILE:graphsage.py",
            "repo://AbanobEssam19/test/src/components/embedding_enhancer/graphsage.py#CLASS:GraphEmbeddingEnhancer",
            "repo://AbanobEssam19/test/src/components/embedding_enhancer/graphsage.py#CLASS:GraphSAGEModel",
            "repo://AbanobEssam19/test/src/components/embedding_enhancer/graphsage.py#FUNCTION:GraphEmbeddingEnhancer.enhance",
            "repo://AbanobEssam19/test/src/components/embedding_enhancer/graphsage.py#FUNCTION:GraphEmbeddingEnhancer._fetch_graph",
            "repo://AbanobEssam19/test/src/components/embedding_enhancer/graphsage.py#FUNCTION:GraphEmbeddingEnhancer._train_and_infer",
            "repo://AbanobEssam19/test/src/components/embedding_enhancer/graphsage.py#FUNCTION:GraphEmbeddingEnhancer._write_embeddings",
            "repo://AbanobEssam19/test/src/components/embedding_enhancer/graphsage.py#FUNCTION:GraphEmbeddingEnhancer._ensure_vector_index",
            "repo://AbanobEssam19/test/src/components/embedding_enhancer/graphsage.py#FUNCTION:GraphSAGEModel.forward",
            "repo://AbanobEssam19/test/src/components/embedding_enhancer/graphsage.py#FUNCTION:unsupervised_loss",
            # Neo4j-GDS variant — closely related alternative
            "repo://AbanobEssam19/test/src/components/embedding_enhancer/graphsage_neo4j.py#FILE:graphsage_neo4j.py",
            "repo://AbanobEssam19/test/src/components/embedding_enhancer/graphsage_neo4j.py#CLASS:GraphEmbeddingEnhancer",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:19",
            "repo://AbanobEssam19/test#CLUSTER:20",
        ],
        "grading_notes": (
            "GraphEmbeddingEnhancer.enhance() fetches the full node+edge graph from Neo4j, "
            "builds a PyG Data object, trains GraphSAGEModel with unsupervised_loss "
            "(pos/neg sampling), then writes the graph-aware embeddings back via "
            "_write_embeddings(). The Neo4j-GDS variant (graphsage_neo4j.py) instead "
            "projects the graph into GDS memory and trains inside the database."
        ),
    },

    # ── Q6 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the system benchmark and compare the performance of different "
            "clustering strategies and semantic engine implementations?"
        ),
        "ground_truth_uris": [
            # ApproachBenchmark — comparison runner
            "repo://AbanobEssam19/test/src/benchmarks/compare_approaches.py#FILE:compare_approaches.py",
            "repo://AbanobEssam19/test/src/benchmarks/compare_approaches.py#CLASS:ApproachBenchmark",
            "repo://AbanobEssam19/test/src/benchmarks/compare_approaches.py#FUNCTION:ApproachBenchmark.compare_clustering",
            "repo://AbanobEssam19/test/src/benchmarks/compare_approaches.py#FUNCTION:ApproachBenchmark.compare_semantic_engines",
            "repo://AbanobEssam19/test/src/benchmarks/compare_approaches.py#FUNCTION:ApproachBenchmark.run_all_benchmarks",
            # BenchmarkCollector + decorator — OpenTelemetry instrumentation
            "repo://AbanobEssam19/test/src/core/observability.py#FILE:observability.py",
            "repo://AbanobEssam19/test/src/core/observability.py#CLASS:BenchmarkCollector",
            "repo://AbanobEssam19/test/src/core/observability.py#FUNCTION:BenchmarkCollector.record",
            "repo://AbanobEssam19/test/src/core/observability.py#FUNCTION:BenchmarkCollector.get_stats",
            "repo://AbanobEssam19/test/src/core/observability.py#FUNCTION:BenchmarkCollector.export_results",
            "repo://AbanobEssam19/test/src/core/observability.py#FUNCTION:benchmark",
            # Benchmark node runner
            "repo://AbanobEssam19/test/src/benchmark_runner.py#FILE:benchmark_runner.py",
            "repo://AbanobEssam19/test/src/benchmark_runner.py#FUNCTION:create_test_nodes",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:2",
            "repo://AbanobEssam19/test#CLUSTER:3",
        ],
        "grading_notes": (
            "ApproachBenchmark.compare_clustering() and compare_semantic_engines() run each "
            "implementation against the same set of test nodes (created by benchmark_runner) "
            "and collect timing/quality metrics. The @benchmark decorator from observability.py "
            "instruments functions with OpenTelemetry spans and feeds BenchmarkCollector which "
            "accumulates stats and exports results as JSON."
        ),
    },

    # ── Q7 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the system consume indexing tasks from RabbitMQ, process them "
            "through the pipeline, and publish the results back to the generation queue?"
        ),
        "ground_truth_uris": [
            # RabbitMQ service — message bus
            "repo://AbanobEssam19/test/src/services/messageQueue/rabbitmq/service.py#FILE:service.py",
            "repo://AbanobEssam19/test/src/services/messageQueue/rabbitmq/service.py#CLASS:RabbitMQService",
            "repo://AbanobEssam19/test/src/services/messageQueue/rabbitmq/service.py#FUNCTION:RabbitMQService.start_consuming",
            "repo://AbanobEssam19/test/src/services/messageQueue/rabbitmq/service.py#FUNCTION:RabbitMQService._handle_message",
            "repo://AbanobEssam19/test/src/services/messageQueue/rabbitmq/service.py#FUNCTION:RabbitMQService._parse_task_wrapper",
            "repo://AbanobEssam19/test/src/services/messageQueue/rabbitmq/service.py#FUNCTION:RabbitMQService.publish_task_result",
            "repo://AbanobEssam19/test/src/services/messageQueue/rabbitmq/service.py#FUNCTION:RabbitMQService._ensure_connected",
            "repo://AbanobEssam19/test/src/services/messageQueue/rabbitmq/service.py#FUNCTION:RabbitMQService.connect",
            "repo://AbanobEssam19/test/src/services/messageQueue/rabbitmq/service.py#CLASS:MessageContext",
            # Worker — application entry point
            "repo://AbanobEssam19/test/src/worker.py#FILE:worker.py",
            "repo://AbanobEssam19/test/src/worker.py#FUNCTION:process_task",
            "repo://AbanobEssam19/test/src/worker.py#FUNCTION:main",
            # Cluster node
            "repo://AbanobEssam19/test#CLUSTER:13",
        ],
        "grading_notes": (
            "worker.py main() initialises RabbitMQService and calls start_consuming(). "
            "On each message _handle_message() deserialises the protobuf wrapper via "
            "_parse_task_wrapper(), invokes process_task() which runs the Orchestrator, "
            "then publish_task_result() serialises and sends the GenerationResult back "
            "to the output queue using publish_to_generation()."
        ),
    },

    # ── Q8 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the Louvain community detection algorithm identify feature-level "
            "clusters in the knowledge graph and generate LLM-powered summaries for each community?"
        ),
        "ground_truth_uris": [
            # LouvainCommunityDetection — all key methods
            "repo://AbanobEssam19/test/src/components/community_detection/louvain.py#FILE:louvain.py",
            "repo://AbanobEssam19/test/src/components/community_detection/louvain.py#CLASS:LouvainCommunityDetection",
            "repo://AbanobEssam19/test/src/components/community_detection/louvain.py#FUNCTION:LouvainCommunityDetection.detect",
            "repo://AbanobEssam19/test/src/components/community_detection/louvain.py#FUNCTION:LouvainCommunityDetection.load_graph",
            "repo://AbanobEssam19/test/src/components/community_detection/louvain.py#FUNCTION:LouvainCommunityDetection._build_graph_from_data",
            "repo://AbanobEssam19/test/src/components/community_detection/louvain.py#FUNCTION:LouvainCommunityDetection._find_optimal_resolution",
            "repo://AbanobEssam19/test/src/components/community_detection/louvain.py#FUNCTION:LouvainCommunityDetection._find_optimal_level",
            "repo://AbanobEssam19/test/src/components/community_detection/louvain.py#FUNCTION:LouvainCommunityDetection.build_community_nodes",
            "repo://AbanobEssam19/test/src/components/community_detection/louvain.py#FUNCTION:LouvainCommunityDetection._batch_generate_summaries",
            "repo://AbanobEssam19/test/src/components/community_detection/louvain.py#FUNCTION:LouvainCommunityDetection._build_batch_prompt",
            "repo://AbanobEssam19/test/src/components/community_detection/louvain.py#FUNCTION:LouvainCommunityDetection._build_context",
            "repo://AbanobEssam19/test/src/components/community_detection/louvain.py#FUNCTION:LouvainCommunityDetection._fetch_node_details",
            # Orchestrator hook
            "repo://AbanobEssam19/test/src/pipeline/orchestrator.py#FUNCTION:Orchestrator.generate_communities",
            # Cluster node
            "repo://AbanobEssam19/test#CLUSTER:7",
        ],
        "grading_notes": (
            "load_graph() fetches nodes and relationships from Neo4j and builds a networkx graph "
            "via _build_graph_from_data(). detect() runs the Louvain algorithm at the resolution "
            "chosen by _find_optimal_resolution(). build_community_nodes() converts detected "
            "partitions into CLUSTER-kind KGNodes. _batch_generate_summaries() calls the LLM "
            "with a structured prompt (_build_batch_prompt) to produce a feature description "
            "for each community."
        ),
    },

    # ── Q9 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "What is the abstract knowledge graph interface and how does the "
            "Neo4j implementation fulfil it, including schema management and "
            "vector index creation?"
        ),
        "ground_truth_uris": [
            # Abstract interface
            "repo://AbanobEssam19/test/src/services/knowledge_graph/base.py#FILE:base.py",
            "repo://AbanobEssam19/test/src/services/knowledge_graph/base.py#CLASS:KnowledgeGraphBase",
            "repo://AbanobEssam19/test/src/services/knowledge_graph/base.py#FUNCTION:KnowledgeGraphBase.add_node",
            "repo://AbanobEssam19/test/src/services/knowledge_graph/base.py#FUNCTION:KnowledgeGraphBase.add_relation",
            "repo://AbanobEssam19/test/src/services/knowledge_graph/base.py#FUNCTION:KnowledgeGraphBase.build_graph",
            "repo://AbanobEssam19/test/src/services/knowledge_graph/base.py#FUNCTION:KnowledgeGraphBase.delete_file_and_contents",
            "repo://AbanobEssam19/test/src/services/knowledge_graph/base.py#FUNCTION:KnowledgeGraphBase.get_all_nodes",
            # Neo4j concrete implementation
            "repo://AbanobEssam19/test/src/services/knowledge_graph/neo4j.py#FILE:neo4j.py",
            "repo://AbanobEssam19/test/src/services/knowledge_graph/neo4j.py#CLASS:Neo4jKnowledgeGraph",
            "repo://AbanobEssam19/test/src/services/knowledge_graph/neo4j.py#FUNCTION:Neo4jKnowledgeGraph._ensure_schema",
            "repo://AbanobEssam19/test/src/services/knowledge_graph/neo4j.py#FUNCTION:Neo4jKnowledgeGraph._create_vector_index",
            "repo://AbanobEssam19/test/src/services/knowledge_graph/neo4j.py#FUNCTION:Neo4jKnowledgeGraph.add_node",
            "repo://AbanobEssam19/test/src/services/knowledge_graph/neo4j.py#FUNCTION:Neo4jKnowledgeGraph.add_relation",
            "repo://AbanobEssam19/test/src/services/knowledge_graph/neo4j.py#FUNCTION:Neo4jKnowledgeGraph.build_graph",
            "repo://AbanobEssam19/test/src/services/knowledge_graph/neo4j.py#FUNCTION:Neo4jKnowledgeGraph.delete_file_and_contents",
            "repo://AbanobEssam19/test/src/services/knowledge_graph/neo4j.py#FUNCTION:Neo4jKnowledgeGraph._node_to_params",
            # Writer delegates to KG base
            "repo://AbanobEssam19/test/src/components/graph_writer/writer.py#FILE:writer.py",
            "repo://AbanobEssam19/test/src/components/graph_writer/writer.py#CLASS:Writer",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:0",
            "repo://AbanobEssam19/test#CLUSTER:1",
            "repo://AbanobEssam19/test#CLUSTER:29",
            "repo://AbanobEssam19/test#CLUSTER:31",
        ],
        "grading_notes": (
            "KnowledgeGraphBase defines the abstract contract (add_node, add_relation, build_graph, "
            "delete_file_and_contents, get_all_nodes, etc.). Neo4jKnowledgeGraph (Cluster_29) "
            "implements every method against a live Neo4j driver: _ensure_schema() creates "
            "constraints and _create_vector_index() registers HNSW indexes for text_embedding "
            "and code_embedding. Read operations (get_all_nodes, batch queries) are grouped in "
            "Cluster_0; deletion operations in Cluster_1. Writer (Cluster_31) wraps the KG "
            "service and is the component the orchestrator calls directly."
        ),
    },

    # ── Q10 ──────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the system convert incoming protobuf messages from the "
            "message queue into internal domain objects for task processing?"
        ),
        "ground_truth_uris": [
            # ProtobufMapper — bidirectional conversion
            "repo://AbanobEssam19/test/src/services/messageQueue/protobuf/mapper.py#FILE:mapper.py",
            "repo://AbanobEssam19/test/src/services/messageQueue/protobuf/mapper.py#CLASS:ProtobufMapper",
            "repo://AbanobEssam19/test/src/services/messageQueue/protobuf/mapper.py#FUNCTION:ProtobufMapper.task_from_wrapper",
            "repo://AbanobEssam19/test/src/services/messageQueue/protobuf/mapper.py#FUNCTION:ProtobufMapper.task_from_initialize",
            "repo://AbanobEssam19/test/src/services/messageQueue/protobuf/mapper.py#FUNCTION:ProtobufMapper.task_from_update",
            "repo://AbanobEssam19/test/src/services/messageQueue/protobuf/mapper.py#FUNCTION:ProtobufMapper.file_change_from_pb",
            "repo://AbanobEssam19/test/src/services/messageQueue/protobuf/mapper.py#FUNCTION:ProtobufMapper.repository_from_pb",
            "repo://AbanobEssam19/test/src/services/messageQueue/protobuf/mapper.py#FUNCTION:ProtobufMapper.task_metadata_from_pb",
            "repo://AbanobEssam19/test/src/services/messageQueue/protobuf/mapper.py#FUNCTION:ProtobufMapper.create_task_result",
            "repo://AbanobEssam19/test/src/services/messageQueue/protobuf/mapper.py#FUNCTION:ProtobufMapper.pb_task_type_to_domain",
            "repo://AbanobEssam19/test/src/services/messageQueue/protobuf/mapper.py#FUNCTION:ProtobufMapper.pb_file_status_to_domain",
            # Domain schemas for tasks and file changes
            "repo://AbanobEssam19/test/src/schemas/entities/task.py#FILE:task.py",
            "repo://AbanobEssam19/test/src/schemas/entities/task.py#CLASS:DocumentationTask",
            "repo://AbanobEssam19/test/src/schemas/entities/task.py#CLASS:FileChange",
            "repo://AbanobEssam19/test/src/schemas/entities/task.py#CLASS:TaskMetadata",
            "repo://AbanobEssam19/test/src/schemas/entities/repository.py#CLASS:Repository",
            # RabbitMQ service that calls the mapper
            "repo://AbanobEssam19/test/src/services/messageQueue/rabbitmq/service.py#FUNCTION:RabbitMQService._parse_task_wrapper",
            "repo://AbanobEssam19/test/src/services/messageQueue/rabbitmq/service.py#FUNCTION:RabbitMQService._task_from_protobuf",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:17",
            "repo://AbanobEssam19/test#CLUSTER:21",
            "repo://AbanobEssam19/test#CLUSTER:23",
            "repo://AbanobEssam19/test#CLUSTER:24",
        ],
        "grading_notes": (
            "ProtobufMapper.task_from_wrapper() dispatches to task_from_initialize() or "
            "task_from_update() based on the oneof field in the protobuf wrapper. Each mapper "
            "method builds a DocumentationTask (with TaskMetadata, Repository, and a list of "
            "FileChange objects) from the corresponding pb2 message fields — task schemas live "
            "in Cluster_17, task protobuf converters in Cluster_21, datetime/Timestamp utilities "
            "in Cluster_23, and file/repo protobuf converters in Cluster_24. "
            "create_task_result() converts the domain GenerationResult back to protobuf for "
            "publishing. RabbitMQService._parse_task_wrapper() is the caller that feeds raw "
            "bytes into the mapper."
        ),
    },
]
