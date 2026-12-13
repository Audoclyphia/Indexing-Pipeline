# Architecture Overview

The indexing pipeline service responsible for interpreting new commits, preparing and updating knowledge graphs, and generating semantic context for retrievals and generations.

The Indexing-pipeline is a Python-based service that ingests code changes, parses source files, builds and enriches a knowledge graph, and produces semantic summaries for downstream retrieval and generation. It processes commits asynchronously via RabbitMQ, orchestrates parsing, embedding, community detection, and semantic analysis, and persists results to a Neo4j knowledge graph. The service is designed to run as a Docker container with a worker entry point, consuming tasks from a message queue and producing structured graph data.

## Architecture

The system follows a layered architecture with clear separation between orchestration, components, services, and data schemas. The pipeline is driven by a central `Orchestrator` that coordinates the processing of commits through a series of components, each responsible for a specific stage of analysis and enrichment.

### System Overview

The pipeline operates as a message-driven worker that consumes tasks from RabbitMQ, processes code changes through multiple stages, and writes results to a Neo4j knowledge graph. The architecture is organized into four primary layers:

- **Pipeline Layer**: The `Orchestrator` (`src/pipeline/orchestrator.py`) coordinates the end-to-end flow, managing task lifecycle from ingestion to completion.
- **Components Layer**: Self-contained processing units that perform specific analysis tasks — parsing, semantic generation, community detection, embedding enhancement, diff analysis, cross-repository linking, and graph writing.
- **Services Layer**: External integrations including LLM providers (OpenRouter, HuggingFace, Gemini), embedding services (SentenceTransformer), knowledge graph (Neo4j), message queue (RabbitMQ with protobuf), and reranking.
- **Schemas Layer**: Data models and enumerations that define the domain entities (nodes, relations, files, tasks, repositories) and their statuses.

<!-- diagram_key: architecture_system_architecture -->
```mermaid
flowchart TB
    user([End User]) -->|HTTPS| gateway{{API Gateway}}
    
    subgraph Backend_Services [Backend Services]
        gateway --> auth[Auth Service]
        gateway --> logic[Core Logic]
    end
    
    subgraph Storage_Tier [Storage Tier]
        auth --> session[(Redis)]
        logic --> db[(PostgreSQL)]
    end
```

### Core Pipeline Classes

The core pipeline is built around the `Orchestrator` class, which manages the processing lifecycle. It interacts with the `Writer` for graph operations, the `DiffAnalysis` component for detecting changes, the `Validator` for data integrity, and various semantic and community detection engines.

<!-- diagram_key: class_core_pipeline_classes -->
```mermaid
classDiagram
    class Animal {
        +name: String
        +makeSound(): String
    }
    class Dog {
        +makeSound(): String
    }
    class Cat {
        +makeSound(): String
    }
    Animal <|-- Dog
    Animal <|-- Cat
```

### Parser Classes

Source code parsing is handled by a family of language-specific parsers that inherit from `ParserBase`. Each parser uses tree-sitter to extract structural information (classes, functions, namespaces, includes, inheritance) from source files. A factory pattern (`src/components/parser/factory.py`) maps file extensions to the appropriate parser implementation. Supported languages include Python, Java, JavaScript, C++, and HTML.

<!-- diagram_key: class_parser_classes -->
```mermaid
classDiagram
    namespace ParserSystem {
        class BaseParser {
            <<Abstract>>
            +parse(file_path: str): List~Node~
            +extract_relations(file_path: str): List~Relation~
        }

        class PythonParser {
            +parse(file_path: str): List~Node~
            +extract_relations(file_path: str): List~Relation~
        }

        class JavaParser {
            +parse(file_path: str): List~Node~
            +extract_relations(file_path: str): List~Relation~
        }

        class JavaScriptParser {
            +parse(file_path: str): List~Node~
            +extract_relations(file_path: str): List~Relation~
        }

        class HtmlParser {
            +parse(file_path: str): List~Node~
            +extract_relations(file_path: str): List~Relation~
        }

        class CppParser {
            +parse(file_path: str): List~Node~
            +extract_relations(file_path: str): List~Relation~
        }

        class ParserFactory {
            +create_parser(language: str): BaseParser
        }

        class Linker {
            +link_nodes(nodes: List~Node~, relations: List~Relation~): List~Relation~
        }

        class Validator {
            +validate(nodes: List~Node~, relations: List~Relation~): List~Node~
        }
    }

    %% Inheritance relationships
    BaseParser <|-- PythonParser
    BaseParser <|-- JavaParser
    BaseParser <|-- JavaScriptParser
    BaseParser <|-- HtmlParser
    BaseParser <|-- CppParser

    %% Factory relationship
    ParserFactory --> BaseParser : creates

    %% Linker and Validator relationships
    BaseParser ..> Linker : uses
    BaseParser ..> Validator : uses
```

### Knowledge Graph Service Classes

The knowledge graph service provides the persistence layer for the pipeline. The abstract interface (`KnowledgeGraphBase`) defines CRUD operations on nodes and relations, graph traversal, and batch queries. The concrete Neo4j implementation (`src/services/knowledge_graph/neo4j.py`) handles Cypher queries, vector index management, and batch retrieval.

<!-- diagram_key: class_knowledge_graph_service_classes -->
```mermaid
classDiagram
    direction TB

    namespace knowledge_graph {
        class KnowledgeGraphBase {
            <<Interface>>
        }

        class Neo4jKnowledgeGraph {
            <<Concrete>>
        }
    }

    Neo4jKnowledgeGraph ..|> KnowledgeGraphBase : implements
```

### Commit Processing Flow

When a new commit arrives via the message queue, the pipeline processes it through a sequence of stages: message consumption, diff analysis to identify changes, parsing of affected files, node and relation extraction, validation, embedding generation, semantic summary generation, and graph persistence.

<!-- diagram_key: sequence_commit_processing_flow -->
```mermaid
sequenceDiagram
    participant W as Worker
    participant O as Orchestrator
    participant DA as DiffAnalysis
    participant PF as ParserFactory
    participant GW as GraphWriter
    participant SE as SemanticEngine
    participant KG as KnowledgeGraph

    W->>O: process_commit(commit_data)
    activate O
    O->>DA: check_diff(modified_files, old_nodes)
    activate DA
    DA-->>O: diff_result
    deactivate DA

    O->>PF: get_parser(language)
    activate PF
    PF-->>O: parser
    deactivate PF

    O->>GW: write_nodes(nodes)
    activate GW
    GW->>KG: create/update(nodes)
    activate KG
    KG-->>GW: success
    deactivate KG
    GW-->>O: updated
    deactivate GW

    O->>SE: generate_semantics(nodes)
    activate SE
    SE->>KG: fetch_context(nodes)
    activate KG
    KG-->>SE: context
    deactivate KG
    SE-->>O: context_generated
    deactivate SE

    O-->>W: completion
    deactivate O
```

### Cross-Repository Linking Flow

The cross-repository linking component (`CrossRepoLinker`) identifies relationships between nodes across different repositories. It fetches candidate nodes, generates embeddings, reranks them, and uses an LLM to infer relations based on outbound and inbound signals.

<!-- diagram_key: sequence_cross_repository_linking_flow -->
```mermaid
sequenceDiagram
    %% source: Cluster_5 - Cross-repo linker
    participant Caller as "Orchestrator"
    participant Linker as "CrossRepoLinker"
    participant KG as "KnowledgeGraphService"
    participant Emb as "EmbedderService"
    participant LLM as "LLMService"
    
    Note over Caller,LLM: Cross-Repository Linking Flow (Cluster_5)
    
    Caller->>+Linker: repo_linking(target_repo)
    %% source: cross_repo_linker.py#CrossRepoLinker.repo_linking
    Linker->>+KG: fetch_candidate_nodes(repo_id)
    %% source: cross_repo_linker.py#CrossRepoLinker._fetch_candidate_nodes
    KG-->>-Linker: candidate_nodes
    
    Linker->>Linker: _build_embedding_candidates(src_nodes, dst_nodes)
    %% source: cross_repo_linker.py#CrossRepoLinker._build_embedding_candidates
    
    Linker->>+Emb: embed_signal_texts(signal_texts)
    %% source: cross_repo_linker.py#CrossRepoLinker._embed_signal_texts
    Emb-->>-Linker: embeddings
    
    Linker->>Linker: rerank_candidates(candidates, embeddings)
    %% source: cross_repo_linker.py#CrossRepoLinker._cosine_similarity (reranking logic)
    
    Linker->>+LLM: infer_relations_from_candidate_pairs(candidate_pairs)
    %% source: cross_repo_linker.py#CrossRepoLinker.infer_relations_from_candidate_pairs
    LLM-->>-Linker: inferred_relations
    
    Linker-->>-Caller: relations
    Note over Linker: Returns List[Relation] with EXTERNAL_REPO_CALL type
```

### Community Detection Flow

Community detection identifies feature-level clusters within the knowledge graph using either the Leiden or Louvain algorithm. The `CommunityDetectionStrategy` class manages full reclustering or incremental assignment of new nodes, with support for resolution optimization and LLM-based batch summarization of communities.

<!-- diagram_key: sequence_community_detection_flow -->
```mermaid
sequenceDiagram
    autonumber
    %% Participants grounded in context
    participant ES as "ExampleScript"
    participant LCD as "LouvainCommunityDetection"
    participant KG as "KnowledgeGraph"
    participant LLM as "LLM"

    %% Flow: Example script triggers community detection
    ES->>LCD: create instance(config, nodes, relations)
    activate LCD
    LCD-->>ES: instance created
    deactivate LCD

    %% Step 1: Load graph from knowledge graph
    ES->>LCD: load_graph()
    activate LCD
    LCD->>KG: fetch nodes and relations
    activate KG
    KG-->>LCD: nodes, relations
    deactivate KG
    deactivate LCD

    %% Step 2: Detect communities (internal resolution optimization)
    ES->>LCD: detect()
    activate LCD
    note over LCD: Internally runs Louvain algorithm#59; includes resolution optimization
    LCD-->>ES: community assignments
    deactivate LCD

    %% Step 3: Build community nodes with summaries
    ES->>LCD: build_community_nodes(top_k)
    activate LCD
    %% Internal: build context for each community
    LCD->>KG: fetch node details for context building
    activate KG
    KG-->>LCD: node details
    deactivate KG
    %% Internal: generate summaries via LLM
    LCD->>LLM: batch generate summaries(context_map)
    activate LLM
    LLM-->>LCD: summaries
    deactivate LLM
    %% Compute centroids and build nodes/relations
    LCD-->>ES: community nodes and relations
    deactivate LCD
```

### Data Flow Summary

The following describes the high-level data flow through the system:

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  RabbitMQ    │───▶│  Worker /    │───▶│  Orchestrator│───▶│  Parser      │
│  (Task Queue)│    │  Entry Point │    │  (Pipeline)  │    │  (tree-sitter)│
└──────────────┘    └──────────────┘    └──────────────┘    └──────┬───────┘
                                                                   │
                                                                   ▼
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  Neo4j       │◀───│  Writer      │◀───│  Community   │◀───│  Semantic    │
│  (Knowledge  │    │  (Graph Ops) │    │  Detection   │    │  Engine      │
│   Graph)     │    └──────────────┘    └──────────────┘    └──────────────┘
└──────────────┘
```

### Key Design Decisions

- **Message-Driven Architecture**: The pipeline consumes tasks from RabbitMQ, enabling asynchronous processing and horizontal scaling of workers.
- **Protobuf Serialization**: Messages between services use Protocol Buffers for efficient, schema-validated communication.
- **Pluggable LLM Providers**: The LLM service layer abstracts multiple providers (OpenRouter, HuggingFace, Gemini) behind a common interface with fallback mechanisms.
- **Tree-Sitter Parsing**: Source code parsing uses tree-sitter for robust, incremental parsing across multiple languages.
- **Graph Embedding Enhancement**: Two approaches are available — a custom PyTorch GraphSAGE model and Neo4j's built-in GDS GraphSAGE — for enriching node embeddings with graph structure.
- **OpenTelemetry Observability**: The pipeline includes tracing and metrics via OpenTelemetry, with a `BenchmarkCollector` for performance monitoring.
- **Docker Deployment**: The service is containerized with a multi-stage Dockerfile, using `uv` for dependency management and a health check that avoids importing the worker (which would trigger RabbitMQ connection).

## Project Structure

The repository is organized into a clear module hierarchy under `src/`, with supporting infrastructure files at the root level.

```
Indexing-pipeline/
├── Dockerfile                        # Multi-stage Docker build (builder + runtime)
├── requirements.txt                  # Python dependencies (tree-sitter, neo4j, pika, etc.)
├── src/
│   ├── worker.py                     # Entry point for the RabbitMQ worker
│   ├── benchmark_runner.py           # Entry point for running benchmarks
│   ├── benchmarks/                   # Benchmarking tools
│   │   ├── __init__.py
│   │   └── compare_approaches.py     # Compares clustering and semantic engine approaches
│   ├── components/                   # Core processing components
│   │   ├── community_detection/      # Leiden & Louvain community detection
│   │   │   ├── example.py            # Example usage script
│   │   │   ├── leiden.py             # LeidenCommunityDetection class
│   │   │   ├── louvain.py            # LouvainCommunityDetection class
│   │   │   └── updater.py            # CommunityDetectionStrategy (full/incremental)
│   │   ├── cross_repo_linker/        # Cross-repository node linking
│   │   │   └── cross_repo_linker.py  # CrossRepoLinker class
│   │   ├── diff_analysis/            # File diff analysis
│   │   │   └── diff_analysis.py      # DiffAnalysis class
│   │   ├── embedder/                 # Node embedding generation
│   │   │   └── embedder.py           # Embedder class
│   │   ├── embedding_enhancer/       # Graph embedding enhancement
│   │   │   ├── __init__.py
│   │   │   ├── graphsage.py          # Custom PyTorch GraphSAGE model
│   │   │   └── graphsage_neo4j.py    # Neo4j GDS GraphSAGE implementation
│   │   ├── file_checker/             # File property checking
│   │   │   └── checker.py            # FileChecker class
│   │   ├── graph_writer/             # Knowledge graph operations
│   │   │   └── writer.py             # Writer class (add/delete/retrieve nodes & relations)
│   │   ├── parser/                   # Source code parsing
│   │   │   ├── base.py               # ParserBase abstract class & ParserResult
│   │   │   ├── factory.py            # Parser factory (extension → parser mapping)
│   │   │   ├── linker.py             # Linker class (relation linking)
│   │   │   ├── validator.py          # Validator class (node/relation validation)
│   │   │   └── languages/            # Language-specific parsers
│   │   │       ├── cpp.py            # CppParser
│   │   │       ├── html.py           # HTMLParser
│   │   │       ├── java.py           # JavaParser
│   │   │       ├── javascript.py     # JavaScriptParser
│   │   │       └── python.py         # PythonParser
│   │   └── semantic_engine/          # Semantic summary generation & evaluation
│   │       ├── batch_generator.py    # BatchSemanticEngine
│   │       ├── deep_eval.py          # DeepEvaluator & OpenRouterDeepEvalAdapter
│   │       ├── generator.py          # SemanticEngine base class
│   │       ├── smart_batch_generator.py  # SmartBatchSemanticEngine
│   │       ├── topological_semantic_generator.py  # TopologicalSemanticGenerator
│   │       └── validator.py          # SemanticValidator
│   ├── core/                         # Core configuration and observability
│   │   ├── config.py                 # Settings, RabbitMQSettings, Config (Pydantic)
│   │   └── observability.py          # OpenTelemetry tracing, BenchmarkCollector
│   ├── pipeline/                     # Pipeline orchestration
│   │   └── orchestrator.py           # Orchestrator class
│   ├── schemas/                      # Data models and enumerations
│   │   ├── __init__.py
│   │   ├── node.py                   # Node, NodeKind, SemanticSummary
│   │   ├── relation.py               # Relation, UnClearRelation
│   │   ├── entities/                 # Domain entity dataclasses
│   │   │   ├── __init__.py
│   │   │   ├── documentation.py      # DocumentationFile, GenerationResult
│   │   │   ├── file.py               # File, FileMetadata
│   │   │   ├── indexing_result.py     # IndexingResult
│   │   │   ├── repository.py         # Repository
│   │   │   └── task.py               # DocumentationTask, FileChange, FileContent, etc.
│   │   └── enums/                    # Enumerations
│   │       ├── __init__.py
│   │       ├── agent_type.py         # AgentType
│   │       ├── doc_type.py           # DocumentationType, OutputFormat
│   │       └── task_type.py          # TaskType, TaskStatus, DocumentationSection
│   └── services/                     # External service integrations
│       ├── embedding/                # Embedding services
│       │   ├── base.py               # EmbeddingBase (abstract)
│       │   └── sentence_transformer.py  # SentenceTransformerEmbedding
│       ├── knowledge_graph/          # Knowledge graph service
│       │   ├── base.py               # KnowledgeGraphBase (abstract)
│       │   └── neo4j.py              # Neo4j implementation
│       ├── llm/                      # LLM provider integrations
│       │   ├── base.py               # LLMBase (abstract)
│       │   ├── gemini.py             # Gemini LLM service
│       │   ├── huggingface.py        # HuggingFace LLM service
│       │   └── openrouter.py         # OpenRouter LLM service
│       ├── messageQueue/             # Message queue infrastructure
│       │   ├── __init__.py
│       │   ├── protobuf/             # Protobuf serialization
│       │   │   ├── __init__.py
│       │   │   ├── generated/        # Generated protobuf code
│       │   │   └── mapper.py         # Protobuf ↔ domain entity mapping
│       │   └── rabbitmq/             # RabbitMQ service
│       │       ├── __init__.py
│       │       └── service.py        # RabbitMQ service implementation
│       └── reranker/                 # Reranking services
│           ├── base.py               # RerankerBase (abstract)
│           └── cross_encoder_reranker.py  # CrossEncoderReranker
```

### Key Directories

| Directory | Purpose |
|-----------|---------|
| `src/pipeline/` | Central orchestration of the indexing pipeline |
| `src/components/` | Self-contained processing units for parsing, semantic analysis, community detection, and more |
| `src/services/` | External integrations (LLM, Neo4j, RabbitMQ, embedding, reranking) |
| `src/schemas/` | Domain data models and enumerations shared across components |
| `src/core/` | Application configuration and observability infrastructure |
| `src/benchmarks/` | Performance benchmarking and comparison tools |

### Entry Points

| File | Purpose |
|------|---------|
| `src/worker.py` | Main entry point — consumes tasks from RabbitMQ and processes them through the pipeline |
| `src/benchmark_runner.py` | Runs benchmarks for comparing different approaches |
| `src/components/community_detection/example.py` | Example script demonstrating community detection |

### Dependencies

The project uses `pip` as its package manager with key dependencies including:

- **Parsing**: `tree-sitter` with language bindings (`tree_sitter_python`, `tree_sitter_java`, `tree_sitter_javascript`, `tree_sitter_cpp`)
- **Knowledge Graph**: `neo4j`, `langchain_neo4j`
- **LLM**: `openai`, `google-genai`, `langchain_huggingface`
- **Embedding**: `sentence_transformers`
- **Message Queue**: `pika`, `protobuf`
- **Community Detection**: `python-louvain`, `leidenalg`, `python-igraph`, `networkx`
- **Evaluation**: `deepeval`, `ragas`
- **Observability**: `opentelemetry-distro`, `opentelemetry-api`, `opentelemetry-sdk`
- **ML/Data**: `scikit-learn`, `hdbscan`, `umap-learn`, `numpy`, `pyarrow`, `datasets`

For detailed contribution guidelines, see [CONTRIBUTING.md](CONTRIBUTING.md).