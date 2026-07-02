# Indexing Pipeline

> Semantic indexing pipeline for code knowledge graph construction, community detection, and context generation.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB.svg?logo=python&logoColor=white)
![Neo4j](https://img.shields.io/badge/Neo4j-GraphDB-008CC1.svg?logo=neo4j&logoColor=white)
![RabbitMQ](https://img.shields.io/badge/RabbitMQ-Messaging-FF6600.svg?logo=rabbitmq&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Container-2496ED.svg?logo=docker&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-GraphSAGE-EE4C2C.svg?logo=pytorch&logoColor=white)

The Indexing Pipeline service interprets new commits, prepares and updates knowledge graphs, and generates semantic context for downstream retrieval and generation tasks. It provides a complete code analysis pipeline — from source code parsing and diff analysis to community detection, embedding enhancement, and cross-repository linking — all backed by Neo4j and orchestrated via RabbitMQ message queues.

## Overview

This document covers the Indexing Pipeline, a Python-based service responsible for building and maintaining a code knowledge graph. The pipeline ingests commit data, parses source code across multiple languages, generates semantic summaries using LLMs, detects communities within the graph, and enhances node embeddings via GraphSAGE.

The service is designed as a worker process that consumes messages from RabbitMQ, processes code changes through the pipeline, and writes results back to the knowledge graph. It integrates with multiple LLM providers (OpenRouter, HuggingFace, Gemini) and supports both PyTorch-based and Neo4j GDS-based GraphSAGE embedding enhancement.

### Main Components

- **Parser** — Extracts nodes and relations from source code using tree-sitter, supporting Python, Java, JavaScript, C++, and HTML
- **Semantic Engine** — Generates structured semantic summaries for code nodes via LLMs, with batching strategies and evaluation via DeepEval
- **Community Detection** — Identifies feature-level clusters using Leiden and Louvain algorithms, with batch summarization via LLM
- **Embedding Enhancement** — Enhances node embeddings using GraphSAGE (PyTorch custom model or Neo4j GDS)
- **Cross-Repository Linker** — Links nodes across repositories by comparing embeddings and inferring relations via LLM
- **Graph Writer** — Provides CRUD operations on the Neo4j knowledge graph
- **Pipeline Orchestrator** — Coordinates the full indexing pipeline from commit ingestion to graph update
- **Message Queue** — Handles asynchronous task processing via RabbitMQ with protobuf serialization

## Features

- **Multi-language parsing** — Extracts structural and logical relations from Python, Java, JavaScript, C++, and HTML source code using tree-sitter
- **Semantic summary generation** — Produces structured summaries for code nodes using LLMs, with multiple batching strategies (single, batch, smart batch, topological)
- **Community detection** — Identifies feature-level clusters using Leiden and Louvain algorithms with resolution optimization and incremental assignment
- **Graph embedding enhancement** — Supports two approaches: custom PyTorch GraphSAGE with unsupervised contrastive loss, and Neo4j GDS GraphSAGE
- **Cross-repository linking** — Fetches candidate nodes, generates embeddings, reranks, and infers relations across repositories using LLM
- **Semantic evaluation** — Validates generated summaries using DeepEval-based LLM-as-judge evaluations with scoring and repair
- **Diff analysis** — Determines added, modified, and deleted nodes from file changes
- **Observability** — OpenTelemetry tracing and metrics with benchmark collection and export

## Requirements

- Python 3.11 or higher
- Docker (recommended for deployment)
- Neo4j (knowledge graph backend)
- RabbitMQ (message queue)
- System packages: `build-essential`, `gcc`, `g++`, `python3-dev`, `llvm-dev` (for building dependencies), `libgomp1`, `libstdc++6` (runtime)

### Key Python Dependencies

- `tree-sitter` with language grammars (`tree_sitter_python`, `tree_sitter_java`, `tree_sitter_javascript`, `tree_sitter_cpp`)
- `neo4j` — Neo4j Python driver
- `pika` — RabbitMQ client
- `protobuf` — Protocol Buffers for message serialization
- `sentence_transformers` — Embedding generation
- `scikit-learn`, `hdbscan`, `umap-learn` — Clustering and dimensionality reduction
- `networkx`, `python-louvain`, `leidenalg` — Graph analysis and community detection
- `deepeval` — LLM-based evaluation framework
- `opentelemetry-*` — Observability and tracing
- `langchain_*` — LLM orchestration utilities

## Installation

### Using Docker (Recommended)

```bash
# Build the Docker image
docker build -t indexing-pipeline .

# Run the worker
docker run indexing-pipeline
```

The Dockerfile uses a multi-stage build with Python 3.11-slim and `uv` for dependency management. It compiles CPU-only PyTorch and installs all dependencies from `requirements.txt`.

### From Source

```bash
# Clone the repository
git clone https://github.com/Audoclyphia/Indexing-pipeline.git
cd Indexing-pipeline

# Install dependencies
pip install -r requirements.txt

# Set environment variables (see Configuration below)
export NEO4J_URI=bolt://localhost:7687
export NEO4J_USER=neo4j
export NEO4J_PASSWORD=your_password
export RABBITMQ_HOST=localhost
export OPENROUTER_API_KEY=your_key
```

### Configuration

The pipeline uses Pydantic-based settings (`src/core/config.py`). Key configuration classes include:

- `Settings` — Central application settings for RabbitMQ, LLM, embeddings, knowledge graph, and semantic validation thresholds
- `RabbitMQSettings` — RabbitMQ connection and queue configuration, read from environment variables

## Quick Start

1. **Ensure Neo4j and RabbitMQ are running** and accessible.

2. **Set required environment variables**:

   ```bash
   export NEO4J_URI=bolt://localhost:7687
   export NEO4J_USER=neo4j
   export NEO4J_PASSWORD=your_password
   export RABBITMQ_HOST=localhost
   export OPENROUTER_API_KEY=your_api_key
   ```

3. **Start the worker**:

   ```bash
   python src/worker.py
   ```

   The worker consumes messages from RabbitMQ and processes indexing tasks through the pipeline.

4. **Verify the service is running** — The Docker container includes a health check that verifies Python can execute:

   ```bash
   docker run -d indexing-pipeline
   docker inspect --format='{{.State.Health.Status}}' <container_id>
   ```

## Usage

### Parsing Source Code

The parser component extracts nodes and relations from source code using tree-sitter. Language-specific parsers are available for Python, Java, JavaScript, C++, and HTML.

```python
from src.components.parser.factory import get_parser

# Get a parser for a specific language
parser = get_parser("python")
result = parser.parse(source_code)

# ParserResult contains nodes, relations, and unclear relations
print(f"Found {len(result.nodes)} nodes and {len(result.relations)} relations")
```

### Generating Semantic Summaries

The semantic engine generates structured summaries for code nodes using LLMs. Multiple batching strategies are available:

```python
from src.components.semantic_engine.generator import SemanticEngine
from src.components.semantic_engine.batch_generator import BatchSemanticEngine
from src.components.semantic_engine.smart_batch_generator import SmartBatchSemanticEngine

# Single node generation
engine = SemanticEngine(settings)
summaries = engine.generate_semantics(nodes)

# Batch generation for improved throughput
batch_engine = BatchSemanticEngine(settings)
summaries = batch_engine.generate_semantics(nodes)

# Smart batching with dependency-aware ordering
smart_engine = SmartBatchSemanticEngine(settings)
summaries = smart_engine.generate_semantics(nodes)
```

### Community Detection

Detect feature-level clusters in the knowledge graph using Leiden or Louvain algorithms:

```python
from src.components.community_detection.leiden import LeidenCommunityDetection
from src.components.community_detection.louvain import LouvainCommunityDetection

# Leiden-based detection
leiden = LeidenCommunityDetection()
communities = leiden.detect(graph)

# Louvain-based detection
louvain = LouvainCommunityDetection()
communities = louvain.detect(graph)
```

### Graph Embedding Enhancement

Enhance node embeddings using GraphSAGE:

```python
# PyTorch-based GraphSAGE
from src.components.embedding_enhancer.graphsage import GraphEmbeddingEnhancer

enhancer = GraphEmbeddingEnhancer()
enhancer.enhance()

# Neo4j GDS-based GraphSAGE
from src.components.embedding_enhancer.graphsage_neo4j import GraphEmbeddingEnhancer

enhancer = GraphEmbeddingEnhancer()
enhancer.enhance()
```

### Running Benchmarks

Compare different clustering and semantic engine approaches:

```python
from src.benchmarks.compare_approaches import ApproachBenchmark

benchmark = ApproachBenchmark()
benchmark.run_all_benchmarks(nodes, settings)
# Results exported to approach_comparison.json
```

### Cross-Repository Linking

Link nodes across repositories by comparing embeddings and inferring relations:

```python
from src.components.cross_repo_linker.cross_repo_linker import CrossRepoLinker

linker = CrossRepoLinker()
linker.link(source_repo_nodes, target_repo_nodes)
```

## Additional Documentation

- [Architecture Overview](ARCHITECTURE.md) - Provides a comprehensive overview of the system architecture, component interactions, and data flow, essential for understanding the complex indexing pipeline and its modules.
- [Contributing Guidelines](CONTRIBUTING.md) - Guidelines for developers to contribute to the project, including setup, testing, code standards, and development workflows, fostering collaboration and maintaining code quality.
- [API Documentation](api_documentation.yaml) - Generated API reference file

## Diagrams

The following diagrams illustrate the system architecture and component interactions:

- <!-- diagram_key: architecture_system_architecture -->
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
``` — High-level system architecture showing component relationships and data flow
- <!-- diagram_key: class_core_pipeline_classes -->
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
``` — Class diagram for core pipeline components including Orchestrator, Writer, and configuration
- <!-- diagram_key: class_parser_classes -->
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
``` — Class diagram for parser hierarchy with language-specific implementations
- <!-- diagram_key: class_knowledge_graph_service_classes -->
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
``` — Class diagram for knowledge graph service interfaces and Neo4j implementation
- <!-- diagram_key: sequence_commit_processing_flow -->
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
``` — Sequence diagram showing the commit processing flow through the pipeline
- <!-- diagram_key: sequence_cross_repository_linking_flow -->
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
``` — Sequence diagram for cross-repository node linking process
- <!-- diagram_key: sequence_community_detection_flow -->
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
``` — Sequence diagram for community detection pipeline