# Contributing Guidelines

Guidelines for contributing to the Indexing Pipeline service.

The Indexing Pipeline is a Python-based service responsible for interpreting new commits, preparing and updating knowledge graphs, and generating semantic context for retrievals and generations. Contributions to this project help improve code parsing, community detection, semantic analysis, and graph management capabilities.

## Development

### Prerequisites

- Python 3.11
- pip (package manager)
- Docker (for containerized builds)

### Environment Setup

```bash
# Clone the repository
git clone <repository-url>
cd Indexing-pipeline

# Create a virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

The project uses `uv` for package management in Docker builds. For local development, `pip` is the primary package manager.

### Running the Service

The service entry point is `src/worker.py`, which processes messages from RabbitMQ:

```bash
python src/worker.py
```

### Docker Build

```bash
docker build -t indexing-pipeline .
docker run indexing-pipeline
```

The Dockerfile uses a multi-stage build with `python:3.11-slim` as the base image and installs dependencies via `uv`. It includes a health check that verifies Python runs without attempting to connect to RabbitMQ.

### Codebase Structure

The project is organized into the following top-level modules under `src/`:

- **`components/`** — Core pipeline components (parser, semantic engine, community detection, cross-repo linker, diff analysis, embedder, embedding enhancer, file checker, graph writer)
- **`services/`** — Service layer (LLM, knowledge graph, embedding, message queue, reranker)
- **`schemas/`** — Data models and enumerations (entities, enums, node, relation)
- **`core/`** — Configuration and observability
- **`pipeline/`** — Pipeline orchestration
- **`benchmarks/`** — Benchmarking tools for comparing approaches

### Architecture Overview

The following diagrams illustrate the system architecture and key class relationships. Refer to these when modifying components or adding new features.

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

### Available Scripts

No custom scripts or Makefile targets are currently defined. The project relies on standard Python tooling and Docker for builds.

### Code Formatting and Linting

No specific linting or formatting tools are configured in the repository. Contributors should follow consistent Python coding conventions.

### Pre-commit Hooks

No pre-commit hooks are configured.

## Testing

The project includes `pytest` as a dependency in `requirements.txt`. However, no test files are currently present in the repository.

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src

# Run a specific test file
pytest tests/test_example.py
```

### Test Structure

When tests are added, they should follow this structure:

```
tests/
├── test_parser.py
├── test_semantic_engine.py
├── test_community_detection.py
└── ...
```

### Writing Tests

When contributing new features or fixing bugs, add corresponding tests in a `tests/` directory at the project root. Test files should follow the `test_*.py` naming convention.

## Contributing

### Fork and Pull Request Workflow

1. Fork the repository
2. Create a feature branch from `main`
3. Implement changes and add tests
4. Ensure all tests pass
5. Submit a pull request

### Code Style Guidelines

No specific code style guidelines are documented for this project. Contributors should follow standard Python conventions (PEP 8).

### Commit Message Conventions

No specific commit message conventions are documented. Use clear, concise commit messages that describe the changes made.

### Reporting Issues

No specific issue tracker is documented. Issues should be reported via the repository's issue tracking system.