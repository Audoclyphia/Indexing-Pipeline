## Features

- **Multi-Language Code Parsing**: Extract code structure and relationships from Python, Java, JavaScript, and HTML source files by traversing Abstract Syntax Trees (ASTs) to build a detailed, structured graph representation.
- **Semantic Knowledge Graph**: Persist parsed code, dependencies, and metadata into a graph database (e.g., Neo4j), managing nodes, relationships, and schema constraints for a clean, queryable codebase model.
- **Smart Semantic Clustering**: Group related code elements using advanced algorithms (HDBSCAN, UMAP) and Louvain-based community detection, with intelligent strategies for full or incremental reclustering.
- **LLM-Powered Summarization**: Generate high-level semantic descriptions for code snippets and clusters using Large Language Models, with smart batching to optimize token usage and API efficiency.
- **Graph-Enhanced Embeddings**: Boost node embeddings with GraphSAGE, leveraging neighborhood structure from the knowledge graph for advanced similarity search and analysis, with both standalone and database-native implementations.
- **Orchestrated Indexing Pipeline**: Coordinate the entire documentation and analysis workflow—from file parsing and diff analysis to embedding generation and graph storage—for both full and incremental updates.
- **OpenTelemetry Observability**: Benchmark performance and trace execution across the system with decorator-based instrumentation, collecting and exporting detailed metrics for observability.
- **Robust LLM Integration**: Interface with multiple LLM providers (OpenRouter, Google Gemini, HuggingFace) through a standardized client, handling API calls, token counting, and usage statistics.
- **Message Queue Coordination**: Manage asynchronous task processing and result publication via a unified RabbitMQ service, using protobuf for efficient serialization and deserialization of tasks and data.
- **Data Validation & Integrity**: Ensure the quality of the knowledge graph by validating node and relationship structures, removing duplicates, and maintaining a consistent, error-free graph state.