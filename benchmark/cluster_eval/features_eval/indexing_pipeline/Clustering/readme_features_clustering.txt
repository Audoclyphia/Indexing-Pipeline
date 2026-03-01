## Features

- **Knowledge Graph Construction**: Build and persist a unified knowledge graph for software repositories, capturing nodes, relationships, dependencies, and file hierarchies for structured code analysis.
- **Multi-Language Code Parsing**: Analyze source files from Python, Java, JavaScript, and more to extract structural elements (classes, functions, methods) and logical relationships (imports, inheritance, calls) into a dependency graph.
- **Semantic Code Embeddings**: Generate vector representations for code nodes using specialized models, combining metadata and snippets for efficient semantic search and retrieval.
- **Graph-Based Clustering**: Apply unsupervised clustering algorithms (e.g., HDBSCAN, Louvain) to identify feature-level communities and group related code nodes based on semantic similarity and graph structure.
- **Smart Clustering Strategy**: Dynamically choose between full reclustering and incremental assignment based on repository change statistics for optimal performance.
- **LLM-Powered Summarization**: Batch-process code nodes to generate structured semantic summaries (purpose, features) using LLMs with intelligent token optimization.
- **Neo4j Graph Persistence**: Store and query the knowledge graph using Neo4j with enforced schema, vector indexing, and efficient node/relationship management.
- **Observability & Benchmarking**: Instrument functions for tracing, performance monitoring, and error tracking via OpenTelemetry, with a comprehensive benchmarking framework for comparing clustering strategies and exporting results.
- **Unified Query Interface**: Retrieve nodes and relationships from the knowledge graph via single or batch queries for efficient data access.
- **Comprehensive Deletion & Validation**: Remove individual nodes, relationships, or bulk outgoing links, while ensuring data integrity through validation, normalization, and deduplication before insertion.
- **LLM Integration & Monitoring**: Integrate with LLM services (e.g., OpenRouter, HuggingFace) with caching, automatic retries, token counting, and detailed usage statistics tracking.
- **Message Queue Communication**: Manage asynchronous messaging via RabbitMQ with protobuf serialization, connection handling, and extensible message processing.
- **gRPC Service Infrastructure**: Provide gRPC client/server capabilities and protocol buffer definitions for documentation services, enabling efficient remote procedure calls.
- **File Analysis & Filtering**: Scan repository changes to identify and categorize files by language, detect dependencies, and exclude irrelevant files based on configurable rules.
- **Task & Repository Data Modeling**: Define data structures for tasks, repositories, and file changes, including validation for priorities and change categorization to support pipeline processing.