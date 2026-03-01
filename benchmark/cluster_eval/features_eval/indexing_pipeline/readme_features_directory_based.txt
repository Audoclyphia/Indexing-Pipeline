## Features

- **Multi-Language Parsing**: Automatically parses Python, Java, and HTML files to extract code entities and relationships, building a comprehensive knowledge graph.
- **Semantic Knowledge Graph**: Constructs and manages a persistent knowledge graph (e.g., Neo4j) that represents code relationships, enabling complex queries and analysis.
- **Intelligent Clustering**: Groups related code elements using embedding similarity and LLM-generated semantic summaries, with support for both full and incremental clustering strategies.
- **AI-Powered Summarization**: Generates purpose and feature domain summaries for code nodes in batches, leveraging LLMs and code relationships for enhanced context.
- **Semantic Search & Retrieval**: Embeds code nodes into vector representations for efficient semantic search and retrieval capabilities.
- **Incremental Analysis**: Performs diff analysis to identify changed code nodes, enabling efficient updates to the knowledge graph and documentation.
- **Distributed Task Processing**: Orchestrates the documentation pipeline via RabbitMQ, allowing scalable, distributed execution of indexing and processing tasks.
- **Unified LLM Integration**: Provides a single interface for multiple LLM providers (e.g., HuggingFace, OpenRouter) with built-in retry logic, fallback, and usage tracking.
- **Observability & Benchmarking**: Includes comprehensive observability with OpenTelemetry (tracing, metrics) and a framework for benchmarking indexing and clustering approaches.
- **Flexible Configuration & Core Services**: Offers a unified configuration system, lazy-loaded services, and core data structures (schemas, entities, enums) for consistent application behavior.