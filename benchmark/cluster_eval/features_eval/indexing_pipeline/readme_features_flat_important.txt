## Features

- **Configurable Services**: Centralized settings class with lazy-loading for LLM, embedding, and knowledge graph services, ensuring efficient resource management.
- **LLM Integration**: Seamless interface with LLM providers like OpenRouter, handling API calls, token counting, and usage statistics.
- **Embedding Generation**: Convert text into high-quality vector embeddings using SentenceTransformer models for semantic analysis and search.
- **Knowledge Graph Persistence**: Store and query code relationships using a Neo4j-backed knowledge graph, enabling complex relationship analysis.
- **Smart Clustering**: Adaptive clustering strategy that intelligently switches between full reclustering and incremental assignment based on repository changes.
- **Structured Output Schemas**: Define and enforce structured outputs from LLMs with clear schemas for semantic summaries, nodes, and relationships.
- **Message Queue Integration**: Robust RabbitMQ service for managing asynchronous task queues, ensuring reliable message delivery and processing.
- **Performance Observability**: Built-in benchmarking and metrics collection to track operation duration and performance for continuous optimization.