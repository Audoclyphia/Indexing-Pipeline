# Glossary

Key terms and concepts used throughout the Indexing Pipeline documentation.

---

| Term | Definition |
|---|---|
| **Knowledge Graph (KG)** | A property graph representing the entire codebase — its entities, relationships, metadata, and embeddings. Stored in Neo4j. |
| **Property Graph** | A graph model where both nodes and edges can carry typed key-value properties (metadata). |
| **Node** | A vertex in the Knowledge Graph representing a code entity (repository, file, class, function, endpoint, cluster, etc.). |
| **Edge / Relation** | A connection between two nodes encoding a structural or semantic relationship (CONTAINS, USES, INHERITS, DEPENDS, CALLS, BELONGS_TO). |
| **tree-sitter** | A language-agnostic parser generator that produces concrete syntax trees from source code. Used for deterministic structural extraction. |
| **AST (Abstract Syntax Tree)** | A tree representation of the syntactic structure of source code. tree-sitter produces concrete syntax trees, which are closely related. |
| **Stable URI** | A deterministic identifier assigned to each code entity, ensuring consistent tracking across indexing runs. |
| **Code Hash** | A hash of an entity's source code, used to detect whether the entity has changed between indexing runs. |
| **Semantic Generation** | The process of using an LLM to produce structured summaries describing each code entity's purpose and behavior. |
| **LLM-as-a-Judge** | A validation pattern where an LLM evaluates the quality of outputs (summaries) against predefined rubrics. |
| **Validation Batching** | Evaluating multiple summaries simultaneously in a single LLM call to improve throughput. |
| **Topology-Aware Batching** | Grouping structurally related nodes together when forming LLM batches, so the model receives coherent local context. |
| **Token Budget** | The maximum number of input tokens allowed per LLM batch (12,000 tokens, 20 nodes per batch in this system). |
| **Embedding** | A 768-dimensional dense vector representation of a node, computed using `all-mpnet-base-v2`. Stored on the node for similarity-based retrieval. |
| **`all-mpnet-base-v2`** | A Sentence-Transformers model used to generate embeddings. Produces 768-dimensional vectors. |
| **Cosine Similarity** | A metric measuring the angular similarity between two vectors. Used for matching outbound calls to inbound contracts. |
| **Louvain Algorithm** | A community detection algorithm that partitions a graph into groups of densely connected nodes. Used for module detection. |
| **PageRank** | A centrality algorithm that ranks nodes by importance based on the structure of incoming links. Used to select community representatives. |
| **Cluster / Module** | A high-level grouping of related code entities discovered via community detection. Materialized as CLUSTER nodes in the graph. |
| **Cross-Repo Candidate** | A node flagged during enrichment as participating in external communication (API calls, message queues). |
| **Outbound Calls** | Interaction signals representing HTTP/RPC calls made by an entity to external services. |
| **Inbound Contracts** | Interaction signals representing API routes, queue consumers, or event handlers exposed by an entity. |
| **Task Snapshot** | The set of added, modified, and deleted files that drives an incremental indexing run. |
| **Neo4j** | A native graph database used to persist the Knowledge Graph. |
| **Gemini 2.5 Flash-Lite** | A lightweight LLM variant used for the validation loop to maintain throughput at lower cost. |
| **Vector Prefiltering** | Using embedding similarity to narrow down candidate pairs before expensive LLM validation. |
| **Self-Correction Loop** | A retry mechanism where failed summaries are regenerated with the judge's critique as feedback (max 2 retries). |
