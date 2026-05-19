# Pipeline Phases in Detail

This document provides a comprehensive walkthrough of each stage in the Indexing Pipeline. For a high-level overview, see [Architecture Overview](./architecture-overview.md).

---

## Phase 1 — Project Decomposition

The pipeline begins by breaking a root project into its constituent repositories or sub-projects. Each repository is identified and queued as an independent unit for indexing.

In a monorepo or multi-repo project (e.g., a microservice architecture), this phase ensures that each service is processed in isolation before cross-repository relationships are established.

---

## Phase 2 — Repository Indexing

This is the core phase of the pipeline. It transforms raw source files into a repository-scoped, semantically enriched subgraph. The phase operates on a **task snapshot** — a set of added, modified, and deleted files — and proceeds through three sub-stages.

---

### (a) Files Processing

Structural entities and dependency relations are **deterministically extracted** from source syntax trees via static analysis. This is distinct from the probabilistic semantic inference used in later stages.

#### Step 1: File Triage and Classification

Each file in the task snapshot is classified by type:

- **Dependency manifests** (e.g., `package.json`, `requirements.txt`, `pom.xml`) are converted into file nodes connected via `DEPENDS` relations to the packages they declare.
- **Source files** are tagged by programming language and routed to the appropriate parser.
- Other file types (configuration, documentation, etc.) are handled according to their relevance.

#### Step 2: Language-Aware Parsing, Linking, and Validation

A **language-agnostic tree-sitter layer** performs structural extraction:

- **Parsing**: tree-sitter grammars parse source files into ASTs, from which entities (classes, functions, interfaces) and code-level relations (USES, INHERITS) are extracted.
- **Language support**: Currently supports Python, Java, and JavaScript. The system is extensible — new languages are added by providing tree-sitter grammars and entity-mapping configurations.
- **Stable URI assignment**: Each extracted entity receives a deterministic URI for consistent tracking across indexing runs.
- **Cross-file reference resolution**: Imports and references that span multiple files are resolved into graph edges.
- **Validation pass**: A final validation enforces:
  - URI integrity (no dangling references).
  - Relation endpoint existence (both source and target nodes exist).
  - Duplicate removal.

#### Step 3: Incremental Indexing (Update Mode)

When running in update mode (as opposed to full initialization), the system avoids re-indexing the entire repository:

1. New tree-sitter output is compared against existing graph nodes using **code hashes**.
2. Each node is classified as **added**, **modified**, or **deleted**.
3. Stale outgoing relations from modified/deleted nodes are dropped.
4. New and updated nodes and relations are written to the graph.

> See [Incremental Indexing](./incremental-indexing.md) for a deeper exploration of this mechanism.

---

### (b) Nodes Enrichment

After structural parsing, each node is enriched through three sequential steps: semantic generation, validation, and embedding.

#### Step 1: Semantic Generation

Nodes are organized into batches for LLM processing using a **topology-aware, token-budget-aware strategy**:

- **Topology-aware grouping**: Structurally related nodes (e.g., a class and its methods) are batched together so the LLM receives coherent local context.
- **Token budget**: Each batch is capped at **12,000 input tokens** and **20 nodes** to stay within model limits while maximizing throughput.
- **LLM output**: For each node, the LLM produces a structured summary capturing:
  - A **semantic description** of what the entity does.
  - **External interaction signals** — specifically, outbound API calls (`outbound_calls`) and inbound contracts (`inbound_contracts`) the entity participates in.
  - A **`is_cross_repo_candidate`** flag for entities that appear to communicate with external services.

#### Step 2: Semantic Validation and Self-Correction

All generated summaries undergo an **LLM-as-a-judge** validation step:

- **Validation batching**: Multiple summaries are evaluated simultaneously by the judge model, improving throughput.
- **Rubrics**: The judge assesses each summary against criteria including:
  - **Truthfulness** — Does the summary accurately reflect the code?
  - **Conciseness** — Is the summary appropriately brief?
  - **Structural context alignment** — Does the summary correctly reference the entity's position in the code structure?
- **Self-correction loop**: Summaries that fail validation trigger regeneration, with the judge's critique included as feedback. A strict ceiling of **two retries** is enforced; after that, the highest-scoring attempt is used as a fallback.
- **Cost optimization**: The validation loop is routed to a **lightweight model** (e.g., Gemini 2.5 Flash-Lite) to maintain throughput without excessive cost.

#### Step 3: Embedding Generation

A **unified 768-dimensional dense vector** is computed for each node:

- **Model**: `all-mpnet-base-v2` from the Sentence-Transformers library.
- **Input**: A composite of the node's fields — name, type, code structure, and LLM-generated summary.
- **Storage**: The embedding is stored directly on the node as a property, enabling similarity-based retrieval from within the graph without an external vector store.

---

### (c) High-Level Module Detection

Beyond individual code entities, the pipeline discovers **high-level functional modules** that expose the architectural structure of the codebase.

#### Step 1: Community Discovery

The **Louvain algorithm** partitions the repository's graph into functional communities:

- The algorithm operates on the structural edges (CONTAINS, USES, INHERITS, DEPENDS) to identify tightly connected clusters of entities.
- **Representative selection**: Within each community, **PageRank centrality** is computed over the structural subgraph. The highest-ranked nodes — those most central and influential — are selected as community representatives.
- **Module summarization**: Representative nodes are passed to the LLM, which generates a high-level summary describing the module's purpose and responsibilities.

#### Step 2: Cluster Materialization

Detected communities are written to the graph as **CLUSTER nodes**:

- Each cluster node contains the module's summary and metadata.
- **Membership edges** (BELONGS_TO) link individual code entities to their parent cluster.
- This produces an explicit **modular layer** on top of the code graph, making architectural boundaries queryable.

#### Step 3: Initialization vs. Update Handling

- **Initialization**: Full community detection runs over the entire repository graph.
- **Update**: Changed nodes are first assigned incrementally to existing communities. Full re-clustering is triggered **only** when the scope of changes exceeds a predefined threshold — balancing accuracy against computational cost.

---

## Phase 3 — Cross-Repository Linking

After all repositories have been indexed independently, the pipeline resolves integration dependencies between them.

> This phase is documented in detail in [Cross-Repository Linking](./cross-repo-linking.md).

**In brief:**
1. Candidate nodes flagged during enrichment (`is_cross_repo_candidate`) are retrieved.
2. Outbound call signals and inbound contract signals are matched using vector similarity.
3. High-similarity pairs are validated by an LLM for concrete interaction evidence.
4. Confirmed links are persisted as directed edges with confidence scores and evidence.

---

## Phase 4 — Graph Persistence

The fully linked Knowledge Graph — containing all nodes, edges, properties, summaries, embeddings, and cross-repo links — is persisted to **Neo4j**.

The graph is now ready for downstream consumption by services such as:
- Semantic code search and retrieval.
- Impact analysis for code changes.
- AI-assisted code understanding and generation.
- Architectural visualization and documentation.
