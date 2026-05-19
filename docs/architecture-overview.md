# Architecture Overview

This document describes the high-level architecture of the Indexing Pipeline and how its four phases work together to produce a complete Knowledge Graph.

---

## System Purpose

The Indexing Pipeline ingests a root software project — potentially composed of multiple repositories (e.g., a microservice architecture) — and produces a **Knowledge Graph (KG)** that captures:

- **Structural information**: files, classes, functions, interfaces, and their containment/dependency relationships.
- **Semantic information**: LLM-generated summaries describing what each entity does.
- **Embeddings**: dense vector representations stored directly on graph nodes, enabling similarity-based retrieval without an external vector store.
- **Cross-repository links**: integration dependencies between services (HTTP calls, message queues, shared contracts).

---

## The Four Pipeline Phases

The pipeline executes four sequential phases to transform raw source code into a fully linked Knowledge Graph.

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Indexing Pipeline                            │
│                                                                     │
│  Phase 1              Phase 2              Phase 3       Phase 4    │
│  ┌──────────┐   ┌──────────────────┐   ┌───────────┐   ┌────────┐  │
│  │ Project   │──▶│ Repository       │──▶│ Cross-Repo│──▶│ Graph  │  │
│  │ Decomp.   │   │ Indexing         │   │ Linking   │   │ Persist│  │
│  └──────────┘   └──────────────────┘   └───────────┘   └────────┘  │
│                                                                     │
│  Break project    Index each repo       Connect repos    Save the   │
│  into repos       independently         via shared       final KG   │
│                                         interfaces                  │
└─────────────────────────────────────────────────────────────────────┘
```

### Phase 1 — Project Decomposition

The root project is broken down into its constituent parts (individual repositories or sub-projects). Each part is identified and prepared as an independent unit for indexing.

### Phase 2 — Repository Indexing

Each repository is indexed independently. This is the most complex phase and consists of three sub-stages:

| Sub-stage | What it does |
|---|---|
| **(a) Files Processing** | Parses source files using tree-sitter, extracts structural entities and dependency relations, resolves cross-file references. |
| **(b) Nodes Enrichment** | Enriches each node with LLM-generated semantic summaries, validates them, and computes embedding vectors. |
| **(c) Module Detection** | Discovers high-level functional modules via community detection algorithms over the graph structure. |

> See [Pipeline Phases in Detail](./pipeline-phases.md) for a comprehensive walkthrough.

### Phase 3 — Cross-Repository Linking

Integration dependencies between repositories are discovered and validated. The system identifies entities that participate in external communication (outbound HTTP calls, API routes, message queue consumers) and uses a combination of vector similarity and LLM validation to establish cross-repo edges.

> See [Cross-Repository Linking](./cross-repo-linking.md) for the full process.

### Phase 4 — Graph Persistence

The fully linked Knowledge Graph — with all nodes, edges, metadata, summaries, and embeddings — is persisted to Neo4j for downstream consumption.

---

## Key Technologies

| Component | Technology | Role |
|---|---|---|
| **Structural parsing** | tree-sitter | Language-agnostic AST parsing for extracting code entities and relations. |
| **Graph database** | Neo4j | Stores the Knowledge Graph as a property graph with nodes, edges, and metadata. |
| **Semantic generation** | LLM (e.g., Gemini) | Produces structured summaries and validates them for accuracy. |
| **Embedding model** | `all-mpnet-base-v2` (Sentence-Transformers) | Generates 768-dimensional dense vectors for similarity-based retrieval. |
| **Community detection** | Louvain algorithm | Partitions the graph into functional module groups. |
| **Centrality ranking** | PageRank | Selects representative nodes within each detected community. |

---

## Initialization vs. Update

The pipeline supports two modes of operation:

- **Initialization mode**: Full indexing of an entire project from scratch. All files are parsed, all nodes enriched, full community detection runs.
- **Update mode**: Incremental indexing based on a task snapshot of changed files (added, modified, deleted). Only affected nodes are re-processed, and community assignments are updated incrementally when possible.

> See [Incremental Indexing](./incremental-indexing.md) for details on how updates are handled efficiently.

---

## Data Flow Summary

```
Source Code
    │
    ▼
┌──────────────┐
│ tree-sitter   │  ──▶  Structural nodes + dependency edges
│ static parse  │
└──────────────┘
    │
    ▼
┌──────────────┐
│ LLM semantic  │  ──▶  Summaries + interaction signals
│ enrichment    │
└──────────────┘
    │
    ▼
┌──────────────┐
│ LLM-as-judge  │  ──▶  Validated, self-corrected summaries
│ validation    │
└──────────────┘
    │
    ▼
┌──────────────┐
│ Embedding     │  ──▶  768-d vectors stored on nodes
│ generation    │
└──────────────┘
    │
    ▼
┌──────────────┐
│ Community     │  ──▶  Module/cluster layer over the graph
│ detection     │
└──────────────┘
    │
    ▼
┌──────────────┐
│ Cross-repo    │  ──▶  Inter-service integration edges
│ linking       │
└──────────────┘
    │
    ▼
┌──────────────┐
│ Neo4j         │  ──▶  Persisted Knowledge Graph
│ persistence   │
└──────────────┘
```
