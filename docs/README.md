# Indexing Pipeline — Documentation

Welcome to the **Indexing Pipeline** documentation. This guide is designed for new team members and contributors who need to understand how the system works at a conceptual and architectural level.

---

## What Is the Indexing Pipeline?

The Indexing Pipeline is a service that transforms a software codebase into a structured **Knowledge Graph (KG)**. The graph captures code entities (repositories, files, classes, functions, endpoints, etc.) and the relationships between them (containment, dependency, inheritance, cross-service calls). The resulting graph powers downstream tasks such as semantic code search, impact analysis, and AI-assisted code understanding.

---

## Documentation Map

| Document | Description |
|---|---|
| [Architecture Overview](./architecture-overview.md) | High-level system design, the four pipeline phases, and how they connect. |
| [Knowledge Graph Model](./knowledge-graph-model.md) | Node types, edge types, metadata schema, and embedding strategy. |
| [Pipeline Phases in Detail](./pipeline-phases.md) | Deep dive into each phase: project decomposition, repository indexing, cross-repo linking, and graph persistence. |
| [Cross-Repository Linking](./cross-repo-linking.md) | How the system discovers and validates integration dependencies across repositories. |
| [Incremental Indexing](./incremental-indexing.md) | How updates are handled without full re-indexing. |
| [Glossary](./glossary.md) | Key terms, abbreviations, and concepts used throughout the system. |

---

## Quick Start for New Members

1. **Start with** [Architecture Overview](./architecture-overview.md) to understand the big picture — what goes in, what comes out, and the four phases the pipeline executes.
2. **Read** [Knowledge Graph Model](./knowledge-graph-model.md) to understand the data model: what nodes and edges look like, what metadata they carry, and how embeddings are stored.
3. **Deep dive into** [Pipeline Phases in Detail](./pipeline-phases.md) for a thorough walkthrough of every stage — from file parsing to module detection.
4. **Explore** [Cross-Repository Linking](./cross-repo-linking.md) if your work involves multi-service or microservice projects.
5. **Review** [Incremental Indexing](./incremental-indexing.md) to understand how the system handles code changes efficiently.
6. **Refer to** the [Glossary](./glossary.md) whenever you encounter unfamiliar terms.

---

## Key Design Principles

- **Graph-native storage.** All structural and semantic information lives in a single property graph — no external vector store is needed.
- **Language-agnostic parsing.** The system uses tree-sitter grammars, making it extensible to new languages by adding grammars and mappings.
- **Incremental by default.** The pipeline is designed to handle updates efficiently, only re-processing what has changed.
- **LLM-enriched, statically grounded.** Structural relations are extracted deterministically via static analysis; semantic enrichment is layered on top via LLM inference with validation.
