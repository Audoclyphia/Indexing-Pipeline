# Incremental Indexing

This document explains how the Indexing Pipeline handles code changes efficiently without full re-indexing.

---

## Overview

The pipeline supports two modes of operation:

| Mode | When Used | Behavior |
|---|---|---|
| **Initialization** | First-time indexing of a repository. | Full parse, enrichment, and community detection over all files. |
| **Update** | Subsequent runs after code changes. | Only changed entities are re-processed; existing graph is patched. |

---

## How Incremental Updates Work

### File-Level Change Detection

The pipeline operates on a **task snapshot** — a set of files classified as added, modified, or deleted. This snapshot drives which files enter the parsing stage.

### Entity-Level Change Detection

After tree-sitter parses the changed files, the new output is compared against existing graph nodes using **code hashes**:

1. Each entity's source code is hashed deterministically.
2. The new hash is compared against the stored hash on the existing graph node.
3. Each entity is classified as:
   - **Added** — new entity not present in the graph.
   - **Modified** — entity exists but its code hash has changed.
   - **Deleted** — entity exists in the graph but is no longer in the source.

### Graph Patching

- **Added nodes**: Inserted into the graph with their structural relations.
- **Modified nodes**: Updated in place. Stale outgoing relations are dropped and replaced with newly extracted ones.
- **Deleted nodes**: Removed from the graph along with their relations.

### Incremental Enrichment

Only added and modified nodes go through the semantic generation, validation, and embedding pipeline. Unchanged nodes retain their existing summaries and embeddings.

### Incremental Community Detection

- Changed nodes are first assigned **incrementally** to existing communities.
- Full re-clustering is triggered **only** when the scope of changes exceeds a predefined threshold.
- This avoids expensive full-graph community detection on every small code change.

---

## Why This Matters

For large codebases, full re-indexing can be time-consuming and costly (due to LLM calls for enrichment). Incremental indexing ensures that:

- **Latency stays low**: Only changed code is processed.
- **LLM costs are controlled**: Summaries and validations are only generated for new or modified entities.
- **Graph consistency is maintained**: Stale relations and deleted entities are cleaned up automatically.
