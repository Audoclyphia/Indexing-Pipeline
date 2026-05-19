# Cross-Repository Linking

This document describes how the Indexing Pipeline discovers and validates integration dependencies between repositories in the same project.

---

## Problem

In a multi-repository project (e.g., microservices), services communicate through HTTP APIs, RPC calls, and message queues. These integration points are invisible to single-repo static analysis. This phase makes them explicit in the Knowledge Graph.

---

## How Candidates Are Identified

During semantic generation (Phase 2.b), the LLM flags nodes participating in external communications with an **`is_cross_repo_candidate`** attribute and extracts two signal types:

| Signal Type | Description | Examples |
|---|---|---|
| **`outbound_calls`** | HTTP/RPC client calls made by this entity. | `POST /api/orders`, `grpc.OrderService.CreateOrder` |
| **`inbound_contracts`** | API routes, queue consumers exposed by this entity. | `GET /api/users/:id`, `queue: order.created` |

---

## Linking Process

### Step 1: Candidate Filtering

All `is_cross_repo_candidate` nodes are retrieved and separated into:
- **Sources**: Nodes with `outbound_calls`.
- **Destinations**: Nodes with `inbound_contracts`.

### Step 2: Vector Prefiltering

Interaction signals are encoded into dense embeddings and pairwise cosine similarity is computed across candidate pairs. Only pairs exceeding **t = 0.7** proceed to LLM validation.

> The 0.7 threshold was picked empirically to balance recall against LLM cost. It is a tunable hyperparameter.

### Step 3: LLM Validation

High-similarity pairs are submitted to an LLM for strict validation. The LLM must find **concrete interaction matches** — identical URL paths, matching event topics — not just semantic proximity. It outputs a confidence score and supporting evidence.

### Step 4: Persistence

Validated relations are stored in **Neo4j** as directed edges annotated with:
- `confidence`: LLM-assigned confidence score.
- `evidence`: Textual description of the matching evidence.

---

## Design Rationale

- **Why not exhaustive pairwise comparison?** O(n²) cross-repo scans are too expensive. Candidate filtering and vector prefiltering reduce the search space dramatically.
- **Why two-stage (vector + LLM)?** Vectors provide cheap broad recall; the LLM provides precise, evidence-based confirmation. Neither alone is sufficient.
