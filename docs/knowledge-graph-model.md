# Knowledge Graph Model

This document describes the data model of the Knowledge Graph (KG) produced by the Indexing Pipeline — the types of nodes, edges, metadata, and how embeddings are integrated.

---

## Graph Paradigm

The Knowledge Graph is modeled as a **property graph**, where:

- **Nodes** represent discrete code entities.
- **Edges** encode structural and semantic relationships between entities.
- **Properties** are typed key-value pairs attached to both nodes and edges, carrying metadata, summaries, and embeddings.

The graph is stored in **Neo4j**, a native graph database that supports efficient traversal, pattern matching, and property-based filtering.

---

## Node Types

The following entity types are represented as nodes in the graph:

| Node Type | Description |
|---|---|
| **Repository** | A single code repository within the project. Acts as the top-level container for all entities within it. |
| **File** | A source file or configuration/manifest file within a repository. |
| **Module** | A logical grouping of related code entities (e.g., a Python module or a directory-level namespace). |
| **Class** | A class definition extracted from source code. |
| **Interface** | An interface or abstract contract (e.g., Java interfaces, TypeScript interfaces). |
| **Function** | A standalone function or a method within a class. |
| **Endpoint** | An HTTP route, RPC handler, or message queue consumer/producer — representing an externally accessible entry point. |
| **Cluster** | A high-level module discovered via community detection. Represents a functional grouping of related entities. |

---

## Edge Types

Edges encode relationships between nodes. They are broadly divided into **structural** and **semantic** categories.

### Structural Relations

These are deterministically extracted from source code via static analysis.

| Edge Type | Description | Example |
|---|---|---|
| **CONTAINS** | Containment / parent-child hierarchy. | Repository → File, File → Class, Class → Function |
| **DEPENDS** | Dependency declared in a manifest or import. | File → external package (from `package.json`, `requirements.txt`) |
| **USES** | Code-level usage or invocation. | Function A calls Function B. |
| **INHERITS** | Inheritance or implementation. | Class A extends Class B. |

### Semantic / Cross-Repo Relations

These are discovered through LLM-assisted analysis during enrichment and cross-repo linking.

| Edge Type | Description | Example |
|---|---|---|
| **CALLS** | Cross-repository integration call. | Service A's HTTP client → Service B's API endpoint. |
| **BELONGS_TO** | Membership in a detected cluster/module. | Function → Cluster node. |

> Cross-repo edges carry additional properties: a **confidence score** and **supporting evidence** documenting why the link was established.

---

## Node Properties

Every node carries a set of typed metadata properties. The exact fields vary by node type, but common properties include:

| Property | Type | Description |
|---|---|---|
| `uri` | String | A stable, deterministic identifier for the entity. Used for tracking across indexing runs. |
| `name` | String | Human-readable name of the entity. |
| `type` | String | The node type (e.g., `class`, `function`, `file`). |
| `language` | String | Programming language of the source file. |
| `code_hash` | String | Hash of the entity's source code. Used for incremental change detection. |
| `summary` | String | LLM-generated semantic description of the entity. |
| `embedding` | Float[768] | Dense vector representation computed from the node's composite fields. |
| `is_cross_repo_candidate` | Boolean | Flag indicating whether the entity participates in external communication. |
| `outbound_calls` | String[] | Extracted outbound interaction signals (HTTP/RPC calls made by this entity). |
| `inbound_contracts` | String[] | Extracted inbound interaction signals (API routes, queue consumers exposed by this entity). |

---

## Embedding Strategy

### Unified Embedding

Each node stores a single **768-dimensional dense vector** computed using the `all-mpnet-base-v2` model from the Sentence-Transformers library. The embedding is derived from a **composite** of the node's fields — combining source-level context (name, signature, code structure) with LLM-generated summaries.

### Why On-Node Embeddings?

Storing embeddings directly on graph nodes enables a **joint syntactic-semantic representation** within a single graph. This eliminates the need for an external vector store and allows similarity-based retrieval to be performed alongside graph traversals in a unified query.

### Retrieval

Similarity-based retrieval is performed by computing cosine similarity between the query embedding and node embeddings. This can be used for:

- Finding semantically similar functions or classes across the codebase.
- Matching outbound calls to inbound contracts during cross-repo linking.
- Powering semantic search over the Knowledge Graph.

---

## Stable URIs

Every entity is assigned a **stable URI** that serves as its deterministic identifier across indexing runs. This is critical for:

- **Incremental indexing**: comparing new parse output against existing nodes to detect additions, modifications, and deletions.
- **Cross-file reference resolution**: linking entities that reference each other across files.
- **Validation**: enforcing URI integrity and ensuring all relation endpoints point to existing nodes.
