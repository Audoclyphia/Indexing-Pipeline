import logging
from typing import List

from src.core.config import Settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Filtering configuration
# ---------------------------------------------------------------------------
# Node kinds to EXCLUDE – these have no meaningful text_embedding or
# represent synthetic/structural-only nodes.
#   REPOSITORY  – single root node, no code or summary
#   CLUSTER     – aggregation node with centroid, not a real code unit
#   MODULE      – represents a folder/directory, purely structural
EXCLUDED_KINDS: List[str] = ["REPOSITORY", "CLUSTER", "MODULE"]

# Note: FILE nodes come in two flavours:
#   • Dependency files (requirements.txt, pom.xml …) – these never go
#     through semantic/embedding generation so they have no text_embedding
#     and are automatically filtered out by the IS NOT NULL check.
#   • Code files (.py, .java …) – these DO have text_embedding and are
#     included in the projection.

# Relation types to INCLUDE – only edges that carry semantic / structural
# meaning between code symbols.
#   CONTAINS    – hierarchical: FILE→CLASS, CLASS→FUNCTION
#   USES        – call-site / import dependency
#   INHERITS    – class inheritance
#   IMPLEMENTS  – interface implementation
INCLUDED_RELATIONS: List[str] = ["CONTAINS", "USES", "INHERITS", "IMPLEMENTS"]


class GraphEmbeddingEnhancer:
    """
    Produces a **graph_embedding** for every eligible node by running
    Neo4j GDS GraphSAGE over the persisted knowledge graph.

    The embedding fuses each node's ``text_embedding`` (768-d semantic
    vector) with the embeddings of its graph neighbours, giving a
    neighbourhood-aware representation useful for similarity search,
    clustering, and downstream retrieval.

    **Filtering**
    * Only nodes with a ``text_embedding`` *and* an eligible ``kind``
      (FILE, CLASS, INTERFACE, FUNCTION, ENDPOINT) are projected.
      MODULE (folder) nodes, REPOSITORY, and CLUSTER nodes are excluded.
      Dependency FILE nodes (e.g. requirements.txt) are automatically
      excluded because they never receive a text_embedding.
    * Only semantic relations (USES, INHERITS, IMPLEMENTS, CONTAINS)
      are projected — structural-only links (DEPENDS, BELONGS_TO) are
      excluded.
    * Relationships are projected **undirected** so influence flows
      both ways (e.g. if A USES B, B also informs A's embedding).

    **Hyperparameters** (tuned for a mid-size code KG, 768-d features)
    * ``embeddingDimension 256``  – compressed representation that still
      retains neighbourhood signal.
    * ``aggregator 'mean'``       – smooth, equal-weight aggregation;
      appropriate when relationship importance is roughly uniform.
    * ``activationFunction 'relu'`` – avoids vanishing-gradient issues
      that ``sigmoid`` suffers from.
    * ``sampleSizes [10, 5]``     – 2-hop sampling: 10 direct neighbours
      then 5 at hop-2.  Code graphs are typically sparse (5-15 edges per
      node), so large samples would mostly re-sample the same nodes.
    * ``epochs 10``               – enough passes for convergence on a
      graph of a few hundred to a few thousand nodes.
    * ``learningRate 0.003``      – lower than default (0.1) for stable
      training with high-dimensional input features.
    * ``batchSize 100``           – keeps memory bounded; fine-tunable
      upward for very large repos.
    * ``tolerance 1e-4``          – early-stop when loss improvement is
      negligible, prevents overfitting.
    * ``negativeSampleWeight 1.0``– balanced negative-sampling weight;
      the default 20.0 over-penalises and distorts the embedding space.
    * ``searchDepth 3``           – random-walk depth for negative
      sampling; 3 is enough in a small-diameter code graph.

    Runs **after** the graph-writer phase so every node and relation is
    already stored in Neo4j.
    """

    def __init__(self, config: Settings, embedding_dimension: int = 256):
        self.config = config
        self.kg = config.get_knowledge_graph()
        self.repo_name = config.repository.full_name
        self.embedding_dimension = embedding_dimension

        # Unique GDS resource names scoped to this repository
        safe_name = (
            self.repo_name
            .replace("/", "_")
            .replace("-", "_")
            .replace(".", "_")
        )
        self.graph_name = f"graphsage_{safe_name}"
        self.model_name = f"graphsage_model_{safe_name}"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def enhance(self) -> None:
        """Run the full GraphSAGE pipeline: project ➜ train ➜ write ➜ cleanup."""
        try:
            self._cleanup()

            node_count = self._project_graph()
            if node_count < 2:
                logger.warning(
                    "Not enough eligible nodes (%d) to run GraphSAGE. Skipping.",
                    node_count,
                )
                return

            self._train_graphsage()
            self._write_embeddings()
            self._ensure_vector_index()

            logger.info("Graph embedding enhancement completed successfully.")
        except Exception as e:
            logger.error("Graph embedding enhancement failed: %s", e)
            raise
        finally:
            self._cleanup()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _project_graph(self) -> int:
        """
        Project the filtered repository sub-graph into GDS in-memory
        using Cypher aggregation (``gds.graph.project()``).

        * Nodes  – KGNode with text_embedding, excluding EXCLUDED_KINDS
        * Edges  – only INCLUDED_RELATIONS, projected **undirected**
        """
        included_rels_pattern = "|".join(INCLUDED_RELATIONS)

        cypher = (
            f"MATCH (source:KGNode)-[r:{included_rels_pattern}]->(target:KGNode) "
            "WHERE source.text_embedding IS NOT NULL "
            "AND target.text_embedding IS NOT NULL "
            "AND source.uri CONTAINS $repo "
            "AND target.uri CONTAINS $repo "
            "AND NOT source.kind IN $excludedKinds "
            "AND NOT target.kind IN $excludedKinds "
            "WITH gds.graph.project("
            "  $graphName, "
            "  source, "
            "  target, "
            "  { "
            "    sourceNodeProperties: source { .text_embedding }, "
            "    targetNodeProperties: target { .text_embedding } "
            "  }, "
            "  { undirectedRelationshipTypes: ['*'], memory: '2GB' }"
            ") AS g "
            "RETURN g.graphName AS graphName, "
            "g.nodeCount AS nodeCount, "
            "g.relationshipCount AS relationshipCount"
        )

        result = self.kg.query(
            cypher,
            {
                "graphName": self.graph_name,
                "repo": self.repo_name,
                "excludedKinds": EXCLUDED_KINDS,
            },
        )

        node_count = result[0]["nodeCount"] if result else 0
        rel_count = result[0]["relationshipCount"] if result else 0
        logger.info(
            "GDS graph projected — %d nodes, %d relationships "
            "(excluded kinds: %s, included rels: %s)",
            node_count,
            rel_count,
            EXCLUDED_KINDS,
            INCLUDED_RELATIONS,
        )
        return node_count

    def _train_graphsage(self) -> None:
        """Train GraphSAGE with hyperparameters tuned for code knowledge graphs."""
        result = self.kg.query(
            "CALL gds.beta.graphSage.train($graphName, {"
            "  modelName: $modelName,"
            "  featureProperties: ['text_embedding'],"
            "  embeddingDimension: $embDim,"
            "  aggregator: 'mean',"
            "  activationFunction: 'relu',"
            "  sampleSizes: [10, 5],"
            "  batchSize: 100,"
            "  epochs: 10,"
            "  learningRate: 0.003,"
            "  tolerance: 0.0001,"
            "  negativeSampleWeight: 1.0,"
            "  searchDepth: 3"
            "}) YIELD modelInfo "
            "RETURN modelInfo.metrics AS metrics",
            {
                "graphName": self.graph_name,
                "modelName": self.model_name,
                "embDim": self.embedding_dimension,
            },
        )
        if result:
            logger.info("GraphSAGE model trained — metrics: %s", result[0].get("metrics"))
        else:
            logger.info("GraphSAGE model trained successfully.")

    def _write_embeddings(self) -> None:
        """Write the learned graph embeddings back to Neo4j nodes."""
        result = self.kg.query(
            "CALL gds.beta.graphSage.write($graphName, {"
            "  modelName: $modelName,"
            "  writeProperty: 'graph_embedding'"
            "}) YIELD nodePropertiesWritten "
            "RETURN nodePropertiesWritten",
            {
                "graphName": self.graph_name,
                "modelName": self.model_name,
            },
        )
        written = result[0]["nodePropertiesWritten"] if result else 0
        logger.info("Graph embeddings written to %d nodes.", written)

    def _ensure_vector_index(self) -> None:
        """Create a vector index on graph_embedding for similarity search."""
        cypher = f"""
        CREATE VECTOR INDEX kg_graph_embedding_vector_idx IF NOT EXISTS
        FOR (n:KGNode)
        ON (n.graph_embedding)
        OPTIONS {{
          indexConfig: {{
            `vector.dimensions`: {self.embedding_dimension},
            `vector.similarity_function`: 'cosine'
          }}
        }}
        """
        try:
            self.kg.query(cypher)
        except Exception:
            pass

    def _cleanup(self) -> None:
        """Drop the GDS model and graph projection if they exist."""
        # Drop model
        try:
            result = self.kg.query(
                "CALL gds.model.exists($name) YIELD exists RETURN exists",
                {"name": self.model_name},
            )
            if result and result[0].get("exists"):
                self.kg.query(
                    "CALL gds.model.drop($name) YIELD modelInfo RETURN modelInfo",
                    {"name": self.model_name},
                )
        except Exception:
            pass

        # Drop graph projection
        try:
            result = self.kg.query(
                "CALL gds.graph.exists($name) YIELD exists RETURN exists",
                {"name": self.graph_name},
            )
            if result and result[0].get("exists"):
                self.kg.query(
                    "CALL gds.graph.drop($name) YIELD graphName RETURN graphName",
                    {"name": self.graph_name},
                )
        except Exception:
            pass
