import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import SAGEConv

from src.core.config import Settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Filtering configuration
# ---------------------------------------------------------------------------
EXCLUDED_KINDS: List[str] = ["REPOSITORY", "CLUSTER", "MODULE"]

INCLUDED_RELATIONS: List[str] = ["CONTAINS", "USES", "INHERITS", "IMPLEMENTS"]


# ---------------------------------------------------------------------------
# GraphSAGE model (PyTorch Geometric)
# ---------------------------------------------------------------------------
class GraphSAGEModel(torch.nn.Module):
    """2-layer GraphSAGE encoder."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels, aggr="mean")
        self.conv2 = SAGEConv(hidden_channels, out_channels, aggr="mean")

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x, edge_index)
        return x


# ---------------------------------------------------------------------------
# Unsupervised loss (negative sampling)
# ---------------------------------------------------------------------------
def unsupervised_loss(
    z: torch.Tensor,
    edge_index: torch.Tensor,
    num_neg_samples: int = 5,
) -> torch.Tensor:
    """
    Contrastive loss: connected nodes should have similar embeddings,
    random pairs should have dissimilar embeddings.
    """
    # Positive samples — edges that exist
    src, dst = edge_index
    pos_score = (z[src] * z[dst]).sum(dim=1)
    pos_loss = -F.logsigmoid(pos_score).mean()

    # Negative samples — random node pairs
    num_nodes = z.size(0)
    neg_src = src.repeat_interleave(num_neg_samples)
    neg_dst = torch.randint(0, num_nodes, (neg_src.size(0),), device=z.device)
    neg_score = (z[neg_src] * z[neg_dst]).sum(dim=1)
    neg_loss = -F.logsigmoid(-neg_score).mean()

    return pos_loss + neg_loss


class GraphEmbeddingEnhancer:
    """
    Produces a **graph_embedding** for every eligible node by running
    GraphSAGE (PyTorch Geometric) over data fetched from Neo4j.

    Works on **any** Neo4j tier (including AuraDB Free) because all
    computation happens client-side in Python — Neo4j is only used
    for reading the graph and writing back the embeddings.

    **Pipeline**: fetch → build PyG Data → train → infer → write back

    **Hyperparameters** (tuned for mid-size code KG, 768-d features)
    * ``embedding_dimension 256`` – output dim
    * ``hidden_channels 512``     – intermediate layer width
    * ``epochs 50``               – training epochs
    * ``learning_rate 0.003``     – Adam LR
    * ``batch_size 256``          – mini-batch for NeighborLoader
    * ``num_neighbors [10, 5]``   – 2-hop sampling sizes
    """

    def __init__(
        self,
        config: Settings,
        embedding_dimension: int = 256,
        hidden_channels: int = 512,
        epochs: int = 50,
        learning_rate: float = 0.003,
        batch_size: int = 256,
        num_neighbors: Optional[List[int]] = None,
    ):
        self.config = config
        self.kg = config.get_knowledge_graph()
        self.repo_name = config.repository.full_name
        self.embedding_dimension = embedding_dimension
        self.hidden_channels = hidden_channels
        self.epochs = epochs
        self.lr = learning_rate
        self.batch_size = batch_size
        self.num_neighbors = num_neighbors or [10, 5]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def enhance(self) -> None:
        """Run the full GraphSAGE pipeline outside Neo4j."""
        try:
            # 1. Fetch graph data from Neo4j
            node_ids, features, edge_index = self._fetch_graph()

            if len(node_ids) < 2:
                logger.warning(
                    "Not enough eligible nodes (%d) to run GraphSAGE. Skipping.",
                    len(node_ids),
                )
                return

            if edge_index.size(1) == 0:
                logger.warning("No edges found. Skipping GraphSAGE.")
                return

            logger.info(
                "Fetched graph: %d nodes, %d edges (undirected)",
                len(node_ids),
                edge_index.size(1) // 2,
            )

            # 2. Build PyG Data object
            data = Data(x=features, edge_index=edge_index)
            data = data.to(self.device)

            # 3. Train GraphSAGE
            embeddings = self._train_and_infer(data)

            # 4. Write embeddings back to Neo4j
            self._write_embeddings(node_ids, embeddings)

            # 5. Ensure vector index exists
            self._ensure_vector_index()

            logger.info("Graph embedding enhancement completed successfully.")

        except Exception as e:
            logger.error("Graph embedding enhancement failed: %s", e)
            raise

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fetch_graph(self) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
        """
        Fetch nodes (with text_embedding) and edges from Neo4j.

        Returns
        -------
        node_ids : list[str]
            Neo4j element IDs for each node (used when writing back).
        features : Tensor [N, 768]
            text_embedding as float tensor.
        edge_index : Tensor [2, E]
            COO edge index (undirected — both directions included).
        """
        # ---- Nodes ----
        node_query = (
            "MATCH (n:KGNode) "
            "WHERE n.text_embedding IS NOT NULL "
            "AND n.uri CONTAINS $repo "
            "AND NOT n.kind IN $excludedKinds "
            "RETURN elementId(n) AS eid, n.text_embedding AS emb"
        )
        node_rows = self.kg.query(
            node_query,
            {"repo": self.repo_name, "excludedKinds": EXCLUDED_KINDS},
        )

        if not node_rows:
            return [], torch.empty(0), torch.empty((2, 0), dtype=torch.long)

        # Build ID → local-index map
        node_ids: List[str] = []
        id_to_idx: Dict[str, int] = {}
        embeddings_list: List[List[float]] = []

        for row in node_rows:
            eid = row["eid"]
            emb = row["emb"]
            if emb is None:
                continue
            idx = len(node_ids)
            id_to_idx[eid] = idx
            node_ids.append(eid)
            embeddings_list.append(emb)

        features = torch.tensor(embeddings_list, dtype=torch.float32)

        # ---- Edges ----
        included_rels_pattern = "|".join(INCLUDED_RELATIONS)
        edge_query = (
            f"MATCH (s:KGNode)-[r:{included_rels_pattern}]->(t:KGNode) "
            "WHERE s.text_embedding IS NOT NULL "
            "AND t.text_embedding IS NOT NULL "
            "AND s.uri CONTAINS $repo "
            "AND t.uri CONTAINS $repo "
            "AND NOT s.kind IN $excludedKinds "
            "AND NOT t.kind IN $excludedKinds "
            "RETURN elementId(s) AS src, elementId(t) AS tgt"
        )
        edge_rows = self.kg.query(
            edge_query,
            {"repo": self.repo_name, "excludedKinds": EXCLUDED_KINDS},
        )

        src_list: List[int] = []
        tgt_list: List[int] = []
        for row in edge_rows:
            s_idx = id_to_idx.get(row["src"])
            t_idx = id_to_idx.get(row["tgt"])
            if s_idx is not None and t_idx is not None:
                # Add both directions for undirected
                src_list.extend([s_idx, t_idx])
                tgt_list.extend([t_idx, s_idx])

        edge_index = torch.tensor([src_list, tgt_list], dtype=torch.long)

        return node_ids, features, edge_index

    def _train_and_infer(self, data: Data) -> np.ndarray:
        """
        Train GraphSAGE unsupervised and return embeddings for all nodes.
        """
        in_channels = data.x.size(1)  # 768
        model = GraphSAGEModel(
            in_channels=in_channels,
            hidden_channels=self.hidden_channels,
            out_channels=self.embedding_dimension,
        ).to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)

        # Use NeighborLoader for mini-batch training on larger graphs
        use_minibatch = data.num_nodes > 500
        loader = None
        if use_minibatch:
            loader = NeighborLoader(
                data,
                num_neighbors=self.num_neighbors,
                batch_size=self.batch_size,
                input_nodes=torch.arange(data.num_nodes),
                shuffle=True,
            )

        model.train()
        best_loss = float("inf")
        patience_counter = 0
        patience = 10  # early stopping patience

        for epoch in range(1, self.epochs + 1):
            epoch_loss = 0.0

            if use_minibatch and loader is not None:
                num_batches = 0
                for batch in loader:
                    batch = batch.to(self.device)
                    optimizer.zero_grad()
                    z = model(batch.x, batch.edge_index)
                    loss = unsupervised_loss(z, batch.edge_index)
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item()
                    num_batches += 1
                epoch_loss /= max(num_batches, 1)
            else:
                optimizer.zero_grad()
                z = model(data.x, data.edge_index)
                loss = unsupervised_loss(z, data.edge_index)
                loss.backward()
                optimizer.step()
                epoch_loss = loss.item()

            if epoch % 10 == 0 or epoch == 1:
                logger.info("Epoch %3d / %d — loss: %.4f", epoch, self.epochs, epoch_loss)

            # Early stopping
            if epoch_loss < best_loss - 1e-4:
                best_loss = epoch_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(
                        "Early stopping at epoch %d (best loss: %.4f)", epoch, best_loss
                    )
                    break

        # Inference — full-batch forward pass
        model.eval()
        with torch.no_grad():
            embeddings = model(data.x, data.edge_index)
            # L2-normalise so cosine similarity = dot product
            embeddings = F.normalize(embeddings, p=2, dim=1)

        return embeddings.cpu().numpy()

    def _write_embeddings(self, node_ids: List[str], embeddings: np.ndarray) -> None:
        """Write graph_embedding back to Neo4j in batches."""
        BATCH_SIZE = 200
        total = len(node_ids)

        for start in range(0, total, BATCH_SIZE):
            end = min(start + BATCH_SIZE, total)
            batch_params = []
            for i in range(start, end):
                batch_params.append(
                    {
                        "eid": node_ids[i],
                        "emb": embeddings[i].tolist(),
                    }
                )

            self.kg.query(
                "UNWIND $batch AS item "
                "MATCH (n:KGNode) WHERE elementId(n) = item.eid "
                "SET n.graph_embedding = item.emb",
                {"batch": batch_params},
            )

        logger.info("Graph embeddings written to %d nodes.", total)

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
            logger.info("Vector index on graph_embedding ensured.")
        except Exception as e:
            logger.warning("Could not create vector index: %s", e)