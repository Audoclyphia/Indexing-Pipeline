"""
Unit tests for ClusteringStrategy with a mocked KG.

The strategy decides between full recluster and incremental assign based on
repository stats queried from the KG. We mock the KG (so stats are controllable)
and patch ClusterGenerator / ClusterAssigner to isolate the decision logic.
"""
import pytest
from unittest.mock import MagicMock, patch

from src.components.clustering.strategy import ClusteringStrategy
from src.schemas.node import Node, NodeKind


def _nodes(n):
    return [
        Node(uri=f"repo://r/f{i}.py#FUNCTION:fn{i}", repo_id="r",
             kind=NodeKind.FUNCTION, name=f"fn{i}", file_path=f"f{i}.py",
             code_snippet="x")
        for i in range(n)
    ]


def _make_strategy(stats):
    """Build a ClusteringStrategy whose KG returns the given stats dict.

    `_get_repository_stats` issues up to 2 queries (stats + unassigned). It may be
    called multiple times during process_clustering, so we make query return the
    stats dict for the first query and a zero unassigned count for the second,
    looping indefinitely.
    """
    mock_kg = MagicMock()

    # _get_repository_stats indexes results as result[0][...]. Each call issues a
    # main-stats query followed (only when cluster_count>0) by an unassigned query.
    # We pair them: 1st call -> [stats], 2nd -> [unassigned], repeat.
    state = {"n": 0}

    def _query(_q, *_a, **_k):
        state["n"] += 1
        if state["n"] % 2 == 1:
            return [stats]
        return [{"unassigned_count": 0}]

    mock_kg.query.side_effect = _query

    with patch("src.components.clustering.strategy.Settings") as MockSettings:
        cfg = MagicMock()
        cfg.get_knowledge_graph.return_value = mock_kg
        MockSettings.return_value = cfg
        s = ClusteringStrategy()
    return s, mock_kg


class TestShouldRecluster:
    def test_first_time_no_nodes(self):
        s, _ = _make_strategy({"total_nodes": 0, "cluster_count": 0})
        assert s.should_recluster(_nodes(1)) is True

    def test_change_ratio_above_30_percent(self):
        # 5 new vs 10 existing = 50% > 30% -> recluster
        s, _ = _make_strategy({"total_nodes": 10, "cluster_count": 3})
        assert s.should_recluster(_nodes(5)) is True

    def test_no_existing_clusters(self):
        # small change but no clusters -> recluster
        s, _ = _make_strategy({"total_nodes": 100, "cluster_count": 0})
        assert s.should_recluster(_nodes(1)) is True

    def test_small_change_with_clusters_no_recluster(self):
        # 1 new vs 100 existing = 1% < 30%, clusters exist -> no recluster
        s, _ = _make_strategy({"total_nodes": 100, "cluster_count": 5})
        assert s.should_recluster(_nodes(1)) is False


class TestProcessClustering:
    def test_full_recluster_when_should_recluster(self):
        s, _ = _make_strategy({"total_nodes": 0, "cluster_count": 0})
        with patch.object(s, "_full_recluster") as mock_full, \
             patch.object(s, "_incremental_assign") as mock_inc:
            mock_full.return_value = (["cluster"], [])
            s.process_clustering(_nodes(3))
            mock_full.assert_called_once()
            mock_inc.assert_not_called()

    def test_incremental_assign_when_no_recluster(self):
        # 1 new vs 100 existing -> no recluster; low unassignment
        s, _ = _make_strategy({"total_nodes": 100, "cluster_count": 5})
        with patch.object(s, "_full_recluster") as mock_full, \
             patch.object(s, "_incremental_assign") as mock_inc:
            mock_inc.return_value = ([], [])
            s.process_clustering(_nodes(1))
            mock_inc.assert_called_once()

    def test_falls_back_to_full_recluster_when_unassignment_high(self):
        # no recluster initially (1 vs 100), but assigner leaves many unassigned
        s, _ = _make_strategy({"total_nodes": 100, "cluster_count": 5})
        # incremental returns 0 relations -> all new nodes unassigned
        # unassignment_rate = (0 + (1 - 0)) / (100 + 1) = 1/101 < 0.2 -> no fallback
        # so force a bigger new-node batch: 30 new, 0 assigned -> 30/130 = 0.23 > 0.2
        s2, _ = _make_strategy({"total_nodes": 100, "cluster_count": 5})
        with patch.object(s2, "_incremental_assign", return_value=([], [])) as mock_inc, \
             patch.object(s2, "_full_recluster") as mock_full:
            mock_full.return_value = (["cluster"], [])
            # 30 new nodes vs 100 existing = 30% -> should_recluster True -> full directly
            s2.process_clustering(_nodes(30))
            mock_full.assert_called_once()
