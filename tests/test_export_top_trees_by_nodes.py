from __future__ import annotations

import numpy as np

from scripts.export_top_trees_by_nodes import rank_tree_components


def test_rank_tree_components_orders_by_node_count_then_area_rank() -> None:
    node_component_ranks = np.array([0, 0, 0, 1, 2, 2, 3, 3])

    order, counts = rank_tree_components(node_component_ranks, component_count=4)

    assert counts.tolist() == [3, 1, 2, 2]
    assert order.tolist() == [0, 2, 3, 1]
