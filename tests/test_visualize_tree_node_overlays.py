from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from scripts.visualize_tree_node_overlays import inject_html_toggles, tree_order_from_rows


def test_tree_order_from_rows_returns_area_ranks_in_tree_rank_order() -> None:
    rows = [
        {"tree_node_rank": 2, "area_rank": 1},
        {"tree_node_rank": 1, "area_rank": 3},
    ]

    assert tree_order_from_rows(rows).tolist() == [2, 0]


def test_inject_html_toggles_is_idempotent() -> None:
    html_path = Path("tests") / f".tree-overlay-{uuid4().hex}.html"
    try:
        html_path.write_text("<html><head></head><body><canvas></canvas></body></html>")

        inject_html_toggles(html_path)
        inject_html_toggles(html_path)

        html = html_path.read_text()
        assert html.count('id="network-toggle-style"') == 1
        assert html.count('id="network-toggle-controls"') == 1
        assert html.count('id="network-toggle-script"') == 1
        assert 'id="toggle-area-network"' in html
        assert 'id="toggle-tree-network"' in html
        assert "actor.setVisibility(state[name])" in html
        assert "globalThis.global?.renderWindow" in html
    finally:
        html_path.unlink(missing_ok=True)
