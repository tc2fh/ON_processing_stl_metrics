from __future__ import annotations

import numpy as np
import pyvista as pv

from scripts.preview_component_skeletons import (
    html_subplot_overlay,
    label_and_rank,
    selection_size,
    skeleton_node_ranks,
    to_trimesh,
)


def disconnected_spheres() -> pv.PolyData:
    meshes = [
        pv.Sphere(radius=radius, center=(offset, 0, 0), theta_resolution=12, phi_resolution=12)
        for radius, offset in ((3.0, 0.0), (2.0, 10.0), (1.0, 17.0))
    ]
    return meshes[0].merge(meshes[1:], merge_points=False)


def test_label_and_rank_orders_components_by_surface_area() -> None:
    labeled, records = label_and_rank(disconnected_spheres())

    assert len(records) == 3
    assert labeled.n_cells > 0
    assert [record["area_rank"] for record in records] == [1, 2, 3]
    assert np.all(np.diff([record["surface_area"] for record in records]) < 0)


def test_selection_size_rounds_up_and_keeps_one() -> None:
    assert selection_size(3, 10) == 1
    assert selection_size(8_045, 40) == 3_218


def test_wavefront_maps_disconnected_mesh_to_multiple_roots() -> None:
    import skeletor as sk

    labeled, _ = label_and_rank(disconnected_spheres())
    mesh = to_trimesh(labeled)
    skeleton = sk.skeletonize.by_wavefront(mesh, waves=1, step_size=1, progress=False)
    node_ranks = skeleton_node_ranks(
        skeleton,
        np.asarray(labeled.point_data["AreaRank"], dtype=np.int64),
    )

    assert len(skeleton.roots) == 3
    assert set(node_ranks) == {0, 1, 2}


def test_html_subplot_overlay() -> None:
    selection = {
        "percentage": 10,
        "component_count": 12,
        "surface_area_fraction": 0.75,
        "skeleton_tree_count": 12,
        "skeleton_node_count": 345,
        "skeleton_length": 6789.0,
    }

    style, labels = html_subplot_overlay([selection])

    assert "Top 10% by surface area rank" in labels
    assert "12 bodies" in labels
    assert "75.0% of total area" in labels
    assert "pointer-events:none" in style
