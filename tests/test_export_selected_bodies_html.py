"""Tests of scripts/export_selected_bodies_html.py on a small mesh of three separate bodies of known size."""

import json

import pytest
import pyvista as pv

from scripts import export_selected_bodies_html as selected


@pytest.fixture
def mesh_file(tmp_path):
    """Three cubes with edges 3, 2 and 1 (surface areas 54, 24 and 6; ranks 1, 2 and 3), far apart, as one STL."""
    cubes = [pv.Cube(center=(10.0 * k, 0, 0), x_length=e, y_length=e, z_length=e) for k, e in enumerate((2, 3, 1))]
    path = tmp_path / "bodies.stl"
    pv.merge([c.triangulate() for c in cubes], merge_points=False).save(path)
    return path


def test_the_chosen_bodies_are_written_with_their_rank_and_area(mesh_file, capsys):
    assert selected.main([str(mesh_file), "--ranks", "1", "3"]) == 0
    page = mesh_file.with_name("bodies.bodies_1_3_by_area.html")
    report = json.loads(page.with_suffix(".json").read_text(encoding="utf-8"))
    assert [(b["rank"], b["faces"]) for b in report["bodies"]] == [(1, 12), (3, 12)]
    assert [b["surface_area"] for b in report["bodies"]] == pytest.approx([54.0, 6.0])
    assert report["total_body_count"] == 3
    assert (report["input"], report["output"]) == ("bodies.stl", "bodies.bodies_1_3_by_area.html")  # names only
    assert "stl" not in report and list(mesh_file.parent.glob("*.stl")) == [mesh_file]
    assert report["selected_surface_area_percent"] == pytest.approx(100.0 * 60.0 / 84.0)
    html = page.read_text(encoding="utf-8")
    # the information box names both bodies with the colours they have on the "top 20" page (tab20 numbers 0 and 2)
    assert "Bodies 1 and 3 by surface area" in html and "24 faces" in html and "71.4% of total surface area" in html
    assert "background:#1f77b4" in html and "background:#ff7f0e" in html
    assert "Body 1<br>" in html and "Body 3<br>" in html and "Body 2<br>" not in html
    assert "71.4%" in capsys.readouterr().out


def test_the_mesh_of_the_chosen_bodies_is_written_when_asked_for(mesh_file):
    stl = mesh_file.parent / "out" / "two.stl"
    assert selected.main([str(mesh_file), "--ranks", "3", "1", "--stl", str(stl)]) == 0
    report = json.loads(mesh_file.with_name("bodies.bodies_3_1_by_area.json").read_text(encoding="utf-8"))
    assert report["stl"] == "two.stl"
    assert stl.read_bytes()[80:84] == (24).to_bytes(4, "little")  # binary STL: the face count follows the header
    bodies = pv.read(stl).connectivity("all")
    assert bodies.n_cells == 24 and bodies["RegionId"].max() == 1
    assert bodies.area == pytest.approx(60.0)  # the cubes of edge 3 and 1, not the one of edge 2
    assert sorted(bodies.bounds[:2]) == pytest.approx([8.5, 20.5])  # cube of edge 3 about x = 10, of edge 1 about 20


@pytest.mark.parametrize("ranks", [["0"], ["4"], ["1", "1"]])
def test_a_wrong_rank_is_a_one_line_error(mesh_file, ranks, capsys):
    assert selected.main([str(mesh_file), "--ranks", *ranks, "--output", str(mesh_file.with_name("x.html"))]) == 2
    lines = capsys.readouterr().err.splitlines()  # the mesh readers print progress bars to stderr before the error
    assert lines[-1].startswith("error: ranks must be distinct and lie between 1 and 3")
    assert sum(line.startswith("error:") for line in lines) == 1
    assert not mesh_file.with_name("x.html").exists()


def test_a_missing_mesh_is_a_one_line_error(tmp_path, capsys):
    assert selected.main([str(tmp_path / "none.stl"), "--ranks", "1"]) == 2
    assert capsys.readouterr().err.startswith("error: no mesh file")
