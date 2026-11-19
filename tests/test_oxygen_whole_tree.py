"""Tests of the whole-tree runner and comparison tool (`scripts.oxygen_whole_tree`) on a small synthetic tree (CPU).

The tree is a binary tree of seven thin vessels whose nodes span exactly 300 um per axis, so that with a margin of
40 um the grid is 8 x 8 x 8 cells at 50 um and 16 x 16 x 16 at 25 um over the same box.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import netflow
import numpy as np
import pytest

from scripts import oxygen_whole_tree as owt
from tests.test_oxygen_field import make_vessels

POINTS = [(50, 200, 200), (150, 200, 200), (250, 300, 100), (250, 100, 300), (350, 350, 50), (350, 250, 150),
          (350, 50, 350), (350, 150, 250)]  # fmt: skip
SEGMENTS = [[0, 1], [1, 2], [1, 3], [2, 4], [2, 5], [3, 6], [3, 7]]
OPTIONS = ["--device", "cpu", "--margin", "40", "--tissue-distance", "80"]


@pytest.fixture(scope="module")
def tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Folder with Network.dat and RheolParams.dat of the synthetic tree (inflow 2.4 nl/min, outlets at 20 mmHg)."""
    folder = tmp_path_factory.mktemp("tree")
    net, _ = make_vessels(POINTS, SEGMENTS, [20, 16, 16, 10, 10, 10, 10], [2.4, 1.4, 1.0, 0.7, 0.7, 0.5, 0.5])
    net = dataclasses.replace(
        net, bcnodname=np.array([1, 5, 6, 7, 8]), bctyp=np.array([2, 0, 0, 0, 0]),
        bcprfl=np.array([2.4, 20, 20, 20, 20.0]), bchd=np.full(5, 0.4),
    )  # fmt: skip
    net.to_file(folder / "Network.dat")
    netflow.RheolParams(consthd=0.4, phaseseparation=False).to_file(folder / "RheolParams.dat")
    return folder


@pytest.fixture(scope="module")
def runs(tree: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Outputs of three runs: 50 um, 25 um (same box), and 50 um with capillaries."""
    out = tmp_path_factory.mktemp("out")
    paths = {name: out / f"{name}.npz" for name in ("h", "h2", "cap")}
    base = ["--tree", str(tree), *OPTIONS]
    owt.main([str(paths["h"]), "--spacing", "50", *base])
    owt.main([str(paths["h2"]), "--spacing", "25", "--float32", *base])
    owt.main([str(paths["cap"]), "--spacing", "50", "--capillary", "--perfusion", "30", *base])
    return paths


def test_round_trip_and_json_statistics_equal_a_recomputation(runs: dict[str, Path]) -> None:
    """The loaded arrays have the saved dtypes and shapes, and every JSON tissue number equals a recomputation."""
    d = owt.load(runs["h"])
    s = d["summary"]
    assert d["po2"].dtype == np.float32 and d["po2"].shape == (8, 8, 8) == tuple(s["grid_shape"])
    assert d["lumen"].dtype == bool and d["tissue"].shape == d["po2"].shape and d["spacing"] == 50.0
    assert "territory" not in d  # None without capillaries is not saved
    for name in ("origin", "piece_segment", "piece_po2", "segment_po2", "segment_diameter", "segment_flow"):
        assert name in d
    assert np.array_equal(d["segment_diameter"], [20, 16, 16, 10, 10, 10, 10])
    assert s["converged"] and s["options"]["spacing"] == 50.0 and s["solute_params"]["tissparam"][0] == 3.75e-4
    assert s["capillary_params"] is None and set(s["tissue"]) == {"all"}
    values = d["po2"][d["tissue"]].astype(np.float64)
    t = s["tissue"]["all"]
    assert t["count"] == values.size == int(d["tissue"].sum()) > 0
    assert t["volume_mm3"] == pytest.approx(values.size * 50.0**3 * 1e-9)
    assert t["mean"] == pytest.approx(values.mean(), rel=1e-12)
    assert t["median"] == pytest.approx(np.median(values), rel=1e-12)
    assert t["p5"] == pytest.approx(np.percentile(values, 5), rel=1e-12)
    assert t["fraction_below_1"] == pytest.approx((values < 1).mean())
    assert t["fraction_below_10"] == (values < 10).mean()
    assert s["box"] == {"low": d["origin"].tolist(), "high": (d["origin"] + 8 * 50.0).tolist()}
    assert s["extraction"] == pytest.approx((s["inflow"] - s["venous_outflow"]) / s["inflow"])
    assert json.loads(runs["h"].with_suffix(".json").read_text(encoding="utf-8")) == s


def test_capillary_run_saves_the_tip_arrays_and_the_split_statistics(runs: dict[str, Path]) -> None:
    """With --capillary the territory and tip arrays are saved, the parameters recorded, and territory plus band cover
    the consuming cells."""
    d = owt.load(runs["cap"])
    s = d["summary"]
    assert len(d["tip_node"]) == 4 and d["tip_uptake"].shape == (4,) and d["territory"].shape == d["po2"].shape
    assert s["capillary_params"]["perfusion"] == 30.0 and s["capillary_params"]["shape"] == "grown"
    assert s["capillary_uptake"] > 0 and abs(s["mass_balance_error"]) < 2e-3
    t = s["tissue"]
    assert t["territory"]["count"] > 0 and t["band"]["count"] >= 0
    assert t["territory"]["count"] + t["band"]["count"] == t["all"]["count"] == int(d["tissue"].sum())
    in_territory = d["tissue"] & (d["territory"] >= 0)
    assert t["territory"]["count"] == int(in_territory.sum())
    assert t["territory"]["mean"] == pytest.approx(d["po2"][in_territory].astype(np.float64).mean(), rel=1e-12)


def test_capillary_overrides_need_capillary(tree: Path, tmp_path: Path) -> None:
    """A capillary parameter without --capillary is an error, and a bad tissue distance too."""
    with pytest.raises(SystemExit):
        owt.main([str(tmp_path / "x.npz"), "--tree", str(tree), "--perfusion", "30", *OPTIONS])
    with pytest.raises(SystemExit):
        owt.main([str(tmp_path / "x.npz"), "--tree", str(tree), "--tissue-distance", "far", "--device", "cpu"])
    with pytest.raises(SystemExit):
        owt.main([])


def test_compare_a_result_with_itself_gives_zeros(runs: dict[str, Path], capsys: pytest.CaptureFixture) -> None:
    """Every difference is zero, the totals and statistics match side by side, and a table is printed."""
    r = owt.compare(runs["h"], runs["h"])
    assert r["segments"]["flow_weighted_mean_abs"] == 0 and r["segments"]["worst_difference"] == 0
    assert r["cells"]["kind"] == "same" and r["cells"]["count"] > 0
    assert r["cells"]["max_abs"] == 0 and r["cells"]["mean_signed"] == 0
    assert all(x == y for x, y in r["totals"].values()) and set(r["tissue"]) == {"all"}
    assert all(x == y for x, y in r["tissue"]["all"].values())
    assert "flow-weighted mean" in capsys.readouterr().out


def test_compare_same_grid_with_and_without_capillaries(runs: dict[str, Path]) -> None:
    """Same-shape grids are compared cell by cell on the common consuming cells; only common stat groups are listed."""
    r = owt.compare(runs["h"], runs["cap"])
    a, b = owt.load(runs["h"]), owt.load(runs["cap"])
    common = a["tissue"] & b["tissue"]
    assert r["cells"]["count"] == int((common & np.isfinite(a["po2"]) & np.isfinite(b["po2"])).sum())
    expect = np.abs(b["po2"][common].astype(np.float64) - a["po2"][common]).max()
    assert r["cells"]["max_abs"] == pytest.approx(expect, rel=1e-12) and expect > 0
    assert set(r["tissue"]) == {"all"} and r["totals"]["capillary_uptake"][0] == 0 < r["totals"]["capillary_uptake"][1]


def test_compare_half_spacing_reports_the_block_means(runs: dict[str, Path]) -> None:
    """25 um against 50 um over the same box: the coarse cell is compared with the mean of its 8 fine cells, on the
    coarse cells whose 8 children all consume."""
    r = owt.compare(runs["h"], runs["h2"])
    a, b = owt.load(runs["h"]), owt.load(runs["h2"])
    assert b["po2"].shape == (16, 16, 16) and r["cells"]["kind"] == "blocks"
    diffs = []
    for i, j, k in np.argwhere(a["tissue"]):
        block = (slice(2 * i, 2 * i + 2), slice(2 * j, 2 * j + 2), slice(2 * k, 2 * k + 2))
        if b["tissue"][block].all():
            diffs.append(b["po2"][block].astype(np.float64).mean() - a["po2"][i, j, k])
    diffs = np.array(diffs)
    assert r["cells"]["count"] == len(diffs) > 0
    assert r["cells"]["mean_abs"] == pytest.approx(np.abs(diffs).mean(), rel=1e-9)
    assert r["cells"]["max_abs"] == pytest.approx(np.abs(diffs).max(), rel=1e-9)
    assert r["cells"]["mean_signed"] == pytest.approx(diffs.mean(), rel=1e-9, abs=1e-12)
    assert r["segments"]["count"] == 7 and r["segments"]["flow_weighted_mean_abs"] > 0
    assert r["segments"]["worst_diameter"] in (20.0, 16.0, 10.0)


def test_compare_of_different_grids_skips_the_cells(runs: dict[str, Path], tree: Path, tmp_path: Path) -> None:
    """A run with another margin has neither the shape nor a 2:1 relation: no cell comparison, segments compared."""
    other = tmp_path / "o.npz"
    owt.main([str(other), "--tree", str(tree), "--spacing", "50", "--device", "cpu", "--margin", "90",
              "--tissue-distance", "80"])  # fmt: skip
    r = owt.compare(runs["h"], other)
    assert r["cells"] is None and r["segments"]["count"] == 7


def test_box_like_gives_exactly_double_cells_and_blocks_and_output_path_is_checked(
    runs: dict[str, Path], tree: Path, tmp_path: Path
) -> None:
    """--box-like reuses the box of a saved run (even with another margin), so a half-spacing run has exactly twice
    the shape per axis and `compare` reports "blocks"; the output folder is created and a non-.npz path is rejected."""
    out = tmp_path / "new" / "folder" / "fine.npz"
    args = ["--tree", str(tree), "--device", "cpu", "--margin", "999", "--tissue-distance", "80"]
    owt.main([str(out), "--spacing", "25", "--box-like", str(runs["h"]), *args])
    fine, coarse = owt.load(out), owt.load(runs["h"])
    assert fine["po2"].shape == tuple(2 * n for n in coarse["po2"].shape)
    assert np.array_equal(fine["origin"], coarse["origin"]) and fine["summary"]["box"] == coarse["summary"]["box"]
    assert owt.compare(runs["h"], out)["cells"]["kind"] == "blocks"
    with pytest.raises(ValueError, match="npz"):
        owt.main([str(tmp_path / "bad.json"), "--spacing", "50", *args])
