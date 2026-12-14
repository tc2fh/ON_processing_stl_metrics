"""Tests of the whole-tree runner and comparison tool (`scripts.oxygen_whole_tree`) on a small synthetic tree (CPU).

The tree is a binary tree of seven thin vessels plus one dead-end stub (no flow) whose nodes span exactly 300 um per
axis, so that with a margin of 40 um the grid is 8 x 8 x 8 cells at 50 um and 16 x 16 x 16 at 25 um over the same
box. Numbers that `compare` reports are checked against a recomputation from the saved arrays, on the real runs and on
fabricated pairs of runs with known mixed-sign differences and different consuming cells.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
from pathlib import Path

import netflow
import numpy as np
import pytest
from greens import Resistance

from oxygen_field import CapillaryParams
from oxygen_field.physics import DIFF_TO_UNIT
from scripts import oxygen_whole_tree as owt
from scripts.oxygen_defaults import CAPILLARY_PARAMS
from tests.test_oxygen_field import make_vessels

POINTS = [(50, 200, 200), (150, 200, 200), (250, 300, 100), (250, 100, 300), (350, 350, 50), (350, 250, 150),
          (350, 50, 350), (350, 150, 250), (80, 230, 200)]  # fmt: skip
SEGMENTS = [[0, 1], [1, 2], [1, 3], [2, 4], [2, 5], [3, 6], [3, 7], [0, 8]]  # the last one is the dead-end stub
DIAMETERS = [20, 16, 16, 10, 10, 10, 10, 10]
BASE = ["--device", "cpu", "--margin", "40"]
OPTIONS = [*BASE, "--tissue-distance", "80"]


def write_tree(folder: Path, points: list = POINTS) -> Path:
    """Write Network.dat and RheolParams.dat of the synthetic tree (inflow 2.4 nl/min, outlets at 20 mmHg).

    Args:
        folder: The (existing) folder.
        points: Node coordinates (um), default POINTS.

    Returns:
        The folder.
    """
    net, _ = make_vessels(points, SEGMENTS, DIAMETERS, [2.4, 1.4, 1.0, 0.7, 0.7, 0.5, 0.5, 0.0])
    net = dataclasses.replace(
        net, bcnodname=np.array([1, 5, 6, 7, 8]), bctyp=np.array([2, 0, 0, 0, 0]),
        bcprfl=np.array([2.4, 20, 20, 20, 20.0]), bchd=np.full(5, 0.4),
    )  # fmt: skip
    net.to_file(folder / "Network.dat")
    netflow.RheolParams(consthd=0.4, phaseseparation=False).to_file(folder / "RheolParams.dat")
    return folder


@pytest.fixture(scope="module")
def tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Folder with the synthetic tree.

    Args:
        tmp_path_factory: Pytest factory of temporary folders.

    Returns:
        The folder.
    """
    return write_tree(tmp_path_factory.mktemp("tree"))


@pytest.fixture(scope="module")
def runs(tree: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Outputs of three runs: 50 um, 25 um (same box, float32), and 50 um with capillaries.

    Args:
        tree: The tree folder.
        tmp_path_factory: Pytest factory of temporary folders.

    Returns:
        The OUT.npz paths by name "h", "h2" and "cap".
    """
    out = tmp_path_factory.mktemp("out")
    paths = {name: out / f"{name}.npz" for name in ("h", "h2", "cap")}
    base = ["--tree", str(tree), *OPTIONS]
    owt.main([str(paths["h"]), "--spacing", "50", *base])
    owt.main([str(paths["h2"]), "--spacing", "25", "--float32", *base])
    owt.main([str(paths["cap"]), "--spacing", "50", "--capillary", "--perfusion", "30", *base])
    return paths


def cli(tree: Path, out: Path, *extra: str) -> dict:
    """Run the command line at 50 um on the synthetic tree with the options BASE (extra ones come last) and load it.

    Args:
        tree: The tree folder.
        out: OUT.npz path.
        *extra: Further command line arguments (they override the earlier ones).

    Returns:
        What `load` returns for the run.
    """
    owt.main([str(out), "--tree", str(tree), "--spacing", "50", *BASE, *extra])
    return owt.load(out)


def fabricate(source: Path, target: Path, **changes: np.ndarray) -> Path:
    """Write a copy of a saved run with some arrays replaced (the JSON is copied unchanged).

    Args:
        source: OUT.npz of the run to copy.
        target: OUT.npz to write.
        **changes: Arrays to replace by name.

    Returns:
        The target path.
    """
    data = owt.load(source)
    summary = data.pop("summary")
    np.savez_compressed(target, **{**data, **changes})
    target.with_suffix(".json").write_text(json.dumps(summary), encoding="utf-8")
    return target


def patch_solve(monkeypatch: pytest.MonkeyPatch, **changes: object) -> None:
    """Make the runner's `solve` return the real result with some fields replaced.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        **changes: FieldResult fields to replace.

    Returns:
        None.
    """
    real = owt.solve
    monkeypatch.setattr(owt, "solve", lambda *a, **k: dataclasses.replace(real(*a, **k), **changes))


def test_tissue_stats_on_crafted_values() -> None:
    """Every statistic equals a hand calculation on ten values (the fractions below 1 and 10 mmHg count cells at 0.5
    and 1.5 mmHg correctly), unselected cells are ignored, and an empty selection gives None.

    Returns:
        None.
    """
    po2 = np.array([0.5, 1.5, 2.5, 9.5, 10.5, 20, 30, 40, 100, 1000, 0.1], dtype=np.float32)
    mask = np.ones(11, bool)
    mask[-1] = False
    t = owt.tissue_stats(po2, mask, 50.0)
    assert t["count"] == 10 and t["volume_mm3"] == pytest.approx(10 * 1.25e-4)
    assert t["mean"] == pytest.approx(121.45) and t["median"] == pytest.approx(15.25)
    assert t["p5"] == pytest.approx(0.95)  # 0.5 + 0.45 * (1.5 - 0.5)
    assert t["fraction_below_1"] == 0.1 and t["fraction_below_10"] == 0.4
    empty = owt.tissue_stats(po2, np.zeros(11, bool), 50.0)
    assert empty["count"] == 0 and empty["volume_mm3"] == 0 and empty["mean"] is None and empty["p5"] is None


def test_round_trip_and_json_statistics_equal_a_recomputation(runs: dict[str, Path]) -> None:
    """The loaded arrays have the saved dtypes and shapes, non-flowing segments carry NaN flow and blood tension, and
    every JSON tissue number equals a recomputation.

    Args:
        runs: The saved runs.

    Returns:
        None.
    """
    d = owt.load(runs["h"])
    s = d["summary"]
    assert d["po2"].dtype == np.float32 and d["po2"].shape == (8, 8, 8) == tuple(s["grid_shape"])
    assert d["lumen"].dtype == bool and d["tissue"].shape == d["po2"].shape and d["spacing"] == 50.0
    assert "territory" not in d  # None without capillaries is not saved
    for name in ("origin", "piece_segment", "piece_po2", "segment_po2", "segment_diameter", "segment_flow"):
        assert name in d
    assert np.array_equal(d["segment_diameter"], DIAMETERS)
    assert np.isnan(d["segment_flow"][7]) and np.isnan(d["segment_po2"][7])  # the stub carries no flow
    assert np.isfinite(d["segment_flow"][:7]).all() and (d["segment_flow"][:7] > 0).all()
    assert np.isfinite(d["segment_po2"][:7]).all()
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
    """With --capillary the territory and tip arrays are saved, the parameters recorded, territory plus band cover the
    consuming cells, and the extraction uses the venous outflow (which differs from the outflow here).

    Args:
        runs: The saved runs.

    Returns:
        None.
    """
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
    extraction = (s["inflow"] - s["venous_outflow"]) / s["inflow"]
    assert s["extraction"] == pytest.approx(extraction, rel=1e-12)
    assert abs(extraction - (s["inflow"] - s["outflow"]) / s["inflow"]) > 1e-3


def test_advected_run_saves_the_blood_tension_and_its_statistics(
    runs: dict[str, Path], tree: Path, tmp_path: Path
) -> None:
    """With --capillary --advected the run saves `capillary_po2` (finite exactly in the territory cells), records
    advected in the capillary parameters and writes "capillary_blood": the statistics of that field over its finite
    cells, "capillary_flow": the quality of the flow solve, and the "capillary" timing; the run without --advected has
    none of them.

    Args:
        runs: The saved runs.
        tree: The tree folder.
        tmp_path: Temporary folder.

    Returns:
        None.
    """
    d = cli(tree, tmp_path / "adv.npz", "--tissue-distance", "80", "--capillary", "--perfusion", "30", "--advected")
    s, blood = d["summary"], d["capillary_po2"]
    assert s["converged"] and s["capillary_params"]["advected"] is True and blood.shape == d["po2"].shape
    assert np.array_equal(np.isfinite(blood), d["territory"] >= 0)
    stats = s["capillary_blood"]
    assert stats == owt.tissue_stats(blood, np.isfinite(blood), 50.0) and stats["count"] > 0
    assert stats["mean"] == pytest.approx(blood[np.isfinite(blood)].mean(), rel=1e-12)
    assert abs(s["mass_balance_error"]) < 2e-3 and s["capillary_uptake"] > 0
    quality = s["capillary_flow"]
    assert set(quality) == {"residual", "deviation", "unfed", "levels"} and quality["residual"] <= 1e-12
    assert (
        quality["deviation"] < 1e-6 and quality["unfed"] >= 0 and quality["levels"] > 1 and "capillary" in s["timings"]
    )
    plain = owt.load(runs["cap"])
    assert "capillary_po2" not in plain and "capillary_blood" not in plain["summary"]
    assert "capillary_flow" not in plain["summary"] and "capillary" not in plain["summary"]["timings"]
    assert plain["summary"]["capillary_params"]["advected"] is False


def test_every_option_reaches_the_solver_and_the_json(runs: dict[str, Path], tree: Path, tmp_path: Path) -> None:
    """--m0, --km, --inlet-po2, --tissue-distance (a number and none) and the capillary overrides are recorded in the
    JSON and change a result number in the expected direction.

    Args:
        runs: The saved runs.
        tree: The tree folder.
        tmp_path: Temporary folder.

    Returns:
        None.
    """
    base = owt.load(runs["h"])["summary"]
    low_m0 = cli(tree, tmp_path / "a.npz", "--tissue-distance", "80", "--m0", "1.5e-4")["summary"]
    assert low_m0["solute_params"]["tissparam"][:2] == [1.5e-4, 10.5] and low_m0["consumption"] < base["consumption"]
    high_km = cli(tree, tmp_path / "b.npz", "--tissue-distance", "80", "--km", "20")["summary"]
    assert high_km["solute_params"]["tissparam"][:2] == [3.75e-4, 20.0] and high_km["consumption"] < base["consumption"]
    low_inlet = cli(tree, tmp_path / "c.npz", "--tissue-distance", "80", "--inlet-po2", "50")["summary"]
    assert low_inlet["options"]["inlet_po2"] == 50.0 and low_inlet["inflow"] < base["inflow"]
    everywhere = cli(tree, tmp_path / "d.npz", "--tissue-distance", "none")
    assert everywhere["summary"]["options"]["tissue_distance"] is None
    assert everywhere["summary"]["tissue"]["all"]["count"] == 8**3 > base["tissue"]["all"]["count"]
    assert base["options"]["tissue_distance"] == 80.0

    capillary = cli(
        tree, tmp_path / "e.npz", "--tissue-distance", "80", "--capillary", "--perfusion", "30", "--length-density",
        "200", "--shape", "balls", "--sizing", "anatomy",
    )["summary"]  # fmt: skip
    expected = dataclasses.replace(
        CAPILLARY_PARAMS, perfusion=30.0, length_density=200.0, shape="balls", sizing="anatomy"
    )
    assert capillary["capillary_params"] == dataclasses.asdict(expected)
    assert capillary["capillary_uptake"] != owt.load(runs["cap"])["summary"]["capillary_uptake"]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--tissue-distance", "nan"], "tissue-distance"),
        (["--tissue-distance", "-5"], "tissue-distance"),
        (["--tissue-distance", "far"], "could not convert"),
        (["--spacing", "0"], "spacing"),
        (["--spacing", "-25"], "spacing"),
        (["--margin", "-1"], "margin"),
        (["--perfusion", "30"], "need --capillary"),
        (["--advected"], "need --capillary"),
        (["--capillary", "--advected", "--shape", "balls"], "advected needs non-overlapping"),
        (["--tree", "NOTHING"], "tree folder"),
        (["--box-like", "NOTHING.npz"], "box-like"),
        (["--box-like", "RUN", "--spacing", "30"], "does not divide"),
    ],
)
def test_bad_options_give_a_one_line_error_and_write_nothing(
    extra: list[str], message: str, runs: dict[str, Path], tree: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """Each bad option exits with code 2 and a message naming it, and no output file is written.

    Args:
        extra: The offending arguments (NOTHING and RUN are replaced by a missing path and a saved run).
        message: Text the error must contain.
        runs: The saved runs.
        tree: The tree folder.
        tmp_path: Temporary folder.
        capsys: Pytest capture fixture.

    Returns:
        None.
    """
    extra = [a.replace("NOTHING", str(tmp_path / "nothing")).replace("RUN", str(runs["h"])) for a in extra]
    with pytest.raises(SystemExit) as stop:
        owt.main([str(tmp_path / "x.npz"), "--tree", str(tree), *OPTIONS, *extra])
    assert stop.value.code == 2 and message in capsys.readouterr().err
    assert not (tmp_path / "x.npz").exists()


def test_output_path_must_be_npz_and_its_folder_is_created(
    tree: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """A path that does not end in .npz is rejected before any work; a new nested folder is created for a good one.

    Args:
        tree: The tree folder.
        tmp_path: Temporary folder.
        capsys: Pytest capture fixture.

    Returns:
        None.
    """
    with pytest.raises(SystemExit):
        owt.main([str(tmp_path / "bad.json"), "--tree", str(tree), "--spacing", "50", *OPTIONS])
    assert ".npz" in capsys.readouterr().err
    cli(tree, tmp_path / "new" / "folder" / "good.npz", "--tissue-distance", "80")
    assert (tmp_path / "new" / "folder" / "good.json").is_file()


def test_a_run_that_did_not_converge_is_flagged_exits_nonzero_and_writes_strict_json(
    tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, runs: dict[str, Path]
) -> None:
    """With converged False the files are written, NOT CONVERGED is printed, the exit code is 1, NaN and infinity
    become null in the JSON, and `compare` marks that side.

    Args:
        tree: The tree folder.
        tmp_path: Temporary folder.
        monkeypatch: Pytest monkeypatch fixture.
        capsys: Pytest capture fixture.
        runs: The saved runs.

    Returns:
        None.
    """
    patch_solve(monkeypatch, converged=False, overshoot=float("nan"), clamped=float("inf"))
    out = tmp_path / "bad.npz"
    with pytest.raises(SystemExit) as stop:
        owt.main([str(out), "--tree", str(tree), "--spacing", "50", *OPTIONS])
    assert stop.value.code == 1 and "NOT CONVERGED" in capsys.readouterr().out
    assert out.is_file()

    def forbid(constant: str) -> None:
        raise AssertionError(f"{constant} in the JSON")

    summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"), parse_constant=forbid)
    assert summary["converged"] is False and summary["overshoot"] is None and summary["clamped"] is None
    r = owt.compare(out, runs["h"])
    text = capsys.readouterr().out
    first, second = text.splitlines()[:2]
    assert r["converged"] == (False, True) and f"A {out}  NOT CONVERGED" in first and "NOT CONVERGED" not in second
    assert "False" in text and "True" in text


def test_compare_a_result_with_itself_gives_zeros(runs: dict[str, Path], capsys: pytest.CaptureFixture) -> None:
    """Every difference is zero, the totals and statistics match side by side, and the table prints booleans.

    Args:
        runs: The saved runs.
        capsys: Pytest capture fixture.

    Returns:
        None.
    """
    r = owt.compare(runs["h"], runs["h"])
    assert r["segments"]["flow_weighted_mean_abs"] == 0 and r["segments"]["worst_difference"] == 0
    assert r["segments"]["count"] == 7 and r["converged"] == (True, True)
    assert r["cells"]["kind"] == "same" and r["cells"]["count"] > 0
    assert r["cells"]["max_abs"] == 0 and r["cells"]["mean_signed"] == 0
    assert all(x == y for x, y in r["totals"].values()) and set(r["tissue"]) == {"all"}
    assert all(x == y for x, y in r["tissue"]["all"].values())
    out = capsys.readouterr().out
    assert "flow-weighted mean" in out and "NOT CONVERGED" not in out
    assert any(line.startswith("converged") and line.split()[1:] == ["True", "True"] for line in out.splitlines())


def test_compare_segment_numbers_match_a_recomputation_with_signs_and_weights(
    runs: dict[str, Path], tmp_path: Path
) -> None:
    """Known blood tension differences: the flow-weighted mean |B - A| (not the plain mean), the worst segment (the
    largest |difference|, reported with its sign, diameter and flow) and the sign convention B - A in both orders.

    Args:
        runs: The saved runs.
        tmp_path: Temporary folder.

    Returns:
        None.
    """
    a = owt.load(runs["h"])
    shift = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -3.0, 0.7, 0.0])
    b_path = fabricate(runs["h"], tmp_path / "b.npz", segment_po2=a["segment_po2"] + shift)
    delta, flow = shift[:7], a["segment_flow"][:7]
    r = owt.compare(runs["h"], b_path)["segments"]
    assert r["count"] == 7 and r["worst_segment"] == 5 and r["worst_difference"] == pytest.approx(-3.0)
    assert r["flow_weighted_mean_abs"] == pytest.approx((flow * np.abs(delta)).sum() / flow.sum(), rel=1e-12)
    assert r["flow_weighted_mean_abs"] != pytest.approx(np.abs(delta).mean(), rel=1e-3)
    assert r["worst_diameter"] == 10.0 and r["worst_flow"] == pytest.approx(a["segment_flow"][5])
    back = owt.compare(b_path, runs["h"])["segments"]  # the weights are those of A
    weights = owt.load(b_path)["segment_flow"][:7]
    assert back["worst_difference"] == pytest.approx(3.0)
    assert back["flow_weighted_mean_abs"] == pytest.approx((weights * np.abs(delta)).sum() / weights.sum(), rel=1e-12)
    real = owt.compare(runs["h"], runs["cap"])["segments"]
    cap = owt.load(runs["cap"])
    d = (cap["segment_po2"] - a["segment_po2"])[:7]
    assert real["worst_segment"] == int(np.argmax(np.abs(d)))
    assert real["worst_difference"] == pytest.approx(d[real["worst_segment"]])
    assert real["flow_weighted_mean_abs"] == pytest.approx((flow * np.abs(d)).sum() / flow.sum(), rel=1e-12)
    reverse = owt.compare(runs["cap"], runs["h"])["segments"]
    assert reverse["worst_difference"] == pytest.approx(-real["worst_difference"])


def test_compare_same_grid_uses_the_common_consuming_cells_with_mixed_signs(
    runs: dict[str, Path], tmp_path: Path
) -> None:
    """Differences of +3 and -1 mmHg on cells of which A and B each lose different consuming cells (with absurd values
    there): count, mean |diff|, rms, max and the signed mean all equal a recomputation on the common cells.

    Args:
        runs: The saved runs.
        tmp_path: Temporary folder.

    Returns:
        None.
    """
    a = owt.load(runs["h"])
    flat = np.arange(a["po2"].size).reshape(a["po2"].shape)
    ranks = np.cumsum(a["tissue"].ravel()).reshape(a["po2"].shape)  # 1, 2, 3 ... on the consuming cells
    tissue_a = a["tissue"] & (ranks % 7 != 0)
    tissue_b = a["tissue"] & (ranks % 5 != 0)
    b_po2 = (a["po2"] + np.where(flat % 2 == 0, 3.0, -1.0)).astype(np.float32)
    b_po2 = np.where(a["tissue"] & ~tissue_b, np.float32(1000.0), b_po2)
    a_po2 = np.where(a["tissue"] & ~tissue_a, np.float32(-5000.0), a["po2"])
    pa = fabricate(runs["h"], tmp_path / "a.npz", po2=a_po2, tissue=tissue_a)
    pb = fabricate(runs["h"], tmp_path / "b.npz", po2=b_po2, tissue=tissue_b)
    c = owt.compare(pa, pb)["cells"]
    common = tissue_a & tissue_b
    d = b_po2[common].astype(np.float64) - a_po2[common]
    assert c["kind"] == "same" and c["count"] == int(common.sum())
    assert c["count"] < int(tissue_a.sum()) and c["count"] < int(tissue_b.sum())
    assert c["mean_abs"] == pytest.approx(np.abs(d).mean(), rel=1e-12)
    assert c["max_abs"] == pytest.approx(np.abs(d).max())
    assert c["rms"] == pytest.approx(np.sqrt((d * d).mean()), rel=1e-12)
    assert c["mean_signed"] == pytest.approx(d.mean(), rel=1e-12)
    assert 1.5 < c["mean_abs"] < 2.5 and 0.5 < c["mean_signed"] < 1.5 and c["rms"] > c["mean_abs"] + 0.1


def test_compare_with_no_common_consuming_cell_reports_zero_cells(
    runs: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """When B has no consuming cell, the cell comparison has count 0 and None statistics, and nothing crashes.

    Args:
        runs: The saved runs.
        tmp_path: Temporary folder.
        capsys: Pytest capture fixture.

    Returns:
        None.
    """
    none = np.zeros_like(owt.load(runs["h"])["tissue"])
    empty = fabricate(runs["h"], tmp_path / "empty.npz", tissue=none)
    cells = owt.compare(runs["h"], empty)["cells"]
    assert cells == {"kind": "same", "count": 0, "mean_abs": None, "rms": None, "max_abs": None, "mean_signed": None}
    assert "0 common consuming cells" in capsys.readouterr().out
    assert (
        owt.compare(
            runs["h"], fabricate(runs["h2"], tmp_path / "e2.npz", tissue=np.zeros_like(owt.load(runs["h2"])["tissue"]))
        )["cells"]["count"]
        == 0
    )  # blocks with no fine consuming cell


def test_compare_same_grid_with_and_without_capillaries(runs: dict[str, Path]) -> None:
    """Same-shape grids are compared cell by cell on the common consuming cells; only common stat groups are listed.

    Args:
        runs: The saved runs.

    Returns:
        None.
    """
    r = owt.compare(runs["h"], runs["cap"])
    a, b = owt.load(runs["h"]), owt.load(runs["cap"])
    common = a["tissue"] & b["tissue"]
    assert r["cells"]["count"] == int((common & np.isfinite(a["po2"]) & np.isfinite(b["po2"])).sum())
    expect = np.abs(b["po2"][common].astype(np.float64) - a["po2"][common]).max()
    assert r["cells"]["max_abs"] == pytest.approx(expect, rel=1e-12) and expect > 0
    assert set(r["tissue"]) == {"all"} and r["totals"]["capillary_uptake"][0] == 0 < r["totals"]["capillary_uptake"][1]


def test_compare_half_spacing_reports_the_block_means(runs: dict[str, Path]) -> None:
    """25 um against 50 um over the same box: the coarse cell is compared with the mean of its 8 fine cells, on the
    coarse cells whose 8 children all consume.

    Args:
        runs: The saved runs.

    Returns:
        None.
    """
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
    """A run with another margin has neither the shape nor a 2:1 relation: no cell comparison, segments compared.

    Args:
        runs: The saved runs.
        tree: The tree folder.
        tmp_path: Temporary folder.

    Returns:
        None.
    """
    cli(tree, tmp_path / "o.npz", "--margin", "90", "--tissue-distance", "80")
    r = owt.compare(runs["h"], tmp_path / "o.npz")
    assert r["cells"] is None and r["segments"]["count"] == 7


def test_compare_rejects_unusable_pairs(runs: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Different trees, no common flowing segment, a finer A, a missing file and solve options next to --compare are
    reported as clear errors.

    Args:
        runs: The saved runs.
        tmp_path: Temporary folder.
        capsys: Pytest capture fixture.

    Returns:
        None.
    """
    a = owt.load(runs["h"])
    other = fabricate(runs["h"], tmp_path / "other.npz", segment_diameter=a["segment_diameter"] + 1.0)
    with pytest.raises(ValueError, match="different trees"):
        owt.compare(runs["h"], other)
    dead = fabricate(runs["h"], tmp_path / "dead.npz", segment_po2=np.full_like(a["segment_po2"], np.nan))
    with pytest.raises(ValueError, match="no segment carries flow"):
        owt.compare(runs["h"], dead)
    with pytest.raises(ValueError, match="A is the finer run"):
        owt.compare(runs["h2"], runs["h"])
    for argv, text in (
        (["--compare", str(tmp_path / "missing.npz"), str(runs["h"])], "missing.npz"),
        (["--compare", str(runs["h"]), str(runs["h"]), "--spacing", "25"], "takes no other options"),
        (["--compare", str(runs["h"]), str(other)], "different trees"),
    ):
        with pytest.raises(SystemExit) as stop:
            owt.main(argv)
        assert stop.value.code == 2 and text in capsys.readouterr().err


def test_box_like_gives_exactly_double_cells_and_blocks(runs: dict[str, Path], tree: Path, tmp_path: Path) -> None:
    """--box-like reuses the box of a saved run (even with another margin), so a half-spacing run has exactly twice
    the shape per axis and `compare` reports "blocks".

    Args:
        runs: The saved runs.
        tree: The tree folder.
        tmp_path: Temporary folder.

    Returns:
        None.
    """
    out = tmp_path / "fine.npz"
    owt.main([str(out), "--tree", str(tree), "--spacing", "25", "--box-like", str(runs["h"]), *OPTIONS[:2],
              "--margin", "999", "--tissue-distance", "80"])  # fmt: skip
    fine, coarse = owt.load(out), owt.load(runs["h"])
    assert fine["po2"].shape == tuple(2 * n for n in coarse["po2"].shape)
    assert np.array_equal(fine["origin"], coarse["origin"]) and fine["summary"]["box"] == coarse["summary"]["box"]
    assert owt.compare(runs["h"], out)["cells"]["kind"] == "blocks"


def test_scales_need_regions(tree: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """--sheath-scale and --gap-scale without --regions are a one-line error.

    Args:
        tree: The tree folder.
        tmp_path: Temporary folder.
        capsys: Pytest capture fixture.

    Returns:
        None.
    """
    with pytest.raises(SystemExit):
        cli(tree, tmp_path / "x.npz", "--gap-scale", "0.5")
    assert "need --regions" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli(tree, tmp_path / "x.npz", "--territory-block", "sheath")
    assert "need --regions" in capsys.readouterr().err


def test_regions_run_writes_labels_and_per_region_statistics(
    runs: dict[str, Path], tree: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """A run with --regions and capillaries on a label file of nested cubes (core, gap, sheath around the middle of
    the box): the labels are in the npz, territories hold no gap or core cell, the JSON has the four regions with the
    default scales 0.1 (sheath), 1 and 1, the region consumptions add up to the total, the demand is the scale times
    M0 times the volume, the core depth profile starts at one cell, a zero sheath scale removes the sheath's
    consumption, a bad scale or file is a one-line error, and `compare` works between runs with and without
    regions.

    Args:
        runs: The saved runs.
        tree: The tree folder.
        tmp_path: Temporary folder.
        capsys: Pytest capture fixture.

    Returns:
        None.
    """
    centre = (np.indices((24, 16, 16)) + 0.5).transpose(1, 2, 3, 0) * 25.0 - 200.0
    cheb = np.abs(centre).max(axis=-1)
    labels = np.where(cheb < 75, 3, np.where(cheb < 125, 2, np.where(cheb < 175, 1, 0))).astype(np.uint8)
    labels[19:, 4:12, 4:12] = 1  # a sheath stub beyond the usual box (x up to 600 um), which must widen the box
    path = tmp_path / "regions.npz"
    np.savez_compressed(
        path, labels=labels, voxel_size=np.full(3, 25.0), origin=np.zeros(3), axis_order="xyz",
        sha256_core="c0", sha256_gap="c1", sha256_sheath="c2", rim_excluded=(centre[..., 1] > 0).astype(np.uint8),
    )  # fmt: skip
    options = ["--tissue-distance", "80", "--capillary", "--perfusion", "30", "--regions", str(path)]
    data = cli(tree, tmp_path / "r.npz", *options)
    s, regions = data["summary"], data["summary"]["regions"]
    assert data["regions"].dtype == np.uint8 and data["regions"].shape == data["po2"].shape
    assert {int(v) for v in np.unique(data["regions"])} == {0, 1, 2, 3}
    assert not (data["territory"][data["regions"] >= 2] >= 0).any()
    assert [k for k in regions if k != "nerve_inflow"] == list(owt.REGIONS) and s["options"]["sheath_scale"] == 0.1
    source = s["regions_source"]
    assert source["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest() and source["file"] == str(path.resolve())
    assert [source[f"sha256_{k}"] for k in ("core", "gap", "sheath")] == ["c0", "c1", "c2"]
    assert source["box_widened"] and source["nerve_high"][0] == 600.0
    assert s["box"]["high"][0] >= 640.0  # the nerve padded by the margin (40 um)
    assert data["po2"].shape[0] > owt.load(runs["h"])["po2"].shape[0]
    assert [regions[n]["scale"] for n in owt.REGIONS] == [None, 0.1, 1.0, 1.0]
    names = list(owt.REGIONS)
    assert sum(regions[n]["consumption"] for n in names) == pytest.approx(s["consumption"], rel=1e-9)
    outside = data["tissue"] & (data["regions"] == 0)  # the old meaning of the tissue statistics
    assert s["tissue"]["all"] == owt.tissue_stats(data["po2"], outside, data["spacing"])
    assert s["tissue"]["band"] == owt.tissue_stats(data["po2"], outside & (data["territory"] < 0), data["spacing"])
    flow = regions["nerve_inflow"]
    for union, codes in (("gap_core", (2, 3)), ("sheath_gap_core", (1, 2, 3))):
        capillary = float(data["capillary_source"][np.isin(data["regions"], codes)].sum())
        assert flow[union]["consumption"] == pytest.approx(sum(regions[names[c]]["consumption"] for c in codes))
        assert flow[union]["capillary"] == pytest.approx(capillary, rel=1e-9)
        assert flow[union]["inflow"] + flow[union]["capillary"] + flow[union]["vessels"] == pytest.approx(
            flow[union]["consumption"], rel=1e-9
        )
    m0, h = s["solute_params"]["tissparam"][0], data["spacing"]
    for name, code in (("sheath", 1), ("gap", 2), ("core", 3)):
        count = int(((data["regions"] == code) & ~data["lumen"]).sum())
        assert regions[name]["count"] == count > 0
        assert regions[name]["demand"] == pytest.approx(regions[name]["scale"] * m0 * count * (h * 1e-4) ** 3)
        assert 0 < regions[name]["fraction_of_demand"] <= 1.0
    depth = regions["core"]["depth"]
    assert depth[0]["depth_um"] == 0.5 * h and sum(b["count"] for b in depth) == regions["core"]["count"]
    assert regions["core"]["depth_below_1"] is None or regions["core"]["depth_below_1"] >= 0
    reliable = regions["core"]["depth_reliable"]  # the rim of the +y half of the box is excluded
    assert 0 < sum(b["count"] for b in reliable) < regions["core"]["count"]
    assert 0 < regions["core"]["surface_excluded_fraction"] < 1 and "depth_below_1_reliable" in regions["core"]
    off = cli(tree, tmp_path / "z.npz", *options, "--sheath-scale", "0")["summary"]["regions"]
    assert off["sheath"]["consumption"] == 0 and off["sheath"]["fraction_of_demand"] is None
    assert off["gap"]["consumption"] > 0
    assert owt.load(runs["h"])["summary"]["regions"] is None
    owt.compare(runs["cap"], tmp_path / "r.npz")
    assert "tissue, all cells" in capsys.readouterr().out
    for extra, message in ((["--sheath-scale", "-1"], "sheath-scale"), (["--regions", "NOTHING.npz"], "regions")):
        with pytest.raises(SystemExit):
            cli(tree, tmp_path / "bad.npz", *options, *extra)
        assert message in capsys.readouterr().err


def test_territory_block_sheath_keeps_territories_out_of_the_sheath_too(tree: Path, tmp_path: Path) -> None:
    """With --territory-block nerve (the default) territories may hold sheath cells but no gap or core cell; with sheath
    none of the three; the option is recorded in the JSON.

    Args:
        tree: The tree folder.
        tmp_path: Temporary folder.

    Returns:
        None.
    """
    labels = np.zeros((16, 16, 16), np.uint8)
    labels[4:12, 4:12, 4:12] = 1
    labels[5:11, 5:11, 5:11] = 2
    labels[7:9, 7:9, 7:9] = 3
    path = tmp_path / "regions.npz"
    np.savez_compressed(path, labels=labels, voxel_size=np.full(3, 25.0), origin=np.zeros(3), axis_order="xyz")
    options = ["--tissue-distance", "80", "--capillary", "--perfusion", "30", "--regions", str(path)]
    held = {}
    for mode in ("nerve", "sheath"):
        data = cli(tree, tmp_path / f"{mode}.npz", *options, "--territory-block", mode)
        assert data["summary"]["options"]["territory_block"] == mode
        held[mode] = [int(((data["territory"] >= 0) & (data["regions"] == c)).sum()) for c in (1, 2, 3)]
    assert held["nerve"][1:] == [0, 0] and held["sheath"] == [0, 0, 0]
    assert owt.load(tmp_path / "nerve.npz")["summary"]["options"]["territory_block"] == "nerve"
    default = cli(tree, tmp_path / "d.npz", *options)["summary"]["options"]["territory_block"]
    assert default == "nerve"


CAP = ["--capillary", "--tissue-distance", "80"]


def reference_run(tree: Path, out: Path, *extra: str) -> dict:
    """A saved run with capillaries at 50 um (the usual reference).

    Args:
        tree: The tree folder.
        out: OUT.npz path.
        *extra: Further command line arguments.

    Returns:
        What `load` returns for the run.
    """
    return cli(tree, out, *CAP, *extra)


def test_territories_from_a_reference_reproduce_it_with_its_parameters_and_statistics(
    runs: dict[str, Path], tree: Path, tmp_path: Path
) -> None:
    """With --territories-from the run takes the grid, the cells, the volumes, the conductances and the capillary
    parameters of the reference (its perfusion 30, not the default), the same options reproduce the reference field, the
    tip positions are saved, and the JSON records the file, its SHA-256, the stored conductance and the cells counted in
    the territory statistic.

    Args:
        runs: The saved runs.
        tree: The tree folder.
        tmp_path: Temporary folder.
    """
    ref = owt.load(runs["cap"])
    same = cli(tree, tmp_path / "same.npz", *CAP, "--territories-from", str(runs["cap"]))
    assert np.array_equal(same["po2"], ref["po2"]) and np.array_equal(same["territory"], ref["territory"])
    assert same["summary"]["capillary_params"] == ref["summary"]["capillary_params"]
    assert same["summary"]["capillary_params"]["perfusion"] == 30.0
    info = same["summary"]["territories_from"]
    assert info["conductance"] == "stored" and info["file"] == str(runs["cap"].resolve())
    assert info["sha256"] == hashlib.sha256(runs["cap"].read_bytes()).hexdigest() and "tip_conductance" in ref
    assert info["cells"] == same["summary"]["tissue"]["territory"]["count"] > 0 and info["not_tissue"] == 0
    assert ref["summary"]["territories_from"] is None
    assert np.array_equal(ref["tip_position"], np.array(POINTS, float)[ref["tip_node"]])


def test_the_territory_statistic_follows_the_reference_cells_that_are_tissue(
    runs: dict[str, Path], tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a reference the statistic "territory" covers the reference's territory cells that are tissue in the run,
    whatever the run's own territory array says (cells of a closed tip count), lumen cells that dropped out do not, and
    the JSON counts the cells counted and those that are not tissue now.

    Args:
        runs: The saved runs.
        tree: The tree folder.
        tmp_path: Temporary folder.
        monkeypatch: Pytest monkeypatch fixture.
    """
    ref = owt.load(runs["cap"])
    owned = np.flatnonzero(ref["territory"].ravel() >= 0)
    tissue = ref["tissue"].copy()
    tissue.flat[owned[:5]] = False  # five reference cells are lumen now
    territory = np.where(ref["territory"] == 0, -1, ref["territory"])  # the run's own array lost tip 0 (closed)
    patch_solve(monkeypatch, tissue=tissue, territory=territory)
    run = cli(tree, tmp_path / "r.npz", *CAP, "--territories-from", str(runs["cap"]))
    mask = (ref["territory"] >= 0) & tissue
    stats = run["summary"]["tissue"]
    assert stats["territory"] == owt.tissue_stats(run["po2"], mask, 50.0)
    assert stats["band"] == owt.tissue_stats(run["po2"], tissue & ~(ref["territory"] >= 0), 50.0)
    assert run["summary"]["territories_from"]["cells"] == int(mask.sum()) and mask.sum() == len(owned) - 5
    assert run["summary"]["territories_from"]["not_tissue"] == 5


def test_the_recomputed_conductance_follows_density_diffusion_and_empty_tips(tree: Path, tmp_path: Path) -> None:
    """A reference file without `tip_conductance` gets k_L rho_L V_i from its own JSON: for a run with another length
    density, maximum consumption and Michaelis constant it equals the stored value; with another tissue diffusion in the
    JSON it equals the independent computation with that diffusion; a tip without cells gets 0.

    Args:
        tree: The tree folder.
        tmp_path: Temporary folder.
    """
    ref = reference_run(tree, tmp_path / "dense.npz", "--length-density", "400", "--m0", "2e-4", "--km", "5")
    data, summary = dict(ref), ref["summary"]
    del data["summary"], data["tip_conductance"]
    data["spacing"] = np.float64(data["spacing"])
    old = tmp_path / "old.npz"
    np.savez_compressed(old, **data)
    old.with_suffix(".json").write_text(json.dumps(summary), encoding="utf-8")
    loaded, _, info = owt.load_reference(old)
    assert info["conductance"] == "recomputed" and summary["capillary_params"]["length_density"] == 400.0
    assert np.allclose(loaded.conductance, ref["tip_conductance"], rtol=1e-12, atol=0.0)
    summary["solute_params"]["diff"] = 9e-10
    data["tip_cells"] = np.array([0, *data["tip_cells"][1:]])
    odd = tmp_path / "odd.npz"
    np.savez_compressed(odd, **data)
    odd.with_suffix(".json").write_text(json.dumps(summary), encoding="utf-8")
    loaded, _, _ = owt.load_reference(odd)
    k_l = CapillaryParams(**summary["capillary_params"]).conductance(Resistance(), 9e-10 * DIFF_TO_UNIT)
    expected = k_l * 400.0e-6 * data["tip_volume"]
    assert loaded.conductance[0] == 0.0 and np.allclose(loaded.conductance[1:], expected[1:], rtol=1e-12, atol=0.0)
    assert not np.allclose(loaded.conductance[1:], ref["tip_conductance"][1:], rtol=1e-3)


def test_the_box_of_the_reference_is_taken_without_box_like(tree: Path, tmp_path: Path) -> None:
    """Without --box-like the grid is the reference's even where the run's own box (margin 40) would differ.

    Args:
        tree: The tree folder.
        tmp_path: Temporary folder.
    """
    wide = reference_run(tree, tmp_path / "wide.npz", "--margin", "80")
    own = cli(tree, tmp_path / "own.npz", *CAP)
    assert own["po2"].shape != wide["po2"].shape
    run = cli(tree, tmp_path / "run.npz", *CAP, "--territories-from", str(tmp_path / "wide.npz"))
    assert run["po2"].shape == wide["po2"].shape and np.array_equal(run["origin"], wide["origin"])
    assert np.array_equal(run["territory"], wide["territory"])


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--territories-from", "RUN"], "need --capillary"),
        (["--capillary", "--territories-from", "NOTHING"], "needs the saved run"),
        (["--capillary", "--territories-from", "RUN"], "has no capillaries"),
        (["--capillary", "--territories-from", "BOGUS"], "no usable parameters"),
        (["--capillary", "--spacing", "25", "--territories-from", "CAP"], "another grid"),
        (["--capillary", "--box-like", "WIDE", "--territories-from", "CAP"], "different grids"),
        (["--capillary", "--territories-from", "BALLS"], "overlap"),
        (["--capillary", "--territories-from", "CHAIN"], "use its reference"),
        (["--capillary", "--perfusion", "60", "--territories-from", "CAP"], "no effect with --territories-from"),
        (["--capillary", "--sizing", "anatomy", "--territories-from", "CAP"], "no effect with --territories-from"),
    ],
)
def test_bad_territories_from_gives_a_one_line_error_and_writes_nothing(
    extra: list[str], message: str, runs: dict[str, Path], tree: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """No --capillary, a missing reference, a reference without capillary parameters or with an unknown key in them,
    another spacing, a --box-like box that is not the reference's, a reference with overlapping territories, a chained
    reference and ignored sizing options each exit with code 2 and a message, and nothing is written.

    Args:
        extra: The arguments (NOTHING, RUN, CAP, WIDE, BALLS, BOGUS and CHAIN are replaced by paths).
        message: Text the error must contain.
        runs: The saved runs.
        tree: The tree folder.
        tmp_path: Temporary folder.
        capsys: Pytest capture fixture.
    """
    reference_run(tree, tmp_path / "balls.npz", "--shape", "balls")
    cli(tree, tmp_path / "wide.npz", "--margin", "80", "--tissue-distance", "80")
    cli(tree, tmp_path / "chain.npz", *CAP, "--territories-from", str(runs["cap"]))
    shutil.copy(runs["cap"], tmp_path / "bogus.npz")
    summary = json.loads(runs["cap"].with_suffix(".json").read_text(encoding="utf-8"))
    summary["capillary_params"]["bogus"] = 1
    (tmp_path / "bogus.json").write_text(json.dumps(summary), encoding="utf-8")
    names = {
        "NOTHING": tmp_path / "nothing", "RUN": runs["h"], "CAP": runs["cap"], "WIDE": tmp_path / "wide.npz",
        "BALLS": tmp_path / "balls.npz", "BOGUS": tmp_path / "bogus.npz", "CHAIN": tmp_path / "chain.npz",
    }  # fmt: skip
    extra = [str(names.get(a, a)) for a in extra]
    with pytest.raises(SystemExit) as stop:
        owt.main([str(tmp_path / "x.npz"), "--tree", str(tree), *BASE, "--tissue-distance", "80", *extra])
    assert stop.value.code == 2 and message in capsys.readouterr().err
    assert not (tmp_path / "x.npz").exists()


def test_the_output_may_not_be_the_reference_and_a_wrong_spacing_fails_before_the_flow_solve(
    runs: dict[str, Path], tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Writing over the reference file is refused and leaves it unchanged; a spacing other than the reference's is
    refused before the flow is solved.

    Args:
        runs: The saved runs.
        tree: The tree folder.
        tmp_path: Temporary folder.
        monkeypatch: Pytest monkeypatch fixture.
        capsys: Pytest capture fixture.
    """
    own = str(shutil.copy(runs["cap"], tmp_path / "self.npz"))
    shutil.copy(runs["cap"].with_suffix(".json"), tmp_path / "self.json")
    before = Path(own).read_bytes()
    with pytest.raises(SystemExit):
        owt.main([own, "--tree", str(tree), "--spacing", "50", *BASE, *CAP, "--territories-from", own])
    assert "must not be the reference" in capsys.readouterr().err and Path(own).read_bytes() == before
    monkeypatch.setattr(owt.netflow, "simulate", lambda *a, **k: pytest.fail("the flow was solved"))
    with pytest.raises(SystemExit):
        owt.main([str(tmp_path / "x.npz"), "--tree", str(tree), "--spacing", "25", *BASE, *CAP,
                  "--territories-from", str(runs["cap"])])  # fmt: skip
    assert "another grid" in capsys.readouterr().err


def test_the_runner_hands_the_tip_positions_to_the_solver(
    runs: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """On a tree whose two open tips (nodes 4 and 5) swapped places the same nodes mean other tips: the run stops with a
    one-line error naming them, exit code 2, and writes nothing.

    Args:
        runs: The saved runs.
        tmp_path: Temporary folder.
        capsys: Pytest capture fixture.
    """
    points = list(POINTS)
    points[4], points[5] = points[5], points[4]
    (tmp_path / "swapped_tree").mkdir()
    swapped = write_tree(tmp_path / "swapped_tree", points)
    with pytest.raises(SystemExit) as stop:
        owt.main([str(tmp_path / "x.npz"), "--tree", str(swapped), "--spacing", "50", *BASE, *CAP,
                  "--territories-from", str(runs["cap"])])  # fmt: skip
    err = capsys.readouterr().err
    assert stop.value.code == 2 and "tips [4, 5] of this run lie elsewhere" in err and not (tmp_path / "x.npz").exists()


@pytest.mark.parametrize("reference_advected", [False, True])
def test_a_run_keeps_its_own_advected_choice(
    reference_advected: bool, runs: dict[str, Path], tree: Path, tmp_path: Path
) -> None:
    """Whether the capillary blood is advected is the run's own option, not the reference's: the JSON records it, the
    capillary blood tension is saved only for an advected run, and the field differs from the reference's.

    Args:
        reference_advected: Whether the reference run is advected.
        runs: The saved runs.
        tree: The tree folder.
        tmp_path: Temporary folder.
    """
    path = tmp_path / "ref.npz" if reference_advected else runs["cap"]
    ref = reference_run(tree, path, "--advected") if reference_advected else owt.load(path)
    run_flag = [] if reference_advected else ["--advected"]
    run = cli(tree, tmp_path / "run.npz", *CAP, *run_flag, "--territories-from", str(path))
    assert run["summary"]["capillary_params"]["advected"] is (not reference_advected)
    assert ref["summary"]["capillary_params"]["advected"] is reference_advected
    assert ("capillary_po2" in run) is (not reference_advected) and np.array_equal(run["territory"], ref["territory"])
    assert np.abs(run["po2"] - ref["po2"]).max() > 1e-4


def test_a_different_tissue_definition_is_warned_about(
    runs: dict[str, Path], tree: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """Another --tissue-distance, or --regions in only one of the two runs, gives one warning line on stderr and in the
    JSON warnings that names both values; the run still completes. The same definition gives no such warning.

    Args:
        runs: The saved runs.
        tree: The tree folder.
        tmp_path: Temporary folder.
        capsys: Pytest capture fixture.
    """
    same = cli(tree, tmp_path / "same.npz", *CAP, "--territories-from", str(runs["cap"]))
    assert not any("tissue definition" in w for w in same["summary"]["warnings"])
    capsys.readouterr()
    other = cli(tree, tmp_path / "other.npz", "--capillary", "--tissue-distance", "120", "--territories-from",
                str(runs["cap"]))  # fmt: skip
    note = [w for w in other["summary"]["warnings"] if "tissue definition" in w]
    assert len(note) == 1 and "--tissue-distance 120.0 here, 80.0 in the reference" in note[0]
    assert note[0] in capsys.readouterr().err and other["summary"]["converged"]
    shutil.copy(runs["cap"], tmp_path / "with_regions.npz")
    summary = json.loads(runs["cap"].with_suffix(".json").read_text(encoding="utf-8"))
    summary["options"]["regions"] = "nerve_regions.npz"
    (tmp_path / "with_regions.json").write_text(json.dumps(summary), encoding="utf-8")
    run = cli(tree, tmp_path / "r.npz", *CAP, "--territories-from", str(tmp_path / "with_regions.npz"))
    assert any("--regions None here, 'nerve_regions.npz' in the reference" in w for w in run["summary"]["warnings"])
