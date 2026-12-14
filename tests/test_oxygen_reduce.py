"""Tests of scripts/oxygen_reduce.py: the reduction of a saved oxygen run to profiles, distributions and planes."""

from pathlib import Path

import numpy as np
import pytest

from scripts.oxygen_reduce import BINS, CLASSES, IDLE, LUMEN, main, reduce


def saved_run(path: Path, regions: bool = True) -> dict:
    """Write a small synthetic saved run (12 x 6 x 5 cells of 50 um) to `path` and return its arrays."""
    rng = np.random.default_rng(3)
    shape = (12, 6, 5)
    arrays = {
        "po2": rng.uniform(0.0, 130.0, shape).astype(np.float32),
        "lumen": rng.random(shape) < 0.1,
        "tissue": rng.random(shape) < 0.6,
        "origin": np.array([100.0, -20.0, 7.0]),
        "spacing": np.float64(50.0),
        "segment_po2": rng.uniform(20.0, 75.0, 4),
        "tip_flow": rng.uniform(1.0, 9.0, 3),
        "piece_po2": rng.uniform(20.0, 75.0, 9),
    }
    if regions:
        arrays["regions"] = rng.integers(0, 4, shape).astype(np.uint8)
    np.savez_compressed(path, **arrays)
    return arrays


def test_profiles_histogram_and_planes(tmp_path: Path) -> None:
    """Sums, counts, histogram and planes equal a direct evaluation of the saved arrays."""
    run = saved_run(tmp_path / "run.npz")
    got = reduce(tmp_path / "run.npz", tmp_path / "sub" / "small.npz", [130.0, 660.0])
    with np.load(tmp_path / "sub" / "small.npz") as file:
        stored = {k: file[k] for k in file.files}
    assert set(stored) == set(got)
    cls = np.where(run["regions"] > 0, run["regions"], np.where(run["tissue"], 0, IDLE))
    cls[run["lumen"]] = LUMEN
    assert list(stored["classes"]) == list(CLASSES)
    np.testing.assert_allclose(stored["x_um"], 100.0 + (np.arange(12) + 0.5) * 50.0)
    for c in range(len(CLASSES)):
        mine = np.where(cls == c, run["po2"].astype(np.float64), 0.0)
        np.testing.assert_allclose(stored["profile_sum"][c], mine.sum(axis=(1, 2)), rtol=1e-12)
        np.testing.assert_array_equal(stored["profile_count"][c], (cls == c).sum(axis=(1, 2)))
        np.testing.assert_array_equal(stored["histogram"][c], np.histogram(run["po2"][cls == c], BINS)[0])
    assert stored["histogram"].sum() == (cls != LUMEN).sum()
    assert stored["histogram"][:, -1].sum() == ((run["po2"] >= 100.0) & (cls != LUMEN)).sum() > 0
    np.testing.assert_array_equal(stored["plane_yz_x_um"], [125.0, 675.0])  # nearest slice centres
    np.testing.assert_array_equal(stored["plane_yz_class"], cls[[0, 11]])
    nerve = np.argwhere((cls >= 1) & (cls <= 3))
    j, k = np.rint(nerve[:, 1:].mean(axis=0)).astype(int)
    assert stored["plane_xz_y_um"] == -20.0 + (j + 0.5) * 50.0 and stored["plane_xy_z_um"] == 7.0 + (k + 0.5) * 50.0
    np.testing.assert_array_equal(stored["plane_xy_class"], cls[:, :, k])
    plane = stored["plane_xz"]
    assert plane.dtype == np.float16 and np.array_equal(np.isnan(plane), run["lumen"][:, j, :])
    np.testing.assert_allclose(plane[~np.isnan(plane)], run["po2"][:, j, :][~run["lumen"][:, j, :]], rtol=1e-3)
    np.testing.assert_array_equal(stored["segment_po2"], run["segment_po2"])
    np.testing.assert_array_equal(stored["tip_flow"], run["tip_flow"])
    assert "piece_po2" not in stored


def test_without_regions_and_without_cross_sections(tmp_path: Path) -> None:
    """A run without nerve labels has only consuming and idle cells; the planes go through the middle of the box."""
    run = saved_run(tmp_path / "run.npz", regions=False)
    got = main([str(tmp_path / "run.npz"), str(tmp_path / "small.npz")])
    assert got["profile_count"][1:4].sum() == 0
    assert got["profile_count"][0].sum() == (run["tissue"] & ~run["lumen"]).sum()
    assert got["profile_count"][IDLE].sum() == (~run["tissue"] & ~run["lumen"]).sum()
    assert got["plane_yz"].shape == (0, 6, 5)
    assert got["plane_xz_y_um"] == -20.0 + 3.5 * 50.0 and got["plane_xy_z_um"] == 7.0 + 2.5 * 50.0


def test_errors(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """A cross section outside the grid, a wrong output suffix and a missing run end in a one-line error."""
    saved_run(tmp_path / "run.npz")
    with pytest.raises(ValueError, match="must lie between"):
        reduce(tmp_path / "run.npz", tmp_path / "small.npz", [5000.0])
    with pytest.raises(ValueError, match="must end in .npz"):
        reduce(tmp_path / "run.npz", tmp_path / "small.txt", [])
    with pytest.raises(SystemExit) as stop:
        main([str(tmp_path / "missing.npz"), str(tmp_path / "small.npz")])
    assert stop.value.code == 2 and capsys.readouterr().err.startswith("error: ")
    assert not (tmp_path / "small.npz").exists()
