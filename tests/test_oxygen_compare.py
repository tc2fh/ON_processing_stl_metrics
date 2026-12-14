"""Tests of scripts/oxygen_compare.py: the comparison page and the slide figures built from reduced oxygen runs."""

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.oxygen_compare import PLANE_MAX, colours, main
from scripts.oxygen_reduce import reduce
from tests.test_oxygen_field import make_vessels


def study(folder: Path, spacings: tuple[float, ...] = (50.0, 50.0, 50.0)) -> Path:
    """Write a manifest with three runs (two cases, two pressures) of synthetic fields into `folder`."""
    rng = np.random.default_rng(5)
    runs = []
    for n, ((case, pressure), h) in enumerate(zip((("rigid", 62), ("reg0", 62), ("reg0", 50)), spacings)):
        shape = tuple(round(s * 50.0 / h) for s in (12, 6, 4))
        np.savez_compressed(
            folder / f"run{n}.npz", po2=rng.uniform(0.0, 80.0, shape).astype(np.float32), lumen=rng.random(shape) < 0.1,
            tissue=rng.random(shape) < 0.7, regions=rng.integers(0, 4, shape).astype(np.uint8),
            origin=np.array([1000.0, 0.0, 0.0]), spacing=np.float64(h), tip_flow=np.array([1.0e5, 2.0e5 + n]),
        )  # fmt: skip
        reduce(folder / f"run{n}.npz", folder / f"run{n}.viz.npz", [1300.0])
        region = {"mean": 10.0 + n, "fraction_of_demand": 0.5}
        stats = {"volume_mm3": 3.0, "mean": 20.0 + n, "fraction_below_10": 0.1}
        summary = {"converged": True, "inflow": 8.0e-4, "extraction": 0.5, "tissue": {"all": stats, "territory": stats},
                   "regions": {"sheath": region, "gap": region, "core": region}}  # fmt: skip
        (folder / f"run{n}.json").write_text(json.dumps(summary), encoding="utf-8")
        runs.append({"case": case, "pressure_mmhg": pressure, "viz": f"run{n}.viz.npz", "summary": f"run{n}.json"})
    manifest = {
        "title": "Study", "intro": "Intro", "status": [{"kind": "info", "head": "H", "text": "T"}],
        "method": [{"head": "M", "html": "<p>m</p>"}], "notes": {"profile": "N"},
        "control": {"case": "rigid", "pressure_mmhg": 62},
        "zinn_haller": {"x_um": 1200, "low_um": 1100, "high_um": 1300},
        "cases": [{"id": "rigid", "label": "Rigid", "neutral": True}, {"id": "reg0", "label": "Passive"},
                  {"id": "all", "label": "All three"}],
        "groups": [{"id": "mechanisms", "label": "mechanisms", "cases": ["rigid", "reg0", "all"]},
                   {"id": "capacity", "label": "capacity", "ordered": True, "cases": ["rigid", "reg0", "all"]}],
        "runs": runs,
    }  # fmt: skip
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder / "manifest.json"


def page_data(page: Path) -> dict:
    """The data block embedded in a built page."""
    text = page.read_text(encoding="utf-8")
    start = text.index('<script id="data" type="application/json">') + len('<script id="data" type="application/json">')
    return json.loads(text[start : text.index("</script>", start)])


def test_page_and_figures(tmp_path: Path) -> None:
    """The page embeds every run with its numbers, profiles and planes, and the figures are written."""
    out = tmp_path / "out"
    page = main([str(study(tmp_path)), str(out)])
    data = page_data(page)
    assert "__DATA__" not in page.read_text(encoding="utf-8") and "__TITLE__" not in page.read_text(encoding="utf-8")
    assert [r["id"] for r in data["runs"]] == ["rigid_62", "reg0_62", "reg0_50"]
    assert data["control_run"] == "rigid_62" and data["pressures"] == [50.0, 62.0]
    assert data["zinn_haller"] == {"x_mm": 1.2, "lo_mm": 1.1, "hi_mm": 1.3}
    run = data["runs"][0]
    with np.load(tmp_path / "run0.viz.npz") as file:
        small = {k: file[k] for k in file.files}
    np.testing.assert_allclose(run["profile"]["x"], small["x_um"] / 1000.0)
    np.testing.assert_allclose(run["profile"]["sum"]["core"], small["profile_sum"][3] * 0.0025, rtol=1e-4)
    np.testing.assert_allclose(run["profile"]["area"]["gap"], small["profile_count"][2] * 0.0025, rtol=1e-4)
    assert run["cdf"]["sheath"][-1] == pytest.approx(1.0) and len(run["cdf"]["sheath"]) == len(data["cdf_x"]) == 200
    assert run["metrics"]["inflow_ml_min"] == pytest.approx(0.3) and run["metrics"]["sheath_met"] == pytest.approx(50.0)
    assert [k for k, _ in data["plane_keys"]] == ["xy", "xz", "yz1500"]
    plane = run["planes"]["xy"]
    assert data["runs"][1]["planes"]["xy"]["png"] != plane["png"] and len(data["images"]) == 9
    png = base64.b64decode(data["images"][plane["png"]].split(",")[1])
    rgb = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(float)
    assert rgb.shape == (plane["h"], plane["w"], 3) == (6, 12, 3)
    field, kind = small["plane_xy"].T[::-1].astype(float), small["plane_xy_class"].T[::-1]
    np.testing.assert_array_equal(rgb[..., 2], kind)
    decoded = (rgb[..., 0] * 256 + rgb[..., 1]) / 65535 * PLANE_MAX
    np.testing.assert_allclose(decoded[kind != 255], field[kind != 255], atol=PLANE_MAX / 65535)
    assert (plane["u"], plane["v"], plane["u0"], plane["du"]) == ("x", "y", 1000.0, 50.0)
    names = {p.name for p in (out / "figures").iterdir()}
    assert {"along_x_mechanisms_62mmHg_tissue.png", "along_x_mechanisms_62mmHg_nerve.png",
            "along_x_capacity_62mmHg_tissue.png", "along_x_reg0_pressures_tissue.png",
            "distribution_mechanisms_62mmHg.png", "response_mechanisms.png", "map_xy_rigid_62.png",
            "map_xy_reg0_62_minus_control.png", "map_xz_reg0_50.png"} <= names  # fmt: skip
    assert "map_xy_rigid_62_minus_control.png" not in names and "along_x_mechanisms_50mmHg_tissue.png" not in names


def test_finer_run_is_block_averaged(tmp_path: Path) -> None:
    """A 25 um run is shown on pairs of cells, so its planes have the shape of a 50 um run."""
    data = page_data(main([str(study(tmp_path, (50.0, 25.0, 50.0))), str(tmp_path / "out")]))
    coarse, fine = data["runs"][0]["planes"]["xy"], data["runs"][1]["planes"]["xy"]
    assert (fine["w"], fine["h"], fine["du"]) == (coarse["w"], coarse["h"], 50.0)
    assert len(data["runs"][1]["profile"]["x"]) == 24


def test_colours_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """Colours follow the case; a manifest with a bad case, a duplicate run or a missing control ends in an error."""
    cases = {"rigid": {"neutral": True}, "a": {}, "b": {}, "c": {}}
    plain = colours({"cases": ["rigid", "a", "b", "c"]}, cases)
    ordered = colours({"cases": ["rigid", "a", "b", "c"], "ordered": True}, cases)
    assert plain["rigid"] == ordered["rigid"] and len(set(plain.values())) == 4 and len(set(ordered.values())) == 4
    assert colours({"cases": ["a", "c"]}, cases)["c"] != plain["c"]  # position among the group's own cases
    manifest = json.loads(study(tmp_path).read_text(encoding="utf-8"))
    for change in ({"control": {"case": "all", "pressure_mmhg": 62}}, {"runs": manifest["runs"][:1] * 2},
                   {"runs": [{**manifest["runs"][0], "case": "nobody"}]}):  # fmt: skip
        (tmp_path / "bad.json").write_text(json.dumps({**manifest, **change}), encoding="utf-8")
        with pytest.raises(SystemExit) as stop:
            main([str(tmp_path / "bad.json"), str(tmp_path / "bad")])
        assert stop.value.code == 2 and capsys.readouterr().err.startswith("error: ")
        assert not (tmp_path / "bad" / "index.html").exists()


def test_vessels(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """With a tree in the manifest the page holds the segment ends and each run's diameter change against control,
    the measures follow, a figure is written per run with changed diameters, and another network is an error."""
    points = [(50, 200, 200), (150, 200, 200), (250, 300, 100), (250, 100, 300)]
    net, _ = make_vessels(points, [[0, 1], [1, 2], [1, 3]], [20, 16, 10], [2.0, 1.2, 0.8])
    (tmp_path / "tree").mkdir()
    net.to_file(tmp_path / "tree" / "Network.dat")
    manifest = json.loads(study(tmp_path).read_text(encoding="utf-8"))
    for n, factor in enumerate(([1, 1, 1], [1, 1, 1], [1.0, 0.9, 1.2])):
        with np.load(tmp_path / f"run{n}.viz.npz") as file:
            arrays = {k: file[k] for k in file.files}
        np.savez(tmp_path / f"run{n}.viz.npz", **arrays, segment_diameter=np.array([20.0, 16.0, 10.0]) * factor)
    (tmp_path / "manifest.json").write_text(json.dumps({**manifest, "tree": "tree"}), encoding="utf-8")
    out = tmp_path / "out"
    data = page_data(main([str(tmp_path / "manifest.json"), str(out)]))
    np.testing.assert_allclose(np.reshape(data["vessels"]["ends"], (3, 2, 3))[1] * 1000, [points[1], points[2]])
    assert data["vessels"]["diameter"] == [20.0, 16.0, 10.0]
    assert [r["diameter_change"] for r in data["runs"]] == [None, None, pytest.approx([0.0, -10.0, 20.0])]
    metrics = data["runs"][2]["metrics"]
    assert metrics["diameter_median"] == pytest.approx(0.0) and metrics["diameter_p95"] == pytest.approx(18.0)
    assert metrics["inflow_rel"] == pytest.approx(100.0 * 300002 / 300000)
    assert data["runs"][1]["metrics"]["diameter_median"] == 0.0
    names = {p.name for p in (out / "figures").iterdir()}
    assert "vessels_reg0_50.png" in names and "vessels_reg0_62.png" not in names and "vessels_rigid_62.png" not in names
    with np.load(tmp_path / "run0.viz.npz") as file:
        arrays = {k: file[k] for k in file.files}
    np.savez(tmp_path / "run0.viz.npz", **{**arrays, "segment_diameter": np.array([21.0, 16.0, 10.0])})
    with pytest.raises(SystemExit) as stop:
        main([str(tmp_path / "manifest.json"), str(tmp_path / "bad")])
    assert stop.value.code == 2 and "not the network of the control run" in capsys.readouterr().err
