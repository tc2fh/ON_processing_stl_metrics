"""Tests for vessel_trace/cli.py: the whole worker path, the blind review with controls, role refusals, point
references, strict JSON, exports and score, on one small synthetic project.

The synthetic image (level 0 voxels 2 x 2 x 4 um, extent 200 x 120 x 120 um from the origin) holds in channel 0
("sma") tube A along x (y 40, z 50, radius 5 um, through the whole image) and tube B along y (x 70, z 80, y 5 to 95,
radius 5 um), and in all three channels a blob stretched along z (centre (30, 80, 50), semi-axes 4, 4, 30 um). The
regions file marks x < 100 um as core (3) and the rest as gap (2); the hand-traced tree holds tubes A and B. Blocks
are 100 um with 10 um overlap, so block b0_0_0 holds tube B, the blob and the first half of tube A.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path

import h5py
import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from tests.test_ims_io import bin_level, bytes_array
from vessel_trace import cli

REPO = Path(__file__).resolve().parents[1]
SHAPE = (30, 60, 100)  # (z, y, x) level 0 voxels
VOXEL = np.array([2.0, 2.0, 4.0])  # um (x, y, z)
TUBE_A = (np.array([0.0, 40.0, 50.0]), np.array([200.0, 40.0, 50.0]))
TUBE_B = (np.array([70.0, 5.0, 80.0]), np.array([70.0, 95.0, 80.0]))
BLOB = (np.array([30.0, 80.0, 50.0]), np.array([4.0, 4.0, 30.0]))
RADIUS, BACKGROUND, BRIGHT = 5.0, 20.0, 200.0
BLUR_UM = np.array([2.0, 2.0, 6.0])  # Gaussian sigma (x, y, z) of the image, as the real data is blurred
BLOCK = "b0_0_0"
A_END = "105,40,50"  # on tube A, 5 um beyond the cell of b0_0_0 and inside its work box (the trace may not leave it)


def segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance of points to the straight piece a -> b.

    Args:
        points: (n, 3) points in um.
        a: Start (x, y, z).
        b: End (x, y, z).

    Returns:
        (n,) distances in um.
    """
    t = np.clip((points - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(points - (a + t[:, None] * (b - a)), axis=1)


def write_project_files(folder: Path) -> dict[str, Path]:
    """Write the synthetic image (2 levels, 3 channels), the regions file and the hand-traced tree.

    Args:
        folder: Output folder.

    Returns:
        {"image", "regions", "nodes", "segments"} paths.
    """
    z, y, x = np.indices(SHAPE)
    points = (np.stack([x, y, z], axis=-1).reshape(-1, 3) + 0.5) * VOXEL
    tubes = (segment_distance(points, *TUBE_A) <= RADIUS) | (segment_distance(points, *TUBE_B) <= RADIUS)
    blob = (((points - BLOB[0]) / BLOB[1]) ** 2).sum(axis=1) <= 1
    rng = np.random.default_rng(0)
    path = folder / "synthetic.ims"
    with h5py.File(path, "w") as file:
        info = file.create_group("DataSetInfo/Image")
        for i in range(3):
            info.attrs[f"ExtMin{i}"] = bytes_array("0.000")
            info.attrs[f"ExtMax{i}"] = bytes_array(f"{SHAPE[2 - i] * VOXEL[i]:.3f}")
        for channel in range(3):
            value = (BRIGHT - BACKGROUND) * ((tubes if channel == 0 else False) | blob)
            volume = BACKGROUND + ndimage.gaussian_filter(
                value.reshape(SHAPE).astype(float), BLUR_UM[::-1] / VOXEL[::-1]
            )
            volume = np.rint(volume + rng.normal(0, 3, SHAPE)).astype(np.uint16)
            group = file.create_group(f"DataSetInfo/Channel {channel}")
            group.attrs["Color"] = bytes_array("1.000 1.000 1.000")
            group.attrs["ColorRange"] = bytes_array("0 4000")
            for level in range(2):
                if level:
                    volume = bin_level(volume, (True, True, True))
                group = file.create_group(f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel {channel}")
                for axis, size in zip("ZYX", volume.shape, strict=True):
                    group.attrs[f"ImageSize{axis}"] = bytes_array(str(size))
                group.create_dataset("Data", data=volume, chunks=(8, 16, 16))
    labels = np.full((20, 12, 12), 2, np.uint8)
    labels[:10] = 3
    np.savez(folder / "regions.npz", labels=labels, voxel_size=np.array([10.0, 10.0, 10.0]))
    nodes, edges = [], []
    for a, b in (TUBE_A, TUBE_B):
        first = len(nodes) + 1
        nodes += [a + t * (b - a) for t in np.linspace(0, 1, 11)]
        edges += [(first + i, first + i + 1) for i in range(10)]
    lines = ["node_id,x_um,y_um,z_um,radius_um"] + [
        f"{i + 1},{p[0]},{p[1]},{p[2]},{RADIUS}" for i, p in enumerate(nodes)
    ]
    (folder / "tree.nodes.csv").write_text("\n".join(lines) + "\n")
    lines = ["segment_id,start_node,end_node"] + [f"{i + 1},{a},{b}" for i, (a, b) in enumerate(edges)]
    (folder / "tree.segments.csv").write_text("\n".join(lines) + "\n")
    return {
        "image": path,
        "regions": folder / "regions.npz",
        "nodes": folder / "tree.nodes.csv",
        "segments": folder / "tree.segments.csv",
    }


def vt(folder: Path, role: str, job: str, *args: str) -> tuple[int, dict]:
    """Run one command through cli.main and parse its standard output as strict JSON.

    Args:
        folder: Project folder.
        role: Role of the job.
        job: Job id.
        *args: Command and options.

    Returns:
        (exit code, the JSON object).
    """
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        code = cli.main([*args, "--project", str(folder), "--job", job, "--role", role])
    text = buffer.getvalue()
    assert text.count("\n") == 1, text  # exactly one JSON object on one line
    data = json.loads(text, parse_constant=lambda c: pytest.fail(f"non-strict JSON constant {c}"))
    assert isinstance(data["images"], list)
    assert (code == 2) == ("error" in data)
    return code, data


def ok(folder: Path, role: str, job: str, *args: str) -> dict:
    """Run a command that must succeed.

    Args:
        folder: Project folder.
        role: Role of the job.
        job: Job id.
        *args: Command and options.

    Returns:
        The JSON object.
    """
    code, data = vt(folder, role, job, *args)
    assert code == 0, data
    return data


def refused(folder: Path, role: str, job: str, *args: str) -> str:
    """Run a command that must fail.

    Args:
        folder: Project folder.
        role: Role of the job.
        job: Job id.
        *args: Command and options.

    Returns:
        The error message.
    """
    code, data = vt(folder, role, job, *args)
    assert code == 2, data
    return data["error"]


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A project with blocks and block b0_0_0 prepared (sma and endomucin), made through the command line.

    Args:
        tmp_path_factory: Pytest factory of temporary folders.

    Returns:
        The project folder.
    """
    root = tmp_path_factory.mktemp("cli")
    files = write_project_files(root)
    folder = root / "project"
    out = ok(
        folder, "orchestrator", "o1", "init", "--image", str(files["image"]), "--regions", str(files["regions"]),
        "--truth-nodes", str(files["nodes"]), "--truth-segments", str(files["segments"]), "--block-size", "100",
        "--overlap", "10",
    )  # fmt: skip
    assert [c["name"] for c in out["channels"]] == ["sma", "endomucin", "lyve1"]
    assert out["extent_um"] == [[0.0, 0.0, 0.0], [200.0, 120.0, 120.0]] and out["registered"] == "o1"
    for job, role in (("w1", "worker"), ("w2", "worker"), ("w9", "worker"), ("v1", "verifier"), ("v2", "verifier")):
        assert ok(folder, "orchestrator", "o1", "job", "add", job, "--as", role) == {
            "job": job,
            "role": role,
            "images": [],
        }
    assert "not registered" in refused(folder, "worker", "w7", "summary")
    assert "registered as worker, not verifier" in refused(folder, "verifier", "w1", "summary")
    assert "never changes" in refused(folder, "orchestrator", "o1", "job", "add", "w1", "--as", "verifier")
    assert "must match" in refused(folder, "orchestrator", "o1", "job", "add", "W1", "--as", "worker")
    assert ok(folder, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")["blocks"] == 8
    out = ok(folder, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "97")
    assert set(out["channels"]) == {"sma", "endomucin"} and out["cache_mb"] < 5
    again = ok(folder, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "97")
    assert again["already_prepared"] and again["channels"]["sma"]["candidates"] == out["channels"]["sma"]["candidates"]
    return folder


@pytest.fixture(autouse=True)
def short_chains(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """The volumes of the older tests (blocks of 100 um) hold no chain of 200 um: there a chain counts from 40 um, so
    that what they test (the worker's path, the blind review, the controls) does not depend on the chain rule; the
    tests of the chain rule (fixtures chained, chain_traced) keep the store's 200 um.

    Args:
        request: The test's request.
        monkeypatch: The test's monkeypatch.
    """
    from vessel_trace import store

    if not {"chained", "chain_traced"} & set(request.fixturenames):
        monkeypatch.setattr(store, "CHAIN_MIN_UM", 40.0)


@pytest.fixture
def project(prepared: Path, tmp_path: Path) -> Path:
    """A fresh copy of the prepared project for one test.

    Args:
        prepared: The prepared project.
        tmp_path: Pytest temporary folder.

    Returns:
        The copy's folder.
    """
    return Path(shutil.copytree(prepared, tmp_path / "project"))


def known_candidates(folder: Path) -> dict[str, dict]:
    """The sma candidates of tube A, tube B and the blob, found by position and direction.

    Args:
        folder: Project folder.

    Returns:
        {"A", "B", "blob"}: candidate dicts as the `candidates` command lists them.
    """
    found = ok(folder, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"]  # full fields
    sma = [c for c in found if c["channel"] == "sma"]

    def pick(test: object) -> dict:
        """The one candidate passing a test."""
        chosen = [c for c in sma if test(np.array(c["point"]), np.abs(c["axis"]))]
        assert len(chosen) == 1, sma
        return chosen[0]

    return {
        "A": pick(lambda p, a: abs(p[1] - 40) < 3 and abs(p[2] - 50) < 3 and a[0] > 0.99),
        "B": pick(lambda p, a: abs(p[0] - 70) < 3 and abs(p[2] - 80) < 3 and a[1] > 0.99),
        "blob": pick(
            lambda p, a: np.linalg.norm(p[:2] - BLOB[0][:2]) < 4 and abs(p[2] - BLOB[0][2]) < 15 and a[2] > 0.95
        ),
    }


@pytest.fixture
def crowded_shift(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a shifted control lie on a vessel. In the small test volume the only structures that give a shifted copy
    a measurable radius are the two tubes and the blob, so every measurable copy touches one of them; the tests of
    the other control rules switch the "known to be false" limits off (test_shifted_control_must_be_off_every_vessel
    tests them)."""
    monkeypatch.setattr(cli, "FALSE_BODY_SHARE", 1.0)
    monkeypatch.setattr(cli, "FALSE_OVERLAP_SHARE", 1.0)


def end_at(folder: Path, candidate: str, end: int) -> str:
    """A candidate's end as plain coordinates "x,y,z" (a verifier may not name a candidate that lies on a segment).

    Args:
        folder: Project folder.
        candidate: Candidate id.
        end: 0 or 1.

    Returns:
        The coordinates.
    """
    found = ok(folder, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"]
    return ",".join(f"{v:.2f}" for v in next(c for c in found if c["id"] == candidate)["ends"][end])


def close(folder: Path, job: str, end: str, reason: str = "image_edge") -> dict:
    """Close an end as a worker honestly would: with the reason given when the tool accepts it there, else as fades
    (image_edge far from the image's face), after a look at the end when the tool asks for one.

    Args:
        folder: Project folder.
        job: Worker job.
        end: End id "sN:K".
        reason: The reason tried first.

    Returns:
        The answer of the close that was accepted.
    """
    code, out = vt(folder, "worker", job, "end", end, "--state", "closed", "--reason", reason)
    if code and "from the image's face" in out["error"]:
        reason = "fades"
        code, out = vt(folder, "worker", job, "end", end, "--state", "closed", "--reason", reason)
    if code and "is not closed as" in out["error"]:
        ok(folder, "worker", job, "view", "--centre", end, "--width", "60")
        out = ok(folder, "worker", job, "end", end, "--state", "closed", "--reason", reason)
    assert "error" not in out, out
    return out


def sample(monkeypatch: pytest.MonkeyPatch, *ids: str) -> None:
    """Make the verifier's sample of dismissed candidates exactly these (cli.reexamined).

    Args:
        monkeypatch: The test's monkeypatch.
        *ids: Candidate ids.
    """
    monkeypatch.setattr(cli, "reexamined", lambda session, block: [c for c in session.store.candidates(block)
                                                                    if c["id"] in ids])  # fmt: skip


def work_block(folder: Path) -> dict:
    """The worker part used by several tests: trace and accept tube A, dismiss everything else, settle the ends.

    Args:
        folder: Project folder (b0_0_0 open and prepared).

    Returns:
        {"segment": id of the accepted segment, "candidates": known_candidates}.
    """
    known = known_candidates(folder)
    ok(folder, "worker", "w1", "claim")
    a = known["A"]["id"]
    segment = ok(folder, "worker", "w1", "trace", f"{a}:0", A_END, "--channel", "sma")["segment"]
    ok(folder, "worker", "w1", "accept", segment, "--class", "artery", "--confidence", "high", "--note", "tube",
       "--candidates", a)  # fmt: skip
    pending = ok(folder, "worker", "w1", "candidates", "--disposition", "pending")["candidates"]
    blob = known["blob"]["id"]  # the blob is dismissed as uncertain, every other candidate as no tube
    ok(folder, "worker", "w1", "dismiss", blob, "--reason", "uncertain: short, may be a piece of a tube")
    others = [c["id"] for c in pending if c["id"] != blob]
    if others:
        ok(folder, "worker", "w1", "dismiss", *others, "--reason", "not a tube")
    close(folder, "w1", f"{segment}:0")
    ok(folder, "worker", "w1", "end", f"{segment}:1", "--state", "leaves_block")
    ok(folder, "worker", "w1", "finish", BLOCK, "--note", "tube A")
    return {"segment": segment, "candidates": known}


def test_prepare_finds_both_tubes_and_flags_the_blob(project: Path) -> None:
    """prepare stores candidates on tube A, tube B and the blob (along_z) and caches compact arrays."""
    known = known_candidates(project)
    assert not known["A"]["along_z"] and not known["B"]["along_z"] and known["blob"]["along_z"]
    assert known["B"]["length_um"] == pytest.approx(85.0, abs=12.0)  # 90 um tube minus about a radius at each end
    with np.load(project / "cache" / f"{BLOCK}.npz") as cache:
        assert cache["sma_image"].dtype == np.uint16 and cache["sma_tube"].dtype == np.float16
        assert cache["sma_depth"].dtype == np.float16 and list(cache["channels"]) == ["sma", "endomucin"]
        on_axis = cache["sma_depth"][17, 13, 20]  # voxel (60, 39, 51) um on the axis of tube A, 5 um radius
        assert 3.0 <= on_axis <= 8.0 and cache["sma_depth"][5, 30, 20] == 0  # (60, 90, 15) um: background
        np.testing.assert_allclose(cache["spacing"], 3.0)
        np.testing.assert_allclose(cache["origin"], [0.0, 0.0, 0.0])  # the read box starts at the image edge
    listed = ok(project, "orchestrator", "o1", "blocks", "list")["blocks"]
    assert [b["id"] for b in listed if b["prepared"]] == [BLOCK] and len(listed) == 8


def test_worker_path(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """claim, view with marks, trace with and without warnings, accept, ends, finish and their refusals."""
    known = known_candidates(project)
    claimed = ok(project, "worker", "w1", "claim")
    assert claimed["block"] == BLOCK and claimed["work_box"] == [[-10.0] * 3, [110.0] * 3]
    assert claimed["todo"]["pending_candidates"] >= 3
    assert "holds block b0_0_0" in refused(project, "worker", "w1", "claim")
    short = ok(project, "worker", "w1", "candidates")["candidates"]  # the worker's short list
    assert all({"id", "channel", "length_um", "along_z", "point", "disposition"} <= set(c) for c in short)
    assert not set().union(*short) - {"id", "channel", "length_um", "along_z", "point", "disposition", "faint",
                                      "reason", "segment", "review", "review_reason"}  # fmt: skip
    assert all(isinstance(c["length_um"], int) and all(isinstance(v, int) for v in c["point"]) for c in short)
    order = [(c["along_z"], -c["length_um"]) for c in short]
    assert order == sorted(order) and short[-1]["along_z"]  # tubes first, longest first; blob-like ones last
    assert "not prepared" in refused(project, "worker", "w2", "claim", "b1_0_0")

    monkeypatch.setattr(cli, "AUTO_MARKS", 2)  # fewer marks than candidates: the rule decides which are drawn
    shown = ok(project, "worker", "w1", "view", "--block", BLOCK, "--thickness", "120")
    monkeypatch.undo()
    assert shown["view"] == "v1" and Path(shown["images"][0]) == project / "views" / "w1" / "v1.png"
    assert Path(shown["images"][0]).is_file() and (project / "views" / "w1" / "v1.json").is_file()
    labels = {m["label"] for m in shown["marks"]}  # auto: the longest not along_z first, along_z candidates last
    assert labels == {known["A"]["id"], known["B"]["id"]}
    assert known["blob"]["id"] in shown["marks_not_drawn"] and "--marks all" in shown["marks_not_drawn"]
    every = ok(project, "worker", "w1", "view", "--block", BLOCK, "--thickness", "120", "--marks", "all")
    assert {known[k]["id"] for k in known} <= {m["label"] for m in every["marks"]} and "marks_not_drawn" not in every
    listed = ok(
        project, "worker", "w1", "view", "--block", BLOCK, "--marks", f"{known['blob']['id']},{known['A']['id']}"
    )
    assert [m["label"] for m in listed["marks"]] == [known["blob"]["id"], known["A"]["id"]]
    assert shown["slab"] == "z -10 to 110 um" and shown["size_um"] == [120.0, 120.0]
    assert "x to the right, y downwards" in shown["shows"]
    thin = ok(project, "worker", "w1", "view", "--centre", "60,60,80", "--thickness", "10", "--marks", "candidates")
    assert thin["view"] == "v4" and known["B"]["id"] in {m["label"] for m in thin["marks"]}
    assert known["A"]["id"] not in {m["label"] for m in thin["marks"]} and thin["marks_outside_slab"] >= 2

    blob = known["blob"]["id"]
    out = ok(project, "worker", "w1", "trace", f"{blob}:0", f"{blob}:1", "--channel", "sma")
    text = " ".join(out["warnings"])
    # the lead dropped the "bright in every channel" rule (a real 45 um vessel tripped it); brightness stays a measure
    assert "within 25 degrees of z" in text and "bright in every channel" not in text
    assert out["measures"]["along_z_share"] > 0.9 and min(out["measures"]["brightness"].values()) > 3
    assert Path(out["images"][0]).name == f"{out['segment']}_evidence.png" and Path(out["images"][0]).is_file()
    message = refused(project, "worker", "w1", "accept", out["segment"], "--class", "unknown", "--confidence", "high",
                      "--note", "a tube")  # fmt: skip
    assert "within 25 degrees of z" in message and "--confidence low" in message and "reject" in message
    ok(project, "worker", "w1", "reject", out["segment"], "--note", "z blob")
    gap = ok(project, "worker", "w1", "trace", "30,40,50", "70,40,80", "--channel", "sma", "--dry-run")  # A to B
    assert gap["measures"]["in_body_share"] < 0.8 and "inside the vessel body" in " ".join(gap["warnings"])
    assert gap["measures"]["longest_gap_um"] > 15.0 and "leaves the vessel body for" in " ".join(gap["warnings"])
    assert len(gap["waypoints_snapped_um"]) == 2 and max(gap["waypoints_snapped_um"]) < 2.0

    a = known["A"]["id"]
    back = ok(project, "worker", "w1", "trace", f"{a}:0", A_END, "30,40,50", "--channel", "sma", "--dry-run")
    assert back["measures"]["self_overlap_share"] > 0.25  # out of order: to the far end and 75 um back
    assert back["measures"]["reversed_points"] >= 2
    assert "turns back on itself" in " ".join(back["warnings"]) and "waypoints in order" in " ".join(back["warnings"])
    assert "points" not in back and "--dry-run only" in refused(
        project, "worker", "w1", "trace", f"{a}:0", A_END, "--channel", "sma", "--points"
    )
    full = ok(project, "worker", "w1", "trace", f"{a}:0", A_END, "--channel", "sma", "--dry-run", "--points")
    points = np.array(full["points"])
    assert len(full["radius_per_point"]) == len(points) == full["n_points"]
    out = ok(project, "worker", "w1", "trace", f"{a}:0", A_END, "--channel", "sma")
    seg_a, measures = out["segment"], out["measures"]
    assert out["warnings"] == [] and out["stored"] and measures["self_overlap_share"] == 0.0
    assert "points" not in out and "radius_per_point" not in out and out["n_points"] == len(points)
    np.testing.assert_allclose(out["ends"], points[[0, -1]], atol=0.1)
    assert out["radius_um"]["min"] <= out["radius_um"]["median"] <= out["radius_um"]["max"]
    # the radius is the larger of profile half width and body depth; at this low threshold (97th percentile) the
    # body is wider than the 5 um tube, so the depth overestimates it (reported to the lead)
    assert RADIUS - 1.0 <= measures["radius_mean_um"] <= 1.7 * RADIUS and measures["along_z_share"] == 0.0
    assert measures["in_body_share"] == 1.0 and measures["radius_measured"] == 1.0
    assert measures["z_angle_deg"] == pytest.approx(90.0, abs=2.0) and measures["tortuosity"] < 1.05
    assert measures["brightness"]["sma"] > 3 and measures["brightness"]["lyve1"] < 1.5
    assert np.abs(points[:, 1:] - [40.0, 50.0]).max() < 2.0
    assert measures["length_um"] == pytest.approx(np.ptp(points[:, 0]), rel=0.02)
    np.testing.assert_allclose(points[[0, -1], 0], [known["A"]["ends"][0][0], 105.0], atol=0.5)
    np.testing.assert_allclose(points[[0, -1], 1:], [[40.0, 50.0]] * 2, atol=0.3)  # ends snapped onto the true axis
    b = known["B"]["id"]
    seg_b = ok(project, "worker", "w1", "trace", f"{b}:0", f"{b}:1", "--channel", "sma")["segment"]
    assert "'v9' is no picture of job w1" in refused(project, "worker", "w1", "accept", seg_a, "--class", "artery", "--confidence",
                                 "high", "--note", "x", "--evidence", "v9")  # fmt: skip
    out = ok(project, "worker", "w1", "accept", seg_a, "--class", "artery", "--confidence", "high", "--note",
             "continuous tube along x", "--candidates", a, "--evidence", "v1")  # fmt: skip
    assert out["status"] == "accepted" and out["candidates_accepted"] == [a]
    assert out["ends"] == [f"{seg_a}:0", f"{seg_a}:1"]
    ok(project, "worker", "w1", "accept", seg_b, "--class", "vein", "--confidence", "medium", "--note", "tube B",
       "--candidates", b)  # fmt: skip
    again = ok(project, "worker", "w1", "trace", f"{a}:0", A_END, "--channel", "sma", "--dry-run")
    assert again["measures"]["overlap_with"] == seg_a and again["measures"]["overlap_share"] > 0.9
    assert f"of this path lies on {seg_a}: that tube is already traced" in " ".join(again["warnings"])
    assert measures["overlap_share"] == 0.0 and measures["overlap_with"] is None  # the first trace of A
    marked = ok(project, "worker", "w1", "view", "--block", BLOCK, "--thickness", "120", "--marks", "ends")
    assert {m["label"] for m in marked["marks"]} >= {f"{seg_a}:0", f"{seg_b}:0", f"{seg_b}:1"}
    assert set(marked["traces"]) == {seg_a, seg_b}

    assert "25 um away" in refused(project, "worker", "w1", "end", f"{seg_b}:0", "--state", "joined", "--other", seg_a)
    out = ok(project, "worker", "w1", "end", f"{seg_a}:1", "--state", "leaves_block")
    assert out["handed_to"] == "b1_0_0" and out["state"] == "leaves_block"
    close(project, "w1", f"{seg_a}:0")
    assert "closing reason" in refused(project, "worker", "w1", "end", f"{seg_b}:0", "--state", "closed",
                                       "--reason", "gone")  # fmt: skip
    # tube B goes on beyond the traced piece: "fades" is refused until the worker has looked at that end
    going_on = refused(project, "worker", "w1", "end", f"{seg_b}:0", "--state", "closed", "--reason", "fades")
    assert (
        going_on.startswith(f"{seg_b}:0 is not closed as fades: the tube response goes on")
        and "view --centre" in going_on
    )
    assert "is not closed as fades" in refused(project, "worker", "w1", "end", f"{seg_b}:0", "--state", "closed",
                                               "--reason", "fades")  # fmt: skip
    from vessel_trace.store import Store

    with contextlib.closing(Store(project)) as stored:
        at = np.asarray(next(e for e in stored.ends(BLOCK) if e["id"] == f"{seg_b}:0")["point"], float)
    for centre, thickness in ((at + [0.0, 0.0, 40.0], "10"), (at + [60.0, 0.0, 0.0], "40")):  # wrong depth, wrong place
        ok(project, "worker", "w1", "view", "--centre", ",".join(f"{v:.1f}" for v in centre), "--width", "20",
           "--thickness", thickness)  # fmt: skip
    assert "is not closed as fades" in refused(project, "worker", "w1", "end", f"{seg_b}:0", "--state", "closed",
                                               "--reason", "fades")  # fmt: skip
    ok(project, "worker", "w1", "view", "--centre", f"{seg_b}:0", "--width", "80")
    ok(project, "worker", "w1", "end", f"{seg_b}:0", "--state", "closed", "--reason", "fades")  # looked at: accepted
    close(project, "w1", f"{seg_b}:1")
    message = refused(project, "worker", "w1", "finish", BLOCK, "--note", "done")
    assert "pending_candidates" in message and blob in message
    assert "holds no block" in refused(project, "worker", "w2", "finish", BLOCK, "--note", "done")
    pending = [c["id"] for c in ok(project, "worker", "w1", "candidates", "--disposition", "pending")["candidates"]]
    assert "not candidates of block" in refused(project, "worker", "w1", "dismiss", "c999", "--reason", "x")
    assert ok(project, "worker", "w1", "dismiss", *pending, "--reason", "z blob")["todo"]["pending_candidates"] == 0
    out = ok(project, "worker", "w1", "finish", BLOCK, "--note", "tubes A and B")
    assert out["status"] == "traced" and set(out["accepted_length_um"]) == {"artery", "vein"}
    summary = ok(project, "worker", "w1", "summary", "--block", BLOCK)
    assert summary["segments"] == {"proposed": 0, "accepted": 2, "accepted, disputed": 0, "rejected": 1}
    assert summary["in_short"].startswith(f"block {BLOCK}: 2 segments accepted (0 of them disputed by a review)")
    assert summary["todo"]["rework_segments"] == [] and summary["todo"]["rework_candidates"] == []


@pytest.mark.usefixtures("crowded_shift")
def test_blind_review_and_controls(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Controls are planted (true, shifted; a blob path is refused); nothing a verifier can print before its verdicts
    tells a control from the worker's segment: the same keys, listed by id number, no candidate on any segment (the
    true control lies on dismissed tube B), no worker decision, no open end; verdicts and reveals only on what review
    list gives; reveal needs a verdict first; control report scores the verifier; after retire the candidates on the
    controls come back. (Chains count from 40 um here, short_chains: each control is a chain of one piece.)"""
    worked = work_block(project)
    seg, known = worked["segment"], worked["candidates"]
    truth = ok(project, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--truth")
    assert truth["control"] == "true" and "hand-traced nodes" in truth["source"] and len(truth["segments"]) == 1
    piece = truth["members"][0]
    assert piece["warnings"] == []
    # tube B (the piece no segment covers), traced with the worker's tools: snapped ends a little inside the 90 um
    assert 75.0 <= piece["measures"]["length_um"] <= 92.0 and piece["measures"]["radius_measured"] > 0.8
    shift = ok(project, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--shift", seg)
    assert shift["control"] == "false" and 0 < shift["members"][0]["measures"]["radius_measured"] < 0.5
    truth["segment"], shift["segment"] = truth["segments"][0], shift["segments"][0]
    from vessel_trace.store import Store

    stored = Store(project)
    lines = {t["id"]: t for t in stored.segments(reveal_controls=True)}
    stored.close()
    planted_b = lines[truth["segment"]]
    assert np.ptp(planted_b["radius_um"]) > 0  # measured by the tools, not the constant hand-traced 5 um
    assert np.abs(planted_b["points"][:, [0, 2]] - [70.0, 80.0]).max() < RADIUS  # on the hand-traced line
    copy, source = lines[shift["segment"]], lines[seg]
    cut_off = (
        np.linalg.norm(np.diff(source["points"], axis=0), axis=1).sum()
        - np.linalg.norm(np.diff(copy["points"], axis=0), axis=1).sum()
    )
    assert 2 * cli.TRACE_STEP_UM - 2 <= cut_off <= 6 * cli.TRACE_STEP_UM + 2  # 1 to 3 points cut off each end
    axes = [np.linalg.svd(t["points"] - t["points"].mean(axis=0))[2][0] for t in (copy, source)]
    assert 4.5 <= np.degrees(np.arccos(min(abs(axes[0] @ axes[1]), 1.0))) <= 12.5  # turned 5 to 12 degrees
    # paths through blobs are no longer planted: a blob cannot reach the length of a chain that counts
    message = refused(project, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--blob", known["blob"]["id"])
    assert "a blob cannot reach the 200 um a chain needs to count" in message

    listed = ok(project, "verifier", "v1", "review", "list", "--block", BLOCK)
    controls = {truth["segment"], shift["segment"]}
    with contextlib.closing(sqlite3.connect(project / "traces.sqlite")) as db:
        notes = [db.execute("select note from segments where id = ?", (c,)).fetchone()[0] for c in sorted(controls)]
    assert notes == ["tube"] * 2  # the block worker's own note of the channel, not a template that marks a control
    assert all(set(c) == {"chain", "length_um", "members"} for c in listed["chains"])
    listed["segments"] = [m for c in listed["chains"] for m in c["members"]]
    assert {s["id"] for s in listed["segments"]} == {seg} | controls
    assert all(set(s) == {"id", "channel", "block", "ends", "length_um", "n_points"} for s in listed["segments"])
    chosen = listed["dismissed_candidates"]
    on_controls = {known["B"]["id"]}  # the true control runs along B
    assert not on_controls & {c["id"] for c in chosen}
    assert all(set(c) == {"id", "point", "channel", "length_um", "score"} for c in chosen)
    number = lambda item: int(item["id"][1:])
    assert listed["segments"] == sorted(listed["segments"], key=number) and chosen == sorted(chosen, key=number)
    assert ok(project, "verifier", "v1", "review", "list", "--block", BLOCK) == {
        k: v for k, v in listed.items() if k != "segments"
    }  # repeatable choice
    worker_view = ok(project, "worker", "w2", "candidates", "--block", BLOCK)["candidates"]
    assert not {"job", "disposed_by"} & set().union(*worker_view)
    seen = ok(project, "verifier", "v1", "candidates", "--block", BLOCK)["candidates"]
    private = {"reason", "disposed_by", "review", "review_reason", "job", "segment", "disposition"}
    assert not private & set().union(*seen)  # here every candidate lies on a segment, so the list may be empty
    assert seen == sorted(seen, key=number)
    for c in seen:  # no candidate on any segment, the worker's or a control: none marks either kind
        spots = np.array([c["point"]], float)
        for t in lines.values():
            if t["id"] in {seg} | controls:
                near = min(segment_distance(spots, a, b).min() for a, b in zip(t["points"][:-1], t["points"][1:]))
                assert near > cli.ON_SEGMENT_UM
    # the rule on made-up candidates: a side branch whose end lies on the worker's segment stays visible; one whose
    # middle lies on the worker's segment or on a control is hidden
    middle = lambda t: t["points"][len(t["points"]) // 2]
    branch = middle(lines[seg]) + [0.0, 0.0, -30.0]
    assert all(
        min(segment_distance(branch[None], a, b)[0] for a, b in zip(t["points"][:-1], t["points"][1:])) > 25.0
        for t in lines.values()
        if t["id"] in {seg} | controls
    )
    made_up = [
        {"id": "c901", "point": branch.tolist(), "ends": [middle(lines[seg]).tolist(), (branch - [0, 0, 20]).tolist()]},
        {"id": "c902", "point": (middle(lines[seg]) + [0, 5, 0]).tolist(), "ends": []},
        {"id": "c903", "point": middle(lines[truth["segment"]]).tolist(), "ends": []},
    ]
    session = cli.Session(cli.argparse.Namespace(project=str(project), job="v1", role="verifier", key="candidates"))
    try:
        assert [c["id"] for c in session.screened(made_up)] == ["c901"]
    finally:
        session.close()
    assert "without --disposition" in refused(project, "verifier", "v1", "candidates", "--block", BLOCK,
                                              "--disposition", "dismissed")  # fmt: skip
    marked = ok(project, "verifier", "v1", "view", "--block", BLOCK, "--marks", "all")
    assert marked["traces"] == sorted(
        marked["traces"], key=cli.id_number
    )  # by id number: no control drawn first or last
    labels = {m["label"] for m in marked["marks"]}
    assert not labels & (on_controls | {known["A"]["id"]}) and not any(":" in label for label in labels)  # no ends
    assert set(ok(project, "verifier", "v1", "summary", "--block", BLOCK)) == {
        "block",
        "counting",
        "counting_segments",
        "counting_length_um",
        "images",
    }
    for c in on_controls:  # neither judged nor revealed: a throwaway verdict would reveal the disposition
        assert "not among the segments and candidates" in refused(project, "verifier", "v1", "review", "verdict", c,
                                                                  "--verdict", "rejected", "--reason", "x")  # fmt: skip
        assert "not among" in refused(project, "verifier", "v1", "review", "reveal", c)
        assert f"no candidate {c}" in refused(project, "verifier", "v1", "snap", c, "--channel", "sma")

    assert "record your verdict" in refused(project, "verifier", "v1", "review", "reveal", seg)
    evidence = ok(project, "verifier", "v1", "review", "evidence", seg)
    assert sorted(evidence) == ["images", "segment"]  # as for the controls below
    assert Path(evidence["images"][0]) == project / "views" / "v1" / f"{seg}_evidence.png"
    verifier_views(project, "v1", seg)
    ok(project, "verifier", "v1", "review", "verdict", seg, "--verdict", "confirmed")
    assert "judge all 3 segments of block" in refused(project, "verifier", "v1", "review", "reveal", seg)  # 2 left
    assert "needs a reason" in refused(project, "verifier", "v1", "review", "verdict", shift["segment"], "--verdict",
                                       "rejected")  # fmt: skip
    for planted in controls:  # before a verdict every segment's evidence answer is the same: pictures only
        assert sorted(ok(project, "verifier", "v1", "review", "evidence", planted)) == ["images", "segment"]
    verifier_views(project, "v1", truth["segment"])
    ok(project, "verifier", "v1", "review", "verdict", truth["segment"], "--verdict", "confirmed")
    shown_ends = ok(project, "verifier", "v1", "review", "evidence", truth["segment"])["ends"]  # like a worker's closed
    assert [e.split(" ", 1)[1].startswith("closed (") for e in shown_ends] == [True, True]
    ok(project, "verifier", "v1", "review", "verdict", shift["segment"], "--verdict", "rejected", "--reason", "no tube")
    revealed = ok(project, "verifier", "v1", "review", "reveal", seg)  # every segment judged: reveals open
    assert revealed["class"] == "artery" and revealed["note"] == "tube" and len(revealed["evidence"]) == 1
    assert revealed["warnings"] == [] and revealed["measures"]["in_body_share"] == 1.0 and revealed["radius_um"]["max"]
    assert Path(revealed["evidence"][0]).is_file()
    planted = ok(project, "verifier", "v1", "review", "reveal", truth["segment"])  # it looks like the worker's own
    assert (planted["class"], planted["confidence"]) == ("artery", "high") and planted["note"]
    assert Path(planted["evidence"][0]) == project / "views" / "w1" / f"{truth['segment']}_evidence.png"
    shown = ok(project, "verifier", "v1", "review", "reveal", shift["segment"])
    assert shown["warnings"]  # the numbers only after the verdict
    verifier_views(project, "v1", shift["segment"])
    second = ok(project, "verifier", "v1", "review", "verdict", shift["segment"], "--verdict", "confirmed")
    assert second["verdict"] == "confirmed"  # a second verdict after the reveal; the control report keeps the first
    again = ok(project, "verifier", "v1", "review", "list", "--block", BLOCK)
    assert again["chains"] == [] and again["dismissed_candidates"] == chosen
    report = ok(project, "orchestrator", "o1", "control", "report", "--block", BLOCK)["report"]["v1"]
    assert report["hit_rate"] == 1.0 and report["false_alarm_rate"] == 0.0 and report["chains_seen"] == 2
    assert "registered as worker" in refused(project, "verifier", "w1", "review", "verdict", seg, "--verdict",
                                             "confirmed")  # fmt: skip
    if chosen:
        message = refused(project, "verifier", "v1", "review", "finish", BLOCK, "--note", "ok")
        assert "selected for you have no verdict yet" in message and chosen[0]["id"] in message
    for c in again["dismissed_candidates"]:
        ok(project, "verifier", "v1", "review", "verdict", c["id"], "--verdict", "confirmed")
    assert ok(project, "verifier", "v1", "review", "finish", BLOCK, "--note", "ok")["status"] == "reviewed"
    assert "blocks reopen b0_0_0" in refused(project, "worker", "w2", "claim", BLOCK)
    assert "live controls" in refused(project, "orchestrator", "o1", "blocks", "reopen", BLOCK, "--note", "rework")
    voided = ok(project, "orchestrator", "o1", "review", "void", "v1", "--block", BLOCK, "--reason", "test")
    assert voided["voided"] == 4 + len(again["dismissed_candidates"]) and voided["block_status"] == "traced"
    retired = ok(project, "orchestrator", "o1", "control", "retire", BLOCK)
    assert sorted(retired["retired"]) == sorted(controls)
    after = ok(project, "verifier", "v2", "review", "list", "--block", BLOCK)
    assert {m["id"] for c in after["chains"] for m in c["members"]} == {seg}
    assert known["B"]["id"] in {c["id"] for c in after["dismissed_candidates"]}  # off every segment again; top score
    assert ok(project, "orchestrator", "o1", "blocks", "reopen", BLOCK, "--note", "rework")["block"]["status"] == "open"
    assert ok(project, "worker", "w2", "claim", BLOCK)["block"] == BLOCK


@pytest.mark.usefixtures("crowded_shift")
def test_controls_must_be_measurable(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A control is a line a worker's trace could have stored: a line without any measurable radius is refused, and
    --shift takes the emptiest copy that is measurable."""
    from vessel_trace import geometry

    worked = work_block(project)
    original, calls = geometry.measure_line, []

    def unmeasurable(*args: object, **kwargs: object) -> dict:
        """measure_line refusing every line."""
        calls.append(1)
        raise ValueError("no measurable tube along this path")

    monkeypatch.setattr(geometry, "measure_line", unmeasurable)
    message = refused(project, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--shift", worked["segment"])
    assert "has a measurable radius" in message and "shift another segment" in message and len(calls) >= 2
    blob = worked["candidates"]["blob"]["id"]
    monkeypatch.setattr(cli, "reexamined", lambda session, block: [])
    assert "a blob cannot reach" in refused(project, "orchestrator", "o1", "control", "add", "--block", BLOCK,
                                            "--blob", blob)  # fmt: skip

    def first_refused(*args: object, **kwargs: object) -> dict:
        """measure_line refusing only the first (emptiest) copy."""
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("no measurable tube along this path")
        return original(*args, **kwargs)

    calls.clear()
    monkeypatch.setattr(geometry, "measure_line", first_refused)
    out = ok(project, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--shift", worked["segment"])
    assert len(calls) >= 2 and out["control"] == "false" and out["members"][0]["measures"]["radius_measured"] > 0


def test_true_control_refusals(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A true control is refused, naming why, when the tools' trace of the hand-traced piece trips a warning or
    leaves the hand-traced line by more than its radius."""
    from vessel_trace import geometry

    work_block(project)
    monkeypatch.setattr(cli, "alerts", lambda measures: ["The path is only 3 um long."])
    message = refused(project, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--truth")
    assert "no uncovered piece" in message and "trips warnings (The path is only 3 um long.)" in message
    assert "known limit" not in message  # the path stays in the body: no hole
    traced = geometry.path

    def holed(*args: object, **kwargs: object) -> dict:
        """geometry.path with the body missing under the middle of a bright tube (a wide vessel's hole)."""
        line = traced(*args, **kwargs)
        inside = np.asarray(line["in_body"], bool).copy()
        inside[len(inside) // 3 : 2 * len(inside) // 3] = False
        return line | {"in_body": inside}

    with monkeypatch.context() as patch:
        patch.setattr(geometry, "path", holed)
        message = refused(project, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--truth")
    assert "lies in a wide vessel whose body has holes (known limit" in message and "another block" in message
    assert "pieces and halves tried" in message

    monkeypatch.setattr(cli, "alerts", lambda measures: [])
    original = geometry.path

    def aside(*args: object, **kwargs: object) -> dict:
        """geometry.path with its line moved 8 um sideways (more than the 5 um hand-traced radius)."""
        line = original(*args, **kwargs)
        return line | {"points": line["points"] + np.array([8.0, 0.0, 0.0])}

    monkeypatch.setattr(geometry, "path", aside)
    message = refused(project, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--truth")
    assert "the trace leaves the hand-traced line (by" in message and "radius is 5.0 um" in message
    monkeypatch.setattr(
        geometry, "path", original
    )  # a piece refused as a whole (here: everything over 60 um "turns back") gives its halves a chance
    monkeypatch.setattr(cli, "alerts", lambda measures, rework=False: ["The path turns back on itself."]
                        if measures["length_um"] > 60 else [])  # fmt: skip
    planted = ok(project, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--truth")
    assert "half" in planted["source"] and "of the pieces tried" in planted["source"]
    assert 40.0 <= planted["members"][0]["measures"]["length_um"] <= 60.0


def test_shifted_control_must_be_off_every_vessel(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A shifted copy with low filter response against its bright source is still refused while it lies in a vessel
    body or on another segment (on the real image such a copy landed on a fainter real tube and was labelled
    false); with the limits lifted the same copy is planted, which shows that the limits are what refused it."""
    seg = work_block(project)["segment"]

    def stored() -> int:
        """Number of segments in the project's store, controls included."""
        with contextlib.closing(sqlite3.connect(project / "traces.sqlite")) as db:
            return db.execute("select count(*) from segments").fetchone()[0]

    before = stored()
    monkeypatch.setattr(cli, "FALSE_BODY_SHARE", -1.0)  # as if every copy lay in a vessel body
    message = refused(project, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--shift", seg)
    assert "not known to be false" in message and "shift another segment" in message and stored() == before
    monkeypatch.setattr(cli, "FALSE_BODY_SHARE", 1.0)
    monkeypatch.setattr(cli, "FALSE_OVERLAP_SHARE", 1.0)
    planted = ok(project, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--shift", seg)
    assert planted["control"] == "false" and stored() == before + 1


@pytest.mark.usefixtures("crowded_shift")
def test_control_id_cannot_be_taken_by_a_worker(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker's trace stored while a control is being planted waits for it: the control keeps the id its picture
    is named after, the worker gets another one, and neither picture is overwritten. A block whose worker accepted
    nothing gets no control."""
    seg = work_block(project)["segment"]
    ok(project, "orchestrator", "o1", "prepare", "b1_0_0", "--percentile", "97")
    ok(project, "worker", "w2", "claim", "b1_0_0")
    env = dict(os.environ, VT_PROJECT=str(project), VT_JOB="w2", VT_ROLE="worker", OMP_NUM_THREADS="2")
    original, worker, errors, blocked = cli.evidence, [], [], threading.Event()

    def read_errors(stream: object) -> None:
        """Collect the worker's standard error and note when it says it waits for the segment lock."""
        for text in stream:
            errors.append(text)
            if "waiting for segments.lock" in text:
                blocked.set()

    def slow(*args: object, **kwargs: object) -> None:
        """Start a worker's trace while the control holds the lock, and go on only once the worker waits for it."""
        if not worker:
            worker.append(subprocess.Popen(
                [sys.executable, "-m", "vessel_trace", "trace", "120,40,50", "180,40,50", "--channel", "sma"],
                cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            ))  # fmt: skip
            threading.Thread(target=read_errors, args=(worker[0].stderr,), daemon=True).start()
            assert blocked.wait(timeout=300), "".join(errors)  # the order is explicit: the worker is at the lock
        original(*args, **kwargs)

    monkeypatch.setattr(cli, "evidence", slow)
    planted = ok(project, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--shift", seg)
    output = worker[0].stdout.read()
    worker[0].wait(timeout=300)
    traced = json.loads(output)
    assert "error" not in traced, (traced, "".join(errors))
    assert traced["segment"] not in planted["segments"]  # the worker waited and drew another id
    control_picture = project / "views" / "w1" / f"{planted['segments'][0]}_evidence.png"
    worker_picture = project / "views" / "w2" / f"{traced['segment']}_evidence.png"
    assert control_picture.is_file() and worker_picture.is_file()
    assert not list((project / "views" / "w1").glob(".*")) and (project / "segments.lock").read_text() == "free"
    monkeypatch.setattr(cli, "evidence", original)
    ok(project, "worker", "w2", "reject", traced["segment"], "--note", "test")
    pending = [c["id"] for c in ok(project, "worker", "w2", "candidates", "--disposition", "pending")["candidates"]]
    ok(project, "worker", "w2", "dismiss", *pending, "--reason", "test")
    close(project, "w2", f"{seg}:1")
    ok(project, "worker", "w2", "finish", "b1_0_0", "--note", "nothing")
    message = refused(project, "orchestrator", "o1", "control", "add", "--block", "b1_0_0", "--truth")
    assert "a control would be the only segment of the block" in message


def test_refusals_say_what_to_do(project: Path) -> None:
    """Unknown blocks, bad numbers and a join without its segment are refused with a sentence to act on; NaN
    measures trip their warnings."""
    ok(project, "worker", "w1", "claim")
    for command in (("summary", "--block", "b9_9_9"), ("candidates", "--block", "b9_9_9"),
                    ("view", "--block", "b9_9_9")):  # fmt: skip
        assert "no block 'b9_9_9'" in refused(project, "worker", "w1", *command)
    assert "no block 'b9_9_9'" in refused(project, "orchestrator", "o1", "control", "report", "--block", "b9_9_9")
    assert "no block 'b9_9_9'" in refused(project, "verifier", "v1", "review", "finish", "b9_9_9", "--note", "x")
    for option, value in (("--width", "-5"), ("--thickness", "nan"), ("--tiles", "0"), ("--size", "2"),
                          ("--smooth", "inf"), ("--height", "0")):  # fmt: skip
        assert f"argument {option}: must be" in refused(
            project, "worker", "w1", "view", "--block", BLOCK, option, value
        )
    assert "must be a finite number above 0" in refused(project, "worker", "w1", "snap", "60,40,50", "--channel",
                                                        "sma", "--radius", "-1")  # fmt: skip
    assert "--tolerance: must be" in refused(
        project, "orchestrator", "o1", "score", "--block", BLOCK, "--tolerance", "0"
    )
    assert "not all zero" in refused(project, "worker", "w1", "view", "--block", BLOCK, "--normal", "0,0,0")
    assert "not all zero" in refused(project, "worker", "w1", "view", "--block", BLOCK, "--normal", "a,b")
    assert "give --other SEGMENT" in refused(project, "worker", "w1", "end", "s1:0", "--state", "joined")
    nan = {"weakest": {"index": 0, "point": [0, 0, 0]}, "along_z_share": 0.0, "length_um": 100.0,
           "in_body_share": None, "radius_measured": float("nan"), "contrast_min": None}  # fmt: skip
    text = " ".join(cli.alerts(nan))
    assert "inside the vessel body" in text and "measurable radius" in text and "contrast" in text


def test_whole_block_view_and_candidates_outside_the_slab(project: Path) -> None:
    """view --block without --thickness shows the whole block in 6 tiles; a thin slab says how many candidates of
    the block lie in the field but beyond its depth."""
    ok(project, "worker", "w1", "claim")
    whole = ok(project, "worker", "w1", "view", "--block", BLOCK)
    assert "in 6 tiles of 20 um each" in whole["shows"] and whole["slab"] == "z -10 to 110 um"
    assert "candidates_outside_slab" not in whole
    thin = ok(project, "worker", "w1", "view", "--block", BLOCK, "--thickness", "10")  # z 45 to 55: tube A only
    assert "candidates of the block lie in this field but outside the slab's depth" in thin["candidates_outside_slab"]


def test_warning_thresholds_from_both_sides() -> None:
    """Each warning rule trips just beyond its limit and not at it."""
    base = {"weakest": {"index": 0, "point": [0.0, 0.0, 0.0]}, "along_z_share": 0.0, "length_um": 100.0,
            "in_body_share": 1.0, "radius_measured": 1.0, "contrast_min": 5.0, "self_overlap_share": 0.0,
            "reversed_points": 0, "longest_gap_um": 0.0, "overlap_share": 0.0, "overlap_with": None}  # fmt: skip
    assert cli.alerts(base) == []
    for key, fine, tripped, words in (
        ("radius_measured", 0.7, 0.69, "measurable radius"),
        ("contrast_min", 1.5, 1.49, "contrast"),
        ("along_z_share", 0.5, 0.51, "within 25 degrees of z"),
        ("length_um", 40.0, 39.9, "um long"),
        ("in_body_share", 0.8, 0.79, "inside the vessel body"),
        ("longest_gap_um", 15.0, 15.1, "leaves the vessel body"),
        ("self_overlap_share", 0.1, 0.11, "turns back on itself"),
        ("reversed_points", 1, 2, "turns back on itself"),
        ("overlap_share", 0.5, 0.51, "already traced"),
    ):
        changed = base | {key: fine} | ({"gap_at": [1.0, 2.0, 3.0]} if key == "longest_gap_um" else {})
        assert cli.alerts(changed) == [], key
        found = " ".join(cli.alerts(changed | {key: tripped}))
        assert words in found, key


def test_a_dead_lock_holder_blocks_nobody(project: Path) -> None:
    """A process that dies holding the segment lock does not block the next trace, and what it may have left (a
    hidden control picture, the evidence picture of an id never stored) is removed."""
    ok(project, "worker", "w1", "claim")
    (project / "views" / "w1").mkdir(parents=True, exist_ok=True)
    stray = [project / "views" / "w1" / ".s9_control.png", project / "views" / "w1" / "s99_evidence.png"]
    holder = (
        "import os, sys; from pathlib import Path; from vessel_trace import cli\n"
        "class S: pass\n"
        "s = S(); s.folder = Path(sys.argv[1])\n"
        "with cli.segment_lock(s):\n"
        "    [Path(p).write_bytes(b'x') for p in sys.argv[2:]]\n"
        "    os._exit(1)\n"
    )  # fmt: skip
    done = subprocess.run(
        [sys.executable, "-c", holder, str(project), *map(str, stray)], cwd=REPO, timeout=120, check=False
    )
    assert done.returncode == 1 and all(p.is_file() for p in stray)
    assert (project / "segments.lock").read_text().startswith("holding")
    started = time.monotonic()
    out = ok(project, "worker", "w1", "trace", f"{known_candidates(project)['B']['id']}:0", "70,80,80", "--channel",
             "sma")  # fmt: skip
    assert out["stored"] and time.monotonic() - started < 100 and not any(p.exists() for p in stray)  # not 120 s
    assert (project / "segments.lock").read_text() == "free"


@pytest.mark.usefixtures("crowded_shift")
def test_more_refusals_and_what_a_verifier_sees(project: Path) -> None:
    """finish of another block, a control over an existing picture, NaN numbers; the verifier's view marks every
    candidate alike and draws accepted segments only."""
    worked = work_block(project)
    seg = worked["segment"]
    assert "argument --width: must be" in refused(project, "worker", "w2", "view", "--centre", "60,40,50", "--width",
                                                  "nan")  # fmt: skip
    ok(project, "orchestrator", "o1", "prepare", "b1_0_0", "--percentile", "97")
    ok(project, "worker", "w2", "claim", "b1_0_0")
    assert "holds block b1_0_0, not b0_0_0" in refused(project, "worker", "w2", "finish", BLOCK, "--note", "x")
    from vessel_trace.store import Store

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Store, "draw_segment_id", lambda self: "s7777")
        lonely = project / "views" / "w1" / "s7777_evidence.png"
        lonely.write_bytes(b"someone's picture")
        assert "exists already" in refused(project, "orchestrator", "o1", "control", "add", "--block", BLOCK,
                                           "--shift", seg)  # fmt: skip
        assert lonely.read_bytes() == b"someone's picture"
        lonely.unlink()
    rejected = ok(project, "worker", "w2", "trace", "120,40,50", "180,40,50", "--channel", "sma")["segment"]
    ok(project, "worker", "w2", "reject", rejected, "--note", "test")
    proposed = ok(project, "worker", "w2", "trace", "120,40,50", "170,40,50", "--channel", "sma")["segment"]
    shown = ok(project, "verifier", "v1", "view", "--centre", "100,40,50", "--width", "220", "--height", "220",
               "--thickness", "120", "--marks", "all")  # fmt: skip
    every = {c["id"] for c in ok(project, "orchestrator", "o1", "candidates", "--block", "b1_0_0")["candidates"]}
    seen = {c["id"] for c in ok(project, "verifier", "v1", "candidates", "--block", "b1_0_0")["candidates"]}
    assert seen <= every and seen <= {m["label"] for m in shown["marks"]}  # every candidate off a segment is marked
    assert seg in shown["traces"] and rejected not in shown["traces"] and proposed not in shown["traces"]
    whole = ok(project, "verifier", "v1", "view", "--block", BLOCK, "--marks", "all")
    accepted_a = worked["candidates"]["A"]["id"]  # accepted onto seg: on a segment, so not shown to a verifier
    assert accepted_a not in {m["label"] for m in whole["marks"]} and "reviews" not in ok(
        project, "verifier", "v1", "summary", "--block", BLOCK
    )
    assert "disposition" not in ok(project, "verifier", "v1", "candidates", "--block", BLOCK)["candidates"][0]


def test_trace_is_cut_at_the_block_face(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A path that leaves the block's work box keeps its longest part inside (cut once or twice, each cut end named
    for leaves_block); a path mostly outside is refused."""
    known = known_candidates(project)
    a = known["A"]["id"]
    ok(project, "worker", "w1", "claim")
    beyond = f"{a}:1"  # the candidate's far end lies 55 um beyond the work box; only trace cuts there
    assert ok(project, "worker", "w1", "view", "--centre", beyond, "--width", "60")["centre"][0] > 160
    assert ok(project, "worker", "w1", "snap", beyond, "--channel", "sma")["point"][0] > 150
    assert ok(project, "worker", "w1", "look", a)["candidates"][0]["id"] == a
    out = ok(project, "worker", "w1", "trace", f"{a}:0", beyond, "--channel", "sma")
    seg = out["segment"]
    (cut,) = out["cut_at_block_face"]
    assert cut["end"] == f"{seg}:1" and f"end {seg}:1 --state leaves_block" in cut["note"]
    assert 105.0 <= out["ends"][1][0] <= 115.0 and out["measures"]["length_um"] < 115.0
    ok(project, "worker", "w1", "accept", seg, "--class", "artery", "--confidence", "high", "--note", "tube A")
    assert ok(project, "worker", "w1", "end", f"{seg}:1", "--state", "leaves_block")["handed_to"] == "b1_0_0"
    original = cli.Session.block

    def narrow(self: cli.Session, block: str, low: float = 30.0, high: float = 80.0) -> dict:
        """The block with its work box narrowed along x."""
        found = original(self, block)
        work = [np.array(found["work"][0]), np.array(found["work"][1])]
        work[0][0], work[1][0] = low, high
        return found | {"work": work}

    monkeypatch.setattr(cli.Session, "block", narrow)
    both = ok(project, "worker", "w1", "trace", f"{a}:0", A_END, "--channel", "sma", "--dry-run")
    assert [c["end"] for c in both["cut_at_block_face"]] == ["the segment:0", "the segment:1"]
    assert 25.0 <= both["ends"][0][0] <= 35.0 and 75.0 <= both["ends"][1][0] <= 85.0
    monkeypatch.setattr(cli.Session, "block", lambda self, block: narrow(self, block, 30.0, 55.0))
    message = refused(project, "worker", "w1", "trace", f"{a}:0", A_END, "--channel", "sma", "--dry-run")
    assert f"the tube lies outside block {BLOCK}" in message and "neighbouring block" in message


def test_a_cache_of_the_old_geometry_is_rebuilt(project: Path) -> None:
    """A cache without the current version is refused with the command that rebuilds it, and prepare rebuilds it
    (the stored candidates stay)."""
    path = project / "cache" / f"{BLOCK}.npz"
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files if key != "version"}
    np.savez_compressed(path, **arrays)
    ok(project, "worker", "w1", "claim")
    message = refused(project, "worker", "w1", "snap", "60,40,50", "--channel", "sma")
    assert "made by an older geometry" in message and f"prepare {BLOCK}" in message
    rebuilt = ok(project, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "97")
    assert "already_prepared" not in rebuilt and not rebuilt["channels"]["sma"]["stored"]
    assert ok(project, "worker", "w1", "snap", "60,40,50", "--channel", "sma")["moved_um"] < 3.0


def test_hollow_vessel_snaps_to_its_axis(tmp_path: Path) -> None:
    """A wide vessel stained only in its wall (dark lumen) in a prepared block: the cached body fills the lumen, so a
    point inside the lumen snaps to the axis (writer C's imaged vessel, written as a 3 um Imaris file)."""
    from tests.test_vessel_trace_geometry import imaged_scene

    volume = imaged_scene((200.0, 200.0, 200.0), [((-300.0, 100.0, 100.0), (500.0, 100.0, 100.0), 20.0, 0.0)])
    path = tmp_path / "hollow.ims"
    with h5py.File(path, "w") as file:
        info = file.create_group("DataSetInfo/Image")
        for i in range(3):
            info.attrs[f"ExtMin{i}"] = bytes_array("-1.500")  # voxel centres on the scene's samples 0, 3, 6, ... um
            info.attrs[f"ExtMax{i}"] = bytes_array(f"{volume.shape[2 - i] * 3.0 - 1.5:.3f}")
        group = file.create_group("DataSetInfo/Channel 0")
        group.attrs["Color"] = bytes_array("1.000 1.000 1.000")
        group.attrs["ColorRange"] = bytes_array("0 4000")
        group = file.create_group("DataSet/ResolutionLevel 0/TimePoint 0/Channel 0")
        for axis, size in zip("ZYX", volume.shape, strict=True):
            group.attrs[f"ImageSize{axis}"] = bytes_array(str(size))
        group.create_dataset("Data", data=np.clip(np.rint(volume), 0, 65535).astype(np.uint16), chunks=(8, 16, 16))
    np.savez(tmp_path / "regions.npz", labels=np.full((20, 20, 20), 3, np.uint8), voxel_size=np.full(3, 10.0))
    folder = tmp_path / "project"
    ok(folder, "orchestrator", "o1", "init", "--image", str(path), "--channels", "sma:0", "--regions",
       str(tmp_path / "regions.npz"), "--block-size", "200", "--overlap", "0")  # fmt: skip
    ok(folder, "orchestrator", "o1", "job", "add", "w1", "--as", "worker")
    ok(folder, "orchestrator", "o1", "blocks", "make", "--labels", "3")
    ok(folder, "orchestrator", "o1", "prepare", BLOCK, "--channels", "sma", "--percentile", "97")
    ok(folder, "worker", "w1", "claim")
    hit = ok(folder, "worker", "w1", "snap", "100,112,100", "--channel", "sma")  # 12 um off the axis, in the lumen
    assert np.hypot(hit["point"][1] - 100.0, hit["point"][2] - 100.0) < 2.0, hit
    assert hit["radius_um"] == pytest.approx(20.0, rel=0.2)


def test_min_length_per_channel(tmp_path: Path) -> None:
    """--min-length sets min_length_um per channel: the blob is an endomucin candidate at 20 um and not at 80 um,
    while sma keeps the same candidates; without the option endomucin gets 80 um (a project without that channel is
    prepared all the same: test_hollow_vessel_snaps_to_its_axis); malformed or too small values are refused. The
    projects choose no network channel (`--network-channels ""`), so geometry.candidates makes every channel's."""
    files = write_project_files(tmp_path)
    counts = {}
    for minimum in ("20", "80", None):
        folder = tmp_path / f"project{minimum}"
        ok(folder, "orchestrator", "o1", "init", "--image", str(files["image"]), "--regions", str(files["regions"]),
           "--block-size", "100", "--overlap", "10", "--network-channels", "")  # fmt: skip
        ok(folder, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")
        option = ["--min-length", f"endomucin:{minimum}"] if minimum else []
        out = ok(folder, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "97", *option)
        assert out["channels"]["endomucin"]["min_length_um"] == float(minimum or 80)
        assert out["channels"]["sma"]["min_length_um"] == 40.0  # not named: 40 um
        counts[minimum] = {name: report["candidates"] for name, report in out["channels"].items()}
    # in endomucin the blob's centre line is 20 to 40 um long: a candidate at 20 um, none at 80 um
    assert counts["80"]["endomucin"] < counts["20"]["endomucin"] and counts["80"]["sma"] == counts["20"]["sma"]
    assert counts[None] == counts["80"]
    for bad in ("endomucin:10", "endomucin", "dapi:40"):
        assert "--min-length" in refused(tmp_path / "project20", "orchestrator", "o1", "prepare", "b1_0_0",
                                         "--min-length", bad)  # fmt: skip


def test_a_reader_that_closes_the_pipe_gets_no_traceback(project: Path) -> None:
    """`vt ... | head`: when the reader goes away before the answer is written, the command ends without a traceback
    and with the exit code of its work."""
    command = [sys.executable, "-m", "vessel_trace", "blocks", "list", "--project", str(project), "--job", "o1",
               "--role", "orchestrator"]  # fmt: skip
    env = os.environ | {"PYTHONPATH": str(Path(cli.__file__).resolve().parent.parent)}
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env) as process:
        process.stdout.close()  # nobody reads
        errors = process.stderr.read().decode(errors="replace")
        assert process.wait(timeout=120) == 0, errors
    assert "Traceback" not in errors and "Error" not in errors, errors


def test_rework_after_review_and_true_counts(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """After a review that rejects a segment and a dismissal, the reopened block shows that rework (without who
    reviewed), counts the segment as disputed, refuses finish until each item has a new decision, and finish reports
    the true counts in one line. Candidates lie in their block's own cell; `end --note` and `--mark` are understood."""
    for c in ok(project, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"]:
        assert all(0.0 <= v < 100.0 for v in c["point"])  # the cell of b0_0_0, not its work box
    worked = work_block(project)
    seg, b = worked["segment"], worked["candidates"]["B"]["id"]
    sample(monkeypatch, b)
    ok(project, "verifier", "v1", "review", "verdict", seg, "--verdict", "rejected", "--reason", "a wall, not a tube")
    ok(project, "verifier", "v1", "review", "verdict", b, "--verdict", "rejected", "--reason", "a real tube")
    ok(project, "verifier", "v1", "review", "finish", BLOCK, "--note", "one wrong segment, one missed tube")
    ok(project, "orchestrator", "o1", "blocks", "reopen", BLOCK, "--note", f"retrace {seg}, trace the dismissed tube")
    claimed = ok(project, "worker", "w2", "claim", BLOCK)
    assert next(iter(claimed)) == "task" and claimed["task"] == f"rework: retrace {seg}, trace the dismissed tube"
    assert claimed["rework"] == {"rework_segments": [seg], "rework_candidates": [b]}
    standing = ok(project, "worker", "w2", "summary")
    assert next(iter(standing)) == "task"
    assert standing["segments"]["accepted, disputed"] == 1 and standing["segments"]["accepted"] == 0
    assert "v1" not in json.dumps(standing) and "(1 of them disputed by a review)" in standing["in_short"]
    message = refused(project, "worker", "w2", "finish", BLOCK, "--note", "done")
    assert f"segments {seg}" in message and f"candidates {b}" in message
    ok(project, "worker", "w2", "reject", seg, "--note", "the verifier is right: a wall")
    pending = [c["id"] for c in ok(project, "worker", "w2", "candidates", "--disposition", "pending")["candidates"]]
    ok(project, "worker", "w2", "dismiss", *pending, b, "--reason", "looked again: outside the nerve")
    assert "did you mean --marks?" in refused(project, "worker", "w2", "view", "--block", BLOCK, "--mark", "none")
    done = ok(project, "worker", "w2", "finish", BLOCK, "--note", "reworked")
    every = len(ok(project, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"])
    assert done["in_short"] == (
        f"block {BLOCK}: 0 segments accepted (0 of them disputed by a review), 0 um in all; chains: 0 count (0 um), "
        "0 are fragments (0 um, `chains` shows how to grow them); candidates: 0 accepted, "
        f"{every} dismissed, 0 pending"
    )


def test_overlap_is_judged_again_at_accept(project: Path) -> None:
    """A retrace that lay on the worker's own first try is accepted normally once that try is rejected: accept judges
    the overlap against the segments as they are then."""
    ok(project, "worker", "w1", "claim")
    a = known_candidates(project)["A"]["id"]
    first = ok(project, "worker", "w1", "trace", f"{a}:0", A_END, "--channel", "sma")["segment"]
    second = ok(project, "worker", "w1", "trace", f"{a}:0", A_END, "--channel", "sma")
    assert second["measures"]["overlap_with"] == first and "already traced" in " ".join(second["warnings"])
    assert "already traced" in refused(project, "worker", "w1", "accept", second["segment"], "--class", "artery",
                                       "--confidence", "high", "--note", "x")  # fmt: skip
    ok(project, "worker", "w1", "reject", first, "--note", "first try")
    out = ok(project, "worker", "w1", "accept", second["segment"], "--class", "artery", "--confidence", "high",
             "--note", "the tube")  # fmt: skip
    assert out["status"] == "accepted"
    from vessel_trace.store import Store

    store = Store(project)  # the overlap as judged at accept is what is stored (and what a reveal shows)
    stored = store.segments(ids=[second["segment"]])[0]["measures"]
    store.close()
    assert stored["overlap_share"] == 0.0 and stored["overlap_with"] is None
    closed = ok(project, "worker", "w1", "end", f"{second['segment']}:0", "--state", "closed", "--reason", "fades",
                "--note", "it fades into haze")  # fmt: skip
    assert closed["reason"] == "fades" and closed["note"].startswith("not stored")
    joined_note = ok(project, "worker", "w1", "end", f"{second['segment']}:1", "--state", "leaves_block", "--note",
                     "runs on into b1_0_0")  # fmt: skip
    assert joined_note["reason"] == "runs on into b1_0_0"


def test_shifted_control_bends_the_other_way(
    project: Path, crowded_shift: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shifted control is no translated copy: a source bent to one side gives a control bent to the other side
    about its own axis, with about the source's length (turned and cut a little at the ends)."""
    from vessel_trace.store import Store

    ok(project, "worker", "w1", "claim")
    t = np.linspace(0.0, 1.0, 25)
    bent = np.stack(
        [15.0 + 90.0 * t, 40.0 + 20.0 * np.sin(np.pi * t), np.full(25, 50.0)], axis=1
    )  # bulges to +y; in the work box
    (project / "proof.png").write_bytes(b"png")
    store = Store(project)
    source = store.add_segment("w1", BLOCK, "sma", bent, np.full(25, 5.0), {"length_um": 140.0})
    store.set_segment("w1", source, "accepted", "artery", "high", "a bent tube", ["proof.png"])
    store.close()
    for end in (f"{source}:0", f"{source}:1"):
        close(project, "w1", end)
    pending = [c["id"] for c in ok(project, "worker", "w1", "candidates", "--disposition", "pending")["candidates"]]
    ok(project, "worker", "w1", "dismiss", *pending, "--reason", "not a tube")
    ok(project, "worker", "w1", "finish", BLOCK, "--note", "one bent tube")
    monkeypatch.setattr(cli, "control_line", painted_control_line)  # the empty ground of the copy made measurable
    planted = ok(project, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--shift", source)
    store = Store(project)
    copy = store.segments(ids=[planted["segments"][0]], reveal_controls=True)[0]["points"]
    store.close()

    def bulge(points: np.ndarray) -> np.ndarray:
        """The point of a line farthest from the chord between its ends, relative to the chord."""
        chord = points[-1] - points[0]
        offset = points - points[0]
        side = offset - np.outer(offset @ chord / (chord @ chord), chord)
        return side[int(np.argmax(np.linalg.norm(side, axis=1)))]

    assert bulge(copy) @ bulge(bent) < 0  # mirrored: the bend points the other way
    assert np.linalg.norm(bulge(copy)) == pytest.approx(np.linalg.norm(bulge(bent)), rel=0.35)
    lengths = [np.linalg.norm(np.diff(line, axis=0), axis=1).sum() for line in (copy, bent)]
    assert 0.6 * lengths[1] <= lengths[0] < lengths[1]  # 1 to 3 points cut off each end


def test_faint_trace(project: Path) -> None:
    """trace --faint follows the tube response: it traces tube A, its waypoints move to the ridge on their own and
    the measures say faint; a waypoint where no ridge stands out is refused by its own name; --no-snap does not go
    with --faint."""
    ok(project, "worker", "w1", "claim")
    a = known_candidates(project)["A"]["id"]
    out = ok(project, "worker", "w1", "trace", f"{a}:0", "100,44,50", "--channel", "sma", "--faint", "--dry-run",
             "--points")  # fmt: skip
    points = np.array(out["points"])
    assert np.abs(points[:, 1:] - [40.0, 50.0]).max() < 3.0 and out["measures"]["faint"] is True
    assert out["waypoints_snapped_um"][1] <= 20.0  # 100,44,50 moved to the strongest ridge within 20 um, on the axis
    assert np.abs(points[-1, 1:] - [40.0, 50.0]).max() < 3.0
    message = refused(project, "worker", "w1", "trace", f"{a}:0", "60,100,110", "--channel", "sma", "--faint")
    assert message.startswith("waypoint 2 (60,100,110)") and "trace without --faint" in message
    assert "leave out --no-snap" in refused(project, "worker", "w1", "trace", f"{a}:0", A_END, "--channel", "sma",
                                            "--faint", "--no-snap")  # fmt: skip
    cut = ok(project, "worker", "w1", "trace", f"{a}:0", f"{a}:1", "--channel", "sma", "--faint", "--dry-run")
    assert cut["cut_at_block_face"] and cut["measures"]["faint"] and cut["measures"]["in_body_share"] > 0.9
    assert cut["measures"]["length_um"] < 120.0  # cut at the face, its faint measures kept for the part inside


def test_faint_candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """prepare keeps faint candidates of at least --faint-min-length (default 80 um) in the cell, reports how many,
    the worker's table marks them, and a trace from one that finds no vessel middle points to --faint."""
    from vessel_trace import geometry

    files = write_project_files(tmp_path)
    folder = tmp_path / "project"
    ok(folder, "orchestrator", "o1", "init", "--image", str(files["image"]), "--regions", str(files["regions"]),
       "--block-size", "100", "--overlap", "10")  # fmt: skip
    ok(folder, "orchestrator", "o1", "job", "add", "w1", "--as", "worker")
    ok(folder, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")
    original = geometry.candidates

    def with_faint(*args: object, **kwargs: object) -> list[dict]:
        """The real candidates plus a long and a short faint one in the cell, as the faint pass would add them."""
        assert kwargs.get("faint") is True  # the faint pass runs by default
        found = original(*args, **kwargs)
        long_one = {"point": (20.0, 100.0 - 5.0, 15.0), "ends": [(20.0, 55.0, 15.0), (20.0, 99.0, 15.0)],
                    "length_um": 90.0, "score": 1.0, "contrast": 1.2, "axis": (0.0, 1.0, 0.0), "z_angle_deg": 90.0,
                    "along_z": False, "faint": True}  # fmt: skip
        return [*found, long_one, long_one | {"length_um": 50.0, "point": (25.0, 90.0, 15.0)}]

    monkeypatch.setattr(geometry, "candidates", with_faint)
    out = ok(folder, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "97", "--channels", "sma")
    assert out["channels"]["sma"]["faint"] == 1  # the 50 um one is below the 80 um minimum
    assert "at least 40" in refused(folder, "orchestrator", "o1", "prepare", "b1_0_0", "--faint-min-length", "30")
    ok(folder, "worker", "w1", "claim")
    table = ok(folder, "worker", "w1", "candidates")["candidates"]
    faint = [c for c in table if c.get("faint")]
    assert len(faint) == 1 and faint[0]["length_um"] == 90 and all("faint" not in c for c in table if c not in faint)

    def nothing(*args: object, **kwargs: object) -> dict:
        """No vessel middle anywhere near (the faint tube has no body)."""
        raise ValueError("no ridge of the vessel body lies within the radius")

    monkeypatch.setattr(geometry, "snap", nothing)
    fid = faint[0]["id"]
    message = refused(folder, "worker", "w1", "trace", f"{fid}:0", f"{fid}:1", "--channel", "sma")
    assert f"{fid} is a faint candidate: trace it with --faint" in message


def test_batch_two_texts(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Items 54 and 57 to 60: no identity option suggested; dismiss --note joins the reason; "/" separates channels; an
    unprepared channel and a pixel off the image say what to do; a verifier's dry run answers with its picture only
    and that picture is evidence; review finish counts candidate verdicts; a reopened block shows its task."""
    worked = work_block(project)
    seg = worked["segment"]
    ok(project, "orchestrator", "o1", "prepare", "b1_0_0", "--percentile", "97")
    ok(project, "worker", "w2", "claim", "b1_0_0")
    assert "did you mean --role" not in refused(project, "worker", "w2", "summary", "--rol", "x")
    pending = [c["id"] for c in ok(project, "worker", "w2", "candidates", "--disposition", "pending")["candidates"]]
    if pending:
        ok(project, "worker", "w2", "dismiss", pending[0], "--reason", "blob", "--note", "dot from above")
        reasons = {c["id"]: c["reason"] for c in ok(project, "orchestrator", "o1", "candidates", "--block",
                                                    "b1_0_0")["candidates"]}  # fmt: skip
        assert reasons[pending[0]] == "blob; dot from above"
    shown = ok(project, "worker", "w2", "view", "--centre", "150,40,50", "--channels", "sma/endomucin")
    assert shown["channels"] == ["sma", "endomucin"]
    message = refused(project, "worker", "w2", "trace", "120,40,50", "180,40,50", "--channel", "lyve1")
    assert "prepared for sma, endomucin only" in message and "lymphatic" in message
    assert "the image area is columns" in refused(project, "worker", "w2", "click", shown["view"], "1", "1")
    sample(monkeypatch, worked["candidates"]["blob"]["id"])
    a = worked["candidates"]["A"]["id"]
    dry = ok(project, "verifier", "v1", "trace", end_at(project, a, 0), A_END, "--channel", "sma", "--dry-run")
    assert set(dry) == {"segment", "stored", "dry_run", "images"} and dry["dry_run"] == "dry1"
    verifier_views(project, "v1", seg)
    ok(project, "verifier", "v1", "review", "verdict", seg, "--verdict", "confirmed", "--evidence", "dry1")
    blob = worked["candidates"]["blob"]["id"]
    ok(project, "verifier", "v1", "review", "verdict", blob, "--verdict", "rejected", "--reason", "a short tube")
    finished = ok(project, "verifier", "v1", "review", "finish", BLOCK, "--note", "fine")
    assert finished["candidate_reviews"] == {"confirmed": 0, "rejected": 1, "uncertain": 0}
    reopened = ok(project, "orchestrator", "o1", "blocks", "reopen", BLOCK, "--note", "trace the short tube")
    assert reopened["task"] == "rework: trace the short tube" and "note" not in reopened["block"]
    assert ok(project, "orchestrator", "o1", "summary", "--block", BLOCK)["task"] == "rework: trace the short tube"


def test_repair_after_a_confirmation(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A confirmed segment with a repair stays verified, shows up in the worker's rework as "repair" with the text,
    keeps finish refused, and is settled only when the worker really changes one of its ends (which makes the review
    stale); a repair needs a confirmed verdict."""
    worked = work_block(project)
    seg = worked["segment"]
    monkeypatch.setattr(cli, "reexamined", lambda session, block: [])
    assert "confirmed segment verdict only" in refused(project, "verifier", "v1", "review", "verdict", seg,
                                                       "--verdict", "rejected", "--reason", "x", "--repair", "y")  # fmt: skip
    verifier_views(project, "v1", seg)
    ok(project, "verifier", "v1", "review", "verdict", seg, "--verdict", "confirmed", "--repair",
       "the trace stops 15 um short of the tube's end: trace on and join")  # fmt: skip
    ok(project, "verifier", "v1", "review", "finish", BLOCK, "--note", "one repair")
    replaced = ok(project, "verifier", "v1", "review", "finish", BLOCK, "--note", "one repair, line short at its end")
    assert replaced["note"] == "replaced your earlier finishing note"
    assert "only v1 may replace its note" in refused(
        project, "verifier", "v2", "review", "finish", BLOCK, "--note", "x"
    )
    ok(project, "orchestrator", "o1", "blocks", "reopen", BLOCK, "--note", f"repair {seg}")
    claimed = ok(project, "worker", "w2", "claim", BLOCK)
    assert claimed["rework"] == {
        "rework_repair": [f"{seg}: the trace stops 15 um short of the tube's end: trace on and join"]
    }
    assert "repair" in refused(project, "worker", "w2", "finish", BLOCK, "--note", "done")
    close(project, "w2", f"{seg}:0")  # as it was
    assert ok(project, "worker", "w2", "summary")["todo"]["rework_repair"]  # nothing changed: still open
    ok(project, "worker", "w2", "end", f"{seg}:0", "--state", "closed", "--reason", "fades")  # a real change
    assert ok(project, "worker", "w2", "summary")["todo"]["rework_repair"] == []
    from vessel_trace.store import Store

    with contextlib.closing(Store(project)) as stored:
        assert stored.segments(ids=[seg])[0]["review"] is None  # the verifier must look again
    assert ok(project, "worker", "w2", "finish", BLOCK, "--note", "repaired")["status"] == "traced"


def test_rework_messages(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In rework, a retrace over the disputed segment says to reject that one first; a re-accept that changes
    nothing is refused as such; `claim --block B` names the plain form."""
    worked = work_block(project)
    seg, a = worked["segment"], worked["candidates"]["A"]["id"]
    sample(monkeypatch)
    ok(project, "verifier", "v1", "review", "verdict", seg, "--verdict", "rejected", "--reason", "runs beside it")
    ok(project, "verifier", "v1", "review", "finish", BLOCK, "--note", "x")
    ok(project, "orchestrator", "o1", "blocks", "reopen", BLOCK, "--note", f"retrace {seg}")
    assert (
        refused(project, "worker", "w2", "claim", "--block", BLOCK)
        == "claim takes the block as a plain argument: claim B"
    )
    ok(project, "worker", "w2", "claim", BLOCK)
    hint = f"{seg} is under rework: if this trace replaces it, `reject {seg} --note ...` first, then accept this one"
    new = ok(project, "worker", "w2", "trace", f"{a}:0", A_END, "--channel", "sma")
    assert any(hint in w for w in new["warnings"])
    refusal = refused(project, "worker", "w2", "accept", new["segment"], "--class", "artery", "--confidence", "high",
                      "--note", "retraced")  # fmt: skip
    assert hint in refusal and f"reject {new['segment']}" not in refusal  # no advice to drop the retrace
    same = refused(
        project, "worker", "w2", "accept", seg, "--class", "artery", "--confidence", "high", "--note", "tube"
    )
    assert same.startswith(f"nothing changed: {seg} is accepted") and "what in the picture shows it" in same
    assert "what in the picture shows it" in refused(project, "worker", "w2", "finish", BLOCK, "--note", "x")
    ok(project, "worker", "w2", "reject", seg, "--note", "the verifier is right")
    ok(project, "worker", "w2", "accept", new["segment"], "--class", "artery", "--confidence", "high", "--note", "retraced",
       "--candidates", a)  # fmt: skip


def test_nerve_filter(tmp_path: Path) -> None:
    """With a regions file that labels only y < 20 um: prepare leaves out the blob (middle 65 um from the nerve) and
    keeps tubes A and B, saying how many it left out; a trace along tube B is cut where it leaves the 50 um margin
    and names that end for leaves_nerve; a line wholly outside is refused."""
    files = write_project_files(tmp_path)
    labels = np.full((20, 12, 12), 2, np.uint8)
    labels[:, 2:] = 0  # only y < 20 um is nerve
    np.savez(files["regions"], labels=labels, voxel_size=np.array([10.0, 10.0, 10.0]))
    folder = tmp_path / "project"
    ok(folder, "orchestrator", "o1", "init", "--image", str(files["image"]), "--regions", str(files["regions"]),
       "--block-size", "100", "--overlap", "10")  # fmt: skip
    ok(folder, "orchestrator", "o1", "job", "add", "w1", "--as", "worker")
    ok(folder, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")
    prepared = ok(folder, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "97")
    found = ok(folder, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"]
    points = np.array([c["point"] for c in found])
    assert not np.any(np.linalg.norm(points[:, :2] - BLOB[0][:2], axis=1) < 8)  # the blob is gone
    assert np.any(np.abs(points[:, 1] - 40) < 3) and np.any(np.abs(points[:, 0] - 70) < 3)  # tubes A and B stay
    assert prepared["channels"]["sma"]["outside_nerve"] == 1  # the blob (endomucin keeps only pieces of 80 um)
    ok(folder, "worker", "w1", "claim")
    out = ok(folder, "worker", "w1", "trace", "70,10,80", "70,95,80", "--channel", "sma", "--no-snap")
    (cut,) = out["cut_at_nerve"]
    assert (
        cut["end"] == f"{out['segment']}:1"
        and "--reason leaves_nerve" in cut["note"]
        and "cut_at_block_face" not in out
    )
    assert 60.0 <= out["ends"][1][1] <= 75.0  # cut near y 70: 50 um beyond the last labelled voxel centre (y 15)
    message = refused(folder, "worker", "w1", "trace", "30,85,25", "30,85,70", "--channel", "sma", "--no-snap")
    assert "outside the nerve" in message


def test_adopt_and_the_joins_at_a_t(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tube B ends on tube A (a T). prepare stores each candidate's line and, for B, the candidate it meets at the
    branch point (as an id). adopt makes pending segments from the candidates' own lines (cut at the block face, with
    evidence, one row each in the picture); a refused candidate says what to do; reject leaves the candidate pending,
    a second adopt while one is proposed is refused; accepting A and then B marks both done and joins B's end to A's
    segment at the T."""
    monkeypatch.setattr(sys.modules[__name__], "TUBE_B", (np.array([70.0, 40.0, 50.0]), np.array([70.0, 95.0, 50.0])))
    files = write_project_files(tmp_path)
    folder = tmp_path / "project"
    ok(folder, "orchestrator", "o1", "init", "--image", str(files["image"]), "--regions", str(files["regions"]),
       "--block-size", "100", "--overlap", "10")  # fmt: skip
    ok(folder, "orchestrator", "o1", "job", "add", "w1", "--as", "worker")
    ok(folder, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")
    ok(folder, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "95")
    found = ok(folder, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"]
    assert all("line" not in c for c in found)  # never listed
    a = next(c for c in found if c["channel"] == "sma" and abs(c["point"][1] - 40) < 3)["id"]
    b = next(c for c in found if c["channel"] == "sma" and abs(c["point"][0] - 70) < 3)["id"]
    assert next(c for c in found if c["id"] == b)["meets"] == [[a], []]  # B's end 0 lies on A
    ok(folder, "worker", "w1", "claim")
    assert "at most 4 candidates" in refused(folder, "worker", "w1", "adopt", a, b, a, b, a)
    from vessel_trace.store import Store

    plain = Store.candidates
    with monkeypatch.context() as patch:  # as in a project prepared before candidates kept their lines
        patch.setattr(Store, "candidates", lambda self, *args: [{k: v for k, v in c.items() if k != "line"}
                                                                for c in plain(self, *args)])  # fmt: skip
        assert f"trace {b}:0 {b}:1 --channel sma" in refused(folder, "worker", "w1", "adopt", b)
    from vessel_trace import geometry

    measured, calls = geometry.measure_line, []

    def first_fails(*args: object, **kwargs: object) -> dict:
        """geometry.measure_line refusing its first line only."""
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("no measurable tube along this path")
        return measured(*args, **kwargs)

    with monkeypatch.context() as patch:  # one line cannot be measured: the other is adopted all the same
        patch.setattr(geometry, "measure_line", first_fails)
        mixed = ok(folder, "worker", "w1", "adopt", a, b)["segments"]
    assert mixed[0]["segment"] is None and "no measurable tube" in mixed[0]["refused"] and mixed[1]["segment"]
    ok(folder, "worker", "w1", "reject", mixed[1]["segment"], "--note", "test")
    adopted = ok(folder, "worker", "w1", "adopt", a, b, "--full")
    (row_a, row_b) = adopted["segments"]
    assert (row_a["candidate"], row_b["candidate"]) == (a, b) and row_a["cut_at_block_face"]  # A runs on to x 160
    assert row_b["measures"]["in_body_share"] > 0.9 and row_b["warnings"] == []
    for row in adopted["segments"]:
        assert (folder / "views" / "w1" / f"{row['segment']}_evidence.png").is_file()
    with Image.open(folder / "views" / "w1" / f"{adopted['view']}.png") as picture:
        assert picture.width == cli.ADOPT_ROW_WIDTH and picture.height > 1.5 * picture.width  # two rows
    assert f"adopted already as {row_b['segment']}" in refused(folder, "worker", "w1", "adopt", b)
    assert "`reject sK --note WHY --dismiss` also dismisses the candidate" in adopted["next"]
    rejected = ok(folder, "worker", "w1", "reject", row_b["segment"], "--note", "try again")
    assert rejected["next"] == f"{b} is pending again: trace the tube by hand, or `dismiss {b} --reason ...`"
    with monkeypatch.context() as patch:  # B as a network candidate: measured on the faint body along its line
        patch.setattr(Store, "candidates", lambda self, *args: [c | ({"network": True} if c["id"] == b else {})
                                                                for c in plain(self, *args)])  # fmt: skip
        network = ok(folder, "worker", "w1", "adopt", b, "--full")["segments"][0]
    assert network["measures"]["faint"] and network["measures"]["in_body_share"] > 0.9
    ok(folder, "worker", "w1", "reject", network["segment"], "--note", "try again")
    again = ok(folder, "worker", "w1", "adopt", b)["segments"][0]  # still pending after the rejects
    first = ok(folder, "worker", "w1", "accept", row_a["segment"], "--class", "artery", "--confidence", "high",
               "--note", "tube A")  # fmt: skip
    assert first["candidates_accepted"] == [a] and "joined" not in first  # A meets nothing at its ends
    second = ok(folder, "worker", "w1", "accept", again["segment"], "--class", "artery", "--confidence", "high",
                "--note", "branch B")  # fmt: skip
    assert second["candidates_accepted"] == [b]
    assert [(j["end"], j["other"]) for j in second["joined"]] == [(f"{again['segment']}:0", row_a["segment"])]
    assert "is accepted; only a pending candidate is adopted" in refused(folder, "worker", "w1", "adopt", a)


def test_network_generator_per_channel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`init --network-channels endomucin` keeps the choice in project.json; prepare then makes the endomucin
    candidates with vessel_trace.network (here a stand-in) and the sma ones with geometry.candidates, and keeps the cell
    rule and the meets of the kept candidates (a partner outside the cell is dropped)."""
    import types

    import vessel_trace

    calls = []

    def stand_in(image: np.ndarray, origin: np.ndarray, spacing: np.ndarray, **options: float) -> list[dict]:
        """Three network candidates on tube A: two in the cell meeting at x 60, one beyond it meeting the second."""
        calls.append(options)
        pieces = [(20.0, 60.0), (60.0, 95.0), (95.0, 150.0)]
        found = []
        for k, (a, b) in enumerate(pieces):
            line = [[x, 40.0, 50.0] for x in np.arange(a, b + 0.1, 5.0)]
            found.append({"point": [(a + b) / 2, 40.0, 50.0], "ends": [line[0], line[-1]], "line": line,
                          "length_um": b - a, "along_z": False, "axis": [1.0, 0.0, 0.0], "network": True,
                          "radius_um": 5.0, "meets": [[k - 1] if k else [], [k + 1] if k < 2 else []]})  # fmt: skip
        return found

    fake = types.ModuleType("vessel_trace.network")
    fake.network = stand_in
    monkeypatch.setitem(sys.modules, "vessel_trace.network", fake)
    monkeypatch.setattr(vessel_trace, "network", fake, raising=False)
    files = write_project_files(tmp_path)
    folder = tmp_path / "project"
    assert "names unknown channel 'vessels'" in refused(tmp_path / "other", "orchestrator", "o1", "init", "--image",
                                                  str(files["image"]), "--network-channels", "vessels")  # fmt: skip
    assert not (tmp_path / "other" / "project.json").exists()
    made = ok(folder, "orchestrator", "o1", "init", "--image", str(files["image"]), "--regions", str(files["regions"]),
              "--block-size", "100", "--overlap", "10", "--network-channels", "endomucin")  # fmt: skip
    assert made["network_channels"] == ["endomucin"]
    assert json.loads((folder / "project.json").read_text(encoding="utf-8"))["network_channels"] == ["endomucin"]
    ok(folder, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")
    prepared = ok(folder, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "97")["channels"]
    assert prepared["endomucin"]["generator"] == "network" and prepared["sma"]["generator"] == "candidates"
    assert calls == [{"min_length_um": 40.0}] and prepared["endomucin"]["candidates"] == 2

    def runaway(*args: object, **kwargs: object) -> list[dict]:
        """The generator's own refusal of a track that never ends."""
        raise RuntimeError("a track from the seed at (1.0, 2.0, 3.0) um ran over 20000 steps")

    fake.network = runaway
    message = refused(folder, "orchestrator", "o1", "prepare", "b1_0_0", "--percentile", "97")
    assert (
        message == "block b1_0_0, channel endomucin: a track from the seed at (1.0, 2.0, 3.0) um ran over 20000 steps"
    )
    kept = [c for c in ok(folder, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"]
            if c["channel"] == "endomucin"]  # fmt: skip
    first, second = sorted(kept, key=lambda c: c["point"][0])
    assert first["network"] and first["meets"] == [[], [second["id"]]] and second["meets"] == [[first["id"]], []]


def test_worker_candidates_in_pages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker's `candidates` gives CANDIDATE_PAGE rows with shown, total and how to get the next ones (`--offset`,
    or the pending ones again after deciding these); `--all` gives every row; the orchestrator gets every row."""
    import types

    import vessel_trace

    def many(image: np.ndarray, origin: np.ndarray, spacing: np.ndarray, **options: float) -> list[dict]:
        """30 short network pieces in the cell of b0_0_0, 50 um long, in rows 3 um apart."""
        found = []
        for k in range(30):
            line = [[10.0 + x, 5.0 + 3.0 * k, 30.0] for x in np.arange(0.0, 50.1, 5.0)]
            found.append({"point": line[5], "ends": [line[0], line[-1]], "line": line, "length_um": 50.0 + k,
                          "along_z": False, "axis": [1.0, 0.0, 0.0], "network": True, "meets": [[], []]})  # fmt: skip
        return found

    fake = types.ModuleType("vessel_trace.network")
    fake.network = many
    monkeypatch.setitem(sys.modules, "vessel_trace.network", fake)
    monkeypatch.setattr(vessel_trace, "network", fake, raising=False)
    files = write_project_files(tmp_path)
    folder = tmp_path / "project"
    ok(folder, "orchestrator", "o1", "init", "--image", str(files["image"]), "--regions", str(files["regions"]),
       "--block-size", "100", "--overlap", "10")  # fmt: skip
    ok(folder, "orchestrator", "o1", "job", "add", "w1", "--as", "worker")
    ok(folder, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")
    ok(folder, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "97")
    every = ok(folder, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"]
    total = len(every)
    assert total > cli.CANDIDATE_PAGE + 5
    ok(folder, "worker", "w1", "claim")
    first = ok(folder, "worker", "w1", "candidates")
    assert (first["shown"], first["total"]) == (cli.CANDIDATE_PAGE, total) and len(first["candidates"]) == 24
    assert first["more"].startswith(f"these are rows 1 to 24 of {total}") and "--offset 24" in first["more"]
    lengths = [c["length_um"] for c in first["candidates"] if not c["along_z"]]
    assert lengths == sorted(lengths, reverse=True)  # tubes first, longest first
    rest = ok(folder, "worker", "w1", "candidates", "--offset", "24")
    assert rest["shown"] == total - 24 and "more" not in rest
    assert not {c["id"] for c in rest["candidates"]} & {c["id"] for c in first["candidates"]}
    assert len(ok(folder, "worker", "w1", "candidates", "--all")["candidates"]) == total
    ok(folder, "worker", "w1", "dismiss", *[c["id"] for c in first["candidates"]], "--reason", "test")
    after = ok(folder, "worker", "w1", "candidates", "--disposition", "pending")
    assert {c["id"] for c in after["candidates"]} == {c["id"] for c in rest["candidates"]} and "more" not in after


def stand_in_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[dict]) -> tuple[Path, dict]:
    """A claimed block whose sma network candidates come from a stand-in for vessel_trace.network: tube A along x and
    tube B along y, with the keys of `flags` (one dict per tube: prominence, low_contrast, width_um).

    Returns:
        The project folder and the worker's sma candidate rows {id: row}.
    """
    import types

    import vessel_trace

    def pieces(image: np.ndarray, origin: np.ndarray, spacing: np.ndarray, **options: float) -> list[dict]:
        """Tube A and tube B as network pieces with the given keys."""
        lines = ([[x, 40.0, 50.0] for x in np.arange(10.0, 95.1, 5.0)],
                 [[70.0, y, 80.0] for y in np.arange(10.0, 90.1, 5.0)])  # fmt: skip
        return [{"point": line[len(line) // 2], "ends": [line[0], line[-1]], "line": line, "length_um": 80.0,
                 "along_z": False, "axis": [1.0, 0.0, 0.0], "network": True, "meets": [[], []]} | keys
                for line, keys in zip(lines, flags, strict=True)]  # fmt: skip

    fake = types.ModuleType("vessel_trace.network")
    fake.network = pieces
    monkeypatch.setitem(sys.modules, "vessel_trace.network", fake)
    monkeypatch.setattr(vessel_trace, "network", fake, raising=False)
    files = write_project_files(tmp_path)
    folder = tmp_path / "project"
    ok(folder, "orchestrator", "o1", "init", "--image", str(files["image"]), "--regions", str(files["regions"]),
       "--block-size", "100", "--overlap", "10", "--network-channels", "sma")  # fmt: skip
    for job, role in (("w1", "worker"), ("v1", "verifier")):
        ok(folder, "orchestrator", "o1", "job", "add", job, "--as", role)
    ok(folder, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")
    ok(folder, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "97")
    ok(folder, "worker", "w1", "claim")
    return folder, {c["id"]: c for c in ok(folder, "worker", "w1", "candidates")["candidates"] if c["channel"] == "sma"}


def look_thin(folder: Path, message: str) -> None:
    """Run the thin views an accept refusal asks for (the `view ...` commands quoted in it).

    Args:
        folder: Project folder.
        message: The refusal.
    """
    for command in re.findall(r"`(view [^`]+)`", message):
        ok(folder, "worker", "w1", *command.split())


def test_wide_or_low_contrast_lines_need_thin_views(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Item 107: `candidates` and `adopt` show width_um; a line over 30 um wide (or low_contrast) warns in the adopt
    answer, and its accept is refused until the worker made, after the adopt, a thin view from above and one from the
    side without traces that hold the segment; then it is accepted with the worker's own confidence."""
    folder, rows = stand_in_network(tmp_path, monkeypatch, [
        {"prominence": 12.4, "low_contrast": False, "width_um": 45.0},
        {"prominence": 12.4, "low_contrast": False, "width_um": 12.0},
    ])  # fmt: skip
    wide = next(c for c in rows.values() if c.get("width_um") == 45.0)
    plain = next(c for c in rows.values() if c.get("width_um") == 12.0)
    adopted = {r["candidate"]: r for r in ok(folder, "worker", "w1", "adopt", wide["id"], plain["id"])["segments"]}
    warning = (
        "lies in a bright structure about 45 um wide: accept only if your own thin views show a band of its own with a "
        "dark margin on both sides"
    )
    assert any(warning in w for w in adopted[wide["id"]]["warnings"])
    assert "bright structure" not in " ".join(adopted[plain["id"]].get("warnings", []))
    assert "wide" in adopted[wide["id"]]["line"]
    seg = adopted[wide["id"]]["segment"]
    accept = ("accept", seg, "--class", "artery", "--confidence", "high", "--note", "a band of its own")
    ok(folder, "worker", "w1", "view", "--centre", "50,40,50", "--normal", "z", "--thickness", "60")  # too thick
    message = refused(folder, "worker", "w1", *accept)
    assert message.startswith(f"{seg} lies in a bright structure about 45 um wide: before you accept it")
    commands = re.findall(r"`(view [^`]+)`", message)
    assert len(commands) == 2 and all("--thickness 25" in c and "--no-traces" in c for c in commands)
    assert "--normal z" in commands[0] and "--normal y" in commands[1]
    ok(folder, "worker", "w1", *commands[0].split())  # one of the two
    assert "still missing: the view from the side" in refused(folder, "worker", "w1", *accept)
    ok(folder, "worker", "w1", *commands[1].split())
    assert ok(folder, "worker", "w1", *accept)["status"] == "accepted"  # its own confidence, high
    other = adopted[plain["id"]]["segment"]
    ok(folder, "worker", "w1", "accept", other, "--class", "vein", "--confidence", "high", "--note", "B")


def test_low_contrast_network_pieces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A network piece flagged low_contrast (vessel_trace.network, here a stand-in on sma) shows its prominence in the
    worker's rows, warns in the adopt answer and, for the verifier, in `review reveal` after its verdict; before the
    verdict `review evidence` of the warned and the plain segment answer the same keys (pictures only)."""
    folder, rows = stand_in_network(tmp_path, monkeypatch, [
        {"prominence": 3.1, "low_contrast": True}, {"prominence": 12.4, "low_contrast": False},
    ])  # fmt: skip
    low = next(c for c in rows.values() if c.get("low_contrast"))
    clear = next(c for c in rows.values() if not c.get("low_contrast"))
    assert (low["prominence"], clear["prominence"]) == (3.1, 12.4)
    adopted = {r["candidate"]: r for r in ok(folder, "worker", "w1", "adopt", low["id"], clear["id"])["segments"]}
    warning = "does not stand out from its surroundings (prominence 3.1; tubes read 6 to 24)"
    assert any(warning in w for w in adopted[low["id"]]["warnings"])
    assert not any("stand out" in w for w in adopted[clear["id"]].get("warnings", []))
    warned, plain = adopted[low["id"]]["segment"], adopted[clear["id"]]["segment"]
    accept = ("--class", "artery", "--confidence", "low", "--note", "x")
    look_thin(folder, refused(folder, "worker", "w1", "accept", warned, *accept))  # item 107: thin views first
    for seg in (warned, plain):
        ok(folder, "worker", "w1", "accept", seg, *accept)
    for end in (f"{warned}:0", f"{warned}:1", f"{plain}:0", f"{plain}:1"):
        close(folder, "w1", end)
    pending = [
        c["id"] for c in ok(folder, "worker", "w1", "candidates", "--disposition", "pending", "--all")["candidates"]
    ]
    if pending:
        ok(folder, "worker", "w1", "dismiss", *pending, "--reason", "not a tube")
    ok(folder, "worker", "w1", "finish", BLOCK, "--note", "two pieces")
    before = [ok(folder, "verifier", "v1", "review", "evidence", seg) for seg in (warned, plain)]
    assert [sorted(b) for b in before] == [["images", "segment"]] * 2  # before the verdict: pictures only
    for seg in (warned, plain):
        verifier_views(folder, "v1", seg)
        ok(folder, "verifier", "v1", "review", "verdict", seg, "--verdict", "confirmed")
    assert any(warning in w for w in ok(folder, "verifier", "v1", "review", "reveal", warned)["warnings"])
    assert not any("stand out" in w for w in ok(folder, "verifier", "v1", "review", "reveal", plain)["warnings"])


def test_a_loop_is_not_joined_to_itself(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A network piece that meets itself (a closed ring: both ends at one point) is adopted and accepted without a
    join of its end to its own other end; both ends stay open for the worker."""
    import types

    import vessel_trace

    def ring(image: np.ndarray, origin: np.ndarray, spacing: np.ndarray, **options: float) -> list[dict]:
        """One ring of radius 25 um around (50, 50, 50), meeting itself."""
        angles = np.linspace(0.0, 2 * np.pi, 33)
        line = [[50.0 + 25.0 * np.cos(t), 50.0 + 25.0 * np.sin(t), 50.0] for t in angles]
        return [{"point": line[16], "ends": [line[0], line[-1]], "line": line, "length_um": 157.0, "along_z": False,
                 "axis": [1.0, 0.0, 0.0], "network": True, "meets": [[0], [0]]}]  # fmt: skip

    fake = types.ModuleType("vessel_trace.network")
    fake.network = ring
    monkeypatch.setitem(sys.modules, "vessel_trace.network", fake)
    monkeypatch.setattr(vessel_trace, "network", fake, raising=False)
    files = write_project_files(tmp_path)
    folder = tmp_path / "project"
    ok(folder, "orchestrator", "o1", "init", "--image", str(files["image"]), "--regions", str(files["regions"]),
       "--block-size", "100", "--overlap", "10", "--network-channels", "endomucin")  # fmt: skip
    ok(folder, "orchestrator", "o1", "job", "add", "w1", "--as", "worker")
    ok(folder, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")
    ok(folder, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "97")
    loop = next(c for c in ok(folder, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"]
                if c["channel"] == "endomucin")  # fmt: skip
    assert loop["meets"] == [[loop["id"]], [loop["id"]]]
    ok(folder, "worker", "w1", "claim")
    with monkeypatch.context() as patch:  # the ring lies in background: give it a body so that it can be measured
        from vessel_trace import geometry

        patch.setattr(geometry, "faint_body_along", lambda tube, origin, spacing, points: np.ones_like(tube))
        row = ok(folder, "worker", "w1", "adopt", loop["id"])["segments"][0]
    assert row["segment"], row
    accepted = ok(folder, "worker", "w1", "accept", row["segment"], "--class", "capillary", "--confidence", "low",
                  "--note", "a ring")  # fmt: skip
    assert "joined" not in accepted and "join_refused" not in accepted
    assert ok(folder, "worker", "w1", "summary")["todo"]["open_ends"] == [f"{row['segment']}:0", f"{row['segment']}:1"]


def test_a_ring_as_two_arcs_is_joined_at_both_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """vessel_trace.network gives a closed ring as two arcs that meet each other at both ends ("meets" [[j], [j]]).
    Stand-in on sma: two arcs along tube A between x 10 and 90, the second the way back (the test image has no ring;
    the arcs' shapes do not matter here). Adopting and accepting both joins the second arc's two ends to the first."""
    import types

    import vessel_trace

    def arcs(image: np.ndarray, origin: np.ndarray, spacing: np.ndarray, **options: float) -> list[dict]:
        """Two arcs between x 10 and x 90 on tube A, the second the way back."""
        found = []
        for k, (start, stop) in enumerate(((10.0, 90.0), (90.0, 10.0))):
            line = [[x, 40.0, 50.0] for x in np.linspace(start, stop, 17)]
            found.append({"point": line[8], "ends": [line[0], line[-1]], "line": line, "length_um": 78.5,
                          "along_z": False, "axis": [1.0, 0.0, 0.0], "network": True,
                          "meets": [[1 - k], [1 - k]]})  # fmt: skip
        return found

    fake = types.ModuleType("vessel_trace.network")
    fake.network = arcs
    monkeypatch.setitem(sys.modules, "vessel_trace.network", fake)
    monkeypatch.setattr(vessel_trace, "network", fake, raising=False)
    files = write_project_files(tmp_path)
    folder = tmp_path / "project"
    ok(folder, "orchestrator", "o1", "init", "--image", str(files["image"]), "--regions", str(files["regions"]),
       "--block-size", "100", "--overlap", "10", "--network-channels", "sma")  # fmt: skip
    ok(folder, "orchestrator", "o1", "job", "add", "w1", "--as", "worker")
    ok(folder, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")
    ok(folder, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "97")
    ring = [c["id"] for c in ok(folder, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"]
            if c["channel"] == "sma"]  # fmt: skip
    ok(folder, "worker", "w1", "claim")
    from vessel_trace import geometry

    with monkeypatch.context() as patch:  # the ring lies in background: give it a body so that it can be measured
        patch.setattr(geometry, "faint_body_along", lambda tube, origin, spacing, points: np.ones_like(tube))
        rows = ok(folder, "worker", "w1", "adopt", *ring)["segments"]
    assert all(r["segment"] for r in rows), rows
    first, second = (r["segment"] for r in rows)
    ok(folder, "worker", "w1", "accept", first, "--class", "capillary", "--confidence", "low", "--note", "arc 1")
    out = ok(folder, "worker", "w1", "accept", second, "--class", "capillary", "--confidence", "low", "--note", "arc 2")
    assert sorted((j["end"], j["other"]) for j in out["joined"]) == [(f"{second}:0", first), (f"{second}:1", first)]


def test_real_network_generator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With the real vessel_trace.network on sma and endomucin (`--network-channels sma,endomucin`): tube A, laid
    obliquely (the network drops straight lines along x or y as the microscope's grid), gives a network candidate with
    its line and meets, and `adopt` of it measures it the faint way; a project without network_channels gets the
    default, endomucin on the network and sma on geometry.candidates."""
    tube = (np.array([0.0, 10.0, 40.0]), np.array([200.0, 90.0, 60.0]))
    monkeypatch.setattr(sys.modules[__name__], "TUBE_A", tube)
    files = write_project_files(tmp_path)
    folder = tmp_path / "project"
    made = ok(folder, "orchestrator", "o1", "init", "--image", str(files["image"]), "--regions", str(files["regions"]),
              "--block-size", "100", "--overlap", "10", "--network-channels", "sma,endomucin")  # fmt: skip
    assert made["network_channels"] == ["sma", "endomucin"]
    ok(folder, "orchestrator", "o1", "job", "add", "w1", "--as", "worker")
    ok(folder, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")
    prepared = ok(folder, "orchestrator", "o1", "prepare", BLOCK)["channels"]
    assert prepared["sma"]["generator"] == prepared["endomucin"]["generator"] == "network"
    found = [c for c in ok(folder, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"]
             if c["channel"] == "sma"]  # fmt: skip
    on_a = [c for c in found if segment_distance(np.array([c["point"]]), *tube)[0] < 3.0]
    assert on_a and all(c["network"] and len(c["meets"]) == 2 for c in on_a)
    ok(folder, "worker", "w1", "claim")
    adopted = ok(folder, "worker", "w1", "adopt", on_a[0]["id"], "--full")["segments"][0]
    assert adopted["measures"]["faint"] and adopted["measures"]["in_body_share"] > 0.8
    # reject --dismiss: the adopted line and its candidate go in one call; "uncertain" works as with dismiss
    gone = ok(folder, "worker", "w1", "reject", adopted["segment"], "--note", "uncertain: a chain of dots", "--dismiss")
    assert gone["dismissed"] == [on_a[0]["id"]] and on_a[0]["id"] not in gone["candidates_pending_again"]
    stored = {c["id"]: c for c in ok(folder, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"]}
    assert stored[on_a[0]["id"]]["disposition"] == "dismissed"
    assert stored[on_a[0]["id"]]["reason"] == "uncertain: a chain of dots"  # re-examined like any uncertain one
    traced = ok(folder, "worker", "w1", "trace", "70,20,80", "70,80,80", "--channel", "sma")["segment"]
    assert "was traced, not adopted" in refused(folder, "worker", "w1", "reject", traced, "--note", "x", "--dismiss")
    default = tmp_path / "default"  # a project without network_channels gets NETWORK_CHANNELS
    ok(default, "orchestrator", "o1", "init", "--image", str(files["image"]), "--regions", str(files["regions"]),
       "--block-size", "100", "--overlap", "10")  # fmt: skip
    ok(default, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")
    channels = ok(default, "orchestrator", "o1", "prepare", BLOCK)["channels"]
    assert (channels["sma"]["generator"], channels["endomucin"]["generator"]) == ("candidates", "network")


def test_fades_refused_where_a_candidate_goes_on(project: Path) -> None:
    """A trace of the first part of tube A closed as fades at its far end: tube A's candidate goes on from there, so
    the close is refused naming it (adopt it, or look and close again), as is the tube response; ends with no signal
    close at once."""
    a = known_candidates(project)["A"]["id"]
    ok(project, "worker", "w1", "claim")
    part = ok(project, "worker", "w1", "trace", "10,40,50", "45,40,50", "--channel", "sma")["segment"]
    ok(project, "worker", "w1", "accept", part, "--class", "artery", "--confidence", "low", "--note", "part of A")
    message = refused(project, "worker", "w1", "end", f"{part}:1", "--state", "closed", "--reason", "fades")
    assert f"candidate {a} goes on from here: adopt it, or look at it and close again" in message
    assert "the tube response goes on" in message
    close(project, "w1", f"{part}:0")  # not checked


def tee_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str, str]:
    """A project with the T (tube B ending on A), b0_0_0 prepared and claimed by w1.

    Args:
        tmp_path: The test's folder.
        monkeypatch: The test's monkeypatch.

    Returns:
        (project folder, candidate of A, candidate of B).
    """
    monkeypatch.setattr(sys.modules[__name__], "TUBE_B", (np.array([70.0, 40.0, 50.0]), np.array([70.0, 95.0, 50.0])))
    files = write_project_files(tmp_path)
    folder = tmp_path / "project"
    ok(folder, "orchestrator", "o1", "init", "--image", str(files["image"]), "--regions", str(files["regions"]),
       "--block-size", "100", "--overlap", "10", "--network-channels", "")  # fmt: skip
    ok(folder, "orchestrator", "o1", "job", "add", "w1", "--as", "worker")
    ok(folder, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")
    ok(folder, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "95")
    found = ok(folder, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"]
    a = next(c for c in found if c["channel"] == "sma" and abs(c["point"][1] - 40) < 3)["id"]
    b = next(c for c in found if c["channel"] == "sma" and abs(c["point"][0] - 70) < 3)["id"]
    ok(folder, "worker", "w1", "claim")
    return folder, a, b


def consistent(folder: Path) -> None:
    """The invariant between candidates and segments (brief): a candidate is accepted exactly when it names an
    accepted segment; an accepted adopted segment is the one its candidate names; a dismissed candidate has no live
    adopted segment; at most one proposed segment is adopted from a candidate.

    Args:
        folder: Project folder.
    """
    from vessel_trace.store import Store

    with contextlib.closing(Store(folder)) as stored:
        lines = {t["id"]: t for t in stored.segments(block=BLOCK)}
        for c in stored.candidates(BLOCK):
            named = lines.get(c.get("segment") or "")
            assert (c["disposition"] == "accepted") == (named is not None and named["status"] == "accepted"), c["id"]
            adopted = [t for t in lines.values() if t.get("candidate") == c["id"]]
            assert sum(t["status"] == "proposed" for t in adopted) <= 1, c["id"]
            for t in adopted:
                assert t["status"] != "accepted" or c["segment"] == t["id"], (c["id"], t["id"])
                assert c["disposition"] != "dismissed" or t["status"] == "rejected", (c["id"], t["id"])


def test_candidates_and_segments_stay_consistent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Odd orders of adopt, dismiss, reject and accept keep the invariant after every step; the reviewer's cases are
    refused with what holds the candidate: a stale `reject --dismiss` of a candidate a later segment holds, one a
    hand-traced segment holds, `dismiss` of a candidate with a proposed adopted segment, `accept` of an adopted segment
    whose candidate went elsewhere, and repeated ids before anything is stored."""
    folder, a, b = tee_project(tmp_path, monkeypatch)
    consistent(folder)
    assert "named more than once" in refused(folder, "worker", "w1", "adopt", b, b)
    assert "named more than once" in refused(folder, "worker", "w1", "dismiss", a, a, "--reason", "x")
    assert "named more than once" in refused(folder, "worker", "w1", "look", a, a)
    from vessel_trace.store import Store

    with contextlib.closing(Store(folder)) as stored:
        assert stored.segments(block=BLOCK) == []  # nothing was stored by the refused adopt
    s1 = ok(folder, "worker", "w1", "adopt", b)["segments"][0]["segment"]
    consistent(folder)
    message = refused(folder, "worker", "w1", "dismiss", b, "--reason", "not a tube")
    assert f"{b} is held by proposed segment {s1}: `reject {s1} --note ... --dismiss` instead" in message
    ok(folder, "worker", "w1", "reject", s1, "--note", "first try")
    consistent(folder)
    s2 = ok(folder, "worker", "w1", "adopt", b)["segments"][0]["segment"]
    ok(folder, "worker", "w1", "accept", s2, "--class", "artery", "--confidence", "high", "--note", "B")
    consistent(folder)
    message = refused(folder, "worker", "w1", "reject", s1, "--note", "old try", "--dismiss")  # stale: s2 holds B
    assert message.startswith(f"{b} is held by accepted segment {s2}")
    consistent(folder)
    # a hand-traced segment takes B while an adopted one of B is proposed: the adopted one can only be rejected
    ok(folder, "worker", "w1", "reject", s2, "--note", "again")
    s3 = ok(folder, "worker", "w1", "adopt", b)["segments"][0]["segment"]
    s4 = ok(folder, "worker", "w1", "trace", f"{b}:0", f"{b}:1", "--channel", "sma")["segment"]
    ok(folder, "worker", "w1", "accept", s4, "--class", "artery", "--confidence", "low", "--note", "B by hand",
       "--candidates", b)  # fmt: skip
    consistent(folder)
    assert f"is held by accepted segment {s4}" in refused(folder, "worker", "w1", "reject", s3, "--note", "dup",
                                                           "--dismiss")  # fmt: skip
    with contextlib.closing(Store(folder)) as stored:
        assert stored.segments(ids=[s3])[0]["status"] == "proposed"  # refused before anything changed
    assert f"{s3} was adopted from {b}, which is accepted with {s4} now" in refused(
        folder, "worker", "w1", "accept", s3, "--class", "artery", "--confidence", "low", "--note", "B adopted"
    )
    ok(folder, "worker", "w1", "reject", s3, "--note", "duplicate of the hand trace")
    consistent(folder)
    s5 = ok(folder, "worker", "w1", "adopt", a)["segments"][0]["segment"]
    assert "belong to another accepted segment" in refused(folder, "worker", "w1", "accept", s5, "--class", "artery",
                                                           "--confidence", "low", "--note", "A", "--candidates", b)  # fmt: skip
    ok(folder, "worker", "w1", "accept", s5, "--class", "artery", "--confidence", "low", "--note", "A")
    consistent(folder)


def test_verifier_rows_name_no_hidden_candidate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On the T with the bar A adopted and accepted (its candidate hidden from the verifier, its middle on the line),
    the verifier's row of the dismissed stem B names no candidate it does not list (no "meets"); the adopted segment
    has the point spacing of a traced line, so length over points tells nothing either."""
    folder, a, b = tee_project(tmp_path, monkeypatch)
    ok(folder, "orchestrator", "o1", "job", "add", "v1", "--as", "verifier")
    bar = ok(folder, "worker", "w1", "adopt", a)["segments"][0]["segment"]
    ok(folder, "worker", "w1", "accept", bar, "--class", "artery", "--confidence", "low", "--note", "A")
    for end in (f"{bar}:0", f"{bar}:1"):
        if ok(folder, "worker", "w1", "summary")["todo"]["open_ends"].count(end):
            close(folder, "w1", end)
    pending = [
        c["id"] for c in ok(folder, "worker", "w1", "candidates", "--disposition", "pending", "--all")["candidates"]
    ]
    ok(folder, "worker", "w1", "dismiss", *pending, "--reason", "not a tube")
    ok(folder, "worker", "w1", "finish", BLOCK, "--note", "the bar")
    rows = ok(folder, "verifier", "v1", "candidates", "--block", BLOCK)["candidates"]
    listed = {c["id"] for c in rows}
    assert b in listed and a not in listed
    named = {p for c in rows for side in c.get("meets", []) for p in side}
    assert named <= listed, named - listed
    ((line,),) = [c["members"] for c in ok(folder, "verifier", "v1", "review", "list", "--block", BLOCK)["chains"]]
    assert 6.0 <= line["length_um"] / (line["n_points"] - 1) <= 10.0  # a traced line's 8 um step


def test_verifier_lists_share_no_value_with_a_segment_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Three network pieces end at one skeleton node (the T's branch point): A's left part (adopted and accepted), A's
    right part and the stem B (dismissed). Before its verdict nothing the verifier is shown (`candidates` rows, `review
    list`) holds a 3-vector equal to an end of a segment, which would mark the segment as adopted, a worker's; a listed
    candidate's ends still work as points (`view --centre cN:1`)."""
    import types

    import vessel_trace

    node = [70.0, 40.0, 50.0]

    def pieces(image: np.ndarray, origin: np.ndarray, spacing: np.ndarray, **options: float) -> list[dict]:
        """A's left part, A's right part and the stem B, each ending at the node."""
        lines = [[[x, 40.0, 50.0] for x in np.arange(10.0, 70.1, 5.0)], [[x, 40.0, 50.0] for x in np.arange(70.0, 98.1, 4.0)],
                 [[70.0, y, 50.0] for y in np.arange(40.0, 90.1, 5.0)]]  # fmt: skip
        meets = [[[], [1, 2]], [[0, 2], []], [[0, 1], []]]
        return [{"point": line[len(line) // 2], "ends": [line[0], line[-1]], "line": line, "length_um": 50.0,
                 "along_z": False, "axis": [1.0, 0.0, 0.0], "network": True, "meets": m}
                for line, m in zip(lines, meets, strict=True)]  # fmt: skip

    fake = types.ModuleType("vessel_trace.network")
    fake.network = pieces
    monkeypatch.setitem(sys.modules, "vessel_trace.network", fake)
    monkeypatch.setattr(vessel_trace, "network", fake, raising=False)
    monkeypatch.setattr(sys.modules[__name__], "TUBE_B", (np.array([70.0, 40.0, 50.0]), np.array([70.0, 95.0, 50.0])))
    files = write_project_files(tmp_path)
    folder = tmp_path / "project"
    ok(folder, "orchestrator", "o1", "init", "--image", str(files["image"]), "--regions", str(files["regions"]),
       "--block-size", "100", "--overlap", "10", "--network-channels", "sma")  # fmt: skip
    for job, role in (("w1", "worker"), ("v1", "verifier")):
        ok(folder, "orchestrator", "o1", "job", "add", job, "--as", role)
    ok(folder, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")
    ok(folder, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "95")
    ok(folder, "worker", "w1", "claim")
    found = ok(folder, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"]
    left = next(c for c in found if c["channel"] == "sma" and c["point"][0] < 60)["id"]
    seg = ok(folder, "worker", "w1", "adopt", left)["segments"][0]["segment"]
    ok(folder, "worker", "w1", "accept", seg, "--class", "artery", "--confidence", "low", "--note", "A's left part")
    for end in (f"{seg}:0", f"{seg}:1"):
        close(folder, "w1", end)
    pending = [
        c["id"] for c in ok(folder, "worker", "w1", "candidates", "--disposition", "pending", "--all")["candidates"]
    ]
    ok(folder, "worker", "w1", "dismiss", *pending, "--reason", "not a tube")
    ok(folder, "worker", "w1", "finish", BLOCK, "--note", "A's left part")
    from vessel_trace.store import Store

    with contextlib.closing(Store(folder)) as stored:
        ends = [p for t in stored.segments(status="accepted") for p in (t["points"][0], t["points"][-1])]
    assert any(np.allclose(e, node) for e in ends)  # the segment ends at the shared node

    def vectors(item: object) -> list[np.ndarray]:
        """Every list of 3 numbers inside an answer."""
        if isinstance(item, dict):
            return [v for value in item.values() for v in vectors(value)]
        if isinstance(item, list) and len(item) == 3 and all(isinstance(v, int | float) for v in item):
            return [np.asarray(item, float)]
        return [v for value in item for v in vectors(value)] if isinstance(item, list) else []

    rows = ok(folder, "verifier", "v1", "candidates", "--block", BLOCK)["candidates"]
    listed = ok(folder, "verifier", "v1", "review", "list", "--block", BLOCK)["dismissed_candidates"]
    assert rows and all("ends" not in c for c in rows + listed)
    shown = vectors(rows) + vectors(listed)
    assert not [v for v in shown if any(np.allclose(v, e, atol=1e-6) for e in ends)]
    ok(folder, "verifier", "v1", "view", "--centre", f"{rows[0]['id']}:1", "--width", "60")  # ends still work as points


MIXED_TUBES = [  # (channel, a, b, radius, brightness) in a 300 x 300 x 120 um image, blocks of 200 um, overlap 20 um
    (0, (10, 40, 50), (300, 40, 50), 5, 200),  # A: adopted, cut at the block face (x 220)
    (0, (60, 40, 50), (60, 150, 50), 5, 200),  # B: a T on A, adopted, joined
    (0, (150, 20, 80), (150, 175, 80), 5, 200),  # C: hand trace
    (0, (100, 120, 30), (200, 120, 30), 3, 70),  # E: faint trace
    (0, (196, 20, 60), (196, 110, 60), 5, 200),  # K: hand trace near the face (a shifted copy goes out)
    (0, (110, 120, 95), (110, 300, 95), 5, 200),  # F: leaves the nerve margin (labels y < 140)
    (0, (20, 130, 20), (95, 130, 20), 5, 200),  # G: in the hand-traced tree only (the true control), in the nerve
    (1, (20, 90, 100), (180, 90, 100), 5, 200),  # H: endomucin, a network candidate
]


@pytest.fixture(scope="module")
def mixed(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """A traced block with worker segments of every origin (hand trace, faint trace, adopted, adopted and cut at the
    face, adopted and cut at the nerve margin, joined, closed, leaving the block) and a control of every kind (true,
    shifted copies of four of them, blob), reviewer R6's build; then a copy reviewed by nobody yet.

    Args:
        tmp_path_factory: pytest's factory of folders.

    Returns:
        {"folder", "worker": {name: segment}, "controls": {name: segment}, "refusals": {name: why a control was not
        planted}, "work": [low, high]}.
    """
    root = tmp_path_factory.mktemp("mixed")
    shape, voxel = (30, 150, 150), np.array([2.0, 2.0, 4.0])
    blob = (np.array([30.0, 170.0, 60.0]), np.array([4.0, 4.0, 45.0]))  # a streak along z long enough for a candidate
    z, y, x = np.indices(shape)
    points = (np.stack([x, y, z], axis=-1).reshape(-1, 3) + 0.5) * voxel
    in_blob = (((points - blob[0]) / blob[1]) ** 2).sum(axis=1) <= 1
    rng = np.random.default_rng(0)
    image = root / "synthetic.ims"
    with h5py.File(image, "w") as file:
        info = file.create_group("DataSetInfo/Image")
        for i in range(3):
            info.attrs[f"ExtMin{i}"] = bytes_array("0.000")
            info.attrs[f"ExtMax{i}"] = bytes_array(f"{shape[2 - i] * voxel[i]:.3f}")
        for channel in range(3):
            value = np.zeros(len(points))
            for ch, a, b, r, bright in MIXED_TUBES:
                if ch == channel:
                    value = np.maximum(value, (bright - 20) * (segment_distance(points, np.array(a, float),
                                                                                np.array(b, float)) <= r))  # fmt: skip
            value = np.maximum(value, 180 * in_blob)
            volume = BACKGROUND + ndimage.gaussian_filter(value.reshape(shape), BLUR_UM[::-1] / voxel[::-1])
            volume = np.rint(volume + rng.normal(0, 3, shape)).astype(np.uint16)
            group = file.create_group(f"DataSetInfo/Channel {channel}")
            group.attrs["Color"] = bytes_array("1.000 1.000 1.000")
            group.attrs["ColorRange"] = bytes_array("0 4000")
            for level in range(2):
                if level:
                    volume = bin_level(volume, (True, True, True))
                g = file.create_group(f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel {channel}")
                for axis, size in zip("ZYX", volume.shape, strict=True):
                    g.attrs[f"ImageSize{axis}"] = bytes_array(str(size))
                g.create_dataset("Data", data=volume, chunks=(8, 16, 16))
    labels = np.zeros((30, 30, 12), np.uint8)
    labels[:, :14, :] = 3  # y < 140: nerve
    np.savez(root / "regions.npz", labels=labels, voxel_size=np.array([10.0, 10.0, 10.0]))
    a, b = np.array(MIXED_TUBES[6][1], float), np.array(MIXED_TUBES[6][2], float)
    nodes = [a + t * (b - a) for t in np.linspace(0, 1, 11)]
    (root / "tree.nodes.csv").write_text("node_id,x_um,y_um,z_um,radius_um\n" + "".join(
        f"{i + 1},{p[0]},{p[1]},{p[2]},5\n" for i, p in enumerate(nodes)))  # fmt: skip
    (root / "tree.segments.csv").write_text("segment_id,start_node,end_node\n" + "".join(
        f"{i + 1},{i + 1},{i + 2}\n" for i in range(10)))  # fmt: skip
    f = root / "project"
    ok(f, "orchestrator", "o1", "init", "--image", str(image), "--regions", str(root / "regions.npz"),
       "--truth-nodes", str(root / "tree.nodes.csv"), "--truth-segments", str(root / "tree.segments.csv"),
       "--block-size", "200", "--overlap", "20")  # fmt: skip
    for job, role in (("w1", "worker"), ("v1", "verifier"), ("v2", "verifier")):
        ok(f, "orchestrator", "o1", "job", "add", job, "--as", role)
    ok(f, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")
    ok(f, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "95")
    found = ok(f, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"]
    ok(f, "worker", "w1", "claim")

    def pick(channel: str, test: object) -> str | None:
        """The longest candidate of a channel whose point passes a test (None when there is none)."""
        chosen = [c for c in found if c["channel"] == channel and test(np.asarray(c["point"]))]
        return max(chosen, key=lambda c: c["length_um"])["id"] if chosen else None

    worker = {}
    for name, cid in (("A_cut_face", pick("sma", lambda p: abs(p[1] - 40) < 4 and abs(p[2] - 50) < 5 and p[0] > 70)),
                      ("B_joined", pick("sma", lambda p: abs(p[0] - 60) < 4 and abs(p[2] - 50) < 5 and p[1] > 45)),
                      ("H_network", pick("endomucin", lambda p: abs(p[1] - 90) < 5 and abs(p[2] - 100) < 8)),
                      ("F_cut_nerve", pick("sma", lambda p: abs(p[0] - 110) < 4 and abs(p[2] - 95) < 8))):  # fmt: skip
        if cid is None:  # the network drops straight lines along x or y (the grid), so H may give none
            continue
        sid = ok(f, "worker", "w1", "adopt", cid)["segments"][0]["segment"]
        ok(f, "worker", "w1", "accept", sid, "--class", "artery", "--confidence", "low", "--note", name)
        worker[name] = sid
    for name, ends, extra in (("C_hand", ["150,25,80", "150,170,80"], []), ("K_hand_face", ["196,25,60", "196,105,60"], []),
                              ("E_faint", ["105,120,30", "195,120,30"], ["--faint"])):  # fmt: skip
        sid = ok(f, "worker", "w1", "trace", *ends, "--channel", "sma", *extra)["segment"]
        ok(f, "worker", "w1", "accept", sid, "--class", "artery", "--confidence", "low", "--note", name)
        worker[name] = sid
    pending = [c["id"] for c in ok(f, "worker", "w1", "candidates", "--disposition", "pending", "--all")["candidates"]]
    blob_ids = [
        c["id"] for c in found if c.get("along_z") and np.linalg.norm(np.asarray(c["point"][:2]) - [30, 170]) < 6
    ]
    ok(f, "worker", "w1", "dismiss", *pending, "--reason", "not a tube")
    for side in (0, 1):  # A leaves the block at the face
        if vt(f, "worker", "w1", "end", f"{worker['A_cut_face']}:{side}", "--state", "leaves_block")[0] == 0:
            break
    for end in ok(f, "worker", "w1", "summary")["todo"]["open_ends"]:
        close(f, "w1", end)
    ok(f, "worker", "w1", "finish", BLOCK, "--note", "done")
    controls, refusals = {}, {}
    from vessel_trace import store

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(store, "CHAIN_MIN_UM", 40.0)  # as short_chains: a volume of short lines
        patch.setattr(cli, "FALSE_BODY_SHARE", 1.0)
        patch.setattr(cli, "FALSE_OVERLAP_SHARE", 1.0)
        patch.setattr(cli, "reexamined", lambda session, block: [])
        for name, option in (("truth", ["--truth"]), ("shift_K", ["--shift", worker["K_hand_face"]]),
                             ("shift_C", ["--shift", worker["C_hand"]]), ("shift_E", ["--shift", worker["E_faint"]]),
                             *([("blob", ["--blob", blob_ids[0]])] if blob_ids else [])):  # fmt: skip
            code, out = vt(f, "orchestrator", "o1", "control", "add", "--block", BLOCK, *option)
            if code == 0:  # a chain of pieces: the first under the name, the others numbered on
                controls |= {name if k == 0 else f"{name}_{k}": sid for k, sid in enumerate(out["segments"])}
            else:
                refusals[name] = out["error"]
    session = cli.Session(cli.argparse.Namespace(project=str(f), job="o1", role="orchestrator", key="summary"))
    try:
        work = session.block(BLOCK)["work"]
    finally:
        session.close()
    return {"folder": f, "worker": worker, "controls": controls, "refusals": refusals, "work": work}


def test_controls_go_through_the_workers_cut(mixed: dict) -> None:
    """Item 91: every control, of every kind, lies within the work box + 5 um and the nerve margin like every worker's
    line, and is at least 40 um long; a shifted copy of a line near the face is cut there, not left reaching out."""
    from vessel_trace.store import Store
    from vessel_trace.volume import Project

    low, high = mixed["work"]
    with contextlib.closing(Store(mixed["folder"])) as stored:
        lines = {t["id"]: t for t in stored.segments(block=BLOCK, reveal_controls=True) if t["status"] == "accepted"}
    assert set(mixed["controls"]) >= {"truth", "shift_C"}, (mixed["controls"], mixed["refusals"])
    # the copy of K, beside the block face, is cut there and then too short: not planted, rather than reaching out
    assert "is only" in mixed["refusals"].get("shift_K", "is only"), mixed["refusals"]
    worker_notes = {lines[sid]["note"] for sid in mixed["worker"].values() if lines[sid]["channel"] == "sma"}
    for sid in mixed["controls"].values():  # each control's note is one the worker wrote on an sma line
        assert lines[sid]["note"] in worker_notes, (sid, lines[sid]["note"])
    for sid in [*mixed["worker"].values(), *mixed["controls"].values()]:
        points = lines[sid]["points"]
        beyond = float(np.max(np.maximum(low - points, points - high)))
        length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        outside = cli.nerve_distance(Project(mixed["folder"]), points) > cli.NERVE_MARGIN_UM
        assert beyond <= cli.WORK_SLACK_UM + 0.01 and length >= 40.0 and not outside.any(), (sid, beyond, length)
    assert "give a member of a chain" in refused(mixed["folder"], "orchestrator", "o1", "control", "add", "--block", BLOCK,
                                          "--shift", "")  # fmt: skip


def test_verifier_evidence_has_one_cut_width(mixed: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """Item 92: the verifier's evidence of every segment, control or worker's, is cut 120 um across, whatever radius
    was measured on it (a shifted control measured on empty ground can read 30 to 50 um). The worker's radius rule is
    made to bite here (a 20 um floor), so the radii of these lines would give different widths under it."""
    from vessel_trace import geometry
    from vessel_trace.store import Store

    widths, original = [], geometry.cross_sections

    def noted(*args: object, **kwargs: object) -> np.ndarray:
        """geometry.cross_sections, noting the half width asked for."""
        widths.append(kwargs["half_width_um"])
        return original(*args, **kwargs)

    monkeypatch.setattr(geometry, "cross_sections", noted)
    monkeypatch.setattr(cli, "EVIDENCE_CUT_UM", (20.0, 4.0, 300.0))
    everyone = [*mixed["worker"].values(), *mixed["controls"].values()]
    with contextlib.closing(Store(mixed["folder"])) as stored:
        radii = [float(np.median(stored.segments(ids=[sid], reveal_controls=True)[0]["radius_um"])) for sid in everyone]
    assert max(radii) > 2 * min(radii)  # widths would differ under the worker's rule
    for sid in everyone:
        ok(mixed["folder"], "verifier", "v2", "review", "evidence", sid)
    assert widths == [60.0] * len(everyone)


def on_lattice(values: object, step: float = 5.0) -> bool:
    """Whether every number in an answer's 3-vectors lies on the step um lattice.

    Args:
        values: A 3-vector or a list of them.
        step: Lattice step in um.

    Returns:
        True when all do.
    """
    array = np.asarray(values, float)
    return bool(np.all(np.abs(array / step - np.round(array / step)) < 1e-6))


def test_verifier_gets_ends_on_a_5_um_lattice(mixed: dict) -> None:
    """Item 93: the ends in `review list`, and every point a verifier's command echoes from a segment end (the view's
    centre, snap's "from", profile's "from" and "to"), lie on a 5 um lattice: an adopted line's ends sit on the 3 um
    cache grid, a control's do not; the exact ends stay reachable as point references sK:0 and sK:1."""
    folder = mixed["folder"]
    listed = [
        m for c in ok(folder, "verifier", "v2", "review", "list", "--block", BLOCK)["chains"] for m in c["members"]
    ]
    assert listed and all(on_lattice(t["ends"]) for t in listed)
    some = listed[0]["id"]
    assert on_lattice(ok(folder, "verifier", "v2", "view", "--centre", f"{some}:0", "--width", "60")["centre"])
    assert on_lattice(ok(folder, "verifier", "v2", "snap", f"{some}:1", "--channel", "sma")["from"])
    shown = ok(folder, "verifier", "v2", "profile", "sma", f"{some}:0", f"{some}:1")
    assert on_lattice(shown["from"]) and on_lattice(shown["to"])


def test_reveal_names_no_other_segment(mixed: dict, tmp_path: Path) -> None:
    """Item 94: `review reveal` (and the ends of a later `review evidence`) name no other segment: a joined end says
    "joined", an overlap says "another accepted segment"; every id they could name is a worker's (controls are planted
    with closed ends, afterwards), so a verifier revealing as it goes could strike those off."""
    folder = tmp_path / "copy"
    shutil.copytree(mixed["folder"], folder)  # verdicts here do not reach the other tests of the mixed project

    for sid in [*mixed["worker"].values(), *mixed["controls"].values()]:
        verifier_views(folder, "v1", sid)
        ok(folder, "verifier", "v1", "review", "verdict", sid, "--verdict", "confirmed")
    for sid in [*mixed["worker"].values(), *mixed["controls"].values()]:
        for answer in (ok(folder, "verifier", "v1", "review", "reveal", sid),
                       ok(folder, "verifier", "v1", "review", "evidence", sid)):  # fmt: skip
            named = set(cli.re.findall(r"\bs\d+\b", json.dumps(answer))) - {sid}
            assert not named, (sid, named, answer.get("ends"), answer.get("warnings"))


def test_blind_review_of_every_origin(mixed: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Item 96: one control of each kind beside worker segments of each origin (hand trace, faint trace, adopted,
    adopted and cut at the face, adopted and cut at the nerve, joined, closed, leaving the block). For everything the
    verifier role gets before a verdict, the properties reviewer R6 told them apart by hold for all alike: no end beyond
    the work box + 5 um, one cut width, ends on the 5 um lattice, the same evidence answer; and no answer, before or
    after the verdict, names another segment."""
    from vessel_trace import geometry

    folder = tmp_path / "copy"
    shutil.copytree(mixed["folder"], folder)
    widths, original = [], geometry.cross_sections
    monkeypatch.setattr(
        geometry, "cross_sections", lambda *a, **k: widths.append(k["half_width_um"]) or original(*a, **k)
    )
    low, high = mixed["work"]
    everyone = {**mixed["worker"], **mixed["controls"]}
    listed = {
        t["id"]: t
        for c in ok(folder, "verifier", "v1", "review", "list", "--block", BLOCK)["chains"]
        for t in c["members"]
    }
    assert set(listed) == set(everyone.values())
    for name, sid in everyone.items():
        ends = np.asarray(listed[sid]["ends"], float)
        beyond = float(np.max(np.maximum(low - ends, ends - high)))
        assert beyond <= cli.WORK_SLACK_UM + cli.VERIFIER_LATTICE_UM / 2 and on_lattice(ends), (name, ends)
        before = ok(folder, "verifier", "v1", "review", "evidence", sid)
        assert sorted(before) == ["images", "segment"], (name, before)
        assert on_lattice(ok(folder, "verifier", "v1", "view", "--centre", f"{sid}:0", "--width", "60")["centre"])
    assert widths == [cli.VERIFIER_CUT_UM / 2] * len(everyone)
    assert "a blob cannot reach" in mixed["refusals"]["blob"]  # the blob path is no control any more
    revealed = {}
    for sid in everyone.values():
        verifier_views(folder, "v1", sid)
        ok(folder, "verifier", "v1", "review", "verdict", sid, "--verdict", "confirmed")
    for name, sid in everyone.items():
        revealed[name] = ok(folder, "verifier", "v1", "review", "reveal", sid)
        for answer in (revealed[name], ok(folder, "verifier", "v1", "review", "evidence", sid)):
            assert not set(cli.re.findall(r"\bs\d+\b", json.dumps(answer))) - {sid}, (name, answer)
    # after the verdict: the same keys for all, in the answer and in the measures it gives (by construction)
    assert len({tuple(sorted(answer)) for answer in revealed.values()}) == 1, {
        n: sorted(a) for n, a in revealed.items()
    }
    for name, answer in revealed.items():
        assert {"faint", "overlap_share", "length_um", "radius_median_um"} <= set(answer["measures"]), name
    # after the controls are retired, the verifier's own judged segments still answer alike (no error for a control)
    ok(folder, "orchestrator", "o1", "control", "retire", BLOCK)
    for name, sid in everyone.items():
        assert sorted(ok(folder, "verifier", "v1", "review", "reveal", sid)) == sorted(revealed[name]), name
        assert "segment" in ok(folder, "verifier", "v1", "review", "evidence", sid), name


def test_joins_leave_set_and_cut_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The tool joins only open ends that are still the candidate's own ends: (a) the stem B accepted first, its end at
    the T closed by the worker (fades, after a look): accepting the bar A later leaves it closed; (b) a piece P along A
    from x 150 (beyond the work box: cut at the face) whose cut end "meets" B: that end is neither joined nor tried."""
    import types

    import vessel_trace

    def pieces(image: np.ndarray, origin: np.ndarray, spacing: np.ndarray, **options: float) -> list[dict]:
        """The bar A (x 10 to 95), the stem B (from the T up), and P along A from x 150 back to x 20."""
        bar = [[x, 40.0, 50.0] for x in np.arange(10.0, 95.1, 5.0)]
        stem = [[70.0, y, 50.0] for y in np.arange(45.0, 90.1, 5.0)]
        piece = [[x, 40.0, 50.0] for x in np.arange(150.0, 19.9, -5.0)]
        return [{"point": line[len(line) // 2], "ends": [line[0], line[-1]], "line": line, "length_um": 80.0,
                 "along_z": False, "axis": [1.0, 0.0, 0.0], "network": True, "meets": meets}
                for line, meets in ((bar, [[], []]), (stem, [[0], []]), (piece, [[1], []]))]  # fmt: skip

    fake = types.ModuleType("vessel_trace.network")
    fake.network = pieces
    monkeypatch.setitem(sys.modules, "vessel_trace.network", fake)
    monkeypatch.setattr(vessel_trace, "network", fake, raising=False)
    monkeypatch.setattr(sys.modules[__name__], "TUBE_B", (np.array([70.0, 40.0, 50.0]), np.array([70.0, 95.0, 50.0])))
    files = write_project_files(tmp_path)
    folder = tmp_path / "project"
    ok(folder, "orchestrator", "o1", "init", "--image", str(files["image"]), "--regions", str(files["regions"]),
       "--block-size", "100", "--overlap", "10", "--network-channels", "sma")  # fmt: skip
    ok(folder, "orchestrator", "o1", "job", "add", "w1", "--as", "worker")
    ok(folder, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")
    ok(folder, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "95")
    rows = ok(folder, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"]
    bar = next(c["id"] for c in rows if c["channel"] == "sma" and c["ends"][0][0] == 10.0)
    stem = next(c["id"] for c in rows if c["channel"] == "sma" and c["ends"][0][1] == 45.0)
    piece = next(c["id"] for c in rows if c["channel"] == "sma" and c["ends"][0][0] == 150.0)

    ok(folder, "worker", "w1", "claim")
    s_stem = ok(folder, "worker", "w1", "adopt", stem)["segments"][0]["segment"]
    ok(folder, "worker", "w1", "accept", s_stem, "--class", "artery", "--confidence", "low", "--note", "B")
    if vt(folder, "worker", "w1", "end", f"{s_stem}:0", "--state", "closed", "--reason", "fades")[0]:  # refused:
        ok(folder, "worker", "w1", "view", "--centre", f"{s_stem}:0", "--width", "60")  # look, then close again
        ok(folder, "worker", "w1", "end", f"{s_stem}:0", "--state", "closed", "--reason", "fades")
    s_bar = ok(folder, "worker", "w1", "adopt", bar)["segments"][0]["segment"]
    joined = ok(folder, "worker", "w1", "accept", s_bar, "--class", "artery", "--confidence", "low", "--note", "A")
    assert "joined" not in joined and "join_refused" not in joined  # (a) the worker's close stands
    from vessel_trace.store import Store

    with contextlib.closing(Store(folder)) as stored:
        end = next(e for e in stored.ends(BLOCK) if e["id"] == f"{s_stem}:0")
    assert (end["state"], end["reason"]) == ("closed", "fades")
    ok(folder, "worker", "w1", "reject", s_bar, "--note", "make room for P")
    s_piece = ok(folder, "worker", "w1", "adopt", piece, "--full")["segments"][0]
    assert s_piece["cut_at_block_face"][0]["end"] == f"{s_piece['segment']}:0"
    accepted = ok(folder, "worker", "w1", "accept", s_piece["segment"], "--class", "artery", "--confidence", "low",
                  "--note", "P")  # fmt: skip
    assert "joined" not in accepted and "join_refused" not in accepted  # (b) its cut end is not the candidate's end


def test_reveal_waits_for_every_segment_verdict(mixed: dict, tmp_path: Path) -> None:
    """Item 100: `review reveal` (of a segment or a candidate) is refused until this verifier holds a current verdict
    on every accepted segment `review list` gives it for the block, so no reveal can inform a first verdict."""
    folder = tmp_path / "copy"
    shutil.copytree(mixed["folder"], folder)
    listed = [t["id"] for c in ok(folder, "verifier", "v1", "review", "list", "--block", BLOCK)["chains"]
              for t in c["members"]]  # fmt: skip
    first, *rest = listed
    verifier_views(folder, "v1", first)
    ok(folder, "verifier", "v1", "review", "verdict", first, "--verdict", "confirmed")
    message = refused(folder, "verifier", "v1", "review", "reveal", first)
    assert message == (f"judge all {len(listed)} segments of block {BLOCK} first: {len(rest)} are left; `review list "
                       f"--block {BLOCK}` shows them")  # fmt: skip
    for sid in rest:
        ok(folder, "verifier", "v1", "review", "verdict", sid, "--verdict", "rejected", "--reason", "x")
    assert ok(folder, "verifier", "v1", "review", "reveal", first)["target"] == first
    # the control report counts the verdict held at the first reveal; a change after it is listed, never scored
    shifted = next(sid for name, sid in mixed["controls"].items() if name != "truth" and sid in rest)
    # rejected above: a false control rightly rejected
    verifier_views(folder, "v1", shifted)
    ok(folder, "verifier", "v1", "review", "verdict", shifted, "--verdict", "confirmed")  # changed after the reveal
    report = ok(folder, "orchestrator", "o1", "control", "report", "--block", BLOCK)["report"]["v1"]
    false_first = first in [sid for name, sid in mixed["controls"].items() if name != "truth"]  # confirmed above
    assert report["false_confirmed"] == int(false_first) and report["false_rejected"] >= 1  # the change not scored
    assert {"id": shifted, "control": "false", "before": "rejected", "after": "confirmed"} in report[
        "changed_after_reveal"
    ]


def test_evidence_of_a_block_has_one_window(mixed: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """Item 102: the evidence pictures of the segments of one block and channel share one grey window, the block's
    own (as the verifier's views of the block have it), so that a faint line looks faint beside a bright one; the
    caption keeps the numbers."""
    from PIL import ImageDraw

    texts = []
    draw_text = ImageDraw.ImageDraw.text
    monkeypatch.setattr(ImageDraw.ImageDraw, "text", lambda self, xy, text, *a, **k: texts.append(str(text))
                        or draw_text(self, xy, text, *a, **k))  # fmt: skip
    windows = set()
    for sid in [*mixed["worker"].values(), *mixed["controls"].values()]:
        texts.clear()
        ok(mixed["folder"], "verifier", "v2", "review", "evidence", sid)
        header = next(t for t in texts if "| window " in t)
        if "| sma |" in header:
            windows.add(cli.re.search(r"window ([\d.-]+-[\d.]+)", header)[1])
    assert len(windows) == 1, windows


def test_reaccept_keeps_an_end_the_worker_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On the T: B:0 joined to A by the tool at accept; the worker closes it (too_thin); a re-accept of B with a new note
    does not join it again."""
    folder, a, b = tee_project(tmp_path, monkeypatch)
    sa, sb = (r["segment"] for r in ok(folder, "worker", "w1", "adopt", a, b)["segments"])
    ok(folder, "worker", "w1", "accept", sa, "--class", "artery", "--confidence", "high", "--note", "A")
    assert ok(folder, "worker", "w1", "accept", sb, "--class", "artery", "--confidence", "high", "--note", "B")[
        "joined"
    ]
    close(folder, "w1", f"{sb}:0", "too_thin")  # after a look: A goes on from there
    again = ok(folder, "worker", "w1", "accept", sb, "--class", "artery", "--confidence", "medium", "--note", "B again")
    assert "joined" not in again
    from vessel_trace.store import Store

    with contextlib.closing(Store(folder)) as stored:
        end = next(e for e in stored.ends(BLOCK) if e["id"] == f"{sb}:0")
    assert (end["state"], end["reason"]) == ("closed", "too_thin")


def test_joins_when_the_stem_comes_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The T again, the stem B accepted before the bar A (B's candidate meets A's, A's names nothing): nothing is
    joined at B's accept; at A's accept B's open end at the T is joined to A's segment and named in the answer."""
    monkeypatch.setattr(sys.modules[__name__], "TUBE_B", (np.array([70.0, 40.0, 50.0]), np.array([70.0, 95.0, 50.0])))
    files = write_project_files(tmp_path)
    folder = tmp_path / "project"
    ok(folder, "orchestrator", "o1", "init", "--image", str(files["image"]), "--regions", str(files["regions"]),
       "--block-size", "100", "--overlap", "10", "--network-channels", "")  # fmt: skip
    ok(folder, "orchestrator", "o1", "job", "add", "w1", "--as", "worker")
    ok(folder, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")
    ok(folder, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "95")
    found = ok(folder, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"]
    a = next(c for c in found if c["channel"] == "sma" and abs(c["point"][1] - 40) < 3)["id"]
    b = next(c for c in found if c["channel"] == "sma" and abs(c["point"][0] - 70) < 3)["id"]
    ok(folder, "worker", "w1", "claim")
    stem, bar = (row["segment"] for row in ok(folder, "worker", "w1", "adopt", b, a)["segments"])
    first = ok(folder, "worker", "w1", "accept", stem, "--class", "artery", "--confidence", "high", "--note", "B")
    assert "joined" not in first  # the bar is still pending
    second = ok(folder, "worker", "w1", "accept", bar, "--class", "artery", "--confidence", "high", "--note", "A")
    assert [(j["end"], j["other"]) for j in second["joined"]] == [(f"{stem}:0", bar)]
    from vessel_trace.store import Store

    with contextlib.closing(Store(folder)) as stored:
        assert {e["id"]: e["state"] for e in stored.ends(BLOCK)}[f"{stem}:0"] == "joined"
    again = ok(folder, "worker", "w1", "end", f"{stem}:0", "--state", "joined", "--other", bar)
    assert again["note"] == f"{stem}:0 was joined with {bar} already; nothing changed"
    piece = ok(folder, "worker", "w1", "trace", "62,40,50", "90,40,50", "--channel", "sma")["segment"]
    ok(folder, "worker", "w1", "accept", piece, "--class", "artery", "--confidence", "low", "--note", "a piece of A")
    moved = ok(folder, "worker", "w1", "end", f"{stem}:0", "--state", "joined", "--other", piece)  # one call
    assert moved["other"] == piece and "note" not in moved


def test_verdict_evidence_by_id_or_file_name(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`review verdict --evidence` takes view ids, dry runs and evidence pictures of the job, also given as their file
    names or paths in the job's views folder; anything else is refused naming the value and the form wanted."""
    seg = work_block(project)["segment"]
    sample(monkeypatch)
    ok(project, "verifier", "v1", "view", "--block", BLOCK)
    ok(project, "verifier", "v1", "review", "evidence", seg)
    folder = project / "views" / "v1"
    given = f"v1.png,views/v1/v1.png,{folder / 'v1.png'},{seg}_evidence.png,{seg}_evidence"
    verifier_views(project, "v1", seg)
    out = ok(project, "verifier", "v1", "review", "verdict", seg, "--verdict", "confirmed", "--evidence", given)
    from vessel_trace.store import Store

    with contextlib.closing(Store(project)) as stored:
        review = stored.reviews(seg)[-1]
    assert out["id"] == review["id"] and set(review["evidence"]) == {"views/v1/v1.png", f"views/v1/{seg}_evidence.png"}
    for bad in ("picture.png", "views/w1/v1.png", "v9"):
        message = refused(
            project, "verifier", "v1", "review", "verdict", seg, "--verdict", "confirmed", "--evidence", bad
        )
        assert f"{bad!r} is no picture of job v1: give view ids such as v37" in message


def test_evidence_projection_keeps_to_the_line_depth(project: Path) -> None:
    """The evidence projections look only within EVIDENCE_DEPTH_UM of the line's depth: seen from above along tube A
    (z 50), tube B (z 80) where it crosses beside A is left out, while the full maximum shows it bright; A stays."""
    from vessel_trace.volume import Project

    data, origin, spacing = Project(project).read("sma", [0.0, 0.0, 0.0], [200.0, 120.0, 120.0])
    line = np.array([[x, 40.0, 50.0] for x in range(20, 121, 10)], float)
    near = cli.near_projection(data, origin, spacing, line, 2, cli.EVIDENCE_DEPTH_UM)
    full = data.max(axis=0)
    at = lambda x, y: (round((y - origin[1]) / spacing[1]), round((x - origin[0]) / spacing[0]))
    assert full[at(70, 70)] > 0.5 * BRIGHT and near[at(70, 70)] < 2 * BACKGROUND  # B, 30 um above the line: left out
    assert near[at(50, 40)] > 0.5 * BRIGHT  # A itself
    pixels = np.arange(0.0, 200.0, 2.57)  # the data's x and y voxel; z voxels are 6 um
    steep = np.array([[50.0 + 0.3 * t, 100.0, 20.0 + t] for t in np.arange(0.0, 160.0, 4.0)])  # 73 degrees up
    back = np.array(
        [[20.0 + t, 100.0, 40.0] for t in range(0, 121, 5)] + [[140.0 - t, 110.0, 100.0] for t in range(0, 121, 5)]
    )
    for line in (steep, back):  # no step between neighbouring pixels larger than one z voxel: no seams or streaks
        depth = cli.line_depth(line, pixels, pixels, 2)
        assert max(np.abs(np.diff(depth, axis=0)).max(), np.abs(np.diff(depth, axis=1)).max()) <= 6.0


def test_verifier_sees_ends_after_its_verdict(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`review evidence` shows a segment's end states only once this verifier holds a verdict of its own on it (a
    control, planted with closed ends, cannot be told apart before); `review reveal` shows them with how to withdraw a
    repair; a confirmed verdict given again without --repair withdraws it; a later verdict-staling change of an end
    still shows the ends (the second pass)."""
    worked = work_block(project)
    seg = worked["segment"]
    sample(monkeypatch)
    assert "ends" not in ok(project, "verifier", "v1", "review", "evidence", seg)  # not judged yet
    verifier_views(project, "v1", seg)
    ok(project, "verifier", "v1", "review", "verdict", seg, "--verdict", "confirmed", "--repair", "join its end")
    ends = [f"{seg}:0 closed (image_edge)", f"{seg}:1 leaves the block to b1_0_0"]
    assert ok(project, "verifier", "v1", "review", "evidence", seg)["ends"] == ends
    revealed = ok(project, "verifier", "v1", "review", "reveal", seg)
    assert revealed["ends"] == ends and "without --repair" in revealed["next"]
    ok(project, "verifier", "v1", "review", "verdict", seg, "--verdict", "confirmed")  # the repair withdrawn
    from vessel_trace.store import Store

    with contextlib.closing(Store(project)) as stored:
        line = stored.segments(ids=[seg])[0]
    assert line["verified"] and not line["repair"]
    ok(project, "verifier", "v1", "review", "finish", BLOCK, "--note", "x")
    ok(project, "orchestrator", "o1", "blocks", "reopen", BLOCK, "--note", "rework")
    ok(project, "worker", "w2", "claim", BLOCK)
    ok(project, "worker", "w2", "end", f"{seg}:0", "--state", "closed", "--reason", "fades")  # stales the verdict
    ok(project, "worker", "w2", "finish", BLOCK, "--note", "x")
    assert ok(project, "verifier", "v1", "review", "evidence", seg)["ends"][0] == f"{seg}:0 closed (fades)"
    assert "ends" not in ok(project, "verifier", "v2", "review", "evidence", seg)  # another verifier: not judged
    ok(project, "orchestrator", "o1", "review", "void", "v1", "--block", BLOCK, "--reason", "test")
    assert "ends" not in ok(project, "verifier", "v1", "review", "evidence", seg)  # a voided verdict does not count


def test_every_closing_reason_answers_for_itself(tmp_path: Path) -> None:
    """Regions label only y < 20 um. too_thin is checked like fades (refused where the tube goes on, accepted after a
    look); image_edge and leaves_volume only within 10 um of the image's face (refused with the distance, naming
    leaves_nerve for an end outside the labels); leaves_nerve only outside the labelled nerve."""
    files = write_project_files(tmp_path)
    labels = np.full((20, 12, 12), 2, np.uint8)
    labels[:, 2:] = 0  # only y < 20 um is nerve
    np.savez(files["regions"], labels=labels, voxel_size=np.array([10.0, 10.0, 10.0]))
    folder = tmp_path / "project"
    ok(folder, "orchestrator", "o1", "init", "--image", str(files["image"]), "--regions", str(files["regions"]),
       "--block-size", "100", "--overlap", "10", "--network-channels", "")  # fmt: skip
    ok(folder, "orchestrator", "o1", "job", "add", "w1", "--as", "worker")
    ok(folder, "orchestrator", "o1", "blocks", "make", "--labels", "2,3")
    ok(folder, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "97")
    ok(folder, "worker", "w1", "claim")
    b = ok(folder, "worker", "w1", "trace", "70,8,80", "70,60,80", "--channel", "sma", "--no-snap")["segment"]
    a = ok(folder, "worker", "w1", "trace", "4,40,50", "60,40,50", "--channel", "sma")["segment"]
    for seg in (a, b):
        ok(folder, "worker", "w1", "accept", seg, "--class", "artery", "--confidence", "low", "--note", "x")
    # image_edge / leaves_volume: a:0 lies 4 um from the face x = 0; a:1 lies 40 um from the nearest face (y = 0)
    ok(folder, "worker", "w1", "end", f"{a}:0", "--state", "closed", "--reason", "image_edge")
    for reason in ("image_edge", "leaves_volume"):
        message = refused(folder, "worker", "w1", "end", f"{a}:1", "--state", "closed", "--reason", reason)
        assert message.startswith(f"{a}:1 lies 40 um from the image's face: it does not leave the image")
        assert "close it with leaves_nerve" in message  # y 40 is outside the labels (y < 20)
    # leaves_nerve: b:0 (y 8) lies in the labelled nerve, a:1 (y 40) outside it
    assert refused(folder, "worker", "w1", "end", f"{b}:0", "--state", "closed", "--reason", "leaves_nerve").startswith(
        f"{b}:0 lies inside the labelled nerve: it does not leave it"
    )
    # too_thin: tube A goes on beyond a:1, so it is refused until the worker has looked there
    assert "is not closed as too_thin: the tube response goes on" in refused(
        folder, "worker", "w1", "end", f"{a}:1", "--state", "closed", "--reason", "too_thin"
    )
    ok(folder, "worker", "w1", "view", "--centre", f"{a}:1", "--width", "60")
    ok(folder, "worker", "w1", "end", f"{a}:1", "--state", "closed", "--reason", "too_thin")
    ok(folder, "worker", "w1", "end", f"{b}:1", "--state", "closed", "--reason", "leaves_nerve")  # y 60: outside


def test_a_worker_session_stays_in_its_block(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Item 101: the runner fixes the session's block (VT_BLOCK): `claim` of another block is refused, `claim` alone
    takes the session's block, `finish` says the session's work is done; the runner refuses a job without --block that
    holds no block before pi starts."""
    from vessel_trace import worker

    with pytest.raises(ValueError, match="job w1 holds no block: give --block B"):
        worker.run(project, "w1", None, 1.0, "")
    monkeypatch.setenv("VT_BLOCK", BLOCK)
    assert refused(project, "worker", "w1", "claim", "b1_0_0") == f"this session works on block {BLOCK} only"
    assert ok(project, "worker", "w1", "claim")["block"] == BLOCK
    pending = [
        c["id"] for c in ok(project, "worker", "w1", "candidates", "--disposition", "pending", "--all")["candidates"]
    ]
    ok(project, "worker", "w1", "dismiss", *pending, "--reason", "not a tube")
    done = ok(project, "worker", "w1", "finish", BLOCK, "--note", "nothing here")
    assert done["next"] == f"this session's work is done: block {BLOCK} is finished; end the session"
    assert refused(project, "worker", "w1", "claim", "b1_0_0") == f"this session works on block {BLOCK} only"


def test_small_things_of_batch_four(project: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Item 104: `--normal -0.6,0.7,0` without "="; `candidates --counts` and `summary --counts` give numbers only;
    the orchestrator reads a verifier's list and reasons with `review list --as JOB` (read only); the adopt answer
    is one line per segment, every number with --full."""
    seg = work_block(project)["segment"]
    shown = ok(project, "worker", "w2", "view", "--centre", "50,40,50", "--normal", "-0.6,0.7,0", "--width", "40")
    assert np.allclose(
        shown["normal"], np.array([-0.6, 0.7, 0.0]) / np.linalg.norm([-0.6, 0.7, 0.0]), atol=1e-3
    )  # rounded in the answer
    counted = ok(project, "orchestrator", "o1", "candidates", "--block", BLOCK, "--counts")
    assert set(counted) == {"block", "counts", "total", "images"} and counted["counts"]["sma"]["dismissed"] >= 1
    summary = ok(project, "orchestrator", "o1", "summary", "--block", BLOCK, "--counts")
    assert all(isinstance(v, int) for v in summary["todo"].values())
    sample(monkeypatch)
    ok(project, "verifier", "v1", "review", "verdict", seg, "--verdict", "rejected", "--reason", "runs beside the tube")
    read = ok(project, "orchestrator", "o1", "review", "list", "--block", BLOCK, "--as", "v1")
    assert read["reviews"] == [{"target": seg, "verdict": "rejected", "reason": "runs beside the tube", "repair": "",
                                "current": True}]  # fmt: skip
    assert "orchestrator role only" in refused(project, "verifier", "v1", "review", "list", "--block", BLOCK, "--as",
                                               "v1")  # fmt: skip
    assert "no verifier job" in refused(project, "orchestrator", "o1", "review", "list", "--block", BLOCK, "--as", "w1")
    (tmp_path / "tee").mkdir()
    folder, _, b = tee_project(tmp_path / "tee", monkeypatch)
    short = ok(folder, "worker", "w1", "adopt", b)["segments"][0]
    assert set(short) <= {"candidate", "segment", "line", "warnings"} and " um long, radius " in short["line"]
    ok(folder, "worker", "w1", "reject", short["segment"], "--note", "again with every number")
    full = ok(folder, "worker", "w1", "adopt", b, "--full")["segments"][0]
    assert {"measures", "radius_um", "ends", "n_points"} <= set(full)


@pytest.mark.parametrize("way", ["replaced", "withdrawn"])
def test_a_confirmed_vessel_is_not_lost_unseen(project: Path, monkeypatch: pytest.MonkeyPatch, way: str) -> None:
    """Item 105: a segment a review confirmed (with a repair) is rejected in rework only with `--replaced-by sK`, an
    accepted segment on the same place, or with `--withdraw-confirmed`; a withdrawal is counted in the worker's and
    the orchestrator's summary."""
    seg = work_block(project)["segment"]
    a = known_candidates(project)["A"]["id"]
    sample(monkeypatch)
    verifier_views(project, "v1", seg)
    ok(project, "verifier", "v1", "review", "verdict", seg, "--verdict", "confirmed", "--repair", "trace it on")
    ok(project, "verifier", "v1", "review", "finish", BLOCK, "--note", "x")
    ok(project, "orchestrator", "o1", "blocks", "reopen", BLOCK, "--note", f"repair {seg}")
    ok(project, "worker", "w2", "claim", BLOCK)
    message = refused(project, "worker", "w2", "reject", seg, "--note", "cannot retrace")
    assert message.startswith(f"{seg} is confirmed by a review: reject it only with `--replaced-by sK`")
    count = "confirmed by a review, then rejected by the worker"
    if way == "replaced":
        other = ok(project, "worker", "w2", "trace", "70,15,80", "70,90,80", "--channel", "sma")["segment"]  # tube B
        ok(project, "worker", "w2", "accept", other, "--class", "vein", "--confidence", "low", "--note", "B")
        message = refused(project, "worker", "w2", "reject", seg, "--note", "x", "--replaced-by", other)
        assert "does not lie on the place" in message  # B is elsewhere
        again = ok(project, "worker", "w2", "trace", f"{a}:0", A_END, "--channel", "sma")["segment"]
        ok(project, "worker", "w2", "reject", seg, "--note", "retraced", "--replaced-by", again)
        ok(project, "worker", "w2", "accept", again, "--class", "artery", "--confidence", "high", "--note", "A again")
        assert count not in ok(project, "worker", "w2", "summary")["segments"]
    else:
        ok(project, "worker", "w2", "reject", seg, "--note", "a fold of the sheath", "--withdraw-confirmed")
        assert ok(project, "worker", "w2", "summary")["segments"][count] == 1
        assert ok(project, "orchestrator", "o1", "summary", "--block", BLOCK)["segments"][count] == 1


def test_picture_sizes(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Evidence cuts are at least 120 um and 4 median radii across (at most 300 um), the side view of the evidence
    looks along x at a line that runs in y (along y otherwise); look's slab from above holds the candidate's z extent
    plus 20 um and every row of a look picture uses one window."""
    from vessel_trace import geometry

    widths = []
    original = geometry.cross_sections

    def measured(*args: object, **kwargs: object) -> np.ndarray:
        """geometry.cross_sections, noting the half width asked for."""
        widths.append(kwargs["half_width_um"])
        return original(*args, **kwargs)

    monkeypatch.setattr(geometry, "cross_sections", measured)
    ok(project, "worker", "w1", "claim")
    known = known_candidates(project)
    a = known["A"]["id"]
    ok(project, "worker", "w1", "trace", f"{a}:0", A_END, "--channel", "sma", "--dry-run")
    assert widths == [60.0]  # a thin tube: the 120 um minimum
    out = ok(project, "worker", "w1", "look", a, known["blob"]["id"])
    blob_z = np.ptp(np.array([*known["blob"]["ends"], known["blob"]["point"]])[:, 2])
    assert out["candidates"][0]["slab_above_um"] == 40.0  # tube A runs flat: the 40 um minimum
    assert out["candidates"][1]["slab_above_um"] == pytest.approx(round(min(blob_z + 20.0, 150.0) / 5) * 5)
    assert out["candidates"][0]["windows"] == out["candidates"][1]["windows"]  # one window for all rows
    assert out["captions"][2].startswith(f"{known['blob']['id']} from above, 200 um, slab ")
    from PIL import ImageDraw

    from vessel_trace.volume import Project

    texts = []
    draw_text = ImageDraw.ImageDraw.multiline_text
    monkeypatch.setattr(ImageDraw.ImageDraw, "multiline_text", lambda self, xy, text, *a, **k: texts.append(text)
                        or draw_text(self, xy, text, *a, **k))  # fmt: skip
    line = np.array([[60.0, 40.0, 50.0], [75.0, 40.0, 50.0]])  # 15 um along, 300 um across: a narrow plane panel
    cli.evidence(Project(project), "sma", line, np.full(2, 80.0), 0, project / "narrow.png", "narrow")
    assert [t for t in texts if t.startswith("plane")] == [f"plane {k}: 15 um along (start left), 300 um across"
                                                           for k in (1, 2)]  # fmt: skip
    assert any(
        t.startswith("max along y within 15 um of the line: x") for t in texts
    )  # a line along x is seen from the side along y
    texts.clear()
    along_y = np.array([[70.0, 20.0, 80.0], [70.0, 50.0, 80.0], [70.0, 80.0, 80.0]])  # tube B: along y
    cli.evidence(Project(project), "sma", along_y, np.full(3, 5.0), 0, project / "side.png", "side")
    assert any(t.startswith("max along x within 15 um of the line: y") for t in texts) and not any(
        "max along y" in t for t in texts
    )


def test_exports_and_score(project: Path, tmp_path: Path) -> None:
    """Exports take verified segments unless --all-accepted; score compares with the tree inside the work box."""
    seg = work_block(project)["segment"]
    swc = tmp_path / "out.swc"
    assert ok(project, "orchestrator", "o1", "export", "--swc", str(swc))["nodes"] == 0  # nothing verified yet
    out = ok(project, "orchestrator", "o1", "export", "--swc", str(swc), "--all-accepted")
    assert out["trees"] == 1 and out["nodes"] == len(np.loadtxt(swc, comments="#"))
    unverified = ok(project, "orchestrator", "o1", "score", "--block", BLOCK, "--verified")
    assert unverified["traced_length_um"] == 0 and unverified["recall"] == 0.0
    verifier_views(project, "v1", seg)
    ok(project, "verifier", "v1", "review", "verdict", seg, "--verdict", "confirmed")
    verified = ok(project, "orchestrator", "o1", "score", "--block", BLOCK, "--verified")
    tables = ok(project, "orchestrator", "o1", "export", "--tables", str(tmp_path / "n.csv"), str(tmp_path / "s.csv"))
    assert tables["nodes"] == out["nodes"] and tables["segments"] == out["nodes"] - 1
    scored = ok(project, "orchestrator", "o1", "score", "--block", BLOCK)
    # truth inside the work box: tube A from x 0 to 110 (110 um) and tube B (90 um); the trace covers tube A
    # the cell, not the work box: tube A from x 0 to 100 (100 um) and tube B from y 5 to 95 (90 um)
    assert scored["truth_length_um"] == pytest.approx(190.0, abs=1.0)
    assert scored["recall"] == pytest.approx(0.55, abs=0.03) and scored["precision"] > 0.98
    assert verified == scored  # the one accepted segment is verified now
    assert scored["centre_error_um"]["median"] < 2.0 and 0.5 <= scored["radius_ratio"]["median"] <= 1.8
    assert scored["missed"][0]["length_um"] == pytest.approx(90.0, abs=2.0)
    boxed = ok(project, "orchestrator", "o1", "score", "--box", "0,0,0,200,120,120", "--tolerance", "10")
    assert boxed["truth_length_um"] == pytest.approx(290.0, abs=1.0) and boxed["tolerance_um"] == 10.0
    message = refused(project, "orchestrator", "o1", "export", "--swc", str(tmp_path / "missing" / "x.swc"))
    assert message.startswith("FileNotFoundError: ")  # an unexpected exception is reported with its type


def test_point_references_and_errors(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every reference form resolves to the right place; unknown ones list the forms; role and option refusals."""
    known = known_candidates(project)
    ok(project, "worker", "w1", "claim")
    shown = ok(project, "worker", "w1", "view", "--block", BLOCK, "--thickness", "120")
    mark = next(m for m in shown["marks"] if m["label"] == known["B"]["id"])
    hit = ok(project, "worker", "w1", "click", "v1", *[str(v) for v in mark["pixel"]])
    np.testing.assert_allclose(hit["point"], known["B"]["point"][:2] + [80.0], atol=3.0)  # depth of the bright tube
    snapped = ok(project, "worker", "w1", "snap", f"v1:{mark['pixel'][0]},{mark['pixel'][1]}", "--channel", "sma")
    assert abs(snapped["point"][0] - 70.0) < 1.5 and abs(snapped["point"][2] - 80.0) < 1.5
    assert snapped["radius_um"] == pytest.approx(RADIUS, abs=0.8)  # 4.4: the rule reads up to 0.8 um under (pinned)
    assert ok(project, "worker", "w1", "snap", "72,50,79", "--channel", "sma")["moved_um"] == pytest.approx(
        np.hypot(2.0, 1.0), abs=1.0
    )
    b = known["B"]["id"]
    dry = ok(project, "worker", "w1", "trace", b, f"{b}:1", "--channel", "sma", "--dry-run", "--points")
    assert dry["segment"] is None and Path(dry["images"][0]).name == "dry1_evidence.png"
    np.testing.assert_allclose(dry["points"][0], known["B"]["point"], atol=1.5)  # snapped to the axis
    assert abs(dry["points"][0][0] - 70.0) < 0.5 and abs(dry["points"][0][2] - 80.0) < 0.5
    seg = ok(project, "worker", "w1", "trace", f"{b}:0", f"{b}:1", "--channel", "sma")["segment"]
    middle = ok(project, "worker", "w1", "view", "--centre", seg, "--width", "60")["centre"]  # sN: its middle
    halfway = np.mean([p[1] for p in known["B"]["ends"]])  # the middle of its length, between the snapped ends
    assert abs(middle[0] - 70.0) < 1.5 and abs(middle[1] - halfway) < 4.0 and abs(middle[2] - 80.0) < 1.5
    a = known["A"]["id"]
    bridge = ok(project, "worker", "w1", "trace", "30,40,50", "70,40,80", "--channel", "sma")["segment"]  # a gap
    assert "--confidence low" in refused(project, "worker", "w1", "accept", bridge, "--class", "unknown",
                                         "--confidence", "medium", "--note", "x")  # fmt: skip
    low = ok(project, "worker", "w1", "accept", bridge, "--class", "unknown", "--confidence", "low", "--note",
             "faint: the gap warning is the dim middle")  # fmt: skip
    assert low["status"] == "accepted"
    line = ok(project, "worker", "w1", "profile", "sma", f"{seg}:0", f"{seg}:1")
    assert line["min"] > 2 * BACKGROUND and abs(line["from"][0] - 70.0) < 0.5 and abs(line["from"][2] - 80.0) < 0.5
    for bad in ("q5", "1,2", "c999", "s99:1", "v9:1,2", "s1:2"):
        message = refused(project, "worker", "w1", "snap", bad, "--channel", "sma")
        assert any(word in message for word in ("unknown point reference", "no candidate", "no segment", "no view"))
    assert REFERENCE_HINT in refused(project, "worker", "w1", "snap", "q5", "--channel", "sma")
    # snapping widens its search 10, 25, 50 um; far moves are named in a warning; a refusal says where a vessel is
    wide = ok(project, "worker", "w1", "snap", "130,40,72", "--channel", "sma")  # 22 um above the axis of tube A
    assert wide["moved_um"] == pytest.approx(22.0, abs=2.0) and abs(wide["point"][2] - 50.0) < 1.5
    message = refused(project, "worker", "w1", "snap", "130,40,72", "--channel", "sma", "--radius", "10")
    assert "the nearest vessel middle is 22 um away" in message and "trace with --faint" in message
    assert "--no-snap" not in message  # since --faint exists, a refused snap points there
    a = known["A"]["id"]
    far = ok(project, "worker", "w1", "trace", f"{a}:0", "100,40,72", "--channel", "sma", "--dry-run")
    assert "waypoint 2 (100,40,72) was moved 22 um to the middle of the nearest vessel" in " ".join(far["warnings"])
    from vessel_trace import geometry

    def nothing(*args: object, **kwargs: object) -> dict:
        """No ridge anywhere, as in a channel where the tube does not show."""
        raise ValueError("no ridge of the vessel body lies within the radius")

    with monkeypatch.context() as patch:
        patch.setattr(geometry, "snap", nothing)
        message = refused(project, "worker", "w1", "trace", f"{b}:0", f"{b}:1", "--channel", "endomucin")
    assert message.count(f"{b} is a candidate of channel sma; you are tracing in endomucin") == 1  # said once
    assert "outside the cached arrays" in refused(project, "worker", "w1", "trace", f"{b}:0", "190,40,50",
                                                  "--channel", "sma")  # fmt: skip
    assert "orchestrator role" in refused(project, "worker", "w1", "prepare", BLOCK)
    assert "has no view ../../project" in refused(project, "worker", "w1", "click", "../../project", "1", "1")
    assert (
        ok(project, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"][0]["reason"] == ""
    )  # unblinded
    assert (
        ok(project, "orchestrator", "o1", "trace", f"{b}:0", f"{b}:1", "--channel", "sma", "--dry-run")["segment"]
        is None
    )
    assert "worker role" in refused(project, "verifier", "v1", "trace", f"{b}:0", f"{b}:1", "--channel", "sma")
    assert "verifier or orchestrator role" in refused(project, "worker", "w1", "review", "list", "--block", BLOCK)
    assert (
        ok(
            project,
            "verifier",
            "v1",
            "trace",
            end_at(project, b, 0),
            end_at(project, b, 1),
            "--channel",
            "sma",
            "--dry-run",
        )["segment"]
        is None
    )
    assert "no role" in refused(project, "", "w1", "summary")
    assert "unrecognized arguments: --proj" in refused(project, "worker", "w1", "summary", "--proj", "x")
    assert "unknown point reference" in refused(project, "worker", "w1", "view", "--block", BLOCK, "--marks", "some")
    assert "usage:" in refused(project, "worker", "w1", "view", "--thickness", "thick")


REFERENCE_HINT = "use x,y,z in um, cN, cN:0, cN:1"


def test_look_shows_candidates_from_above_and_from_the_side(project: Path) -> None:
    """look: one row per candidate with a panel from above and one from the side, captions naming candidate and
    direction and width, the two panels of a row at the same scale, wider rows for longer candidates, pixels of any
    panel usable as vN:PX,PY; at most 4 known candidates."""
    known = known_candidates(project)
    ok(project, "worker", "w1", "claim")
    ids = [known["A"]["id"], known["B"]["id"], known["blob"]["id"]]
    out = ok(project, "worker", "w1", "look", *ids)
    assert out["view"] == "v1" and [c["id"] for c in out["candidates"]] == ids and len(out["images"]) == 1
    assert out["candidates"][2]["along_z"] and set(out["candidates"][0]) >= {"channel", "length_um", "z_angle_deg"}
    side = json.loads((project / "views" / "w1" / "v1.json").read_text(encoding="utf-8"))
    assert len(side["panels"]) == 6
    # the field grows with the candidate: A is 162 um long (1.4 x 162 = 230 um), B 81 um and the blob get 200 um
    assert [c["field_um"] for c in out["candidates"]] == [230.0, 200.0, 200.0]
    assert [p["caption"] for p in side["panels"]][:4] == [
        f"{ids[0]} from above, 230 um, slab 40 um: x right, y down",
        f"{ids[0]} from the side, 230 um, slab 40 um: x right, z down",
        f"{ids[1]} from above, 200 um, slab 40 um: x right, y down",
        f"{ids[1]} from the side, 200 um, slab 40 um: y right, z down",
    ]  # fmt: skip
    scales = [round(p["pixel_um"], 6) for p in side["panels"]]
    assert scales[0::2] == scales[1::2] and scales[0] > scales[2]  # one scale per row, the wide row coarser
    with Image.open(project / "views" / "w1" / "v1.png") as picture:
        assert picture.height <= 1700 * 3 / 4 + 40  # 3 rows of a picture that holds 4 in about 1700 px
    for panel, candidate in zip(side["panels"][::2], ids, strict=True):  # the mark of each top panel
        x, y = next(m["pixel"] for m in panel["marks"] if m["label"] == candidate)
        hit = ok(project, "worker", "w1", "click", "v1", str(x), str(y))
        assert np.linalg.norm(np.array(hit["point"][:2]) - known_by_id(known, candidate)["point"][:2]) < 1.5
    assert "at most 4 candidates" in refused(project, "worker", "w1", "look", *ids, *ids[:2])
    assert "no candidate c999" in refused(project, "worker", "w1", "look", ids[0], "c999")
    assert ok(project, "verifier", "v1", "look", ids[0])["view"] == "v1"  # every role may look


def known_by_id(known: dict, candidate: str) -> dict:
    """The known candidate with an id.

    Args:
        known: Output of known_candidates.
        candidate: Candidate id.

    Returns:
        The candidate dict.
    """
    return next(c for c in known.values() if c["id"] == candidate)


def test_click_takes_the_middle_of_the_bright_run(project: Path) -> None:
    """A click from above on the tall blob (z 20 to 80) lands at its mid-height, not on its brightest voxel; a ray
    through tube A (z 50) and tube B (z 80) takes the middle of one of them and notes the other; on a made-up
    profile the run with the larger integral wins over a brighter but thinner one."""
    ok(project, "worker", "w1", "claim")
    for centre, thickness in (("30,80,50", "100"), ("70,40,65", "100")):  # the second ray: z 15 to 115
        ok(project, "worker", "w1", "view", "--centre", centre, "--width", "40", "--thickness", thickness)
    hits = []
    for view in ("v1", "v2"):
        tile = json.loads((project / "views" / "w1" / f"{view}.json").read_text(encoding="utf-8"))["tiles"][0]
        px, py = tile["left"] + (tile["width"] - 1) / 2, tile["top"] + (tile["height"] - 1) / 2
        hits.append(ok(project, "worker", "w1", "click", view, str(px), str(py), "--channel", "sma"))
    assert abs(hits[0]["point"][2] - 50.0) < 3.0 and hits[0]["runs"] == 1 and "note" not in hits[0]
    assert hits[1]["runs"] == 2 and "another structure lies at" in hits[1]["note"]
    assert min(abs(hits[1]["point"][2] - 50.0), abs(hits[1]["point"][2] - 80.0)) < 2.0
    offsets = np.arange(0.0, 60.0, 1.0)
    profile = np.where((offsets >= 10) & (offsets <= 30), 10.0, 1.0)  # wide run 10 to 30
    profile[45] = 14.0  # a brighter but one-sample run
    centre, run, runs = cli.bright_runs(profile, offsets)
    assert len(runs) == 2 and 19.0 < centre < 21.0 and 9.0 < run[0] < 10.5 and 29.5 < run[1] < 31.0


def test_view_pixel_lands_in_the_vessel_body(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A view pixel used as a point of snap or trace takes its depth from the body depth map (the brightest voxel
    may lie at the far face of a thick slab, as on the real wide vessel); click keeps its own depth."""
    ok(project, "worker", "w1", "claim")
    ok(project, "worker", "w1", "view", "--centre", "130,40,60", "--width", "60", "--thickness", "100")
    side = json.loads((project / "views" / "w1" / "v1.json").read_text(encoding="utf-8"))
    tile = side["tiles"][0]
    px, py = tile["left"] + (tile["width"] - 1) / 2, tile["top"] + (tile["height"] - 1) / 2  # over tube A at x 130
    monkeypatch.setattr(cli, "ray_depth", lambda *args, **kwargs: {"point": [130.0, 40.0, 109.0], "value": 30.0})
    assert ok(project, "worker", "w1", "click", "v1", str(px), str(py))["point"] == [130.0, 40.0, 109.0]
    hit = ok(project, "worker", "w1", "snap", f"v1:{px},{py}", "--channel", "sma", "--radius", "10")
    assert abs(hit["from"][2] - 50.0) < 4.0 and abs(hit["point"][2] - 50.0) < 1.5  # the middle of tube A, not z 109


FAKE_UV = """
import json, pathlib, subprocess, sys, time
args = sys.argv[1:][6:]  # after: --no-sync --group viewer python -m vessel_trace
here = pathlib.Path(__file__).parent
if args[0] == "images":
    paths = [here / f"p{k}.png" for k in range(int(args[1]))]
    for path in paths:
        path.write_bytes(bytes.fromhex(PNG))
    print(json.dumps({"images": [str(p) for p in paths]}))
elif args[0] == "refuse":
    print(json.dumps({"error": "refused for the test", "images": []}))
    sys.exit(2)
elif args[0] == "sleep":
    beat = here / "heartbeat.txt"  # the grandchild writes the time into it twice a second for as long as it lives
    code = f"import time, pathlib\\nwhile True:\\n    pathlib.Path({str(beat)!r}).write_text(repr(time.time()))\\n    time.sleep(0.5)\\n"
    subprocess.Popen([sys.executable, "-c", code])
    time.sleep(120)
else:
    print(json.dumps({"argv": args, "images": []}))
"""
PNG = (  # a 1 x 1 PNG
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d4944415478da63f8ffff3f0005fe02fea7d6a0b10000000049454e44ae426082"
)
HARNESS = """
const mod = await import(process.argv[2]);
let tool;
const handlers = {};
mod.default({ registerTool: (t) => { tool = t; }, on: (name, handler) => { handlers[name] = handler; } });
if (process.argv[4] === "history") {  // a history of N tool results with two pictures each, through the context handler
  const before = Array.from({ length: Number(process.argv[3]) }, (_, k) => ({ role: "toolResult", content: [
    { type: "text", text: `t${k}` }, { type: "image", data: "x" }, { type: "image", data: "y" }] }));
  const copy = JSON.stringify(before);
  const answer = await handlers.context({ messages: before });
  const after = answer ? answer.messages : before;
  const items = after.flatMap((m) => m.content);
  console.log(JSON.stringify({ changed: Boolean(answer), input_untouched: JSON.stringify(before) === copy,
    messages: after.length, pictures: items.filter((i) => i.type === "image").length,
    forgotten: items.filter((i) => i.type === "text" && i.text.startsWith("[picture no longer")).length,
    first_with_picture: after.findIndex((m) => m.content.some((i) => i.type === "image")) }));
  process.exit(0);
}
try {
  const r = await tool.execute("id", { args: JSON.parse(process.argv[3]) }, undefined);
  console.log(JSON.stringify({ isError: r.isError, items: r.content.map((c) => c.type === "text" ? c.text : c.type) }));
} catch (e) {
  console.log(JSON.stringify({ thrown: String(e.message) }));
}
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_pi_tool(tmp_path: Path) -> None:
    """vt.ts with a fake pi and a fake uv: locked options, at most 4 pictures, a refusal as an error result, the time
    limit killing the whole process tree, a bad VT_TIMEOUT_S ignored."""
    repo, bin_dir = tmp_path / "repo", tmp_path / "bin"
    repo.mkdir()
    bin_dir.mkdir()
    (repo / "run").write_text(FAKE_UV.replace("PNG", repr(PNG)), encoding="utf-8")  # `python run ...` acts as uv
    if sys.platform == "win32":  # the venv's launcher, named uv.exe, runs ./run with the arguments uv got
        venv = Path(sys.executable).parent
        shutil.copy(venv / "python.exe", bin_dir / "uv.exe")
        shutil.copy(venv.parent / "pyvenv.cfg", bin_dir / "pyvenv.cfg")
    else:
        (bin_dir / "uv").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
        (bin_dir / "uv").chmod(0o755)
    (tmp_path / "harness.mjs").write_text(HARNESS, encoding="utf-8")
    env = dict(os.environ, VT_REPO=str(repo), VT_PROJECT="p", VT_JOB="w1", VT_ROLE="worker")
    env["PATH"] = str(bin_dir) + os.pathsep + env["PATH"]

    def call(*args: str, **extra: str) -> dict:
        """Run the tool once through the harness."""
        done = subprocess.run(
            ["node", str(tmp_path / "harness.mjs"), (REPO / "vessel_trace" / "pi" / "vt.ts").as_uri(), json.dumps(args)],
            env=env | extra, capture_output=True, text=True, timeout=120, check=False, cwd=repo,
        )  # fmt: skip
        return json.loads(done.stdout.strip().splitlines()[-1]) | {"stderr": done.stderr}

    assert json.loads(call("echo", "a b", "'q'", "$x;&|")["items"][0])["argv"] == ["echo", "a b", "'q'", "$x;&|"]
    for locked in (("summary", "--job", "w2"), ("summary", "--role=verifier"), ("summary", "--", "--project", "x")):
        assert "cannot be given" in call(*locked)["thrown"]
    six = call("images", "6")
    assert six["items"][1:] == ["image"] * 4 and "2 more pictures" in six["items"][0]
    refused_call = call("refuse")
    assert refused_call["isError"] and "refused for the test" in refused_call["items"][0]
    stopped = call("sleep", VT_TIMEOUT_S="10")
    assert "stopped after 10 s" in stopped["thrown"] and "check `summary`" in stopped["thrown"]
    beat = repo / "heartbeat.txt"
    assert beat.exists(), "the grandchild never started within the time limit; nothing was tested"
    last = beat.read_text()
    time.sleep(3.0)  # six beats of a living grandchild
    assert beat.read_text() == last  # the time limit killed the whole tree: no beat since
    bad = call("echo", VT_TIMEOUT_S="abc")
    assert "argv" in bad["items"][0] and "not a positive number of seconds" in bad["stderr"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_pi_tool_forgets_old_pictures(tmp_path: Path) -> None:
    """The model server refuses a request with more than 67 pictures (a pilot session died on its 68th), so the
    extension's context handler replaces the oldest pictures by a line of text before each model call: nothing below
    55 pictures, then the oldest in groups of 25, never more than 54 left, the newest always kept, pi's own history
    untouched."""
    (tmp_path / "harness.mjs").write_text(HARNESS, encoding="utf-8")
    seen = {}
    for results in (27, 28, 40, 100):
        done = subprocess.run(
            ["node", str(tmp_path / "harness.mjs"), (REPO / "vessel_trace" / "pi" / "vt.ts").as_uri(), str(results),
             "history"],
            capture_output=True, text=True, timeout=120, check=False,
        )  # fmt: skip
        seen[results] = json.loads(done.stdout.strip().splitlines()[-1])
        assert seen[results]["input_untouched"] and seen[results]["messages"] == results, done.stderr
    assert seen[27] | {"changed": False, "pictures": 54, "forgotten": 0} == seen[27]
    assert seen[28] | {"changed": True, "pictures": 31, "forgotten": 25, "first_with_picture": 12} == seen[28]
    assert seen[40] | {"pictures": 30, "forgotten": 50, "first_with_picture": 25} == seen[40]
    assert seen[100] | {"pictures": 50, "forgotten": 150} == seen[100]
    assert all(30 <= one["pictures"] <= 54 for one in seen.values())


def test_commands_as_processes(project: Path) -> None:
    """Two real processes: a summary from the environment variables, and a refusal with exit code 2."""
    env = dict(os.environ, VT_PROJECT=str(project), VT_JOB="w9", VT_ROLE="worker", OMP_NUM_THREADS="2")
    done = subprocess.run(
        [sys.executable, "-m", "vessel_trace", "summary", "--block", BLOCK],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    summary = json.loads(done.stdout)
    assert summary["block"] == BLOCK and summary["candidates"]["pending"] >= 3 and summary["images"] == []
    done = subprocess.run(
        [sys.executable, "-m", "vessel_trace", "accept", "s1", "--class", "vein", "--confidence", "high",
         "--note", "x", "--role", "verifier"],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    assert done.returncode == 2 and json.loads(done.stdout) == {
        "error": "`accept` is for the worker role; this job runs as verifier",
        "images": [],
    }


def verifier_views(folder: Path, job: str, segment: str) -> list[str]:
    """Make a verifier's two views of a segment that a confirmed verdict needs (check_seen): from above and from the
    side across the segment, 40 um thick, without traces.

    Args:
        folder: Project folder.
        job: Verifier job.
        segment: Segment id.

    Returns:
        The two view ids.
    """
    from vessel_trace.store import Store

    with contextlib.closing(Store(folder)) as stored:
        points = stored.segments(ids=[segment], reveal_controls=True)[0]["points"]
    extent = np.ptp(points, axis=0)
    across = np.array([-(points[-1] - points[0])[1], (points[-1] - points[0])[0], 0.0])
    across = across / np.linalg.norm(across) if np.linalg.norm(across) > 1e-6 else np.array([1.0, 0.0, 0.0])
    along = float(np.linalg.norm(extent[:2])) + 40.0
    made = []
    for normal, width, height in (("z", extent[0] + 40.0, extent[1] + 40.0),
                                  (",".join(f"{v:.4f}" for v in across), along, extent[2] + 40.0)):  # fmt: skip
        made.append(ok(folder, "verifier", job, "view", "--centre", segment, "--normal", normal, "--width",
                       f"{min(width, 330.0):.0f}", "--height", f"{min(height, 330.0):.0f}", "--thickness", "40",
                       "--no-traces")["view"])  # fmt: skip
    return made


CHAIN_TUBES = [  # (a, b, radius) of sma tubes in a 300 x 300 x 120 um image, blocks of 200 um, overlap 20 um
    ((10, 20, 30), (210, 150, 30), 5),  # P: a diagonal of 238 um, three network pieces 8 um apart
    ((180, 20, 80), (180, 160, 80), 5),  # Q: two pieces 8 um apart (a fragment and its continuation)
    ((20, 190, 40), (58, 190, 40), 22),  # R: a wide tube in two parts (capsules: the bodies end at x 80 and 105)
    ((127, 190, 40), (175, 190, 40), 22),
    ((20, 190, 95), (160, 190, 95), 22),  # S: a wide tube, two pieces 26 um apart over a bright tube
    ((5, 20, 110), (215, 200, 110), 5),  # T: in the hand-traced tree only (the true control chain)
]


def chain_pieces() -> dict[str, list[list[float]]]:
    """The network pieces of the chain project by name (lines every 5 um or less).

    Returns:
        {name: line}.
    """
    a, b = np.array(CHAIN_TUBES[0][0], float), np.array(CHAIN_TUBES[0][1], float)
    along = (b - a) / np.linalg.norm(b - a)
    on_p = lambda start, stop: [list(a + t * along) for t in np.linspace(start, stop, int((stop - start) // 5) + 2)]
    straight = lambda fixed, axis, start, stop: [
        [*(fixed[:axis]), float(v), *(fixed[axis:])] for v in np.linspace(start, stop, int((stop - start) // 5) + 2)
    ]
    return {
        "P1": on_p(2.0, 76.0), "P2": on_p(84.0, 158.0), "P3": on_p(166.0, 236.0),
        "Q1": straight([180.0, 80.0], 1, 25.0, 100.0), "Q2": straight([180.0, 80.0], 1, 108.0, 155.0),
        "R1": straight([190.0, 40.0], 0, 22.0, 78.0), "R2": straight([190.0, 40.0], 0, 104.0, 175.0),
        "S1": straight([190.0, 95.0], 0, 22.0, 78.0), "S2": straight([190.0, 95.0], 0, 104.0, 158.0),
    }  # fmt: skip


@pytest.fixture(scope="module")
def chained(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """A prepared and claimed block whose sma network pieces lie along tubes P, Q, R and S (chain_pieces), and a
    hand-traced tube T: the chain rule's project.

    Args:
        tmp_path_factory: pytest's factory of folders.

    Returns:
        {"folder", "ids": {piece name: candidate id}}.
    """
    import types

    import vessel_trace

    root = tmp_path_factory.mktemp("chained")
    shape, voxel = (30, 150, 150), np.array([2.0, 2.0, 4.0])
    z, y, x = np.indices(shape)
    points = (np.stack([x, y, z], axis=-1).reshape(-1, 3) + 0.5) * voxel
    value = np.zeros(len(points))
    for a, b, r in CHAIN_TUBES:
        value = np.maximum(value, 180.0 * (segment_distance(points, np.array(a, float), np.array(b, float)) <= r))
    rng = np.random.default_rng(0)
    image = root / "synthetic.ims"
    with h5py.File(image, "w") as file:
        info = file.create_group("DataSetInfo/Image")
        for i in range(3):
            info.attrs[f"ExtMin{i}"] = bytes_array("0.000")
            info.attrs[f"ExtMax{i}"] = bytes_array(f"{shape[2 - i] * voxel[i]:.3f}")
        for channel in range(3):
            signal = value if channel == 0 else np.zeros(len(points))
            volume = BACKGROUND + ndimage.gaussian_filter(signal.reshape(shape), BLUR_UM[::-1] / voxel[::-1])
            volume = np.rint(volume + rng.normal(0, 3, shape)).astype(np.uint16)
            group = file.create_group(f"DataSetInfo/Channel {channel}")
            group.attrs["Color"] = bytes_array("1.000 1.000 1.000")
            group.attrs["ColorRange"] = bytes_array("0 4000")
            for level in range(2):
                if level:
                    volume = bin_level(volume, (True, True, True))
                g = file.create_group(f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel {channel}")
                for axis, size in zip("ZYX", volume.shape, strict=True):
                    g.attrs[f"ImageSize{axis}"] = bytes_array(str(size))
                g.create_dataset("Data", data=volume, chunks=(8, 16, 16))
    np.savez(root / "regions.npz", labels=np.full((30, 30, 12), 3, np.uint8), voxel_size=np.array([10.0] * 3))
    a, b = np.array(CHAIN_TUBES[5][0], float), np.array(CHAIN_TUBES[5][1], float)
    nodes = [a + t * (b - a) for t in np.linspace(0, 1, 11)]
    (root / "tree.nodes.csv").write_text("node_id,x_um,y_um,z_um,radius_um\n" + "".join(
        f"{i + 1},{p[0]},{p[1]},{p[2]},5\n" for i, p in enumerate(nodes)))  # fmt: skip
    (root / "tree.segments.csv").write_text("segment_id,start_node,end_node\n" + "".join(
        f"{i + 1},{i + 1},{i + 2}\n" for i in range(10)))  # fmt: skip
    lines = chain_pieces()

    def pieces(image: np.ndarray, origin: np.ndarray, spacing: np.ndarray, **options: float) -> list[dict]:
        """The pieces of chain_pieces as network candidates."""
        return [{"point": line[len(line) // 2], "ends": [line[0], line[-1]], "line": line, "network": True,
                 "length_um": float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()), "along_z": False,
                 "axis": list((np.array(line[-1]) - line[0]) / np.linalg.norm(np.array(line[-1]) - line[0])),
                 "meets": [[], []], "prominence": 12.0, "low_contrast": False, "width_um": 12.0}
                for line in lines.values()]  # fmt: skip

    fake = types.ModuleType("vessel_trace.network")
    fake.network = pieces
    f = root / "project"
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "vessel_trace.network", fake)
        patch.setattr(vessel_trace, "network", fake, raising=False)
        ok(f, "orchestrator", "o1", "init", "--image", str(image), "--regions", str(root / "regions.npz"),
           "--truth-nodes", str(root / "tree.nodes.csv"), "--truth-segments", str(root / "tree.segments.csv"),
           "--block-size", "200", "--overlap", "20", "--network-channels", "sma")  # fmt: skip
        for job, role in (("w1", "worker"), ("v1", "verifier")):
            ok(f, "orchestrator", "o1", "job", "add", job, "--as", role)
        ok(f, "orchestrator", "o1", "blocks", "make", "--labels", "3")
        ok(f, "orchestrator", "o1", "prepare", BLOCK, "--percentile", "95", "--channels", "sma")
    ok(f, "worker", "w1", "claim", BLOCK)
    found = ok(f, "orchestrator", "o1", "candidates", "--block", BLOCK)["candidates"]
    ids = {}
    for name, line in lines.items():
        match = [c["id"] for c in found if np.allclose(c["ends"][0], line[0], atol=0.06)]
        assert len(match) == 1, (name, line[0], [(c["channel"], c["ends"]) for c in found])
        ids[name] = match[0]
    return {"folder": f, "ids": ids}


def adopt_and_accept(folder: Path, candidate: str, note: str) -> dict:
    """Adopt one candidate and accept its segment (low confidence: a wide tube trips the radius warning).

    Args:
        folder: Project folder.
        candidate: Candidate id.
        note: The note.

    Returns:
        The accept answer, with "segment".
    """
    sid = ok(folder, "worker", "w1", "adopt", candidate)["segments"][0]["segment"]
    return ok(folder, "worker", "w1", "accept", sid, "--class", "artery", "--confidence", "low", "--note", note)


def test_a_fragment_grows_into_a_chain(chained: dict, tmp_path: Path) -> None:
    """Chain rule: an accepted piece answers with its chain and, as a fragment, a `next` that offers the piece ahead;
    adopted pieces whose ends continue each other within 25 um are joined by the tool, end to end, both ways; the
    chain counts from 200 um; `chains` lists the fragments first with their continuations."""
    folder = Path(shutil.copytree(chained["folder"], tmp_path / "copy"))
    ids = chained["ids"]
    first = adopt_and_accept(folder, ids["P1"], "P1")
    p1 = first["segment"]
    assert first["chain"] == {"id": p1, "members": [p1], "length_um": first["chain"]["length_um"], "counts": False,
                              "short_by_um": first["chain"]["short_by_um"]}  # fmt: skip
    assert 60 < first["chain"]["length_um"] < 80 and first["chain"]["short_by_um"] > 120
    assert first["next"].startswith(f"chain {p1} is ") and f"`adopt {ids['P2']}`" in first["next"]
    second = adopt_and_accept(folder, ids["P2"], "P2")
    p2 = second["segment"]
    assert second["joined"] == [
        {"end": f"{p2}:0", "other": p1, "distance_um": second["joined"][0]["distance_um"], "also_joined": f"{p1}:1"}
    ]  # end to end: each end to the other segment
    assert set(second["chain"]["members"]) == {p1, p2} and not second["chain"]["counts"]
    third = adopt_and_accept(folder, ids["P3"], "P3")
    assert third["chain"]["counts"] and len(third["chain"]["members"]) == 3 and "next" not in third
    assert third["chain"]["length_um"] >= 200 and third["chain"]["short_by_um"] == 0
    q1 = adopt_and_accept(folder, ids["Q1"], "Q1")["segment"]
    listed = ok(folder, "worker", "w1", "chains")
    assert (listed["counting"], listed["fragments"]) == (1, 1) and "counting_under_200_um_in_block" not in listed
    assert ok(folder, "orchestrator", "o1", "chains", "--block", BLOCK)["counting_under_200_um_in_block"] == 0
    fragment = listed["chains"][0]  # fragments first
    assert fragment["id"] == q1 and not fragment["counts"]
    assert fragment["open_ends"][f"{q1}:1"][0]["adopt"] == ids["Q2"]  # the piece ahead, 8 um on
    assert all(o.get("adopt") != ids["Q2"] for o in fragment["open_ends"][f"{q1}:0"])  # not behind the other end
    assert "chains:" in ok(folder, "worker", "w1", "summary")["in_short"]


def test_a_join_across_a_gap_needs_the_stain(chained: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A join of ends farther apart than 25 um is refused where the stain does not go on between them (R: a dark gap),
    saying to trace between them, and goes through where it does (S: a bright tube); a reject answers with the chains
    that are left."""
    folder = Path(shutil.copytree(chained["folder"], tmp_path / "copy"))
    ids = chained["ids"]
    answers = [adopt_and_accept(folder, ids[n], n) for n in ("R1", "R2")]
    assert not any("joined" in a for a in answers)  # 26 um apart: the tool joins within 25 um only
    r1, r2 = (a["segment"] for a in answers)
    message = refused(folder, "worker", "w1", "end", f"{r1}:1", "--state", "joined", "--other", r2)
    assert message.startswith(f"{r1}:1 lies ") and "needs the stain to go on between them" in message
    assert f"`trace {r1}:1 " in message and "--channel sma`" in message
    s1, s2 = (adopt_and_accept(folder, ids[n], n)["segment"] for n in ("S1", "S2"))
    cache = cli.Session.cache  # no vessel body anywhere: the tube response alone carries the join over the bright gap
    monkeypatch.setattr(cli.Session, "cache", lambda self, block, channel: (data := cache(self, block, channel))
                        | {"depth": np.zeros_like(data["depth"])})  # fmt: skip
    joined = ok(folder, "worker", "w1", "end", f"{s1}:1", "--state", "joined", "--other", s2)
    assert joined["other"] == s2 and set(joined["chain"]["members"]) == {s1, s2} and "next" in joined
    gone = ok(folder, "worker", "w1", "reject", s2, "--note", "test")
    assert gone["chains"] == [{"id": s1, "members": [s1], "length_um": gone["chains"][0]["length_um"],
                               "counts": False, "short_by_um": gone["chains"][0]["short_by_um"]}]  # fmt: skip


@pytest.fixture(scope="module")
def chain_traced(chained: dict, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """The chain project traced: chain P (counts), fragments Q1 and S1 + S2, every end settled, the block finished;
    then a true control chain (on T) and the shifted copy of chain P planted.

    Args:
        chained: The prepared project.
        tmp_path_factory: pytest's factory of folders.

    Returns:
        {"folder", "worker": {name: segment}, "controls": {"truth": [members], "shift": [members]}}.
    """
    folder = Path(shutil.copytree(chained["folder"], tmp_path_factory.mktemp("traced") / "project"))
    ids, worker = chained["ids"], {}
    for name in ("P1", "P2", "P3", "Q1", "S1", "S2"):
        worker[name] = adopt_and_accept(folder, ids[name], name)["segment"]
    ok(folder, "worker", "w1", "end", f"{worker['S1']}:1", "--state", "joined", "--other", worker["S2"])
    pending = [c["id"] for c in ok(folder, "worker", "w1", "candidates", "--disposition", "pending", "--all")
               ["candidates"]]  # fmt: skip
    ok(folder, "worker", "w1", "dismiss", *pending, "--reason", "not a tube")
    for end in ok(folder, "worker", "w1", "summary")["todo"]["open_ends"]:
        close(folder, "w1", end)
    finished = ok(folder, "worker", "w1", "finish", BLOCK, "--note", "done")
    assert finished["chains"]["counting"] == 1 and finished["chains"]["fragments"] == 2
    controls = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cli, "reexamined", lambda session, block: [])  # the real control_line at the real 200 um
        for name, option in (("truth", ["--truth"]), ("shift", ["--shift", worker["P2"]])):
            out = ok(folder, "orchestrator", "o1", "control", "add", "--block", BLOCK, *option)
            controls[name] = out["segments"]
            controls[f"{name}_pieces_from"] = out["pieces_from"]
    return {"folder": folder, "worker": worker, "controls": controls}


ORIGINAL_CONTROL_LINE = cli.control_line


def painted_control_line(data: dict, points: np.ndarray) -> dict:
    """cli.control_line on arrays with a faint tube painted along the line (radius 5 um), as if a real fainter tube
    lay where a shifted copy lands: the synthetic volume is empty there, and no worker could trace empty ground.

    Args:
        data: Cached arrays.
        points: (n, 3) line in um.

    Returns:
        As cli.control_line.
    """
    from scipy.spatial import cKDTree

    shape = data["image"].shape
    z, y, x = np.indices(shape)
    grid = np.stack([x, y, z], axis=-1).reshape(-1, 3) * data["spacing"] + data["origin"]
    distance = cKDTree(cli.dense(points)).query(grid)[0].reshape(shape)
    near = distance <= 5.0
    painted = data | {
        "image": np.where(near, np.maximum(data["image"], 120.0), data["image"]),
        "depth": np.where(near, np.maximum(data["depth"], 5.0 - distance), data["depth"]),
    }
    return ORIGINAL_CONTROL_LINE(painted, points)


def test_control_chains(chain_traced: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """Controls are chains: the true control is T cut into joined pieces of 60 to 150 um that count together; the
    false control copies the whole chain P with its joins (as many members, about as long); the blob path is refused
    with the reason; a fragment cannot be shifted."""
    from vessel_trace.store import Store

    folder, controls = chain_traced["folder"], chain_traced["controls"]
    with contextlib.closing(Store(folder)) as stored:
        chains = {c["chain"]: c for c in stored.chains(block=BLOCK, reveal_controls=False)}
        lines = {t["id"]: t for t in stored.segments(block=BLOCK, reveal_controls=True)}
    length = lambda sid: float(np.linalg.norm(np.diff(lines[sid]["points"], axis=0), axis=1).sum())
    truth, shift = controls["truth"], controls["shift"]
    assert len(truth) >= 2 and all(lines[sid]["control"] == "true" for sid in truth)
    assert len(shift) >= 2 and all(lines[sid]["control"] == "false" for sid in shift)  # cut anew, as the truth
    gaps = []
    for members in (truth, shift):  # 60 to 150 um (on the line's points: within half a step), the last at least 40
        assert all(55.0 <= length(sid) <= 155.0 for sid in members[:-1]) and length(members[-1]) >= 40.0
        for a, b in itertools.pairwise(members):  # a stretch left out between pieces: 0 to 20 um here, never more
            gap = float(np.linalg.norm(lines[a]["points"][-1] - lines[b]["points"][0]))
            assert gap <= 20.0 + 1e-6, gap
            gaps.append(gap)
    assert max(gaps) > 1.0  # pieces do not meet end to end exactly (review 8: every control join had coincided)
    for members in (truth, shift):
        chain = next(c for c in chains.values() if set(c["members"]) == set(members))
        assert chain["counts"], chain
    worker = chain_traced["worker"]
    monkeypatch.setattr(cli, "MAX_CONTROLS", 2)  # the limit counts control chains, not their segments
    assert "the block has 2 control chains already (at most 2 per block)" in refused(
        folder, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--truth"
    )
    monkeypatch.setattr(cli, "MAX_CONTROLS", 12)
    assert "a blob cannot reach the 200 um" in refused(folder, "orchestrator", "o1", "control", "add", "--block",
                                                        BLOCK, "--blob", "c1")  # fmt: skip
    assert "no member of a worker's chain that counts" in refused(folder, "orchestrator", "o1", "control", "add",
                                                                   "--block", BLOCK, "--shift", worker["Q1"])  # fmt: skip
    # the block has 3 members of the worker's counting chains: too few to draw piece lengths from, 60 to 150 um
    assert controls["truth_pieces_from"].startswith("piece lengths 60 to 150 um (block b0_0_0 holds only 3 members")
    assert "gaps 0 to 20 um (only 2 end-to-end joins there)" in controls["truth_pieces_from"]
    seen_chains = ok(folder, "orchestrator", "o1", "chains", "--block", BLOCK)  # controls counted apart
    assert seen_chains["control_chains"] == 2 and not {m for c in seen_chains["chains"] for m in c["members"]} & (
        set(truth) | set(shift)
    )
    seen_chains = ok(folder, "orchestrator", "o1", "chains", "--block", BLOCK)  # controls counted apart
    assert seen_chains["control_chains"] == 2 and not {m for c in seen_chains["chains"] for m in c["members"]} & (
        set(truth) | set(shift)
    )
    report = ok(folder, "orchestrator", "o1", "control", "report", "--block", BLOCK)
    assert report["listed_worker_chains"] == {
        BLOCK: {"worker_chains": 1, "branching": 0, "counting_under_200_um_in_block": 0}
    }


def test_control_pieces_take_the_workers_lengths(
    chain_traced: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With enough members of the worker's counting chains in the block (here the limit lowered to 3), a control's
    pieces take their lengths from them (drawn with replacement; the last piece the rest, or added to the piece before
    when under 40 um), and every piece is resampled at a trace's step."""
    from vessel_trace.store import Store

    folder = Path(shutil.copytree(chain_traced["folder"], tmp_path / "copy"))
    for name, value in (("PIECE_SOURCE_MIN", 3), ("MAX_CONTROLS", 12), ("FALSE_BODY_SHARE", 1.0),
                        ("FALSE_OVERLAP_SHARE", 1.0), ("control_line", painted_control_line)):  # fmt: skip
        monkeypatch.setattr(cli, name, value)
    out = ok(folder, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--shift", chain_traced["worker"]["P1"])
    assert out["piece_lengths"] == "block"
    assert out["pieces_from"].startswith(
        f"piece lengths from the 3 members of the worker's chains that count in {BLOCK}"
    )
    with contextlib.closing(Store(folder)) as stored:
        lines = {t["id"]: t for t in stored.segments(reveal_controls=True)}
    length = lambda sid: float(np.linalg.norm(np.diff(lines[sid]["points"], axis=0), axis=1).sum())
    pool = [length(chain_traced["worker"][n]) for n in ("P1", "P2", "P3")]
    *drawn, last = out["segments"]
    half = 1.0  # exact lengths along the line, its points resampled
    assert drawn and all(min(abs(length(sid) - p) for p in pool) < half for sid in drawn)
    assert length(last) >= 40.0
    for sid in out["segments"]:
        steps = np.linalg.norm(np.diff(lines[sid]["points"], axis=0), axis=1)
        assert np.ptp(steps) < 0.5 and abs(steps.mean() - cli.TRACE_STEP_UM) < 4.1


def test_the_verifier_judges_chains(chain_traced: dict, tmp_path: Path) -> None:
    """The verifier's list gives the chains that count, controls and the worker's alike (same keys, length in the
    block), never a fragment; its views draw no fragment; `review evidence --chain` shows the longest path and names
    the side branches; `review verdict --chain` judges every member that has no verdict of this job, and a confirmed
    one needs views from above and from the side of each member (the refusal names the members without them)."""
    folder = Path(shutil.copytree(chain_traced["folder"], tmp_path / "copy"))
    worker, controls = chain_traced["worker"], chain_traced["controls"]
    listed = ok(folder, "verifier", "v1", "review", "list", "--block", BLOCK)
    members = {m["id"] for c in listed["chains"] for m in c["members"]}
    assert members == {worker["P1"], worker["P2"], worker["P3"], *controls["truth"], *controls["shift"]}
    assert len({tuple(sorted(c)) for c in listed["chains"]}) == 1  # the same keys for every chain
    assert all(c["chain"] in {m["id"] for m in c["members"]} for c in listed["chains"])  # named by a listed member
    drawn = ok(folder, "verifier", "v1", "view", "--block", BLOCK)["traces"]
    assert worker["Q1"] not in drawn and worker["S1"] not in drawn and worker["P1"] in drawn
    p_chain = next(c["chain"] for c in listed["chains"] if worker["P1"] in {m["id"] for m in c["members"]})
    shown = ok(folder, "verifier", "v1", "review", "evidence", "--chain", worker["P3"])
    assert sorted(shown) == ["chain", "channel", "cut_at_branch", "images", "path", "side_branches"]
    assert shown["chain"] == p_chain and len(shown["path"]) == 3 and shown["side_branches"] == []
    assert shown["path"][1] == worker["P2"]  # in order along the line
    for chain in listed["chains"]:  # every chain answers with the same keys
        assert sorted(ok(folder, "verifier", "v1", "review", "evidence", "--chain", chain["chain"])) == sorted(shown)
    assert "is no member of a chain" in refused(folder, "verifier", "v1", "review", "evidence", "--chain", worker["Q1"])
    message = refused(folder, "verifier", "v1", "review", "verdict", "--chain", p_chain, "--verdict", "confirmed",
                      "--reason", "a tube")  # fmt: skip
    assert message.startswith("a confirmed verdict needs views of your own that hold each segment")
    assert all(worker[n] in message for n in ("P1", "P2", "P3"))
    for command in re.findall(r"`(view [^`]+)`", message):  # the views the refusal names, sized to each member
        ok(folder, "verifier", "v1", *command.split())
    done = ok(folder, "verifier", "v1", "review", "verdict", "--chain", p_chain, "--verdict", "confirmed", "--reason",
              "a tube")  # fmt: skip
    assert set(done["targets"]) == {worker["P1"], worker["P2"], worker["P3"]}
    again = refused(folder, "verifier", "v1", "review", "verdict", "--chain", p_chain, "--verdict", "rejected")
    assert "holds a verdict of yours" in again
    assert "--repair goes with one segment" in refused(folder, "verifier", "v1", "review", "verdict", "--chain",
                                                       controls["truth"][0], "--verdict", "confirmed", "--repair", "x")  # fmt: skip
    left = ok(folder, "verifier", "v1", "review", "list", "--block", BLOCK)["chains"]
    assert p_chain not in {c["chain"] for c in left} and len(left) == 2
    assert "give a segment" in refused(folder, "verifier", "v1", "review", "evidence")


@pytest.mark.parametrize("members", [6, 2])
def test_true_control_pieces_from_the_blocks_counting_members(
    chained: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, members: int
) -> None:
    """A block with 6 members of the worker's counting chains (chains count from 40 um here) gives the true control's
    pieces their lengths: every piece but the last has the length of one of them; with 2 members the control falls back
    to 60 to 150 um and says so ("piece_lengths": "default")."""
    from vessel_trace import store
    from vessel_trace.store import Store

    monkeypatch.setattr(store, "CHAIN_MIN_UM", 40.0)
    folder = Path(shutil.copytree(chained["folder"], tmp_path / "copy"))
    ids, accepted = chained["ids"], []
    for name in ("P1", "P2", "P3", "Q1", "S1", "S2")[:members]:
        accepted.append(adopt_and_accept(folder, ids[name], name)["segment"])
    pending = [c["id"] for c in ok(folder, "worker", "w1", "candidates", "--disposition", "pending", "--all")
               ["candidates"]]  # fmt: skip
    ok(folder, "worker", "w1", "dismiss", *pending, "--reason", "not a tube")
    for end in ok(folder, "worker", "w1", "summary")["todo"]["open_ends"]:
        close(folder, "w1", end)
    ok(folder, "worker", "w1", "finish", BLOCK, "--note", "done")
    with contextlib.closing(Store(folder)) as stored:
        lines = {t["id"]: t for t in stored.segments(reveal_controls=True)}
        assert all(t["counts"] for t in stored.segments(ids=accepted))
    length = lambda sid: float(np.linalg.norm(np.diff(lines[sid]["points"], axis=0), axis=1).sum())
    pool = [length(sid) for sid in accepted]
    out = ok(folder, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--truth")
    with contextlib.closing(Store(folder)) as stored:
        lines = {t["id"]: t for t in stored.segments(reveal_controls=True)}
    *drawn, last = out["segments"]
    if members == 6:
        assert out["piece_lengths"] == "block" and drawn, out
        half = 1.0  # exact lengths along the line, its points resampled
        assert all(min(abs(length(sid) - p) for p in pool) < half for sid in drawn), ([length(s) for s in drawn], pool)
        assert length(last) >= 40.0
    else:
        assert out["piece_lengths"] == "default" and "holds only 2 members" in out["pieces_from"]
        assert all(55.0 <= length(sid) <= 155.0 for sid in drawn)
    for sid in out["segments"]:  # resampled at a trace's step
        steps = np.linalg.norm(np.diff(lines[sid]["points"], axis=0), axis=1)
        assert np.ptp(steps) < 0.5 and abs(steps.mean() - cli.TRACE_STEP_UM) < 4.1


def members_project(
    chained: dict, tmp_path: Path, lines: dict[str, np.ndarray], joins: tuple = ()
) -> tuple[Path, dict]:
    """A copy of the chain project whose block holds the given lines as accepted segments of its worker (stored
    directly: the views rule does not look at the image), ends joined as given, every other end closed, the block
    finished, and a verifier v1.

    Args:
        chained: The prepared chain project.
        tmp_path: The test's folder.
        lines: {name: (n, 3) points}.
        joins: (name, side, other name) per join.

    Returns:
        (project folder, {name: segment id}).
    """
    from vessel_trace.store import Store

    folder = Path(shutil.copytree(chained["folder"], tmp_path / "members"))
    (folder / "proof.png").write_bytes(b"png")
    ids = {}
    with contextlib.closing(Store(folder)) as stored:
        for name, points in lines.items():
            sid = stored.add_segment("w1", BLOCK, "sma", points, np.full(len(points), 5.0), {"length_um": 1.0})
            stored.set_segment("w1", sid, "accepted", "artery", "high", name, ["proof.png"])
            ids[name] = sid
        for name, side, other in joins:
            stored.set_end("w1", f"{ids[name]}:{side}", "joined", "", ids[other])
        for e in stored.ends(BLOCK):
            if e["state"] == "open":
                stored.set_end("w1", e["id"], "closed", "fades")
    pending = [c["id"] for c in ok(folder, "worker", "w1", "candidates", "--disposition", "pending", "--all")
               ["candidates"]]  # fmt: skip
    ok(folder, "worker", "w1", "dismiss", *pending, "--reason", "not a tube")
    ok(folder, "worker", "w1", "finish", BLOCK, "--note", "done")
    return folder, ids


def follow_refusal(folder: Path, *verdict: str) -> int:
    """Ask for a confirmed verdict, make exactly the views the refusal names, and ask again: it must pass.

    Args:
        folder: Project folder.
        *verdict: The target (sK or --chain sK).

    Returns:
        The number of views made.
    """
    asked = ("review", "verdict", *verdict, "--verdict", "confirmed", "--reason", "a tube")
    message = refused(folder, "verifier", "v1", *asked)
    commands = re.findall(r"`(view [^`]+)`", message)
    assert commands, message
    for command in commands:
        ok(folder, "verifier", "v1", *command.split())
    assert "error" not in ok(folder, "verifier", "v1", *asked)
    return len(commands)


def test_following_the_views_refusal_always_passes(chained: dict, tmp_path: Path) -> None:
    """Review 8: a U-shaped member, a steep one (120 um in z), one of 520 um and a chain of three: the refusal of a
    confirmed verdict names views (a cover built with the rule's own holding function), and making exactly those
    views lets the verdict pass."""
    t = np.linspace(0.0, 1.0, 60)
    lines = {
        "U": np.concatenate([np.stack([20 + 160 * t, np.full(60, 30.0), np.full(60, 60.0)], axis=1),
                             np.stack([np.full(30, 182.0), 40 + 100 * t[:30] * 2, np.full(30, 60.0)], axis=1),
                             np.stack([180 - 160 * t, np.full(60, 150.0), np.full(60, 60.0)], axis=1)]),
        "steep": np.stack([100 + 40 * np.cos(6 * t), 100 + 40 * np.sin(6 * t), 2 + 120 * t], axis=1),
        "long": np.stack([20 + 180 * np.abs(np.sin(1.5 * np.pi * t)), 20 + 190 * t, 40 + 20 * np.sin(4 * t)], axis=1),
        "a": np.stack([30 + 80 * t, np.full(60, 205.0), np.full(60, 100.0)], axis=1),
        "b": np.stack([115 + 50 * t, 205 - 60 * t, np.full(60, 100.0)], axis=1),
        "c": np.stack([170 + 30 * t, 140 - 100 * t, np.full(60, 100.0)], axis=1),
    }  # fmt: skip
    lengths = {k: float(np.linalg.norm(np.diff(v, axis=0), axis=1).sum()) for k, v in lines.items()}
    assert lengths["long"] > 500 and np.ptp(lines["steep"][:, 2]) >= 120 and lengths["U"] > 300
    joins = (("a", 1, "b"), ("b", 0, "a"), ("b", 1, "c"), ("c", 0, "b"))
    folder, ids = members_project(chained, tmp_path, lines, joins)
    made = [follow_refusal(folder, ids[name]) for name in ("U", "steep", "long")]
    made.append(follow_refusal(folder, "--chain", ids["a"]))
    assert all(made), made


@pytest.mark.parametrize("loosening", ["tilted", "with traces", "too wide", "too thick", "part of it"])
def test_views_that_do_not_count(chain_traced: dict, tmp_path: Path, loosening: str) -> None:
    """Review 8: views that miss the rule do not count: a view tilted 30 degrees from z is not from above, views
    made with the traces do not stand for one without, a view over 330 um wide or 60 um thick per tile does not
    count, and a view that holds only part of the segment is not enough (90 % of its points)."""
    folder = Path(shutil.copytree(chain_traced["folder"], tmp_path / "copy"))
    sid = chain_traced["worker"]["P2"]
    above = ["--normal", "z", "--width", "150", "--height", "150", "--thickness", "40"]
    side = ["--normal", "-0.545,0.839,0", "--width", "150", "--height", "100", "--thickness", "40", "--no-traces"]
    change = {
        "tilted": ["--normal", "0.5,0,0.866", "--width", "150", "--height", "150", "--thickness", "40", "--no-traces"],
        "with traces": above,
        "too wide": ["--normal", "z", "--width", "400", "--height", "150", "--thickness", "40", "--no-traces"],
        "too thick": ["--normal", "z", "--width", "150", "--height", "150", "--thickness", "80", "--no-traces"],
        "part of it": ["--normal", "z", "--width", "30", "--height", "30", "--thickness", "40", "--no-traces"],
    }[loosening]
    if loosening == "with traces":
        side = side[:-1]  # both made with the traces
    ok(folder, "verifier", "v1", "view", "--centre", sid, *change)
    ok(folder, "verifier", "v1", "view", "--centre", sid, *side)
    message = refused(folder, "verifier", "v1", "review", "verdict", sid, "--verdict", "confirmed", "--reason", "x")
    lacks = {"with traces": "without traces"}.get(loosening, "from above")
    assert f"{sid} lacks a view {lacks}" in message or f"and one {lacks}" in message, message
    ok(folder, "verifier", "v1", "view", "--centre", sid, *above, "--no-traces")  # the view that counts
    ok(folder, "verifier", "v1", "review", "verdict", sid, "--verdict", "confirmed", "--reason", "x")


def test_continuations_and_tool_joins_by_their_rules(
    chained: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 8: continuations offer only pending candidates of the end's stain that lie ahead (by their offset and
    their own direction) and off every accepted line, nearest first, and segments of other chains only; the tool
    joins two ends only when they are opposed, face each other and lie within 25 um."""
    folder = Path(shutil.copytree(chained["folder"], tmp_path / "copy"))
    p1 = adopt_and_accept(folder, chained["ids"]["P1"], "P1")["segment"]
    p2 = adopt_and_accept(folder, chained["ids"]["P2"], "P2")["segment"]  # joined to P1 by the tool, 8 um on
    session = cli.Session(cli.argparse.Namespace(project=str(folder), job="w1", role="worker", key="chains"))
    try:
        line = session.store.segments(ids=[p2])[0]["points"]  # its open end 1 is grown
        end, ahead = cli.outward(line, 1)
        side = np.cross(ahead, [0.0, 0.0, 1.0])
        side /= np.linalg.norm(side)
        make = lambda cid, start, direction, channel="sma": {
            "id": cid, "channel": channel, "point": (start + 20 * direction).tolist(), "disposition": "pending",
            "line": [start.tolist(), (start + 20 * direction).tolist(), (start + 40 * direction).tolist()],
        }  # fmt: skip
        fake = [
            make("c901", end + 12 * ahead, ahead),  # ahead, 12 um on: offered
            make("c902", end + 20 * side, ahead),  # beside the end (offset 90 degrees off): not offered
            make("c903", end + 8 * ahead, -ahead),  # running back: not offered
            make("c904", end + 15 * ahead, ahead, "endomucin"),  # another stain: not offered
            make("c905", end + 30 * ahead, ahead),  # ahead but lying on an accepted line (below): not offered
        ]
        plain = session.store.candidates
        monkeypatch.setattr(session.store, "candidates", lambda block=None, disposition=None: fake
                            if disposition == "pending" else plain(block, disposition))  # fmt: skip
        on_line = session.on_accepted
        monkeypatch.setattr(
            session, "on_accepted", lambda point: np.allclose(point, fake[4]["point"]) or on_line(point)
        )
        chain = cli.chain_of(session, p1)
        offers = cli.continuations(session, chain)[f"{p2}:1"]
        assert [o.get("adopt") for o in offers] == ["c901"], offers
        # the chain's own members are never offered: P1 lies 8 um from P2:0 (taken as open here)
        assert all(
            o.get("join") not in (p1, p2)
            for o in cli.continuations(session, chain | {"open_ends": [f"{p2}:0"]})[f"{p2}:0"]
        )
    finally:
        session.close()
    x = np.array([1.0, 0.0, 0.0])
    assert cli.continues(np.zeros(3), x, np.array([20.0, 0, 0]), -x)  # opposed, facing, 20 um
    assert not cli.continues(np.zeros(3), x, np.array([30.0, 0, 0]), -x)  # 30 um: too far
    assert not cli.continues(np.zeros(3), x, np.array([20.0, 0, 0]), np.array([0.0, 1.0, 0]))  # not opposed
    assert not cli.continues(np.zeros(3), x, np.array([0.0, 20.0, 0]), -x)  # beside, not ahead
    assert not cli.continues(np.zeros(3), x, np.array([5.0, 0, 0]), np.array([0.0, 1.0, 0]))  # 5 um, not opposed


def test_a_refused_control_leaves_no_picture(
    chain_traced: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 8: when the store refuses a control chain (one call, all or none), the evidence pictures drawn for its
    members are removed as well."""
    from vessel_trace import store

    folder = Path(shutil.copytree(chain_traced["folder"], tmp_path / "copy"))
    before = sorted(p.name for p in (folder / "views").rglob("*.png"))

    def refuse(*args: object, **kwargs: object) -> list[str]:
        """Store.add_control_chain refusing."""
        raise ValueError("a join may be at most 25 um away")

    monkeypatch.setattr(store.Store, "add_control_chain", refuse)
    for name, value in (
        ("FALSE_BODY_SHARE", 1.0),
        ("FALSE_OVERLAP_SHARE", 1.0),
        ("control_line", painted_control_line),
    ):
        monkeypatch.setattr(cli, name, value)  # a second copy beside the first one: let it reach the store
    message = refused(folder, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--shift",
                      chain_traced["worker"]["P1"])  # fmt: skip
    assert "a join may be at most" in message
    assert sorted(p.name for p in (folder / "views").rglob("*.png")) == before


def test_chain_path_stops_a_member_at_a_branch(chained: dict, tmp_path: Path) -> None:
    """Review 8: the evidence path through a T (b's end joined to the middle of a) runs along a only up to the join
    and names a under cut_at_branch; the rest of a beyond the join is not drawn."""
    t = np.linspace(0.0, 1.0, 40)
    lines = {
        "c": np.stack([np.full(40, 40.0), 60 * t, np.full(40, 60.0)], axis=1),  # up along y to a's start
        "a": np.stack([40 + 160 * t, np.full(40, 60.0), np.full(40, 60.0)], axis=1),  # 160 um along x
        "b": np.stack([np.full(40, 100.0), 60 + 150 * t, np.full(40, 60.0)], axis=1),  # from a's x 100 up along y
    }
    folder, ids = members_project(chained, tmp_path, lines, (("c", 1, "a"), ("a", 0, "c"), ("b", 0, "a")))
    session = cli.Session(cli.argparse.Namespace(project=str(folder), job="o1", role="orchestrator", key="chains"))
    try:
        path, points, _, trimmed = cli.chain_path(session, cli.chain_of(session, ids["a"]), BLOCK)
    finally:
        session.close()
    assert path == [ids["c"], ids["a"], ids["b"]] and trimmed == [ids["a"]]  # from c's free end, nearer the origin
    on_a = points[np.abs(points[:, 1] - 60.0) < 1.0, 0]  # a drawn from x 40 to its point nearest the join at x 100
    assert on_a.max() <= 106.0, on_a


def test_a_chain_verdict_judges_the_blocks_members_only(chained: dict, tmp_path: Path) -> None:
    """Review 8: `review verdict --chain` judges the chain's members in the block that `review list` gives; a member
    in the neighbour block is left to that block's review."""
    from vessel_trace.store import Store

    t = np.linspace(0.0, 1.0, 40)
    lines = {"a": np.stack([20 + 170 * t, np.full(40, 60.0), np.full(40, 60.0)], axis=1)}
    folder, ids = members_project(chained, tmp_path, lines)
    with contextlib.closing(Store(folder)) as stored:  # a second worker's segment in b1_0_0 joined to a
        stored.register_job("w2", "worker")
        stored.claim_block("w2", "b1_0_0")
        beyond = stored.add_segment("w2", "b1_0_0", "sma", np.stack([195 + 80 * t, np.full(40, 60.0),
                                    np.full(40, 60.0)], axis=1), np.full(40, 5.0), {"length_um": 1.0})  # fmt: skip
        (folder / "proof2.png").write_bytes(b"png")
        stored.set_segment("w2", beyond, "accepted", "artery", "high", "x", ["proof2.png"])
        stored.set_end("w2", f"{beyond}:0", "joined", "", ids["a"])
    assert {m["id"] for c in ok(folder, "verifier", "v1", "review", "list", "--block", BLOCK)["chains"]
            for m in c["members"]} == {ids["a"]}  # fmt: skip
    verifier_views(folder, "v1", ids["a"])
    done = ok(folder, "verifier", "v1", "review", "verdict", "--chain", ids["a"], "--verdict", "confirmed", "--reason",
              "x")  # fmt: skip
    assert done["targets"] == [ids["a"]]


def test_a_line_you_rejected_is_not_offered_again(chained: dict, tmp_path: Path) -> None:
    """Review 8: a candidate whose adopted line this worker rejected (without --dismiss) is not offered as a
    continuation; `next` says to dismiss it or trace by hand."""
    folder = Path(shutil.copytree(chained["folder"], tmp_path / "copy"))
    ids = chained["ids"]
    q1 = adopt_and_accept(folder, ids["Q1"], "Q1")["segment"]
    q2 = ok(folder, "worker", "w1", "adopt", ids["Q2"])["segments"][0]["segment"]
    ok(folder, "worker", "w1", "reject", q2, "--note", "not convinced")
    offers = next(c for c in ok(folder, "worker", "w1", "chains")["chains"] if c["id"] == q1)["open_ends"][f"{q1}:1"]
    assert offers == [{"rejected": ids["Q2"], "gap_um": offers[0]["gap_um"]}]
    closed = refused(folder, "worker", "w1", "end", f"{q1}:1", "--state", "closed", "--reason", "fades")  # goes on
    assert "is not closed as fades" in closed
    ok(folder, "worker", "w1", "view", "--centre", f"{q1}:1", "--width", "60")
    answer = close(folder, "w1", f"{q1}:0")
    assert f"{ids['Q2']}: you rejected its line: dismiss it or trace by hand" in answer["next"]


def test_live_controls_are_absent_for_a_worker(chain_traced: dict, tmp_path: Path) -> None:
    """Review 8: a live control (here the true control on T, whose end lies in the overlap strip of block b1_0_0) does
    not exist for the worker of the neighbour block: not drawn in its views, not a point reference, not in `chains`,
    not an overlap of its trace, and a join to it is refused exactly as one to a missing segment."""
    from vessel_trace.store import Store

    folder = Path(shutil.copytree(chain_traced["folder"], tmp_path / "copy"))
    planted = set(chain_traced["controls"]["truth"]) | set(chain_traced["controls"]["shift"])
    with contextlib.closing(Store(folder)) as stored:
        lines = {t["id"]: t for t in stored.segments(reveal_controls=True) if t["id"] in planted}
    near = max(chain_traced["controls"]["truth"], key=lambda sid: lines[sid]["points"][:, 0].max())
    assert lines[near]["points"][:, 0].max() > 185.0  # in the overlap strip of b1_0_0 (its work box from x 180)
    ok(folder, "orchestrator", "o1", "job", "add", "w2", "--as", "worker")
    ok(folder, "orchestrator", "o1", "prepare", "b1_0_0", "--percentile", "95", "--channels", "sma")
    ok(folder, "worker", "w2", "claim", "b1_0_0")
    at = lambda x: f"{x:.0f},{20 + 180 * (x - 5) / 210:.0f},110"  # on T
    shown = ok(folder, "worker", "w2", "view", "--centre", at(195), "--width", "80")
    assert not set(shown["traces"]) & planted
    assert refused(folder, "worker", "w2", "view", "--centre", near) == refused(
        folder, "worker", "w2", "view", "--centre", "s999999"
    ).replace("s999999", near)
    assert not {m for c in ok(folder, "worker", "w2", "chains")["chains"] for m in c["members"]} & planted
    traced = ok(folder, "worker", "w2", "trace", at(186), at(214), "--channel", "sma")
    assert traced["measures"]["overlap_with"] not in planted and not any("lies on" in w for w in traced["warnings"])
    ok(folder, "worker", "w2", "accept", traced["segment"], "--class", "artery", "--confidence", "low", "--note", "T")
    join = ("end", f"{traced['segment']}:0", "--state", "joined", "--other")
    assert refused(folder, "worker", "w2", *join, near) == refused(folder, "worker", "w2", *join, "s999999").replace(
        "s999999", near
    )


def test_a_true_control_takes_a_stretch_of_a_long_piece(
    chained: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 8: a true control takes at most TRUTH_STRETCH_UM of an uncovered hand-traced piece (here lowered to
    150 um, chains counting from 40 um), the stretch a seeded choice, so a long piece does not fill the block."""
    from vessel_trace import store

    monkeypatch.setattr(store, "CHAIN_MIN_UM", 40.0)
    monkeypatch.setattr(cli, "TRUTH_STRETCH_UM", 150.0)
    folder, _ = members_project(chained, tmp_path, {"a": np.stack([np.linspace(20, 120, 30), np.full(30, 30.0),
                                                                  np.full(30, 30.0)], axis=1)})  # fmt: skip
    out = ok(folder, "orchestrator", "o1", "control", "add", "--block", BLOCK, "--truth")
    assert "150 um of it from" in out["source"] and out["length_um"] <= 150.0, out["source"]


def test_a_cut_is_drawn_again_until_the_pieces_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review 8: the stretches left out between pieces do not count; a draw whose pieces fall short of 200 um is
    drawn again (counting_cut), so a line of 212 um still gives a chain that counts."""
    line = {"points": np.stack([np.linspace(0.0, 212.0, 54), np.zeros(54), np.zeros(54)], axis=1),
            "radius_um": np.full(54, 5.0)}  # fmt: skip
    from vessel_trace import store

    monkeypatch.setattr(store, "CHAIN_MIN_UM", 200.0)  # the real minimum
    pools = ([100.0] * 5, [5.0, 5.0, 5.0, 5.0, 20.0])
    short = lambda cuts: sum(b - a for a, b in cuts) < 200.0
    seed = next(k for k in range(200) if short(cli.cut_pieces(line, np.random.default_rng(k), pools, 25.0)))
    cuts = cli.counting_cut(line, np.random.default_rng(seed), pools, 25.0, False)
    assert not short(cuts) and len(cuts) == 2
