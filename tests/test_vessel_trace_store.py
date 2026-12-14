"""Tests for vessel_trace/store.py (jobs, blocks, candidates, segments, ends, reviews, controls, events, exports) and
vessel_trace/score.py, checked against known geometry on small synthetic records."""

from __future__ import annotations

import itertools
import json
import re
import sqlite3
import subprocess
import sys
import threading
import warnings
from pathlib import Path

import numpy as np
import pytest

from vessel_trace import store as store_module
from vessel_trace.score import _within_reach, clip_pieces, score
from vessel_trace.store import Store

REPO = Path(__file__).resolve().parents[1]
SHIPPED_CHAIN_MIN_UM = store_module.CHAIN_MIN_UM
TREE = REPO / "Harvard_Manual_Optic_decimated_1mfaces" / "netflow_largest_tree"
JOBS = {"orch": "orchestrator", "w1": "worker", "w2": "worker", "w3": "worker", "v1": "verifier", "v2": "verifier"}


def new_store(folder: Path, mask: np.ndarray, size_um: float = 50.0, overlap_um: float = 5.0) -> Store:
    """Open a store in a folder, register the jobs of JOBS and make the blocks of a mask with 10 um voxels.

    Args:
        folder: project folder.
        mask: labels, axes (x, y, z); label 3 makes blocks.
        size_um: block size.
        overlap_um: block overlap.

    Returns:
        The open store.
    """
    (folder / "evidence.png").write_bytes(b"png")
    s = Store(folder)
    for job, role in JOBS.items():
        s.register_job(job, role)
    s.make_blocks("orch", mask, (10.0, 10.0, 10.0), (3,), size_um, overlap_um)
    return s


@pytest.fixture(autouse=True)
def short_chains_count(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let every chain count (CHAIN_MIN_UM 1 um) in the tests of other rules, which use short segments; the tests of
    the chain rule ask for `chain_rule` and get the real 200 um.

    Args:
        monkeypatch: pytest monkeypatch.
    """
    monkeypatch.setattr(store_module, "CHAIN_MIN_UM", 1.0)


@pytest.fixture
def chain_rule(monkeypatch: pytest.MonkeyPatch) -> float:
    """The real chain rule (CHAIN_MIN_UM as shipped) for the tests that are about it.

    Args:
        monkeypatch: pytest monkeypatch.

    Returns:
        The minimum chain length in um.
    """
    monkeypatch.setattr(store_module, "CHAIN_MIN_UM", SHIPPED_CHAIN_MIN_UM)
    return SHIPPED_CHAIN_MIN_UM


@pytest.fixture
def store(tmp_path: Path) -> Store:
    """Store with five blocks of 50 um: four cells x, y in {0, 1} at z = 0 and the single cell (3, 0, 1).

    Args:
        tmp_path: pytest folder.

    Returns:
        The open store (closed after the test).
    """
    mask = np.zeros((20, 10, 10), dtype=np.uint8)
    mask[:10, :, :5] = 3
    mask[10:, :, :] = 1  # a label that is not asked for
    mask[15, 0, 9] = 3  # voxel centre (155, 5, 95) -> cell (3, 0, 1)
    s = new_store(tmp_path, mask)
    yield s
    s.close()


def line(a: tuple, b: tuple, count: int) -> np.ndarray:
    """Points evenly spaced on the straight line a -> b.

    Args:
        a, b: end points (x, y, z).
        count: number of points.

    Returns:
        (count, 3) array.
    """
    return np.linspace(a, b, count)


def hold(s: Store, block: str, job: str = "w1") -> None:
    """Make sure a worker holds the claim of a block.

    Args:
        s: store.
        block: block id.
        job: worker.
    """
    if next(b for b in s.blocks() if b["id"] == block)["status"] != "claimed":
        s.claim_block(job, block)


def accepted(
    s: Store, block: str, points: np.ndarray, radius: float = 4.0, vessel_class: str = "artery", job: str = "w1"
) -> str:
    """Add a segment in a block the worker holds (claiming it when needed) and accept it with the evidence file.

    Args:
        s: store.
        block: block id.
        points: (n, 3) centre line.
        radius: radius at every point.
        vessel_class: class to accept it with.
        job: worker.

    Returns:
        The segment id.
    """
    hold(s, block, job)
    seg = s.add_segment(job, block, "sma", points, np.full(len(points), radius), {"contrast": 3.0})
    s.set_segment(job, seg, "accepted", vessel_class, "high", evidence=["evidence.png"])
    return seg


def close_ends(s: Store, seg: str, job: str = "w1") -> None:
    """Close both ends of a segment as fading.

    Args:
        s: store.
        seg: segment id.
        job: worker holding the ends' block.
    """
    for side in (0, 1):
        s.set_end(job, f"{seg}:{side}", "closed", "fades")


def plant(s: Store, block: str, points: np.ndarray, control: str = "false") -> str:
    """Plant a control in a traced block the way the orchestrator does.

    Args:
        s: store.
        block: traced block id.
        points: (n, 3) centre line.
        control: "true" or "false".

    Returns:
        The segment id.
    """
    radius = np.full(len(points), 4.0)
    return s.add_segment(
        "orch",
        block,
        "sma",
        points,
        radius,
        {"contrast": 3.0},
        control,
        ["evidence.png"],
        "artery",
        "high",
        "clear tube",
    )


def status(s: Store, block: str) -> str:
    """Status of a block.

    Args:
        s: store.
        block: block id.

    Returns:
        The status.
    """
    return next(b for b in s.blocks() if b["id"] == block)["status"]


def events(s: Store) -> list[tuple[str, str]]:
    """(job, action) of every logged event, in order.

    Args:
        s: store.

    Returns:
        List of pairs.
    """
    with sqlite3.connect(s.folder / "traces.sqlite") as db:
        return db.execute("SELECT job, action FROM events ORDER BY n").fetchall()


# jobs, blocks and claims


def test_make_blocks_keeps_cells_with_the_labels(store: Store, tmp_path: Path) -> None:
    """Only lattice cells holding a voxel CENTRE of the asked labels become blocks, with their um corners."""
    blocks = {b["id"]: b for b in store.blocks()}
    assert list(blocks) == ["b0_0_0", "b0_1_0", "b1_0_0", "b1_1_0", "b3_0_1"]
    assert blocks["b3_0_1"]["low"] == [150.0, 0.0, 50.0] and blocks["b3_0_1"]["high"] == [200.0, 50.0, 100.0]
    assert blocks["b0_1_0"]["index"] == [0, 1, 0] and blocks["b0_1_0"]["overlap_um"] == 5.0
    assert {b["status"] for b in blocks.values()} == {"open"}
    with pytest.raises(ValueError, match="blocks already"):
        store.make_blocks("orch", np.ones((2, 2, 2)), (1, 1, 1), (1,), 50.0, 5.0)
    assert store._db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    mask = np.zeros((5, 1, 1), dtype=np.uint8)
    mask[4, 0, 0] = 3  # voxel [40, 50) um: corner in cell 0 of 45 um, centre 45 in cell 1
    (tmp_path / "centre").mkdir()
    other = new_store(tmp_path / "centre", mask, size_um=45.0)
    assert [b["id"] for b in other.blocks()] == ["b1_0_0"]
    other.close()


def test_jobs_have_fixed_roles_and_strict_ids(store: Store) -> None:
    """Job ids follow the pattern, roles never change, and every write is limited to its roles."""
    for bad in ("w1 ", "W1", "", "-w", "w" * 65, "w/1"):
        with pytest.raises(ValueError, match="must match"):
            store.register_job(bad, "worker")
    with pytest.raises(ValueError, match="registered as worker"):
        store.register_job("w1", "verifier")
    with pytest.raises(ValueError, match="role must be one of"):
        store.register_job("x1", "boss")
    count = len(events(store))
    assert store.register_job("w1", "worker") == {"job": "w1", "role": "worker"} and len(events(store)) == count
    assert store.jobs()["v1"] == "verifier"
    with pytest.raises(ValueError, match="'w9' is not registered"):
        store.claim_block("w9")
    with pytest.raises(ValueError, match="job v1 has the role verifier; claim_block is for: worker"):
        store.claim_block("v1")
    with pytest.raises(ValueError, match="job orch has the role orchestrator; claim_block is for: worker"):
        store.claim_block("orch")
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    for job in ("w1", "w2", "orch"):  # the worker that made it, another worker and the orchestrator
        with pytest.raises(ValueError, match=f"job {job} has the role .*add_review is for: verifier"):
            store.add_review(job, seg, "confirmed")
    with pytest.raises(ValueError, match="add_candidates is for: orchestrator"):
        store.add_candidates("w1", "b0_1_0", "sma", [{"point": [1, 60, 1]}])
    with pytest.raises(ValueError, match="export_swc is for: orchestrator"):
        store.export_swc("v1", store.folder / "x.swc")
    with pytest.raises(ValueError, match="add_segments is for: orchestrator"):
        plant_args = (line((5, 30, 5), (45, 30, 5), 2), np.ones(2), {}, "true", ["evidence.png"], "vein", "low", "n")
        store.add_segment("w1", "b0_0_0", "sma", *plant_args)


def test_claims_are_atomic_across_connections(tmp_path: Path) -> None:
    """Eight workers claiming at once through their own connections get every block exactly once."""
    s = new_store(tmp_path, np.full((40, 40, 10), 3, dtype=np.uint8), overlap_um=0.0)
    count = len(s.blocks())
    assert count == 8 * 8 * 2
    claimed: list[str] = []
    for i in range(8):
        s.register_job(f"job{i}", "worker")

    def worker(job: str) -> None:
        """Claim blocks until none is open."""
        own = Store(tmp_path)
        while (block := own.claim_block(job)) is not None:
            claimed.append(block["id"])
        own.close()

    threads = [threading.Thread(target=worker, args=(f"job{i}",)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(claimed) == sorted(b["id"] for b in s.blocks()) and len(claimed) == count
    assert len(s.blocks("claimed")) == count and s.claim_block("w1") is None
    s.close()


def test_worker_decisions_need_the_claim_of_the_block(store: Store) -> None:
    """Segments, candidates and ends are decided only by the worker holding their block; joins reach any block."""
    (cand,) = store.add_candidates("orch", "b0_0_0", "sma", [{"point": [5, 5, 5]}])
    with pytest.raises(ValueError, match="block b0_0_0 is open; job w1 must claim it first"):
        store.add_segment("w1", "b0_0_0", "sma", line((5, 5, 5), (45, 5, 5), 3), np.ones(3), {})
    with pytest.raises(ValueError, match="must claim it first"):
        store.dispose_candidate("w1", cand, "dismissed", "blob")
    store.claim_block("w1", "b0_0_0")
    seg = store.add_segment("w1", "b0_0_0", "sma", line((5, 5, 5), (45, 5, 5), 3), np.ones(3), {})
    for call in (
        lambda: store.set_segment("w2", seg, "accepted", "vein", "low", evidence=["evidence.png"]),
        lambda: store.dispose_candidate("w2", cand, "dismissed", "blob"),
        lambda: store.add_segment("w2", "b0_0_0", "sma", line((5, 9, 5), (45, 9, 5), 3), np.ones(3), {}),
    ):
        with pytest.raises(ValueError, match="block b0_0_0 is claimed by job w1; job w2 must claim it first"):
            call()
    store.set_segment("w1", seg, "accepted", "vein", "low", evidence=["evidence.png"])
    with pytest.raises(ValueError, match="job w2 must claim it first"):
        store.set_end("w2", f"{seg}:1", "closed", "fades")
    with pytest.raises(ValueError, match="claimed by job w1"):
        store.claim_block("w2", "b0_0_0")
    other = accepted(store, "b1_0_0", line((60, 5, 5), (90, 5, 5), 2), job="w2")
    out = store.set_end("w2", f"{other}:0", "joined", other=seg)  # the host lies in a block held by w1
    assert out["state"] == "joined" and out["join_point"] == [45.0, 5.0, 5.0]
    with pytest.raises(ValueError, match="claimed by job w1; only it or the orchestrator releases it"):
        store.release_block("w2", "b0_0_0")
    with pytest.raises(ValueError, match="block b0_0_0 is claimed; candidates are added to open blocks only"):
        store.add_candidates("orch", "b0_0_0", "endomucin", [{"point": [5, 5, 5]}])
    assert store.release_block("orch", "b0_0_0")["status"] == "open"  # work is left


def test_block_life_cycle_and_finish_checklist(store: Store) -> None:
    """finish_block refuses while work is left or for another job; review_block needs a traced block without work
    left whose accepted segments all have a current review; rework is traced again on finish."""
    block = store.claim_block("w1", "b0_0_0")
    assert block["status"] == "claimed" and block["job"] == "w1"
    (cand,) = store.add_candidates("orch", "b0_1_0", "sma", [{"point": [10, 60, 10], "length_um": 50.0}])
    seg = store.add_segment("w1", "b0_0_0", "sma", line((5, 5, 5), (45, 5, 5), 5), np.full(5, 3.0), {})
    with pytest.raises(ValueError, match="job w2 must claim it first"):
        store.finish_block("w2", "b0_0_0", "done")
    with pytest.raises(ValueError, match=f"1 proposed_segments \\({seg}\\)$"):
        store.finish_block("w1", "b0_0_0", "done")
    store.set_segment("w1", seg, "accepted", "vein", "medium", evidence=["evidence.png"])
    with pytest.raises(ValueError, match=f"2 open_ends \\({seg}:0, {seg}:1\\)"):
        store.finish_block("w1", "b0_0_0", "done")
    with pytest.raises(ValueError, match="only traced blocks"):
        store.review_block("v1", "b0_0_0", "early")
    close_ends(store, seg)
    summary = store.finish_block("w1", "b0_0_0", "one vein")
    assert summary["accepted_length_um"] == {"vein": 40.0} and summary["ends"]["closed"] == 2
    assert status(store, "b0_0_0") == "traced"
    assert store.claim_block("w3")["id"] == "b0_1_0"  # the next open one; traced blocks are skipped
    with pytest.raises(ValueError, match=f"1 accepted segments without a review: {seg}$"):
        store.review_block("v1", "b0_0_0", "too early")
    store.add_review("v1", seg, "confirmed")
    summary = store.review_block("v1", "b0_0_0", "all confirmed")
    assert summary["reviews"] == {
        "confirmed": 1,
        "rejected": 0,
        "uncertain": 0,
        "unreviewed": 0,
        "verified": 1,
        "exported": 1,
    }
    assert status(store, "b0_0_0") == "reviewed"
    store.reopen_block("orch", "b0_0_0", "recheck")
    store.claim_block("w2", "b0_0_0")
    assert store.release_block("w2", "b0_0_0")["status"] == "open"  # release always gives open
    store.claim_block("w2", "b0_0_0")
    store.finish_block("w2", "b0_0_0", "rework")
    assert status(store, "b0_0_0") == "traced"
    with pytest.raises(ValueError, match=f"1 pending_candidates \\({cand}\\)$"):
        store.finish_block("w3", "b0_1_0", "x")
    store.dispose_candidate("w3", cand, "dismissed", "blob")
    store.finish_block("w3", "b0_1_0", "nothing")
    assert status(store, "b0_1_0") == "traced"
    store._db.execute("UPDATE candidates SET disposition = 'pending' WHERE id = ?", (cand,))  # no API path does this
    with pytest.raises(ValueError, match="block b0_1_0 has work left"):
        store.review_block("v1", "b0_1_0", "guard")


def test_rework_starts_with_the_orchestrator_reopening_the_block(store: Store) -> None:
    """Only open blocks are claimed; the orchestrator reopens a traced or reviewed block, its current reviews stay,
    and after the worker's rework the verifier has to look only at the changed segments."""
    keep = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    change = accepted(store, "b0_0_0", line((5, 20, 5), (45, 20, 5), 3))
    for seg in (keep, change):
        close_ends(store, seg)
    store.finish_block("w1", "b0_0_0", "two arteries")
    with pytest.raises(ValueError, match=r"block b0_0_0 is traced; the orchestrator reopens it for rework with "
                                         r"`blocks reopen b0_0_0`"):  # fmt: skip
        store.claim_block("w1", "b0_0_0")
    with pytest.raises(ValueError, match="reopen_block is for: orchestrator"):
        store.reopen_block("w1", "b0_0_0", "please")
    with pytest.raises(ValueError, match="needs a note"):
        store.reopen_block("orch", "b0_0_0", " ")
    with pytest.raises(ValueError, match="block b0_1_0 is open already"):
        store.reopen_block("orch", "b0_1_0", "x")
    store.add_review("v1", keep, "confirmed")
    store.add_review("v1", change, "rejected", "a fold, not a tube")
    store.review_block("v1", "b0_0_0", "one rejection")  # a rejection is a review: the block is reviewed
    assert status(store, "b0_0_0") == "reviewed"
    with pytest.raises(ValueError, match="block b0_0_0 is reviewed; the orchestrator reopens it"):
        store.claim_block("w1", "b0_0_0")
    assert store.claim_block("w1")["id"] == "b0_1_0"  # the next open block, not the reviewed one
    out = store.reopen_block("orch", "b0_0_0", "rework the rejected segment")
    assert out["status"] == "open" and ("orch", "reopen_block") in events(store)
    assert store.segments(ids=[keep])[0]["verified"] is True  # reviews stay current
    with pytest.raises(ValueError, match="block b0_1_0 is claimed by job w1; use release_block"):
        store.reopen_block("orch", "b0_1_0", "x")
    store.claim_block("w1", "b0_0_0")
    store.set_segment("w1", change, "accepted", confidence="low", note="a faint tube after all")  # new decision
    store.finish_block("w1", "b0_0_0", "rework")
    assert status(store, "b0_0_0") == "traced"
    with pytest.raises(ValueError, match=f"1 accepted segments without a review: {change}$"):
        store.review_block("v1", "b0_0_0", "x")  # only the changed segment is left to review
    store.add_review("v1", change, "confirmed")
    store.review_block("v1", "b0_0_0", "fine")
    assert [s["verified"] for s in store.segments(block="b0_0_0")] == [True, True]


def test_block_status_after_the_automatic_steps(store: Store) -> None:
    """void_reviews takes reviewed back to traced; while a block holds live controls, work handed in by neighbours
    (an end, a freed candidate) neither changes its status nor stops its review, and the block opens only when the
    controls are retired; a worker's refusal never mentions controls."""
    (cand,) = store.add_candidates("orch", "b0_0_0", "sma", [{"point": [45, 5, 5]}])
    neighbour = accepted(store, "b1_0_0", line((60, 5, 5), (90, 5, 5), 3), job="w2")
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    store.dispose_candidate("w1", cand, "accepted", segment=neighbour)
    close_ends(store, seg)
    store.finish_block("w1", "b0_0_0", "x")
    control = plant(store, "b0_0_0", line((5, 30, 5), (45, 30, 5), 3), "false")
    for target in (seg, control):
        store.add_review("v1", target, "confirmed")
    store.review_block("v1", "b0_0_0", "ok")
    store.void_reviews("orch", "v1", "b0_0_0", "missed the control")
    assert status(store, "b0_0_0") == "traced"
    hand = accepted(store, "b1_0_0", line((80, 25, 20), (45, 25, 20), 3), job="w2")  # ends in b0_0_0's cell
    out = store.set_end("w2", f"{hand}:1", "leaves_block")
    assert out["handed_to"] == "b0_0_0" and "reopened_blocks" not in out and status(store, "b0_0_0") == "traced"
    out = store.set_segment("w2", neighbour, "rejected", note="a fold")
    assert out["pending_candidates"] == [cand] and "reopened_blocks" not in out
    assert store.summary("b0_0_0")["todo"]["open_ends"] == [f"{hand}:1"]
    for target in (seg, control):
        store.add_review("v2", target, "confirmed")
    store.review_block("v2", "b0_0_0", "ok")  # the handed-in work waits
    assert status(store, "b0_0_0") == "reviewed"
    with pytest.raises(ValueError, match="block b0_0_0 is reviewed; the orchestrator reopens it") as refused:
        store.claim_block("w1", "b0_0_0")
    assert "control" not in str(refused.value) and "review test" not in str(refused.value)
    with pytest.raises(ValueError, match="block b0_0_0 holds live controls; retire the block's controls first"):
        store.reopen_block("orch", "b0_0_0", "rework")
    out = store.retire_controls("orch", "b0_0_0")
    assert out["reopened_blocks"] == ["b0_0_0"] and status(store, "b0_0_0") == "open"
    assert store.retire_controls("orch", "b0_0_0")["retired"] == []  # nothing live is left to retire
    store.claim_block("w1", "b0_0_0")
    assert store.summary("b0_0_0")["todo"]["pending_candidates"] == [cand]


def test_retiring_controls_without_waiting_work_keeps_the_status(store: Store) -> None:
    """A block whose controls are retired keeps its status when no work waits in it."""
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    close_ends(store, seg)
    store.finish_block("w1", "b0_0_0", "x")
    plant(store, "b0_0_0", line((5, 30, 5), (45, 30, 5), 3), "true")
    assert store.retire_controls("orch", "b0_0_0")["reopened_blocks"] == [] and status(store, "b0_0_0") == "traced"


def test_accepting_again_and_leaving_accepted(store: Store) -> None:
    """Accepting an accepted segment again with only new evidence keeps the joins, the reviews and the other block's
    status, a new note makes the reviews stale (a new decision) but keeps the joins; back to proposed opens the
    joined ends but keeps the candidates; rejecting needs a new note."""
    host = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    (cand,) = store.add_candidates("orch", "b1_0_0", "sma", [{"point": [60, 20, 5]}])
    branch = accepted(store, "b1_0_0", line((60, 20, 5), (45, 8, 5), 3), job="w2")
    store.dispose_candidate("w2", cand, "accepted", segment=host)
    store.set_end("w2", f"{branch}:1", "joined", other=host)
    store.set_end("w2", f"{branch}:0", "closed", "fades")
    store.finish_block("w2", "b1_0_0", "x")
    store.add_review("v1", host, "confirmed")
    (store.folder / "more.png").write_bytes(b"png")
    out = store.set_segment("w1", host, "accepted", evidence=["more.png"])
    assert out["reopened_ends"] == [] and "reopened_blocks" not in out and out["verified"] is True
    out = store.set_segment("w1", host, "accepted", note="a clear artery")
    assert out["reopened_ends"] == [] and out["review"] is None and out["verified"] is False  # a new decision
    store.add_review("v1", host, "uncertain", "faint")
    assert store.set_segment("w1", host, "accepted", note="a clear artery")["review"] == "uncertain"  # same note
    assert status(store, "b1_0_0") == "traced"
    assert {e["id"] for e in store.ends(state="joined")} == {f"{host}:1", f"{branch}:1"}  # joined end to end
    with pytest.raises(ValueError, match="needs a new note"):
        store.set_segment("w1", host, "rejected")  # the accept note does not count
    out = store.set_segment("w1", host, "proposed")
    assert out["reopened_ends"] == [f"{branch}:1"] and out["pending_candidates"] == [cand]
    assert out["reopened_blocks"] == ["b1_0_0"] and store.candidates("b1_0_0")[0]["disposition"] == "pending"
    out = store.set_segment("w1", host, "rejected", note="a fold")
    assert out["pending_candidates"] == [] and out["reopened_ends"] == []


def test_withdraw_reopens_only_blocks_of_accepted_segments(store: Store) -> None:
    """A rejected segment's end that still points at a host does not reopen its block when the host goes."""
    host = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    gone = accepted(store, "b1_0_0", line((60, 20, 5), (45, 8, 5), 3), job="w2")
    store.set_end("w2", f"{gone}:1", "joined", other=host)
    store.set_segment("w2", gone, "rejected", note="a fold")
    store.finish_block("w2", "b1_0_0", "x")
    out = store.set_segment("w1", host, "rejected", note="not a vessel")
    assert (
        out["reopened_ends"] == [f"{gone}:1"] and "reopened_blocks" not in out and status(store, "b1_0_0") == "traced"
    )


def test_control_report_counts_the_verdict_held_at_the_first_reveal(store: Store) -> None:
    """Before its first reveal in a block a verifier may change its mind (the latest verdict before the reveal
    counts); after it, changes are listed apart and never count; a verifier never revealed there is counted by its
    latest verdict; a control first judged after the reveal counts as seen without a verdict."""
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    close_ends(store, seg)
    store.finish_block("w1", "b0_0_0", "x")
    true = plant(store, "b0_0_0", line((5, 30, 5), (45, 30, 5), 3), "true")
    false = plant(store, "b0_0_0", line((5, 45, 5), (45, 45, 5), 3), "false")
    with pytest.raises(ValueError, match="record_reveal is for: verifier"):
        store.record_reveal("w1", seg)
    with pytest.raises(ValueError, match="no segment 's0'"):
        store.record_reveal("v1", "s0")
    store.add_review("v1", true, "uncertain", "faint")
    store.add_review("v1", true, "confirmed")  # before the reveal: this one counts
    store.record_reveal("v1", seg)
    store.add_review("v1", false, "rejected", "no tube")  # first judged after the reveal
    store.add_review("v1", true, "rejected", "on second thought")
    store.record_reveal("v1", false)  # a later reveal does not move the moment
    v1 = store.control_report()["v1"]
    assert (v1["by_segment"]["true_confirmed"], v1["by_segment"]["false_seen"], v1["by_segment"]["false_rejected"]) == (
        1,
        1,
        0,
    )
    assert v1["by_segment"]["misses"] == [{"id": false, "control": "false", "verdict": None}]
    assert (v1["true_confirmed"], v1["false_uncertain"]) == (1, 1)  # a chain without a verdict is uncertain
    assert v1["misses"] == [{"chain": false, "control": "false", "verdict": "uncertain"}]
    assert sorted(v1["changed_after_reveal"], key=lambda c: c["id"]) == sorted(
        [
            {"id": true, "control": "true", "before": "confirmed", "after": "rejected"},
            {"id": false, "control": "false", "before": None, "after": "rejected"},
        ],
        key=lambda c: c["id"],
    )
    store.add_review("v2", false, "rejected", "no tube")
    store.add_review("v2", false, "confirmed")  # never revealed: the latest verdict counts
    assert store.control_report()["v2"]["false_confirmed"] == 1
    with sqlite3.connect(store.folder / "traces.sqlite") as db:
        assert db.execute("SELECT job, target, block FROM reveals ORDER BY n").fetchall() == [
            ("v1", seg, "b0_0_0"),
            ("v1", false, "b0_0_0"),
        ]
    store.retire_controls("orch", "b0_0_0")
    store.record_reveal("v2", true)  # a retired control the verifier judged can still be revealed
    with sqlite3.connect(store.folder / "traces.sqlite") as db:
        assert db.execute("SELECT job, target, block FROM reveals ORDER BY n DESC LIMIT 1").fetchone() == (
            "v2",
            true,
            "b0_0_0",
        )
    store._db.execute("DROP TABLE reveals")  # a store made before reveals were recorded
    store.close()
    again = Store(store.folder)
    assert again.control_report()["v1"]["true_confirmed"] == 0  # no reveal known: the latest verdicts count
    again.close()


def test_reviews_of_controls_are_hidden_unless_revealed(store: Store) -> None:
    """reviews() leaves out the reviews of live and retired controls; control_report still counts them."""
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    close_ends(store, seg)
    store.finish_block("w1", "b0_0_0", "x")
    control = plant(store, "b0_0_0", line((5, 30, 5), (45, 30, 5), 3), "false")
    assert store.add_review("v1", control, "rejected", "no tube")["target"] == control
    store.add_review("v1", seg, "confirmed")
    assert [r["target"] for r in store.reviews(block="b0_0_0")] == [seg]
    assert [r["target"] for r in store.reviews(block="b0_0_0", reveal_controls=True)] == [control, seg]
    assert store.reviews(control) == []
    store.retire_controls("orch", "b0_0_0")
    assert [r["target"] for r in store.reviews()] == [seg]
    assert store.control_report()["v1"]["false_rejected"] == 1


def test_void_reviews_needs_a_verifier_and_stays_in_its_block(store: Store) -> None:
    """Voiding names a registered verifier and touches only the reviews of that block."""
    a = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    b = accepted(store, "b1_0_0", line((60, 5, 5), (90, 5, 5), 3), job="w2")
    store.add_review("v1", a, "confirmed")
    store.add_review("v1", b, "confirmed")
    for reviewer in ("v9", "w1", "V1"):
        with pytest.raises(ValueError, match=f"'{reviewer}' is not a registered verifier"):
            store.void_reviews("orch", reviewer, "b0_0_0", "typo")
    assert store.void_reviews("orch", "v1", "b0_0_0", "failed")["voided"] == 1
    assert store.segments(ids=[a])[0]["review"] is None and store.segments(ids=[b])[0]["review"] == "confirmed"


def test_reopen_returns_its_own_note(store: Store) -> None:
    """reopen_block gives its note under its own key; the block's note stays the finish or review note."""
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    close_ends(store, seg)
    store.finish_block("w1", "b0_0_0", "one artery")
    out = store.reopen_block("orch", "b0_0_0", "check the branch")
    assert out["reopen_note"] == "check the branch" and out["note"] == "one artery" and out["was"] == "traced"


def test_leaving_direction_comes_from_a_point_10_um_back(store: Store) -> None:
    """The outward direction is taken from the first earlier point at least 10 um from the end: a hook or a point
    that coincides with the end does not decide it; without such a point the end is refused."""
    hook = accepted(store, "b0_0_0", np.array([[20.0, 25, 20], [45, 32, 20], [45, 25, 20]]))  # last step: -y, 7 um
    assert store.set_end("w1", f"{hook}:1", "leaves_block")["handed_to"] == "b1_0_0"
    back = accepted(store, "b0_0_0", np.array([[10.0, 30, 20], [45, 30, 20], [40, 30, 20], [45, 30, 20]]))
    assert store.set_end("w1", f"{back}:1", "leaves_block")["handed_to"] == "b1_0_0"  # its third point is the end
    stub = accepted(store, "b0_0_0", np.array([[39.0, 40, 20], [45, 40, 20]]))
    with pytest.raises(ValueError, match=r"no point of its segment lies 10 um or more from the end"):
        store.set_end("w1", f"{stub}:1", "leaves_block")


def test_leaving_at_a_corner_takes_the_face_with_a_block_behind_it(store: Store) -> None:
    """At a corner the best-agreeing face without a block behind it gives way to the next one that has a block;
    an end exactly on a cell face belongs to the cell above it."""
    corner = accepted(store, "b1_0_0", line((65, 18, 20), (95, 45, 20), 3), job="w2")  # heads more +x than +y
    assert store.set_end("w2", f"{corner}:1", "leaves_block")["handed_to"] == "b1_1_0"  # [2, 0, 0] is no block
    on_face = accepted(store, "b0_0_0", line((45, 0, 20), (50, 25, 20), 3))  # x = 50 lies in cell 1
    assert store.set_end("w1", f"{on_face}:1", "leaves_block")["handed_to"] == "b1_0_0"


def test_joins_need_an_accepted_host_and_join_back_only_open_ends(store: Store) -> None:
    """A join onto a proposed or rejected host is refused; a closed host end is not joined back."""
    host = accepted(store, "b0_0_0", line((0, 0, 0), (40, 0, 0), 3))
    store.set_end("w1", f"{host}:1", "closed", "fades")
    near = accepted(store, "b0_0_0", line((38, 30, 0), (38, 3, 0), 2))  # join point 2 um from the closed host end
    out = store.set_end("w1", f"{near}:1", "joined", other=host)
    assert "also_joined" not in out and store.ends(state="closed")[0]["id"] == f"{host}:1"
    proposed = store.add_segment("w1", "b0_0_0", "sma", line((0, 40, 0), (40, 40, 0), 3), np.ones(3), {})
    rejected = store.add_segment("w1", "b0_0_0", "sma", line((0, 45, 0), (40, 45, 0), 3), np.ones(3), {})
    store.set_segment("w1", rejected, "rejected", note="x")
    for other, state in ((proposed, "proposed"), (rejected, "rejected")):
        with pytest.raises(ValueError, match=f"an end joins another accepted segment; {other} is {state}"):
            store.set_end("w1", f"{near}:0", "joined", other=other)


def test_summary_without_controls_counts_their_ends_out(store: Store) -> None:
    """summary(reveal_controls=True) leaves the controls' ends out of the end counts."""
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    close_ends(store, seg)
    store.finish_block("w1", "b0_0_0", "x")
    plant(store, "b0_0_0", line((5, 30, 5), (45, 30, 5), 3))
    assert store.summary("b0_0_0")["ends"]["closed"] == 4
    assert store.summary("b0_0_0", reveal_controls=True)["ends"]["closed"] == 2


def test_candidates_ids_and_dispositions(store: Store) -> None:
    """Ids are unique across blocks; dismissing needs a reason, accepting a live segment; reject returns them."""
    first = store.add_candidates("orch", "b0_0_0", "sma", [{"point": [1, 2, 3], "along_z": True}, {"point": [4, 5, 6]}])
    second = store.add_candidates("orch", "b1_0_0", "sma", [{"point": [60, 2, 3]}])
    assert first == ["c1", "c2"] and second == ["c3"]
    assert store.add_candidates("orch", "b0_0_0", "endomucin", []) == []
    with pytest.raises(ValueError, match="already"):
        store.add_candidates("orch", "b0_0_0", "sma", [{"point": [1, 1, 1]}])
    with pytest.raises(ValueError, match="no block"):
        store.add_candidates("orch", "b9_9_9", "sma", [{"point": [1, 1, 1]}])
    hold(store, "b0_0_0")
    with pytest.raises(ValueError, match="needs a reason"):
        store.dispose_candidate("w1", "c1", "dismissed", "  ")
    with pytest.raises(ValueError, match="segment"):
        store.dispose_candidate("w1", "c2", "accepted")
    store.dispose_candidate("w1", "c1", "dismissed", "z-stretched blob")
    seg = store.add_segment("w1", "b0_0_0", "sma", line((4, 5, 6), (40, 5, 6), 4), np.full(4, 3.0), {})
    store.set_segment("w1", seg, "accepted", "vein", "high", evidence=["evidence.png"])
    assert store.dispose_candidate("w1", "c2", "accepted", segment=seg)["segment"] == seg
    c1 = store.candidates("b0_0_0", "dismissed")[0]
    assert c1["id"] == "c1" and c1["reason"] == "z-stretched blob" and c1["along_z"] is True and c1["job"] == "orch"
    with pytest.raises(ValueError, match="note"):
        store.set_segment("w1", seg, "rejected")
    result = store.set_segment("w1", seg, "rejected", note="follows a blob chain")
    assert result["pending_candidates"] == ["c2"] and store.candidates("b0_0_0", "pending")[0]["id"] == "c2"
    with pytest.raises(ValueError, match=f"c2 is accepted only onto an accepted segment; {seg} is rejected"):
        store.dispose_candidate("w1", "c2", "accepted", segment=seg)
    assert store.summary("b0_0_0")["todo"]["pending_candidates"] == ["c2"]


def test_candidate_meets_are_stored_as_ids(store: Store) -> None:
    """Positions in "meets" become the ids given in the same call; bad positions are refused; the line is kept."""
    found = [
        {"point": [5, 5, 5], "line": [[1, 5, 5], [9, 5, 5]], "meets": [[], [np.int64(1)]]},
        {"point": [15, 5, 5], "meets": [[0], [2]]},
        {"point": [25, 5, 5], "meets": [[1], []]},
        {"point": [35, 5, 5]},
    ]
    ids = store.add_candidates("orch", "b0_0_0", "sma", found)
    stored = {c["id"]: c for c in store.candidates("b0_0_0")}
    assert stored[ids[0]]["meets"] == [[], [ids[1]]] and stored[ids[1]]["meets"] == [[ids[0]], [ids[2]]]
    assert stored[ids[0]]["line"] == [[1, 5, 5], [9, 5, 5]] and "meets" not in stored[ids[3]]
    for meets in ([[5], []], [[0]], [[True], []], [["c1"], []]):
        with pytest.raises(ValueError, match="'meets' must be two lists of positions"):
            store.add_candidates("orch", "b0_1_0", "sma", [{"point": [5, 55, 5], "meets": meets}])


def test_a_segment_remembers_the_candidate_it_was_adopted_from(store: Store) -> None:
    """add_segment(candidate=) takes a pending candidate of the same block, once while a proposal of it is open."""
    (cand,) = store.add_candidates("orch", "b0_0_0", "sma", [{"point": [25, 5, 5]}])
    (other,) = store.add_candidates("orch", "b1_0_0", "sma", [{"point": [75, 5, 5]}])
    hold(store, "b0_0_0")
    pts, r = line((5, 5, 5), (45, 5, 5), 3), np.ones(3)
    with pytest.raises(ValueError, match=f"{other} is a pending candidate of block b1_0_0; a segment of b0_0_0"):
        store.add_segment("w1", "b0_0_0", "sma", pts, r, {}, candidate=other)
    first = store.add_segment("w1", "b0_0_0", "sma", pts, r, {}, candidate=cand)
    assert store.segments(ids=[first])[0]["candidate"] == cand
    with pytest.raises(ValueError, match=f"{cand} is adopted already as {first}; accept or reject {first}"):
        store.add_segment("w1", "b0_0_0", "sma", pts, r, {}, candidate=cand)
    store.set_segment("w1", first, "rejected", note="the line ran beside the tube")
    second = store.add_segment("w1", "b0_0_0", "sma", pts, r, {}, candidate=cand)  # the candidate stays pending
    store.set_segment("w1", second, "accepted", "vein", "high", evidence=["evidence.png"])
    store.dispose_candidate("w1", cand, "accepted", segment=second)
    with pytest.raises(ValueError, match=f"{cand} is a accepted candidate"):
        store.add_segment("w1", "b0_0_0", "sma", pts, r, {}, candidate=cand)
    traced = store.add_segment("w1", "b0_0_0", "sma", pts, r, {})
    assert store.segments(ids=[traced])[0]["candidate"] is None


# the chain rule


def link(store: Store, ids: list[str], job: str = "w1") -> None:
    """Join consecutive segments end to end (last end of one to the next segment; the partner end joins back).

    Args:
        store: store.
        ids: segment ids in path order, each starting where the one before ends.
        job: worker holding their blocks.
    """
    for a, b in itertools.pairwise(ids):
        assert store.set_end(job, f"{a}:1", "joined", other=b)["also_joined"] == f"{b}:0"


def by_number(ids: list[str]) -> list[str]:
    """Ids in id-number order.

    Args:
        ids: segment ids.

    Returns:
        The ids sorted by their number.
    """
    return sorted(ids, key=lambda v: int(v[1:]))


def test_chains_measure_and_count_from_200_um(store: Store, chain_rule: float) -> None:
    """A chain of 80 + 80 + 40 um (exactly 200) counts; 199.9 um and a lone 100 um piece are fragments with what they
    lack; the rows of segments() carry the chain."""
    assert chain_rule == 200.0
    a = accepted(store, "b0_0_0", line((0, 5, 5), (80, 5, 5), 2))
    b = accepted(store, "b0_0_0", line((80, 5, 5), (160, 5, 5), 2))
    c = accepted(store, "b0_0_0", line((160, 5, 5), (200, 5, 5), 2))
    link(store, [a, b, c])
    lone = accepted(store, "b0_0_0", line((0, 20, 5), (100, 20, 5), 2))
    e = accepted(store, "b0_0_0", line((0, 35, 5), (100, 35, 5), 2))
    f = accepted(store, "b0_0_0", line((100, 35, 5), (199.9, 35, 5), 2))
    link(store, [e, f])
    proposed = store.add_segment("w1", "b0_0_0", "sma", line((0, 45, 5), (90, 45, 5), 2), np.ones(2), {})
    found = {c["chain"]: c for c in store.chains()}
    members = by_number([a, b, c])
    whole = found[members[0]]
    assert whole["members"] == members and whole["blocks"] == ["b0_0_0"] and whole["length_um"] == 200.0
    assert whole["length_by_block"] == {"b0_0_0": 200.0} and whole["counts"] and not whole["anchored"]
    assert whole["short_by_um"] == 0.0
    assert whole["open_ends"] == [
        f"{m}:{side}" for m in members for side in (0, 1) if f"{m}:{side}" in (f"{a}:0", f"{c}:1")
    ]
    assert found[lone]["counts"] is False and found[lone]["short_by_um"] == 100.0
    assert found[lone]["open_ends"] == [f"{lone}:0", f"{lone}:1"]
    near = found[by_number([e, f])[0]]
    assert near["counts"] is False and near["short_by_um"] == pytest.approx(0.1) and near["length_um"] == 199.9
    assert [c["chain"] for c in store.chains()] == by_number([members[0], lone, by_number([e, f])[0]])
    rows = {r["id"]: r for r in store.segments()}
    assert (rows[b]["chain"], rows[b]["chain_length_um"], rows[b]["counts"], rows[b]["exported"]) == (
        members[0],
        200.0,
        True,
        False,
    )
    assert (rows[lone]["chain"], rows[lone]["counts"]) == (lone, False)
    assert (rows[proposed]["chain"], rows[proposed]["chain_length_um"], rows[proposed]["counts"]) == (None, None, False)


@pytest.mark.parametrize("reason", ["leaves_nerve", "leaves_volume", "image_edge", "fades", "too_thin"])
def test_only_some_closed_ends_anchor_a_chain(store: Store, chain_rule: float, reason: str) -> None:
    """A 30 um piece counts when one of its ends is closed as leaving the nerve, the volume or the image; fades,
    too_thin, an open end and an end that leaves the block do not anchor."""
    piece = accepted(store, "b0_0_0", line((10, 5, 5), (40, 5, 5), 2))
    store.set_end("w1", f"{piece}:0", "closed", reason)
    leaving = accepted(store, "b0_0_0", line((25, 45, 5), (55, 45, 5), 2))
    assert store.set_end("w1", f"{leaving}:1", "leaves_block")["handed_to"] == "b1_0_0"
    found = {c["chain"]: c for c in store.chains()}
    assert found[piece]["anchored"] is found[piece]["counts"] is (reason in store_module.ANCHOR_REASONS)
    assert found[leaving]["counts"] is False and found[leaving]["open_ends"] == [f"{leaving}:0", f"{leaving}:1"]


def test_a_chain_across_two_blocks(store: Store, chain_rule: float) -> None:
    """Members in two blocks: the length is their sum, length_by_block gives the parts, both blocks list the chain."""
    a = accepted(store, "b0_0_0", line((5, 5, 5), (125, 5, 5), 2))
    b = accepted(store, "b1_0_0", line((125, 5, 5), (225, 5, 5), 2))
    link(store, [a, b])
    (chain,) = store.chains(block="b0_0_0")
    assert chain == store.chains(block="b1_0_0")[0] and store.chains(block="b0_1_0") == []
    assert chain["length_um"] == 220.0 and chain["length_by_block"] == {"b0_0_0": 120.0, "b1_0_0": 100.0}
    assert chain["blocks"] == ["b0_0_0", "b1_0_0"] and chain["counts"]


def test_counts_follow_the_accepted_exported_the_verified(store: Store, chain_rule: float, tmp_path: Path) -> None:
    """Three joined pieces of 100 um with an uncertain middle one: all three count (300 um among the accepted), none
    is exported (the verified outer ones are 100 um each); confirming the middle one exports all three."""
    a, b, c = (accepted(store, "b0_0_0", line((x, 5, 5), (x + 100, 5, 5), 2)) for x in (0, 100, 200))
    link(store, [a, b, c])
    store.add_review("v1", a, "confirmed")
    store.add_review("v1", b, "uncertain", "faint in the middle")
    store.add_review("v1", c, "confirmed")
    rows = {r["id"]: r for r in store.segments()}
    assert [rows[s]["counts"] for s in (a, b, c)] == [True, True, True]
    assert [rows[s]["exported"] for s in (a, b, c)] == [False, False, False]
    assert sorted(len(ch["members"]) for ch in store.chains(verified_only=True)) == [1, 1]
    assert store.export_tables("orch", tmp_path / "n.csv", tmp_path / "s.csv") == {"nodes": 0, "segments": 0}
    assert store.export_tables("orch", tmp_path / "n.csv", tmp_path / "s.csv", False)["segments"] == 3
    store.add_review("v1", b, "confirmed")
    assert all(r["exported"] for r in store.segments())
    (chain,) = store.chains(verified_only=True)
    assert chain["length_um"] == 300.0 and store.summary("b0_0_0")["reviews"]["exported"] == 3
    assert store.export_tables("orch", tmp_path / "n.csv", tmp_path / "s.csv")["segments"] == 3


def test_a_rejected_member_splits_the_chain_and_the_verdicts_stay(store: Store, chain_rule: float) -> None:
    """Rejecting the middle piece leaves two fragments of 100 um; their confirmations stay on record, they are no
    longer exported, and no new verdict is taken on them."""
    a, b, c = (accepted(store, "b0_0_0", line((x, 5, 5), (x + 100, 5, 5), 2)) for x in (0, 100, 200))
    link(store, [a, b, c])
    for s in (a, b, c):
        store.add_review("v1", s, "confirmed")
    store.set_segment("w1", b, "rejected", note="a fold between two tubes")
    assert sorted(ch["length_um"] for ch in store.chains()) == [100.0, 100.0]
    row = store.segments(ids=[a])[0]
    assert (row["review"], row["verified"], row["counts"], row["exported"]) == ("confirmed", True, False, False)
    assert [r["current"] for r in store.reviews(a)] == [True]
    with pytest.raises(ValueError, match=f"{a} is a fragment of a chain of 100 um; only chains of 200 um or anchored"):
        store.add_review("v1", a, "confirmed")


def test_chain_verdicts_and_the_review_of_a_block(store: Store, chain_rule: float) -> None:
    """add_reviews stores one verdict on several segments, all or none; review_block asks verdicts only for the
    segments of chains that count; summary counts chains and fragments with their lengths in the block."""
    a = accepted(store, "b0_0_0", line((0, 5, 5), (120, 5, 5), 2))
    b = accepted(store, "b0_0_0", line((120, 5, 5), (200, 5, 5), 2))
    link(store, [a, b])
    lone = accepted(store, "b0_0_0", line((0, 30, 5), (60, 30, 5), 2))
    close_ends(store, lone)
    store.set_end("w1", f"{a}:0", "closed", "fades")
    store.set_end("w1", f"{b}:1", "closed", "fades")
    store.finish_block("w1", "b0_0_0", "one vessel and a fragment")
    summary = store.summary("b0_0_0")
    assert summary["chains"] == {
        "counting": 1,
        "fragments": 1,
        "counting_segments": 2,
        "fragment_segments": 1,
        "counting_length_um": 200.0,
        "fragment_length_um": 60.0,
    }
    assert summary["reviews"]["unreviewed"] == 2
    with pytest.raises(ValueError, match=f"{lone} is a fragment of a chain of 60 um"):
        store.add_reviews("v1", [a, b, lone], "confirmed")
    assert store.reviews(block="b0_0_0") == []  # all or none
    with pytest.raises(ValueError, match="name each target once"):
        store.add_reviews("v1", [a, a], "confirmed")
    with pytest.raises(ValueError, match="uncertain verdict needs a reason"):
        store.add_reviews("v1", [a, b], "uncertain")
    first, second = by_number([a, b])
    store.add_review("v1", second, "confirmed")
    with pytest.raises(ValueError, match=f"1 accepted segments without a review: {first}$"):
        store.review_block("v1", "b0_0_0", "early")  # the fragment is not asked for
    out = store.add_reviews("v1", [first], "confirmed")
    assert [r["target"] for r in out] == [first]
    out = store.add_reviews("v1", [a, b], "confirmed")
    assert [r["target"] for r in out] == [a, b] and {r["verdict"] for r in out} == {"confirmed"}
    assert store.review_block("v1", "b0_0_0", "the fragment needs no verdict")["reviews"]["unreviewed"] == 0


def member(a: tuple, b: tuple, **extra: object) -> dict:
    """One member of a control chain: a straight line with the evidence file of the fixture.

    Args:
        a, b: end points.
        extra: fields to add or replace.

    Returns:
        The member dict for `add_control_chain`.
    """
    base = {"channel": "sma", "points": line(a, b, 2), "radius_um": np.full(2, 4.0), "measures": {"contrast": 3.0}}
    return (
        base
        | {"evidence": ["evidence.png"], "vessel_class": "artery", "confidence": "high", "note": "clear tube"}
        | extra
    )


def traced_block(store: Store) -> str:
    """Trace and finish b0_0_0 with one closed 40 um piece, ready for controls.

    Args:
        store: store.

    Returns:
        The worker's segment id.
    """
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 2))
    close_ends(store, seg)
    store.finish_block("w1", "b0_0_0", "x")
    return seg


def test_a_control_chain_is_planted_whole(store: Store, chain_rule: float) -> None:
    """Two members of 100 um joined end to end make one chain of 200 um that counts; unjoined ends carry the given
    reasons (an anchoring one too); only the orchestrator plants, only in a traced block."""
    seg = traced_block(store)
    members = [member((0, 30, 5), (100, 30, 5)), member((100, 30, 5), (200, 30, 5))]
    joins = [(0, 1, 1), (1, 0, 0)]
    with pytest.raises(ValueError, match="add_segments is for: orchestrator"):
        store.add_control_chain("w1", "b0_0_0", "true", members, joins)
    with pytest.raises(ValueError, match="block b0_1_0 is open; controls are planted in traced blocks only"):
        store.add_control_chain("orch", "b0_1_0", "true", members, joins)
    k1, k2 = store.add_control_chain(
        "orch", "b0_0_0", "true", members, joins, [("image_edge", "fades"), ("fades", "too_thin")]
    )
    found = {c["chain"]: c for c in store.chains()}
    chain = found[by_number([k1, k2])[0]]
    assert chain["members"] == by_number([k1, k2]) and chain["length_um"] == 200.0 and chain["counts"]
    assert chain["anchored"] and chain["open_ends"] == []
    ends = {e["id"]: (e["state"], e["reason"], e["other"]) for e in store.ends("b0_0_0")}
    assert ends[f"{k1}:0"] == ("closed", "image_edge", None) and ends[f"{k1}:1"] == ("joined", "", k2)
    assert ends[f"{k2}:0"] == ("joined", "", k1) and ends[f"{k2}:1"] == ("closed", "too_thin", None)
    rows = {r["id"]: r for r in store.segments()}
    assert rows[k1]["job"] == rows[seg]["job"] and rows[k1]["counts"] and "control" not in rows[k1]
    short = store.add_control_chain("orch", "b0_0_0", "false", [member((0, 45, 5), (150, 45, 5))])
    assert {c["chain"]: c for c in store.chains()}[short[0]]["counts"] is False  # 150 um alone: a fragment


def test_a_control_cut_at_the_face_leaves_its_block_quietly(store: Store) -> None:
    """A control end with the reason leaves_block is handed to the block across the face as a worker's would be,
    without reopening that block and without being open work anywhere; deep inside its cell it is refused."""
    store.claim_block("w2", "b1_0_0")
    store.finish_block("w2", "b1_0_0", "empty")
    traced_block(store)
    (cut,) = store.add_control_chain(
        "orch", "b0_0_0", "false", [member((0, 30, 5), (48, 30, 5))], [], [("fades", "leaves_block")]
    )
    end = next(e for e in store.ends() if e["id"] == f"{cut}:1")
    assert (end["state"], end["reason"], end["handed_to"], end["owner"]) == ("leaves_block", "", "b1_0_0", "b1_0_0")
    assert status(store, "b1_0_0") == "traced" and store.summary("b1_0_0")["todo"]["open_ends"] == []
    assert next(c for c in store.chains() if cut in c["members"])["open_ends"] == []
    assert all(e["segment"] != cut for e in store.ends(reveal_controls=True))
    with pytest.raises(ValueError, match="lies|heads along"):
        store.add_control_chain(
            "orch", "b0_0_0", "false", [member((0, 20, 5), (25, 20, 5))], [], [("fades", "leaves_block")]
        )


def test_a_control_chain_is_all_or_none(store: Store, chain_rule: float) -> None:
    """A bad second member or a join beyond the limit leaves the store unchanged: segments, ends, controls, events."""
    traced_block(store)

    def snapshot() -> tuple:
        """Counts of the tables a planting writes to."""
        return tuple(
            store._db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("segments", "ends", "controls", "events")
        )

    before = snapshot()
    good = member((0, 30, 5), (100, 30, 5))
    with pytest.raises(ValueError, match="evidence files not found: gone.png"):
        store.add_control_chain(
            "orch", "b0_0_0", "true", [good, member((100, 30, 5), (200, 30, 5), evidence=["gone.png"])]
        )
    far = member((100, 90, 5), (200, 90, 5))  # 60 um off the first member's line
    with pytest.raises(ValueError, match="a join may be at most 25 um away"):
        store.add_control_chain("orch", "b0_0_0", "true", [good, far], [(1, 0, 0)])
    with pytest.raises(ValueError, match="each end of a member is joined at most once"):
        store.add_control_chain(
            "orch", "b0_0_0", "true", [good, member((100, 30, 5), (200, 30, 5))], [(0, 1, 1), (0, 1, 1)]
        )
    with pytest.raises(ValueError, match="never a member to itself"):
        store.add_control_chain("orch", "b0_0_0", "true", [good], [(0, 1, 0)])
    assert snapshot() == before


def test_controls_chain_only_among_themselves(store: Store, chain_rule: float) -> None:
    """A planted control chain of 200 um counts; a worker's 150 um piece joined to it gets no length from it and
    lends none; reveal_controls leaves the control chains out; retiring retires every member."""
    seg = traced_block(store)
    k1, k2 = store.add_control_chain(
        "orch", "b0_0_0", "true", [member((0, 30, 5), (100, 30, 5)), member((100, 30, 5), (200, 30, 5))], [(0, 1, 1)]
    )
    worker = accepted(store, "b1_0_0", line((350, 30, 5), (200, 30, 5), 2), job="w2")
    missing = "s999999999"
    answers = []
    for other in (k2, missing):  # a worker naming a control gets the answer of an id that does not exist
        with pytest.raises(ValueError) as refused:
            store.set_end("w2", f"{worker}:1", "joined", other=other)
        answers.append((type(refused.value), str(refused.value).replace(other, "ID")))
    assert answers[0] == answers[1] == (ValueError, "no segment 'ID' in the store")
    (cand,) = store.add_candidates("orch", "b1_1_0", "sma", [{"point": [1, 60, 1]}])
    hold(store, "b1_1_0", "w2")
    with pytest.raises(ValueError, match=f"no segment '{k2}' in the store"):
        store.dispose_candidate("w2", cand, "accepted", segment=k2)
    with pytest.raises(ValueError, match=f"no segment '{k2}' in the store"):
        store.set_segment("w2", k2, "rejected", note="x")
    with pytest.raises(ValueError, match=f"no end '{k2}:1'"):
        store.set_end("w2", f"{k2}:1", "open")
    store._db.execute("UPDATE ends SET state = 'joined', other = ? WHERE id = ?", (k2, f"{worker}:1"))  # an old link
    found = {c["chain"]: c for c in store.chains()}
    controls = found[by_number([k1, k2])[0]]
    assert controls["members"] == by_number([k1, k2]) and controls["length_um"] == 200.0 and controls["counts"]
    assert found[worker]["members"] == [worker] and found[worker]["counts"] is False
    assert {c["chain"] for c in store.chains(reveal_controls=True)} == {seg, worker}
    rows = {r["id"]: r for r in store.segments()}
    assert rows[k1]["counts"] and rows[k1]["chain_length_um"] == 200.0 and not rows[worker]["counts"]
    assert sorted(store.retire_controls("orch", "b0_0_0")["retired"]) == sorted([k1, k2])
    assert {k1, k2} & {r["id"] for r in store.segments()} == set()


def test_control_report_judges_control_chains(store: Store, chain_rule: float) -> None:
    """A control chain is one chain in the report: confirmed when every member is, rejected when one is and none
    confirmed, mixed when some are confirmed and some rejected, else uncertain; also after retiring."""
    for job in ("v3", "v4"):
        store.register_job(job, "verifier")
    traced_block(store)
    k1, k2 = store.add_control_chain(
        "orch", "b0_0_0", "false", [member((0, 30, 5), (100, 30, 5)), member((100, 30, 5), (200, 30, 5))], [(0, 1, 1)]
    )
    for job, first, second in (
        ("v1", "confirmed", "confirmed"),
        ("v2", "confirmed", "rejected"),
        ("v3", "rejected", "uncertain"),
        ("v4", "uncertain", None),
    ):
        store.add_review(job, k1, first, "why")
        if second:
            store.add_review(job, k2, second, "why")
    store.retire_controls("orch", "b0_0_0")
    report = store.control_report("b0_0_0")
    chain = by_number([k1, k2])
    assert {j: report[j]["chains"] for j in ("v1", "v2", "v3", "v4")} == {
        j: [{"chain": chain[0], "control": "false", "members": chain, "verdict": v}]
        for j, v in (("v1", "confirmed"), ("v2", "mixed"), ("v3", "rejected"), ("v4", "uncertain"))
    }


def test_control_report_scores_chains_not_segments(store: Store, chain_rule: float) -> None:
    """Confirming 1 of the 7 members of a true control chain is no hit (the chain is uncertain); a false chain with
    one member confirmed and the rest rejected is mixed: neither caught nor passed. The per-segment numbers stay
    under by_segment."""
    traced_block(store)
    true_ids = store.add_control_chain(
        "orch",
        "b0_0_0",
        "true",
        [member((x, 30, 5), (x + 40, 30, 5)) for x in range(0, 280, 40)],
        [(i, 1, i + 1) for i in range(6)],
    )
    false_ids = store.add_control_chain(
        "orch",
        "b0_0_0",
        "false",
        [member((x, 45, 5), (x + 70, 45, 5)) for x in range(0, 210, 70)],
        [(i, 1, i + 1) for i in range(2)],
    )
    store.add_review("v1", true_ids[0], "confirmed")
    store.add_review("v1", false_ids[0], "confirmed")
    for seg in false_ids[1:]:
        store.add_review("v1", seg, "rejected", "no tube")
    v1 = store.control_report("b0_0_0")["v1"]
    assert (v1["true_chains"], v1["true_confirmed"], v1["true_uncertain"], v1["hit_rate"]) == (1, 0, 1, 0.0)
    assert (v1["false_chains"], v1["false_rejected"], v1["false_confirmed"], v1["false_mixed"]) == (1, 0, 0, 1)
    assert v1["false_alarm_rate"] == 0.0 and v1["chains_seen"] == 2
    assert sorted((m["control"], m["verdict"]) for m in v1["misses"]) == [("false", "mixed"), ("true", "uncertain")]
    seg = v1["by_segment"]
    assert (seg["true_seen"], seg["true_confirmed"], seg["hit_rate"]) == (1, 1, 1.0)  # what the old headline said
    assert (seg["false_seen"], seg["false_rejected"], seg["false_confirmed"]) == (3, 2, 1)


def test_a_chain_that_starts_to_count_sends_its_reviewed_block_back(store: Store, chain_rule: float) -> None:
    """(a) A 148 um fragment of a reviewed block X starts to count when the worker of Y joins a 100 um piece onto
    it: X is traced again (answer and event), its review asks for the fragment only, and after both verdicts both
    are exported."""
    x, y = "b0_0_0", "b1_0_0"
    f = accepted(store, x, line((-100, 25, 5), (48, 25, 5), 2))
    store.set_end("w1", f"{f}:0", "closed", "fades")
    assert store.set_end("w1", f"{f}:1", "leaves_block")["handed_to"] == y
    store.finish_block("w1", x, "a fragment")
    store.review_block("v1", x, "nothing to judge")
    g = accepted(store, y, line((48, 25, 5), (148, 25, 5), 2), job="w2")
    out = store.set_end("w2", f"{f}:1", "joined", other=g)
    assert out["review_again_blocks"] == [x] and status(store, x) == "traced"
    assert ("w2", "review_again") in events(store)
    (back,) = store.sent_back()
    assert (back["block"], back["job"]) == (x, "w2") and back["time"] and store.sent_back(y) == []
    with pytest.raises(ValueError, match=f"1 accepted segments without a review: {f}$"):
        store.review_block("v1", x, "again")
    store.add_review("v1", f, "confirmed")
    store.review_block("v1", x, "the vessel")
    assert store.sent_back() == []  # reviewed again: no longer sent back
    store.set_end("w2", f"{g}:1", "closed", "fades")
    store.finish_block("w2", y, "its continuation")
    store.add_review("v1", g, "confirmed")
    rows = {r["id"]: r for r in store.segments()}
    assert rows[f]["exported"] and rows[g]["exported"]


def test_a_block_with_live_controls_goes_back_only_when_they_are_retired(store: Store, chain_rule: float) -> None:
    """While X holds live controls its status stays, as with any work handed in; retiring them sends X back."""
    x, y = "b0_0_0", "b1_0_0"
    f = accepted(store, x, line((-100, 25, 5), (48, 25, 5), 2))
    store.set_end("w1", f"{f}:0", "closed", "fades")
    store.set_end("w1", f"{f}:1", "leaves_block")
    store.finish_block("w1", x, "a fragment")
    store.add_control_chain("orch", x, "false", [member((0, 40, 5), (50, 40, 5))])  # a 50 um control: no verdict due
    store.review_block("v1", x, "nothing to judge")
    g = accepted(store, y, line((48, 25, 5), (148, 25, 5), 2), job="w2")
    assert store.set_end("w2", f"{f}:1", "joined", other=g)["review_again_blocks"] == []
    assert status(store, x) == "reviewed"
    assert store.retire_controls("orch", x)["review_again_blocks"] == [x] and status(store, x) == "traced"


def test_an_anchor_from_the_neighbour_sends_the_block_back(store: Store, chain_rule: float) -> None:
    """(b) The worker of Y closes the end of a 98 um fragment of reviewed X as leaving the nerve: X is traced again."""
    f = accepted(store, "b0_0_0", line((-50, 25, 5), (48, 25, 5), 2))
    store.set_end("w1", f"{f}:0", "closed", "fades")
    store.set_end("w1", f"{f}:1", "leaves_block")
    store.finish_block("w1", "b0_0_0", "a fragment")
    store.review_block("v1", "b0_0_0", "nothing to judge")
    hold(store, "b1_0_0", "w2")
    out = store.set_end("w2", f"{f}:1", "closed", "leaves_nerve")
    assert out["review_again_blocks"] == ["b0_0_0"] and status(store, "b0_0_0") == "traced"


def test_a_chain_over_three_blocks_sends_both_reviewed_blocks_back(store: Store, chain_rule: float) -> None:
    """(c) Pieces of 78 and 35.5 um in reviewed X and Y reach 215.5 um when the worker of Z joins on: both go back."""
    x, y, z = "b0_0_0", "b1_0_0", "b1_1_0"
    f = accepted(store, x, line((-30, 25, 5), (48, 25, 5), 2))
    store.set_end("w1", f"{f}:0", "closed", "fades")
    store.set_end("w1", f"{f}:1", "leaves_block")
    store.finish_block("w1", x, "a piece")
    g = accepted(store, y, line((48, 25, 5), (75, 48, 5), 2), job="w2")
    store.set_end("w2", f"{f}:1", "joined", other=g)
    assert store.set_end("w2", f"{g}:1", "leaves_block")["handed_to"] == z
    store.finish_block("w2", y, "a piece")
    for block in (x, y):
        store.review_block("v1", block, "nothing to judge")
    h = accepted(store, z, line((75, 48, 5), (75, 150, 5), 2), job="w3")
    out = store.set_end("w3", f"{g}:1", "joined", other=h)
    assert out["review_again_blocks"] == [x, y] and status(store, x) == status(store, y) == "traced"
    assert store.chains(block=z)[0]["length_um"] == pytest.approx(78 + np.hypot(27, 23) + 102, abs=1e-3)


def test_a_chain_broken_later_leaves_statuses_and_drops_exports(store: Store, chain_rule: float) -> None:
    """(d) Rejecting the middle of a verified 300 um chain over two reviewed blocks leaves X reviewed and nothing
    exported."""
    x, y = "b0_0_0", "b1_0_0"
    a = accepted(store, x, line((-52, 25, 5), (48, 25, 5), 2))
    store.set_end("w1", f"{a}:0", "closed", "fades")
    store.set_end("w1", f"{a}:1", "leaves_block")
    store.finish_block("w1", x, "a")
    b = accepted(store, y, line((48, 25, 5), (148, 25, 5), 2), job="w2")
    c = accepted(store, y, line((148, 25, 5), (248, 25, 5), 2), job="w2")
    store.set_end("w2", f"{a}:1", "joined", other=b)
    link(store, [b, c], "w2")
    store.set_end("w2", f"{c}:1", "closed", "fades")
    store.finish_block("w2", y, "b and c")
    store.add_reviews("v1", [a, b, c], "confirmed")
    for block in (x, y):
        store.review_block("v1", block, "one vessel")
    assert all(r["exported"] for r in store.segments())
    store.reopen_block("orch", y, "b is a fold")
    store.claim_block("w2", y)
    out = store.set_segment("w2", b, "rejected", note="a fold")
    assert out["review_again_blocks"] == [] and status(store, x) == "reviewed"
    assert not any(r["exported"] for r in store.segments())


def test_exported_counts_never_hold_a_control_and_match_the_export(
    store: Store, chain_rule: float, tmp_path: Path
) -> None:
    """summary's exported count leaves controls out, revealed or not, and equals the traces the export writes; the
    all-accepted export leaves fragments out."""
    a = accepted(store, "b0_0_0", line((0, 5, 5), (100, 5, 5), 2))
    b = accepted(store, "b0_0_0", line((100, 5, 5), (200, 5, 5), 2))
    link(store, [a, b])
    lone = accepted(store, "b0_0_0", line((0, 20, 5), (50, 20, 5), 2))
    for end in (f"{a}:0", f"{b}:1", f"{lone}:0", f"{lone}:1"):
        store.set_end("w1", end, "closed", "fades")
    store.finish_block("w1", "b0_0_0", "x")
    k1, k2 = store.add_control_chain(
        "orch", "b0_0_0", "true", [member((0, 30, 5), (100, 30, 5)), member((100, 30, 5), (200, 30, 5))], [(0, 1, 1)]
    )
    store.add_reviews("v1", [a, b, k1, k2], "confirmed")
    assert {r["id"] for r in store.segments() if r["exported"]} == {a, b, k1, k2}  # rows look alike
    store.export_tables("orch", tmp_path / "n.csv", tmp_path / "s.csv")
    written = {r.split(",")[5] for r in (tmp_path / "s.csv").read_text().splitlines()[1:]}
    assert written == {a[1:], b[1:]}
    for reveal in (False, True):
        assert store.summary("b0_0_0", reveal_controls=reveal)["reviews"]["exported"] == len(written) == 2
    store.export_tables("orch", tmp_path / "n.csv", tmp_path / "s.csv", verified_only=False)
    assert {r.split(",")[5] for r in (tmp_path / "s.csv").read_text().splitlines()[1:]} == {a[1:], b[1:]}  # no lone


def test_chain_names_lengths_anchors_and_fragment_counts(store: Store, chain_rule: float) -> None:
    """A chain is named by its smallest id NUMBER (s9 before s10); a stored length sums unequal steps; an anchoring
    word as the note of an open, a leaving or a joined end does not anchor; summary counts fragment chains."""
    traced_block(store)
    s10, s9 = store.add_control_chain(
        "orch",
        "b0_0_0",
        "true",
        [member((0, 30, 5), (100, 30, 5), segment_id="s10"), member((100, 30, 5), (200, 30, 5), segment_id="s9")],
        [(0, 1, 1)],
    )
    chain = next(c for c in store.chains() if s9 in c["members"])
    assert (s10, s9) == ("s10", "s9") and chain["chain"] == "s9" and chain["members"] == ["s9", "s10"]
    hold(store, "b0_1_0")
    steps = np.array([[0.0, 60, 5], [3, 60, 5], [3, 64, 5], [3, 64, 21]])  # steps of 3, 4 and 16 um
    odd = store.add_segment("w1", "b0_1_0", "sma", steps, np.ones(4), {})
    assert store._db.execute("SELECT length_um FROM segments WHERE id = ?", (odd,)).fetchone()[0] == 23.0
    store.set_segment("w1", odd, "accepted", "vein", "high", evidence=["evidence.png"])
    assert next(c for c in store.chains() if odd in c["members"])["length_um"] == 23.0
    worded = accepted(store, "b0_1_0", line((0, 80, 5), (30, 80, 5), 2))
    host = accepted(store, "b0_1_0", line((30, 80, 5), (60, 80, 5), 2))
    store.set_end("w1", f"{worded}:0", "open", "leaves_nerve")
    store.set_end("w1", f"{worded}:1", "joined", "leaves_volume", other=host)
    store.set_end("w1", f"{host}:1", "leaves_block", "image_edge")
    pair = next(c for c in store.chains() if worded in c["members"])
    assert pair["members"] == by_number([worded, host]) and not pair["anchored"] and not pair["counts"]
    summary = store.summary("b0_1_0")["chains"]
    assert summary["fragments"] == 2 and summary["fragment_segments"] == 3  # odd alone, and the pair


def test_a_candidate_belongs_to_one_accepted_segment(store: Store) -> None:
    """A candidate is accepted only onto an accepted segment, and not while another accepted segment holds it (the
    one it is accepted onto, or one adopted from it); accepting it again onto its own segment changes nothing."""
    first, adopted_from = store.add_candidates("orch", "b0_0_0", "sma", [{"point": [25, 5, 5]}, {"point": [25, 9, 5]}])
    one = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    two = accepted(store, "b0_0_0", line((5, 20, 5), (45, 20, 5), 3))
    proposed = store.add_segment("w1", "b0_0_0", "sma", line((5, 30, 5), (45, 30, 5), 3), np.ones(3), {})
    with pytest.raises(ValueError, match=f"{first} is accepted only onto an accepted segment; {proposed} is proposed"):
        store.dispose_candidate("w1", first, "accepted", segment=proposed)
    store.dispose_candidate("w1", first, "accepted", segment=one)
    store.add_review("v1", first, "confirmed")
    assert store.dispose_candidate("w1", first, "accepted", segment=one)["review"] == "confirmed"  # a no-op
    with pytest.raises(ValueError, match=f"{first} is held by accepted segment {one}; .*reject {one}"):
        store.dispose_candidate("w1", first, "accepted", segment=two)
    picked = store.add_segment(
        "w1", "b0_0_0", "sma", line((5, 9, 5), (45, 9, 5), 3), np.ones(3), {}, candidate=adopted_from
    )
    store.set_segment("w1", picked, "accepted", "vein", "high", evidence=["evidence.png"])
    with pytest.raises(ValueError, match=f"{adopted_from} is held by accepted segment {picked}"):
        store.dispose_candidate("w1", adopted_from, "accepted", segment=two)
    assert store.dispose_candidate("w1", adopted_from, "accepted", segment=picked)["segment"] == picked


def test_a_dismissed_candidate_has_no_live_segment(store: Store) -> None:
    """A candidate is not dismissed while a proposed or accepted segment adopted from it, or the accepted segment it
    is accepted onto, still holds it; after the adopted segment is rejected it may go."""
    found = [{"point": [25, y, 5]} for y in (5, 15, 25)]
    by_proposal, by_accept, onto = store.add_candidates("orch", "b0_0_0", "sma", found)
    hold(store, "b0_0_0")
    open_one = store.add_segment(
        "w1", "b0_0_0", "sma", line((5, 5, 5), (45, 5, 5), 3), np.ones(3), {}, candidate=by_proposal
    )
    with pytest.raises(ValueError, match=f"{by_proposal} is held by proposed segment {open_one}: reject {open_one}"):
        store.dispose_candidate("w1", by_proposal, "dismissed", "no tube")
    store.set_segment("w1", open_one, "rejected", note="ran beside the tube")
    assert store.dispose_candidate("w1", by_proposal, "dismissed", "no tube")["disposition"] == "dismissed"
    kept = store.add_segment(
        "w1", "b0_0_0", "sma", line((5, 15, 5), (45, 15, 5), 3), np.ones(3), {}, candidate=by_accept
    )
    store.set_segment("w1", kept, "accepted", "vein", "high", evidence=["evidence.png"])
    with pytest.raises(ValueError, match=f"{by_accept} is held by accepted segment {kept}"):
        store.dispose_candidate("w1", by_accept, "dismissed", "no tube")
    hand = accepted(store, "b0_0_0", line((5, 25, 5), (45, 25, 5), 3))
    store.dispose_candidate("w1", onto, "accepted", segment=hand)
    with pytest.raises(ValueError, match=f"{onto} is held by accepted segment {hand}"):
        store.dispose_candidate("w1", onto, "dismissed", "no tube")


def test_an_adopted_segment_cannot_come_back_against_its_candidate(store: Store) -> None:
    """A rejected segment adopted from a candidate is not proposed or accepted again once the candidate is dismissed,
    and not accepted while the candidate is accepted with another segment."""
    gone, taken = store.add_candidates("orch", "b0_0_0", "sma", [{"point": [25, 5, 5]}, {"point": [25, 15, 5]}])
    hold(store, "b0_0_0")
    first = store.add_segment("w1", "b0_0_0", "sma", line((5, 5, 5), (45, 5, 5), 3), np.ones(3), {}, candidate=gone)
    store.set_segment("w1", first, "rejected", note="ran beside the tube")
    store.dispose_candidate("w1", gone, "dismissed", "no tube")
    for status in ("proposed", "accepted"):
        with pytest.raises(ValueError, match=f"{first} was adopted from {gone}, which is dismissed: {first} cannot be"):
            store.set_segment("w1", first, status, "vein", "high", evidence=["evidence.png"])
    old = store.add_segment("w1", "b0_0_0", "sma", line((5, 15, 5), (45, 15, 5), 3), np.ones(3), {}, candidate=taken)
    store.set_segment("w1", old, "rejected", note="too short")
    hand = accepted(store, "b0_0_0", line((5, 16, 5), (45, 16, 5), 3))
    store.dispose_candidate("w1", taken, "accepted", segment=hand)
    with pytest.raises(ValueError, match=f"{old} was adopted from {taken}, which is accepted with {hand} now"):
        store.set_segment("w1", old, "accepted", "vein", "high", evidence=["evidence.png"])


def test_a_segment_leaving_accepted_lets_its_candidates_go(store: Store) -> None:
    """Back to proposed (or rejected), a segment returns the candidates accepted onto it to pending."""
    (cand,) = store.add_candidates("orch", "b0_0_0", "sma", [{"point": [25, 5, 5]}])
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    store.dispose_candidate("w1", cand, "accepted", segment=seg)
    assert store.set_segment("w1", seg, "proposed")["pending_candidates"] == [cand]
    assert store.candidates("b0_0_0")[0]["disposition"] == "pending"


def test_segment_validation_acceptance_and_ends(store: Store) -> None:
    """Bad geometry is refused; accepting needs class, confidence and evidence; ends sit on the line ends."""
    pts = line((5, 5, 5), (45, 25, 5), 6)
    hold(store, "b0_0_0")
    with pytest.raises(ValueError, match="distinct"):
        store.add_segment("w1", "b0_0_0", "sma", np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]]), np.ones(3), {})
    with pytest.raises(ValueError, match="radius"):
        store.add_segment("w1", "b0_0_0", "sma", pts, np.r_[np.ones(5), np.nan], {})
    with pytest.raises(ValueError, match="given with set_segment"):
        store.add_segment("w1", "b0_0_0", "sma", pts, np.ones(6), {}, evidence=["evidence.png"])
    seg = store.add_segment("w1", "b0_0_0", "sma", pts, np.full(6, 2.5), {"tortuosity": np.float32(1.25)})
    assert re.fullmatch(r"s[1-9][0-9]*", seg) and store.ends() == []
    with pytest.raises(ValueError, match="vessel_class, confidence and at least one evidence"):
        store.set_segment("w1", seg, "accepted", "artery", "low")  # no evidence at all
    with pytest.raises(ValueError, match="vessel_class, confidence"):
        store.set_segment("w1", seg, "accepted", "artery", evidence=["evidence.png"])
    with pytest.raises(ValueError, match="not found: missing.png"):
        store.set_segment("w1", seg, "accepted", "artery", "low", evidence=["missing.png"])
    store.set_segment("w1", seg, "proposed", "capillary", "low", note="faint", evidence=["evidence.png"])
    (store.folder / "second.png").write_bytes(b"png")
    out = store.set_segment("w1", seg, "accepted", evidence=[str(store.folder / "second.png"), "evidence.png"])
    assert out["class"] == "capillary" and out["note"] == "faint" and out["measures"] == {"tortuosity": 1.25}
    assert out["evidence"] == ["evidence.png", str(store.folder / "second.png")]
    np.testing.assert_allclose(out["points"], pts)
    ends = store.ends("b0_0_0")
    assert [e["id"] for e in ends] == [f"{seg}:0", f"{seg}:1"] and {e["state"] for e in ends} == {"open"}
    np.testing.assert_allclose([ends[0]["point"], ends[1]["point"]], [pts[0], pts[-1]])


def test_join_limits_and_unjoin_on_reject(store: Store) -> None:
    """A join lands on the nearest point of the other line, allowed up to 25 um; the end of the other segment is
    joined back when the join point lies within 5 um of it; rejecting the host reopens the joined end."""
    host = accepted(store, "b0_0_0", line((0, 0, 0), (100, 0, 0), 5))
    branch = accepted(store, "b0_0_0", line((40, 50, 0), (40, 10, 0), 3))
    out = store.set_end("w1", f"{branch}:1", "joined", other=host)
    assert out["distance_um"] == 10.0 and out["join_point"] == [40.0, 0.0, 0.0] and out["join_at"] == [1, 0.6]
    assert "also_joined" not in out
    near = accepted(store, "b0_0_0", line((60, 60, 0), (60, 24.9, 0), 2))
    assert store.set_end("w1", f"{near}:1", "joined", other=host)["distance_um"] == 24.9
    far = accepted(store, "b0_0_0", line((70, 60, 0), (70, 25.1, 0), 2))
    with pytest.raises(ValueError, match="25.1 um from the line"):
        store.set_end("w1", f"{far}:1", "joined", other=host)
    with pytest.raises(ValueError, match="own segment"):
        store.set_end("w1", f"{far}:1", "joined", other=far)
    with pytest.raises(ValueError, match="closing reason"):
        store.set_end("w1", f"{far}:1", "closed", "lost")
    with pytest.raises(ValueError, match="given exactly when"):
        store.set_end("w1", f"{far}:1", "open", other=host)
    inside = accepted(store, "b0_0_0", line((95.1, 20, 0), (95.1, 3, 0), 2))  # join point 4.9 um from host:1
    out = store.set_end("w1", f"{inside}:1", "joined", other=host)
    assert out["also_joined"] == f"{host}:1" and out["join_point"] == [100.0, 0.0, 0.0] and out["join_at"] == [3, 1.0]
    other_host = accepted(store, "b0_0_0", line((0, 40, 0), (100, 40, 0), 5))
    outside = accepted(store, "b0_0_0", line((5.1, 20, 0), (5.1, 37, 0), 2))  # join point 5.1 um from its end 0
    out = store.set_end("w1", f"{outside}:1", "joined", other=other_host)
    assert "also_joined" not in out and out["join_point"] == pytest.approx([5.1, 40.0, 0.0])
    assert f"{host}:0" in {e["id"] for e in store.ends(state="open")}
    result = store.set_segment("w1", host, "rejected", note="not a vessel")
    assert sorted(result["reopened_ends"]) == sorted([f"{branch}:1", f"{near}:1", f"{inside}:1"])
    assert {e["id"] for e in store.ends(state="joined")} == {f"{outside}:1"}
    with pytest.raises(ValueError, match="ends exist only for accepted"):
        store.set_end("w1", f"{host}:0", "closed", "fades")


def test_join_limit_grows_with_the_wider_radius(store: Store) -> None:
    """Joins reach 1.5 times the larger radius of the end and the join point (at least 25, at most 80 um)."""
    wide = accepted(store, "b0_0_0", line((0, 0, 0), (40, 0, 0), 3), radius=30.0)  # limit 45 um
    reach = accepted(store, "b0_0_0", line((20, 80, 0), (20, 44, 0), 2))
    assert store.set_end("w1", f"{reach}:1", "joined", other=wide)["distance_um"] == 44.0
    short = accepted(store, "b0_0_0", line((30, 80, 0), (30, 46, 0), 2))
    with pytest.raises(ValueError, match=rf"46.0 um from the line of {wide}; a join may be at most 45 um away here"):
        store.set_end("w1", f"{short}:1", "joined", other=wide)
    thin = accepted(store, "b0_0_0", line((0, 0, 30), (40, 0, 30), 3), radius=2.0)
    fat_end = accepted(store, "b0_0_0", line((20, 80, 30), (20, 40, 30), 2), radius=30.0)  # the end is the wide one
    assert store.set_end("w1", f"{fat_end}:1", "joined", other=thin)["distance_um"] == 40.0
    huge = accepted(store, "b0_0_0", line((0, 0, 45), (40, 0, 45), 3), radius=70.0)  # 105 capped at 80
    far = accepted(store, "b0_0_0", line((20, 90, 45), (20, 81, 45), 2))
    with pytest.raises(ValueError, match=r"a join may be at most 80 um away"):
        store.set_end("w1", f"{far}:1", "joined", other=huge)


def test_measures_are_replaced_only_at_accept(store: Store) -> None:
    """New measures come with the accept of a segment that is not accepted yet; otherwise they are refused."""
    hold(store, "b0_0_0")
    seg = store.add_segment("w1", "b0_0_0", "sma", line((5, 5, 5), (45, 5, 5), 3), np.ones(3), {"overlap_share": 1.0})
    with pytest.raises(ValueError, match="measures are replaced only when the segment becomes accepted"):
        store.set_segment("w1", seg, "proposed", measures={"overlap_share": 0.0})
    out = store.set_segment(
        "w1", seg, "accepted", "vein", "high", evidence=["evidence.png"], measures={"overlap_share": 0.0}
    )
    assert out["measures"] == {"overlap_share": 0.0}
    with pytest.raises(ValueError, match=f"{seg} is accepted, asked accepted"):
        store.set_segment("w1", seg, "accepted", measures={"overlap_share": 0.5})
    assert store.set_segment("w1", seg, "accepted", note="checked")["measures"] == {"overlap_share": 0.0}


def test_blocks_carry_the_reopen_note_until_finished(store: Store, tmp_path: Path) -> None:
    """The reopen note is shown with the block (also to the claiming worker) until the block is finished again; a
    store made before the column existed gets it on opening."""
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    close_ends(store, seg)
    store.finish_block("w1", "b0_0_0", "one artery")
    assert store.blocks("traced")[0]["reopen_note"] is None
    store.reopen_block("orch", "b0_0_0", "split s1 at the branch")
    assert store.claim_block("w2", "b0_0_0")["reopen_note"] == "split s1 at the branch"
    store.finish_block("w2", "b0_0_0", "split")
    assert store.blocks("traced")[0]["reopen_note"] is None
    store._db.execute("ALTER TABLE blocks DROP COLUMN reopen_note")
    store.close()
    again = Store(store.folder)
    assert again.blocks()[0]["reopen_note"] is None
    again.close()


def test_leaving_end_is_handed_to_the_block_that_holds_it(store: Store) -> None:
    """leaves_block hands the end to the block whose cell holds it and reopens that block if it was traced; an end
    deep inside its own cell is refused, one near a face whose neighbour is no block too."""
    store.claim_block("w2", "b1_0_0")
    store.finish_block("w2", "b1_0_0", "empty")
    seg = accepted(store, "b0_0_0", line((25, 25, 20), (62, 10, 10), 5))
    with pytest.raises(
        ValueError,
        match=r"end at \[25.0, 25.0, 20.0\] heads along -x, where block b0_0_0 continues "
        rf"for 28 um: trace on from {seg}:0, or close the end with a reason",
    ):
        store.set_end("w1", f"{seg}:0", "leaves_block")
    out = store.set_end("w1", f"{seg}:1", "leaves_block")
    assert out["handed_to"] == "b1_0_0" and out["owner"] == "b1_0_0" and out["reopened_blocks"] == ["b1_0_0"]
    assert status(store, "b1_0_0") == "open"
    assert store.summary("b0_0_0")["todo"]["open_ends"] == [f"{seg}:0"]
    assert store.summary("b1_0_0")["todo"]["open_ends"] == [f"{seg}:1"]
    assert store.summary("b0_0_0")["ends"] == {"open": 1, "joined": 0, "leaves_block": 1, "closed": 0}
    with pytest.raises(ValueError, match="block b1_0_0 is open; job w1 must claim it first"):
        store.set_end("w1", f"{seg}:1", "closed", "fades")  # the end is b1_0_0's work now
    edge = accepted(store, "b1_0_0", line((60, 25, 20), (95, 25, 20), 3), job="w2")
    with pytest.raises(
        ValueError, match=r"cell \[2, 0, 0\] across the face of block b1_0_0 that the end heads to is not a block"
    ):
        store.set_end("w2", f"{edge}:1", "leaves_block")
    store.set_end("w2", f"{seg}:1", "closed", "fades")
    store.set_end("w2", f"{edge}:0", "closed", "fades")
    store.set_end("w2", f"{edge}:1", "closed", "image_edge")
    assert store.summary("b1_0_0")["todo"]["open_ends"] == []
    out_of_blocks = accepted(store, "b1_0_0", line((60, 10, 10), (120, 10, 10), 3), job="w2")
    with pytest.raises(ValueError, match="no block holds"):
        store.set_end("w2", f"{out_of_blocks}:1", "leaves_block")
    assert sorted(store.summary()["todo"]["open_ends"]) == sorted(
        [f"{seg}:0", f"{out_of_blocks}:0", f"{out_of_blocks}:1"]
    )


def test_leaving_end_must_head_to_the_face(store: Store) -> None:
    """Inside its own cell an end leaves only through a face it heads to: one that is merely near is refused, and of
    two near faces the one ahead wins over the nearer one."""
    sideways = accepted(store, "b0_0_0", line((45, 25, 40), (30, 25, 40), 3))  # heads -x, 10 um from the z face
    with pytest.raises(
        ValueError, match=rf"heads along -x, where block b0_0_0 continues for 30 um: trace on from {sideways}:1"
    ):
        store.set_end("w1", f"{sideways}:1", "leaves_block")
    ahead = accepted(store, "b0_0_0", line((10, 45, 20), (40, 45, 20), 3))  # 10 um from x = 50, 5 um from y = 50
    out = store.set_end("w1", f"{ahead}:1", "leaves_block")
    assert out["handed_to"] == "b1_0_0"  # the nearest face would give b0_1_0
    slanted = accepted(store, "b0_0_0", line((40, 20, 20), (45, 45, 20), 2))  # two points: from the other end
    assert store.set_end("w1", f"{slanted}:1", "leaves_block")["handed_to"] == "b0_1_0"  # 79 degrees from x


def test_segments_box_query_uses_the_line_not_only_its_points(store: Store) -> None:
    """A two-point segment that crosses a box without a point in it is found, one that only touches a face too;
    one beside the box is not."""
    hold(store, "b0_0_0")
    seg = store.add_segment("w1", "b0_0_0", "sma", np.array([[0.0, 0, 0], [100, 0, 0]]), np.ones(2), {})
    short = store.add_segment("w1", "b0_0_0", "sma", np.array([[0.0, 20, 0], [40, 20, 0]]), np.ones(2), {})
    assert [s["id"] for s in store.segments(box=([40, -5, -5], [60, 5, 5]))] == [seg]
    assert [s["id"] for s in store.segments(box=([40, 15, -5], [60, 25, 5]))] == [short]  # touches x = 40
    assert store.segments(box=([40.1, 15, -5], [60, 25, 5])) == []
    assert store.segments(box=([40, 30, -5], [60, 40, 5])) == []
    assert store.segments(block="b1_0_0") == [] and seg in [s["id"] for s in store.segments(status="proposed")]


def test_events_log_every_write_with_its_job(store: Store) -> None:
    """Each write appends one event with its job; refused writes leave no event and no change."""
    hold(store, "b0_0_0")
    seg = store.add_segment("w1", "b0_0_0", "sma", line((5, 5, 5), (40, 5, 5), 3), np.ones(3), {})
    with pytest.raises(ValueError):
        store.set_segment("w1", seg, "accepted")
    store.claim_block("w2")
    assert events(store)[-3:] == [("w1", "claim_block"), ("w1", "add_segment"), ("w2", "claim_block")]
    assert events(store)[:2] == [("orch", "register_job"), ("w1", "register_job")]
    assert len(store.segments()) == 1


# reviews and controls


def test_reviews_need_decided_records_and_reasons(store: Store) -> None:
    """A review needs a decided record; non-confirmed verdicts need a reason; the latest current review counts."""
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    proposed = store.add_segment("w1", "b0_0_0", "sma", line((5, 20, 5), (45, 20, 5), 3), np.ones(3), {})
    (cand, pending) = store.add_candidates("orch", "b0_1_0", "sma", [{"point": [5, 55, 5]}, {"point": [9, 59, 9]}])
    hold(store, "b0_1_0", "w2")
    store.dispose_candidate("w2", cand, "dismissed", "blob")
    with pytest.raises(ValueError, match="not decided yet"):
        store.add_review("v1", proposed, "confirmed")
    with pytest.raises(ValueError, match="not decided yet"):
        store.add_review("v1", pending, "confirmed")
    for verdict in ("rejected", "uncertain"):
        with pytest.raises(ValueError, match=f"{verdict} verdict needs a reason"):
            store.add_review("v1", seg, verdict, " ")
    with pytest.raises(ValueError, match="verdict must be one of"):
        store.add_review("v1", seg, "maybe")
    with pytest.raises(ValueError, match="not found: gone.png"):
        store.add_review("v1", seg, "confirmed", evidence=["gone.png"])
    with pytest.raises(ValueError, match="no segment"):
        store.add_review("v1", "s99", "confirmed")
    first = store.add_review("v1", seg, "uncertain", "faint", evidence=["evidence.png"])
    assert first["id"] == "r1" and first["block"] == "b0_0_0" and first["evidence"] == ["evidence.png"]
    assert first["current"] is True and first["void"] is False
    out = store.segments(ids=[seg])[0]
    assert out["review"] == "uncertain" and out["review_reason"] == "faint" and out["verified"] is False
    store.add_review("v2", seg, "confirmed")
    out = store.segments(ids=[seg])[0]
    assert out["review"] == "confirmed" and out["review_reason"] == "" and out["verified"] is True
    store.add_review("v1", cand, "uncertain", "could be a short vessel")
    c = store.candidates("b0_1_0", "dismissed")[0]
    assert c["review"] == "uncertain" and c["review_reason"] == "could be a short vessel" and c["disposed_by"] == "w2"
    assert store.candidates("b0_1_0", "pending")[0]["review"] is None
    assert [r["target"] for r in store.reviews(block="b0_0_0")] == [seg, seg]
    assert store.reviews(block="b1_0_0") == []


def test_repair_rides_on_a_confirmation_until_settled(store: Store) -> None:
    """A confirmed segment verdict may carry a repair. It stays open until the segment leaves accepted, gets a new
    decision, or one of its ends really changes after the review; that change also makes the review stale, so the
    verifier looks again. A set_end that changes nothing settles nothing."""
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    (cand,) = store.add_candidates("orch", "b0_1_0", "sma", [{"point": [5, 55, 5]}])
    hold(store, "b0_1_0")
    store.dispose_candidate("w1", cand, "dismissed", "blob")
    for verdict, target in (("rejected", seg), ("uncertain", seg), ("confirmed", cand)):
        with pytest.raises(ValueError, match="a repair goes with a confirmed segment verdict only"):
            store.add_review("v1", target, verdict, "why", repair="join the end")
    store.set_end("w1", f"{seg}:0", "closed", "fades")  # before the review: does not settle it
    out = store.add_review("v1", seg, "confirmed", repair="join the last end over the 30 um gap")
    assert out["repair"] == "join the last end over the 30 um gap" and store.reviews(cand) == []
    shown = store.segments(ids=[seg])[0]
    assert shown["repair"] == "join the last end over the 30 um gap" and shown["verified"] is True
    store.set_end("w1", f"{seg}:0", "closed", "fades")  # the state it has: nothing changes
    store.set_end("w1", f"{seg}:1", "open")  # open already: nothing changes
    assert store.segments(ids=[seg])[0]["repair"] == "join the last end over the 30 um gap"
    store.set_end("w1", f"{seg}:1", "closed", "fades")  # a real change: repaired, and to be looked at again
    shown = store.segments(ids=[seg])[0]
    assert shown["repair"] is None and shown["review"] is None and shown["verified"] is False
    with sqlite3.connect(store.folder / "traces.sqlite") as db:
        assert "over the 30 um gap" in db.execute("SELECT args FROM events WHERE action = 'add_review'").fetchone()[0]
    store.add_review("v1", seg, "confirmed", repair="trace on past x = 45")
    store.set_end("w1", f"{seg}:1", "closed", "image_edge")  # a changed reason is a change
    assert store.segments(ids=[seg])[0]["repair"] is None
    store.add_review("v1", seg, "confirmed")
    store.set_end("w1", f"{seg}:1", "closed", "fades")  # no repair open: a change keeps the review current
    assert store.segments(ids=[seg])[0]["verified"] is True
    store.add_review("v1", seg, "confirmed", repair="note where the branch leaves")
    store.set_segment("w1", seg, "accepted", note="the branch leaves at x = 30")  # a new note: a new decision
    assert store.segments(ids=[seg])[0]["repair"] is None
    store.add_review("v1", seg, "confirmed", repair="split at the branch")
    store.set_segment("w1", seg, "rejected", note="it was two vessels")
    assert store.segments(ids=[seg])[0]["repair"] is None
    plain = accepted(store, "b0_0_0", line((5, 20, 5), (45, 20, 5), 3))
    store.add_review("v1", plain, "confirmed")
    assert store.segments(ids=[plain])[0]["repair"] is None and store.reviews(plain)[0]["repair"] == ""


def test_a_partner_join_counts_as_a_change_of_the_host(store: Store) -> None:
    """The automatic end-to-end join changes the host's open end too, which settles a repair open on the host."""
    host = accepted(store, "b0_0_0", line((0, 0, 0), (40, 0, 0), 3))
    store.add_review("v1", host, "confirmed", repair="join the end at x = 40")
    other = accepted(store, "b0_0_0", line((43, 20, 0), (43, 2, 0), 2))
    assert store.set_end("w1", f"{other}:1", "joined", other=host)["also_joined"] == f"{host}:1"
    assert store.segments(ids=[host])[0]["repair"] is None and store.segments(ids=[host])[0]["review"] is None


def test_the_reviewing_verifier_may_replace_the_review_note(store: Store) -> None:
    """A second review_block on a reviewed block replaces the note when the same verifier calls it; anyone else is
    refused with the name of the verifier who reviewed it."""
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    close_ends(store, seg)
    store.finish_block("w1", "b0_0_0", "one artery")
    store.add_review("v1", seg, "confirmed")
    store.review_block("v1", "b0_0_0", "fine")
    assert store.blocks("reviewed")[0]["reviewed_by"] == "v1"
    with pytest.raises(ValueError, match="block b0_0_0 was reviewed by v1; only v1 may replace its note"):
        store.review_block("v2", "b0_0_0", "my note")
    summary = store.review_block("v1", "b0_0_0", "fine; s1 is faint near x = 40")
    assert summary["block"] == "b0_0_0" and status(store, "b0_0_0") == "reviewed"
    assert store.blocks("reviewed")[0]["note"] == "fine; s1 is faint near x = 40"
    with pytest.raises(ValueError, match="block b0_1_0 is open; only traced blocks are reviewed"):
        store.review_block("v1", "b0_1_0", "x")


def test_segment_ids_do_not_show_the_order_of_creation(store: Store) -> None:
    """Ids are drawn at random from 1 to 999,999, unique, and listings follow the id number, not creation; a
    control planted last gets no telltale id."""
    hold(store, "b0_0_0")
    made = [store.add_segment("w1", "b0_0_0", "sma", line((i, 5, 5), (i, 45, 5), 2), np.ones(2), {}) for i in range(40)]
    numbers = [int(v[1:]) for v in made]
    assert len(set(made)) == 40 and all(re.fullmatch(r"s[1-9][0-9]*", v) for v in made) and max(numbers) <= 999_999
    assert numbers != sorted(numbers)  # chance of 40 random draws coming out in order: 1 in 40!
    assert [s["id"] for s in store.segments()] == sorted(made, key=lambda v: int(v[1:]))


def test_a_control_can_be_stored_under_a_drawn_id(store: Store) -> None:
    """The orchestrator draws an id first (so the control's evidence can name it) and plants under it; a taken id
    or a malformed one is refused, and only controls take an id."""
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    close_ends(store, seg)
    store.finish_block("w1", "b0_0_0", "x")
    drawn = store.draw_segment_id()
    assert re.fullmatch(r"s[1-9][0-9]*", drawn) and drawn != seg
    args = ("orch", "b0_0_0", "sma", line((5, 30, 5), (45, 30, 5), 3), np.ones(3), {}, "false", ["evidence.png"])
    planted = store.add_segment(*args, "artery", "high", "clear tube", segment_id=drawn)
    assert planted == drawn
    with pytest.raises(ValueError, match=f"segment id {drawn} is taken; draw another"):
        store.add_segment(*args, "artery", "high", "clear tube", segment_id=drawn)
    with pytest.raises(ValueError, match="must be 's' and a number"):
        store.add_segment(*args, "artery", "high", "clear tube", segment_id="x7")
    hold(store, "b0_1_0")
    with pytest.raises(ValueError, match="segment_id goes with controls only"):
        store.add_segment("w1", "b0_1_0", "sma", line((5, 60, 5), (45, 60, 5), 2), np.ones(2), {}, segment_id="s5")


def test_ids_drawn_early_and_late_come_from_one_range(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    """Whether the store holds 1 segment or 200, every id is drawn from 1 to 999,999: a late id (a control planted
    after the worker finished) is no larger than an early one."""
    bounds: list[int] = []

    def draw(top: int) -> int:
        """Record the range asked for and give the next number in turn."""
        bounds.append(top)
        return len(bounds) * 4999 % top

    monkeypatch.setattr(store_module.secrets, "randbelow", draw)
    hold(store, "b0_0_0")
    for i in range(200):
        store.add_segment("w1", "b0_0_0", "sma", line((i, 5, 5), (i, 45, 5), 2), np.ones(2), {})
    assert set(bounds) == {999_999} and len(bounds) == 200


def test_reviewed_by_is_filled_for_older_stores(store: Store) -> None:
    """A reviewed block without reviewed_by gets the job of its latest review on opening, an empty reviewed block the
    job of its latest review_block event; with neither, any verifier may replace its note."""
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    close_ends(store, seg)
    store.finish_block("w1", "b0_0_0", "x")
    store.add_review("v2", seg, "confirmed")
    store.review_block("v2", "b0_0_0", "fine")
    store.claim_block("w2", "b0_1_0")
    store.finish_block("w2", "b0_1_0", "empty")
    store.review_block("v1", "b0_1_0", "nothing here")  # an empty block: no review, one review_block event
    store._db.execute("UPDATE blocks SET reviewed_by = NULL")
    store._db.execute("UPDATE blocks SET status = 'reviewed' WHERE id = 'b3_0_1'")  # reviewed, but no review exists
    store.close()
    again = Store(store.folder)
    by = {b["id"]: b["reviewed_by"] for b in again.blocks("reviewed")}
    assert by == {"b0_0_0": "v2", "b0_1_0": "v1", "b3_0_1": None}
    with pytest.raises(ValueError, match="block b0_0_0 was reviewed by v2; only v2 may replace its note"):
        again.review_block("v1", "b0_0_0", "mine")
    again.review_block("v1", "b3_0_1", "nothing in this block")  # no reviewer known: any verifier
    assert {b["id"]: b["note"] for b in again.blocks("reviewed")}["b3_0_1"] == "nothing in this block"
    again.close()


def test_columns_added_later_reach_old_stores(store: Store) -> None:
    """A store made before the reopen note, the end marks and the repair text gets those columns when opened."""
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    store.add_review("v1", seg, "confirmed")
    for table, column in (
        ("blocks", "reopen_note"),
        ("blocks", "reviewed_by"),
        ("blocks", "sent_back_time"),
        ("blocks", "sent_back_job"),
        ("reviews", "repair"),
        ("segments", "candidate"),
        ("segments", "length_um"),
    ):
        store._db.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
    store.close()
    again = Store(store.folder)
    assert again.reviews(seg)[0]["repair"] == "" and again.segments(ids=[seg])[0]["repair"] is None
    assert again.chains()[0]["length_um"] == 40.0  # the length is measured again on opening
    assert again.blocks()[0]["reopen_note"] is None and again.blocks()[0]["reviewed_by"] is None
    assert len(again.ends()) == 2
    again.close()


def test_a_rejection_is_answered_only_by_a_new_decision(store: Store, tmp_path: Path) -> None:
    """After a current rejection a later "confirmed" does not verify the segment; a new accept does, once reviewed."""
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    store.add_review("v1", seg, "rejected", "a blob chain")
    store.add_review("v2", seg, "confirmed")
    out = store.segments(ids=[seg])[0]
    assert out["review"] == "confirmed" and out["verified"] is False
    assert store.summary("b0_0_0")["reviews"]["verified"] == 0
    assert store.export_swc("orch", tmp_path / "a.swc")["nodes"] == 0
    store.set_segment("w1", seg, "accepted", confidence="low")  # the worker's new decision
    assert store.segments(ids=[seg])[0]["review"] is None
    store.add_review("v2", seg, "confirmed")
    assert store.segments(ids=[seg])[0]["verified"] is True
    assert store.export_swc("orch", tmp_path / "a.swc")["nodes"] == 3


def test_reviews_go_stale_when_the_decision_changes(store: Store, tmp_path: Path) -> None:
    """Only reviews made after a segment's latest accept (or a change of its class or confidence) or after a
    candidate's latest disposal count; a candidate back to pending loses its reviews."""
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    close_ends(store, seg)
    (cand,) = store.add_candidates("orch", "b0_1_0", "sma", [{"point": [5, 55, 5]}])
    hold(store, "b0_1_0")
    store.dispose_candidate("w1", cand, "accepted", segment=seg)
    store.add_review("v1", seg, "confirmed")
    store.add_review("v1", cand, "confirmed")
    store.set_segment("w1", seg, "accepted", evidence=[str(store.folder / "evidence.png")])  # evidence only
    assert store.segments(ids=[seg])[0]["review"] == "confirmed"
    store.set_segment("w1", seg, "accepted", vessel_class="vein")  # a new decision
    out = store.segments(ids=[seg])[0]
    assert out["review"] is None and out["review_reason"] is None and out["verified"] is False
    assert [r["current"] for r in store.reviews(seg)] == [False]
    assert store.summary("b0_0_0")["reviews"]["unreviewed"] == 1
    assert store.export_swc("orch", tmp_path / "a.swc")["nodes"] == 0
    store.set_segment("w1", seg, "rejected", note="a fold")
    c = store.candidates(block="b0_1_0")[0]
    assert c["disposition"] == "pending" and c["review"] is None  # back to pending: its review is gone
    store.set_segment("w1", seg, "accepted")
    assert store.segments(ids=[seg])[0]["review"] is None
    store.add_review("v1", seg, "confirmed")
    assert [r["current"] for r in store.reviews(seg)] == [False, True]
    assert store.export_swc("orch", tmp_path / "a.swc")["nodes"] == 3
    store.dispose_candidate("w1", cand, "dismissed", "blob")
    store.add_review("v1", cand, "rejected", "a real vessel")
    store.dispose_candidate("w1", cand, "accepted", segment=seg)
    assert store.candidates(block="b0_1_0")[0]["review"] is None


def test_void_reviews_make_a_reviewer_count_for_nothing(store: Store) -> None:
    """Voided reviews stay as history but stop counting; a reviewed block goes back to traced."""
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    close_ends(store, seg)
    store.finish_block("w1", "b0_0_0", "x")
    store.add_review("v1", seg, "confirmed")
    store.review_block("v1", "b0_0_0", "ok")
    with pytest.raises(ValueError, match="needs a reason"):
        store.void_reviews("orch", "v1", "b0_0_0", "")
    with pytest.raises(ValueError, match="void_reviews is for: orchestrator"):
        store.void_reviews("v2", "v1", "b0_0_0", "failed controls")
    assert store.void_reviews("orch", "v1", "b0_0_0", "failed controls") == {"voided": 1, "block_status": "traced"}
    (review,) = store.reviews(seg)
    assert review["void"] is True and review["current"] is False
    assert store.segments(ids=[seg])[0]["review"] is None and status(store, "b0_0_0") == "traced"
    store.add_review("v2", seg, "confirmed")
    store.review_block("v2", "b0_0_0", "ok")
    assert status(store, "b0_0_0") == "reviewed"


def test_controls_look_like_accepted_segments(store: Store, tmp_path: Path) -> None:
    """Nothing a worker or verifier reads tells a control apart: fields, ends, summary, messages and events."""
    real = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3), vessel_class="artery")
    close_ends(store, real)
    with pytest.raises(ValueError, match="controls are planted in traced blocks only"):
        plant(store, "b0_0_0", line((5, 30, 5), (45, 30, 5), 3))
    store.finish_block("w1", "b0_0_0", "one artery")
    with pytest.raises(ValueError, match="needs evidence files and a note"):
        store.add_segment("orch", "b0_0_0", "sma", line((5, 30, 5), (45, 30, 5), 3), np.ones(3), {}, "false",
                          ["evidence.png"], "artery", "high", "")  # fmt: skip
    with pytest.raises(ValueError, match="vessel_class must be one of"):
        store.add_segment("orch", "b0_0_0", "sma", line((5, 30, 5), (45, 30, 5), 3), np.ones(3), {}, "false")
    control = plant(store, "b0_0_0", line((5, 30, 5), (45, 30, 5), 3))
    shown = {s["id"]: s for s in store.segments(block="b0_0_0")}
    fields = ("status", "class", "confidence", "job", "channel", "block", "measures", "review", "verified")
    assert {k: shown[control][k] for k in fields} == {k: shown[real][k] for k in fields}
    assert "control" not in shown[control] and shown[control]["note"] and shown[control]["evidence"]
    assert sorted((e["segment"], e["state"], e["reason"], e["job"]) for e in store.ends("b0_0_0")) == sorted(
        [(real, "closed", "fades", "w1")] * 2 + [(control, "closed", "fades", "w1")] * 2
    )
    summary = store.summary("b0_0_0")
    assert summary["accepted_length_um"] == {"artery": 80.0} and summary["segments"]["accepted"] == 2
    assert summary["ends"]["closed"] == 4 and summary["reviews"]["unreviewed"] == 2
    hidden = store.summary("b0_0_0", reveal_controls=True)
    assert hidden["accepted_length_um"] == {"artery": 40.0} and hidden["segments"]["accepted"] == 1
    store.add_review("v1", real, "confirmed")
    with pytest.raises(ValueError, match=f"1 accepted segments without a review: {control}$"):
        store.review_block("v1", "b0_0_0", "x")
    with pytest.raises(ValueError, match="block b0_0_0 holds live controls; retire the block's controls first"):
        store.reopen_block("orch", "b0_0_0", "rework")
    with sqlite3.connect(store.folder / "traces.sqlite") as db:
        logged = " ".join(a + r for a, r in db.execute("SELECT args, result FROM events"))
    assert '"control"' not in logged and '"false"' not in logged
    assert store.export_tables("orch", tmp_path / "n.csv", tmp_path / "s.csv", verified_only=False)["segments"] == 2


def test_retire_controls_and_report_verdicts_held_at_the_reveal(store: Store, tmp_path: Path) -> None:
    """control_report counts the verdict each verifier held when it was first shown the notes of the block; retired
    controls disappear, the ends joined to them and the candidates accepted onto them return as work, and their
    blocks reopen."""
    real = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    close_ends(store, real)
    store.finish_block("w1", "b0_0_0", "x")
    true = plant(store, "b0_0_0", line((5, 30, 5), (45, 30, 5), 3), "true")
    false = plant(store, "b0_0_0", line((5, 45, 5), (45, 45, 5), 3), "false")
    (cand,) = store.add_candidates("orch", "b1_0_0", "sma", [{"point": [60, 45, 5]}])
    branch = accepted(store, "b1_0_0", line((60, 45, 5), (48, 45, 5), 2), job="w2")
    # a neighbour built on a control (a worker can no longer name one; an older store may hold such links)
    store._db.execute("UPDATE candidates SET disposition = 'accepted', segment = ? WHERE id = ?", (false, cand))
    store._db.execute("UPDATE ends SET state = 'joined', other = ? WHERE id = ?", (false, f"{branch}:1"))
    store.set_end("w2", f"{branch}:0", "closed", "fades")
    store.finish_block("w2", "b1_0_0", "x")
    store.add_review("v1", true, "confirmed")
    store.add_review("v1", false, "confirmed")  # a false alarm ...
    store.record_reveal("v1", real)  # ... held when v1 is shown the notes of the block ...
    store.add_review("v1", false, "rejected", "no tube")  # ... that later verdicts cannot undo
    store.add_review("v2", true, "uncertain", "faint")
    store.add_review("v2", false, "rejected", "no tube")
    assert store.segments(ids=[false])[0]["review"] == "rejected"  # elsewhere the latest verdict counts
    report = store.control_report("b0_0_0")
    assert report["v1"] == {
        "chains_seen": 2,
        "true_chains": 1,
        "true_confirmed": 1,
        "true_rejected": 0,
        "true_mixed": 0,
        "true_uncertain": 0,
        "false_chains": 1,
        "false_confirmed": 1,
        "false_rejected": 0,
        "false_mixed": 0,
        "false_uncertain": 0,
        "hit_rate": 1.0,
        "false_alarm_rate": 1.0,
        "misses": [{"chain": false, "control": "false", "verdict": "confirmed"}],
        "changed_after_reveal": [{"id": false, "control": "false", "before": "confirmed", "after": "rejected"}],
        "by_segment": {
            "controls_seen": 2,
            "true_seen": 1,
            "true_confirmed": 1,
            "false_seen": 1,
            "false_rejected": 0,
            "false_confirmed": 1,
            "hit_rate": 1.0,
            "false_alarm_rate": 1.0,
            "misses": [{"id": false, "control": "false", "verdict": "confirmed"}],
        },
        "chains": sorted(
            [
                {"chain": true, "control": "true", "members": [true], "verdict": "confirmed"},
                {"chain": false, "control": "false", "members": [false], "verdict": "confirmed"},
            ],
            key=lambda c: int(c["chain"][1:]),
        ),
    }
    assert report["v2"]["hit_rate"] == 0.0 and report["v2"]["false_alarm_rate"] == 0.0
    assert report["v2"]["changed_after_reveal"] == []
    assert report["v2"]["misses"] == [{"chain": true, "control": "true", "verdict": "uncertain"}]
    assert store.control_report("b1_1_0") == {}
    out = store.retire_controls("orch", "b0_0_0")
    assert sorted(out["retired"]) == sorted([true, false]) and out["reopened_ends"] == [f"{branch}:1"]
    assert out["pending_candidates"] == [cand] and out["reopened_blocks"] == ["b1_0_0"]
    assert status(store, "b0_0_0") == "traced" and status(store, "b1_0_0") == "open"
    assert sorted(s["id"] for s in store.segments()) == sorted([real, branch])
    assert {s["id"]: s["status"] for s in store.segments(reveal_controls=True)} == {
        real: "accepted",
        true: "retired",
        false: "retired",
        branch: "accepted",
    }
    assert store.control_report("b0_0_0")["v1"]["false_alarm_rate"] == 1.0
    with pytest.raises(ValueError, match="no segment"):
        store.add_review("v1", true, "confirmed")
    assert store.reopen_block("orch", "b0_0_0", "rework after the review")["status"] == "open"
    store.claim_block("w1", "b0_0_0")  # rework is possible again
    assert store.export_swc("orch", tmp_path / "c.swc", verified_only=False)["nodes"] == 3 + 2


# threads, processes and other cases


def test_segments_added_from_two_connections_at_once_get_distinct_ids(tmp_path: Path) -> None:
    """Two workers, each with its own connection and block, adding 30 segments at once get 60 distinct ids."""
    s = new_store(tmp_path, np.full((10, 5, 5), 3, dtype=np.uint8))
    s.claim_block("w1", "b0_0_0")
    s.claim_block("w2", "b1_0_0")
    made: dict[str, list[str]] = {}

    def worker(job: str, block: str, x: float) -> None:
        """Add 30 segments through an own connection."""
        own = Store(tmp_path)
        made[job] = [
            own.add_segment(job, block, "sma", line((x + i, 1, 1), (x + i, 40, 1), 3), np.ones(3), {"i": i})
            for i in range(30)
        ]
        own.close()

    threads = [threading.Thread(target=worker, args=a) for a in (("w1", "b0_0_0", 0.0), ("w2", "b1_0_0", 50.0))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ids = made["w1"] + made["w2"]
    assert len(set(ids)) == 60 and all(re.fullmatch(r"s[1-9][0-9]*", v) and int(v[1:]) <= 999_999 for v in ids)
    stored = {x["id"]: x for x in s.segments()}
    assert all(stored[v]["job"] == job for job in made for v in made[job])
    assert [stored[v]["measures"]["i"] for v in made["w1"]] == list(range(30))
    assert sum(action == "add_segment" for _, action in events(s)) == 60
    s.close()


PROCESS = """
import sys
import numpy as np
from vessel_trace.store import Store
folder, job, phase = sys.argv[1], sys.argv[2], sys.argv[3]
s = Store(folder)
if phase == "open":
    s.register_job(job, "worker")
else:
    done = []
    for _ in range(10):
        s.close()
        s = Store(folder)
        block = s.claim_block(job)
        seg = s.add_segment(job, block["id"], "sma", np.array([[1.0, 1, 1], [9, 9, 9]]), np.ones(2), {})
        s.set_segment(job, seg, "rejected", note="test")
        s.finish_block(job, block["id"], "test")
        done.append(block["id"] + "," + seg)
    print(";".join(done))
s.close()
"""


def test_separate_processes_open_claim_and_write_at_once(tmp_path: Path) -> None:
    """Six processes create and open one store at the same moment, then each reopens it ten times to claim a block,
    add, reject and finish: every block is claimed once, every id is unique and the database stays sound."""

    def run(phase: str) -> list[str]:
        """Start the six processes at once and return their outputs (each must succeed)."""
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", PROCESS, str(tmp_path), f"p{i}", phase],
                cwd=REPO,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for i in range(6)
        ]
        outs = [p.communicate(timeout=300) for p in procs]
        assert all(p.returncode == 0 for p in procs), [err for _, err in outs]
        return [out.strip() for out, _ in outs]

    run("open")  # no store yet: the processes race to create it
    s = Store(tmp_path)
    assert sorted(j for j, r in s.jobs().items() if r == "worker") == [f"p{i}" for i in range(6)]
    s.register_job("orch", "orchestrator")
    s.make_blocks("orch", np.full((40, 40, 10), 3, dtype=np.uint8), (10.0, 10.0, 10.0), (3,), 50.0, 0.0)
    pairs = [p.split(",") for out in run("write") for p in out.split(";")]
    blocks, segs = [b for b, _ in pairs], [x for _, x in pairs]
    assert len(blocks) == 60 and len(set(blocks)) == 60 and len(set(segs)) == 60
    assert all(re.fullmatch(r"s[1-9][0-9]*", v) and int(v[1:]) <= 999_999 for v in segs)
    assert len(s.blocks("traced")) == 60 and {x["status"] for x in s.segments()} == {"rejected"}
    assert s._db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert sum(a == "finish_block" for _, a in events(s)) == 60
    s.close()


def test_reaccepting_a_rejected_segment_brings_its_ends_back(store: Store) -> None:
    """A rejected segment accepted again gets its ends back with their old states and is unreviewed again."""
    seg = accepted(store, "b0_0_0", line((5, 5, 5), (45, 5, 5), 3))
    store.set_end("w1", f"{seg}:0", "closed", "fades")
    store.add_review("v1", seg, "confirmed")
    store.set_segment("w1", seg, "rejected", note="unsure")
    assert store.ends() == []
    out = store.set_segment("w1", seg, "accepted")
    assert out["class"] == "artery" and out["review"] is None
    assert [(e["id"], e["state"]) for e in store.ends()] == [(f"{seg}:0", "closed"), (f"{seg}:1", "open")]


def test_end_handed_on_through_three_blocks_with_end_to_end_joins(store: Store, tmp_path: Path) -> None:
    """A -> B -> C: an end handed to B is continued there by a segment joined end to end (both ends at once) whose
    far end, near B's face, leaves to C; the export merges the two ends into one node."""
    first = accepted(store, "b0_0_0", line((20, 20, 20), (55, 20, 20), 2))  # ends in b1_0_0
    assert store.set_end("w1", f"{first}:1", "leaves_block")["handed_to"] == "b1_0_0"
    store.set_end("w1", f"{first}:0", "closed", "fades")
    second = accepted(store, "b1_0_0", line((56, 22, 20), (75, 48, 20), 2), job="w2")  # 2 um below the y face
    out = store.set_end("w2", f"{first}:1", "joined", other=second)
    assert out["also_joined"] == f"{second}:0" and out["join_point"] == [56.0, 22.0, 20.0] and out["join_at"] == [0, 0]
    assert out["distance_um"] == pytest.approx(np.sqrt(5.0), abs=1e-3)
    back = next(e for e in store.ends(state="joined") if e["id"] == f"{second}:0")
    assert back["id"] == f"{second}:0" and back["other"] == first and back["join_point"] == [55.0, 20.0, 20.0]
    assert back["join_at"] == [0, 1.0]
    out = store.set_end("w2", f"{second}:1", "leaves_block")
    assert out["handed_to"] == "b1_1_0" and out["owner"] == "b1_1_0"
    assert store.summary("b1_0_0")["todo"]["open_ends"] == []
    assert store.summary("b1_1_0")["todo"]["open_ends"] == [f"{second}:1"]
    hold(store, "b1_1_0", "w3")
    store.set_end("w3", f"{second}:1", "closed", "fades")
    assert store.summary()["todo"]["open_ends"] == []
    nodes_csv, segments_csv = tmp_path / "n.csv", tmp_path / "s.csv"
    out = store.export_tables("orch", nodes_csv, segments_csv, verified_only=False)
    assert out == {"nodes": 3, "segments": 2}
    nodes = np.loadtxt(nodes_csv, delimiter=",", skiprows=1)
    # both ends are joined ends; the shared node sits at the end of the segment whose id has the smaller number
    shared = [55.0, 20.0, 20.0] if int(first[1:]) < int(second[1:]) else [56.0, 22.0, 20.0]
    assert sorted(nodes[:, 5].tolist()) == [1, 1, 2] and nodes[nodes[:, 5] == 2, 1:4].tolist() == [shared]


def test_export_tables_shares_join_nodes(store: Store, tmp_path: Path) -> None:
    """A T join inserts a node into the host line, at the host's position even when the joined segment comes first;
    a join within 1 um of a host point uses that point; columns keep x, y and z apart."""
    branch = accepted(store, "b0_0_0", line((40, 50, 2), (40, 10, 2), 2), radius=3.0, vessel_class="vein")
    host = accepted(store, "b0_0_0", line((0, 0, 2), (100, 0, 2), 5), radius=5.0)
    near = accepted(store, "b0_0_0", line((75.5, 40, 2), (75.5, 12, 2), 2), radius=2.0)
    store.set_end("w1", f"{branch}:1", "joined", other=host)
    store.set_end("w1", f"{near}:1", "joined", other=host)
    nodes_csv, segments_csv = tmp_path / "n.csv", tmp_path / "s.csv"
    assert store.export_tables("orch", nodes_csv, segments_csv) == {"nodes": 0, "segments": 0}  # nothing verified
    assert store.export_tables("orch", nodes_csv, segments_csv, False) == {"nodes": 8, "segments": 7}
    nodes = np.loadtxt(nodes_csv, delimiter=",", skiprows=1)
    rows = [r.split(",") for r in segments_csv.read_text().splitlines()]
    assert rows[0] == [
        "segment_id",
        "start_node",
        "end_node",
        "diameter_um",
        "length_um",
        "branch_id",
        "vessel_class",
        "confidence",
        "channel",
        "radius_median_um",
        "radius_half_median_um",
    ]
    pieces = rows[1:]
    assert all(p[9:] == ["", ""] for p in pieces)  # these segments carry no radius measures
    assert (nodes[:, 2] <= 50).all() and (nodes[:, 3] == 2).all()  # y and z in their own columns
    joint = np.flatnonzero(np.abs(nodes[:, 1:4] - [40, 0, 2]).sum(axis=1) < 1e-9)
    assert len(joint) == 1 and nodes[joint[0], 5] == 3 and nodes[joint[0], 4] == 5.0
    assert not (np.abs(nodes[:, 1:4] - [40, 10, 2]).sum(axis=1) < 1e-9).any()  # the joined end moved onto the host
    assert nodes[np.flatnonzero(np.abs(nodes[:, 1:4] - [75, 0, 2]).sum(axis=1) < 1e-9)[0], 5] == 3
    length: dict[str, float] = {}
    for p in pieces:
        length[p[5]] = length.get(p[5], 0.0) + float(p[4])
    assert length == pytest.approx({host[1:]: 100.0, branch[1:]: 50.0, near[1:]: 40.0 + 0.5**2 / 80}, abs=1e-3)
    vein = [p for p in pieces if p[6] == "vein"]
    assert len(vein) == 1 and float(vein[0][3]) == 8.0 and int(vein[0][2]) == joint[0] + 1
    assert sorted(nodes[:, 5].astype(int).tolist()) == [1, 1, 1, 1, 2, 2, 3, 3]


def test_export_tables_give_both_median_radii(store: Store, tmp_path: Path) -> None:
    """Every piece row carries its trace's median of the stored radius and by half maximum, beside the diameter
    from the stored per-point radii."""
    hold(store, "b0_0_0")
    measures = {"radius_median_um": 4.5, "radius_half_median_um": 3.25}
    seg = store.add_segment("w1", "b0_0_0", "sma", line((5, 5, 5), (45, 5, 5), 3), np.full(3, 4.0), measures)
    store.set_segment("w1", seg, "accepted", "vein", "high", evidence=["evidence.png"])
    store.export_tables("orch", tmp_path / "n.csv", tmp_path / "s.csv", verified_only=False)
    rows = [r.split(",") for r in (tmp_path / "s.csv").read_text().splitlines()[1:]]
    assert len(rows) == 2 and all(r[3] == "8.000000" and r[9:] == ["4.500000", "3.250000"] for r in rows)


def test_export_swc_writes_loops_as_node_copies(store: Store, tmp_path: Path) -> None:
    """A triangle of joined verified segments becomes one SWC tree with one copied node closing the loop, with radii
    (not diameters) and the custom type codes; segments that are not verified are left out by default."""
    a = accepted(store, "b0_0_0", np.array([[0.0, 0, 0], [100, 0, 0]]), radius=4.0, vessel_class="artery")
    b = accepted(store, "b0_0_0", np.array([[100.0, 0, 0], [50, 80, 0]]), radius=4.0, vessel_class="vein")
    c = accepted(store, "b0_0_0", np.array([[50.0, 80, 0], [0, 0, 0]]), radius=4.0, vessel_class="capillary")
    store.set_end("w1", f"{b}:0", "joined", other=a)
    store.set_end("w1", f"{c}:0", "joined", other=b)
    store.set_end("w1", f"{c}:1", "joined", other=a)
    path = tmp_path / "t.swc"
    assert store.export_swc("orch", path) == {"nodes": 0, "trees": 0, "loop_copies": 0}
    store.add_review("v1", a, "confirmed")
    store.add_review("v1", b, "uncertain", "faint")
    assert store.export_swc("orch", path) == {"nodes": 2, "trees": 1, "loop_copies": 0}
    store.add_review("v1", b, "confirmed")
    store.add_review("v1", c, "confirmed")
    assert store.export_swc("orch", path) == {"nodes": 4, "trees": 1, "loop_copies": 1}
    table = np.loadtxt(path, comments="#")
    assert table[:, 0].tolist() == [1, 2, 3, 4] and table[0, 6] == -1 and (table[1:, 6] >= 1).all()
    assert (table[:, 5] == 4.0).all()
    edges = {frozenset((tuple(r[2:5]), tuple(table[int(r[6]) - 1, 2:5]))) for r in table[1:]}
    corners = [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (50.0, 80.0, 0.0)]
    assert edges == {frozenset((corners[i], corners[j])) for i, j in ((0, 1), (1, 2), (2, 0))}
    assert set(table[:, 1]) <= {5, 6, 7}  # node types come from the segment that owns the point
    assert "artery 5, vein 6, capillary 7, lymphatic 8" in path.read_text().splitlines()[0]
    assert store.export_swc("orch", path, verified_only=False) == {"nodes": 4, "trees": 1, "loop_copies": 1}


def test_export_of_an_empty_store_and_nan_in_measures(store: Store, tmp_path: Path) -> None:
    """Exports of a store without segments write headers only; NaN in measures is stored as null (strict JSON)."""
    assert store.export_tables("orch", tmp_path / "n.csv", tmp_path / "s.csv") == {"nodes": 0, "segments": 0}
    assert (tmp_path / "n.csv").read_text() == "node_id,x_um,y_um,z_um,radius_um,degree\n"
    assert len((tmp_path / "s.csv").read_text().splitlines()) == 1
    assert store.export_swc("orch", tmp_path / "e.swc", False) == {"nodes": 0, "trees": 0, "loop_copies": 0}
    assert len((tmp_path / "e.swc").read_text().splitlines()) == 2
    measures = {"contrast": float("nan"), "profile": np.array([1.0, np.nan, np.inf]), "weakest": {"index": np.int64(2)}}
    hold(store, "b0_0_0")
    seg = store.add_segment("w1", "b0_0_0", "sma", line((5, 5, 5), (45, 5, 5), 3), np.ones(3), measures)
    with sqlite3.connect(store.folder / "traces.sqlite") as db:
        raw = db.execute("SELECT measures FROM segments WHERE id = ?", (seg,)).fetchone()[0]
        logged = db.execute("SELECT args FROM events WHERE action = 'add_segment'").fetchone()[0]
    for text in (raw, logged):
        json.loads(text, parse_constant=lambda c: pytest.fail(f"non-strict JSON constant {c}"))
    assert store.segments()[0]["measures"] == {"contrast": None, "profile": [1.0, None, None], "weakest": {"index": 2}}


# score


def write_truth(folder: Path, nodes: list[tuple], edges: list[tuple], tag: str = "tree") -> tuple[Path, Path]:
    """Write a truth tree in the column layout of tree.nodes.csv / tree.segments.csv.

    Args:
        folder: output folder.
        nodes: (x, y, z, radius) per node; node ids start at 1; a radius of None is written empty.
        edges: (start node id, end node id) per segment.
        tag: file name stem.

    Returns:
        (nodes csv, segments csv).
    """
    nodes_csv, segments_csv = folder / f"{tag}.nodes.csv", folder / f"{tag}.segments.csv"
    lines = ["node_id,x_um,y_um,z_um,radius_um,tree_id,degree,node_type,neighbor_ids,bc_flow_nl_min"]
    lines += [f"{i + 1},{x},{y},{z},{'' if r is None else r},1,2,path,1;3," for i, (x, y, z, r) in enumerate(nodes)]
    nodes_csv.write_text("\n".join(lines) + "\n")
    lines = ["segment_id,start_node,end_node,diameter_um,length_um,branch_id"]
    lines += [f"{i + 1},{a},{b},1,1,1" for i, (a, b) in enumerate(edges)]
    segments_csv.write_text("\n".join(lines) + "\n")
    return nodes_csv, segments_csv


def trace(a: tuple, b: tuple, count: int = 2, radius: float = 4.0) -> dict:
    """A traced segment dict as `Store.segments(reveal_controls=True)` gives it (not a control).

    Args:
        a, b: end points.
        count: number of points.
        radius: radius at every point.

    Returns:
        Dict with points, radius_um and control.
    """
    return {"points": line(a, b, count), "radius_um": np.full(count, radius), "control": None}


def straight_truth(tmp_path: Path, radius: float = 5.0) -> tuple[Path, Path]:
    """Truth line along x from 0 to 200 um, nodes every 50 um, stored with reversed edge directions."""
    return write_truth(tmp_path, [(x, 0, 0, radius) for x in range(0, 201, 50)], [(2, 1), (2, 3), (4, 3), (4, 5)])


TRACES = [trace((0, 10, 0), (100, 10, 0), 11), trace((100, 40, 0), (200, 40, 0), 6)]
BOX = ([-1, -60, -60], [201, 60, 60])


def test_score_recall_precision_and_runs(tmp_path: Path) -> None:
    """Known overlap: the truth is found up to x = 100 + sqrt(15^2 - 10^2); the far trace is 40 um off; matched
    samples lie 10 um from the truth centre with radius 4 against 5."""
    reach = 100 + np.sqrt(125.0)
    out = score(*straight_truth(tmp_path), TRACES, BOX)
    assert out["truth_length_um"] == pytest.approx(200.0) and out["traced_length_um"] == pytest.approx(200.0)
    assert out["recall"] == pytest.approx(reach / 200, abs=0.01) and out["precision"] == pytest.approx(0.5, abs=0.01)
    assert out["centre_error_um"] == {"median": pytest.approx(10.0, abs=0.01), "p90": pytest.approx(10.0, abs=0.01)}
    assert out["radius_ratio"] == {"median": 0.8, "p10": 0.8, "p90": 0.8}
    (missed,) = out["missed"]  # one run across the truth nodes at x = 150
    assert missed["length_um"] == pytest.approx(200 - reach, abs=2.0)
    np.testing.assert_allclose(sorted(missed["ends"]), [[reach, 0, 0], [200, 0, 0]], atol=2.0)
    (extra,) = out["extra"]
    assert extra["length_um"] == pytest.approx(100.0, abs=0.01)
    np.testing.assert_allclose(sorted(extra["ends"]), [[100, 40, 0], [200, 40, 0]], atol=1.5)
    with pytest.raises(ValueError, match="needs a 'control' key"):
        score(*straight_truth(tmp_path), [{"points": line((0, 0, 0), (1, 0, 0), 2), "radius_um": np.ones(2)}], BOX)


def test_score_truth_radius_widens_the_tolerance_and_box_clips(tmp_path: Path) -> None:
    """A 45 um truth radius makes the 40 um offset trace match; a box keeps only the lengths inside it."""
    out = score(*straight_truth(tmp_path, radius=45.0), TRACES, BOX)
    assert out["recall"] == pytest.approx(1.0) and out["precision"] == pytest.approx(1.0)
    assert out["missed"] == [] and out["extra"] == []
    out = score(*straight_truth(tmp_path), TRACES, ([50, -60, -60], [150, 60, 60]))
    assert out["truth_length_um"] == pytest.approx(100.0) and out["traced_length_um"] == pytest.approx(100.0)
    assert out["recall"] == pytest.approx((np.sqrt(125.0) + 50) / 100, abs=0.02)
    assert out["precision"] == pytest.approx(0.5, abs=0.02)


def test_score_uses_every_truth_point_within_reach(tmp_path: Path) -> None:
    """A trace inside a wide vessel is on the truth even when a thin vessel's centre line lies nearer."""
    nodes = [(0, 0, 0, 45), (200, 0, 0, 45), (0, 50, 0, 2), (200, 50, 0, 2)]
    out = score(*write_truth(tmp_path, nodes, [(1, 2), (3, 4)]), [trace((0, 30, 0), (200, 30, 0))], BOX)
    assert out["precision"] == pytest.approx(1.0)
    assert out["centre_error_um"]["median"] == pytest.approx(20.0, abs=0.01)  # to the nearest centre line: the thin
    assert out["radius_ratio"]["median"] == pytest.approx(2.0)


def test_score_takes_truth_just_outside_the_box(tmp_path: Path) -> None:
    """A trace inside the box confirmed by truth 10 um beyond the box face; a missing truth radius is the tolerance."""
    truth = write_truth(tmp_path, [(0, 0, 65, 3), (200, 0, 65, 3), (0, 9, 0, None), (5, 9, 0, 3)], [(1, 2), (3, 4)])
    out = score(*truth, [trace((0, 0, 55), (200, 0, 55))], BOX)
    assert out["precision"] == pytest.approx(1.0)
    out = score(*truth, [trace((0, 0, 55), (200, 0, 55)), trace((0, 21, 0), (5, 21, 0))], BOX)  # 12 um from it
    assert out["traced_length_um"] == pytest.approx(205.0) and out["precision"] == pytest.approx(1.0)


def test_score_runs_stop_at_box_cuts_and_at_30_um(tmp_path: Path) -> None:
    """Two truth pieces that meet only outside the box are two runs; a 40 um run is listed, a 25 um one is not."""
    truth = write_truth(tmp_path, [(0, 0, 0, 3), (100, 0, 0, 3), (50, 200, 0, 3)], [(3, 1), (3, 2)], "cut")
    out = score(*truth, [], ([-10, -10, -10], [110, 60, 10]))
    inside = np.hypot(15, 60)
    assert [r["length_um"] for r in out["missed"]] == pytest.approx([inside, inside], abs=0.01)
    truth = write_truth(tmp_path, [(0, 0, 0, 3), (40, 0, 0, 3), (0, 30, 0, 3), (25, 30, 0, 3)], [(1, 2), (3, 4)], "lim")
    out = score(*truth, [], ([-10, -10, -10], [110, 60, 10]))
    assert [r["length_um"] for r in out["missed"]] == pytest.approx([40.0], abs=0.01)


def test_score_without_traces_misses_a_branching_tree_as_one_run(tmp_path: Path) -> None:
    """With no traces recall is 0, precision undefined and a Y-shaped truth is one missed run; an empty truth table
    scores without warnings."""
    nodes = [(0, 0, 0, 3), (100, 0, 0, 3), (200, 50, 0, 3), (200, -30, 0, 3)]
    out = score(*write_truth(tmp_path, nodes, [(1, 2), (2, 3), (2, 4)]), [], ([-10, -100, -10], [300, 100, 10]))
    assert out["recall"] == 0.0 and out["precision"] is None and out["extra"] == []
    assert out["centre_error_um"] == {"median": None, "p90": None}
    (run,) = out["missed"]
    assert run["length_um"] == pytest.approx(100 + np.hypot(100, 50) + np.hypot(100, 30), abs=0.01)
    np.testing.assert_allclose(sorted(run["ends"]), [[0, 0, 0], [200, 50, 0]], atol=1.5)
    with pytest.raises(ValueError, match="low < high"):
        score(*write_truth(tmp_path, nodes, [(1, 2)]), [], ([0, 0, 0], [0, 1, 1]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = score(*write_truth(tmp_path, nodes[:1], [], "empty"), [trace((0, 2, 0), (200, 2, 0))], BOX)
    assert out["truth_length_um"] == 0 and out["recall"] is None and out["precision"] is None  # no hand tracing


def test_within_reach_is_exact() -> None:
    """The binned reach search gives the brute-force answer, also for points between a bin's lowest and highest
    reach."""
    ref, reach = np.array([[0.0, 0, 0], [1000, 0, 0]]), np.array([45.0, 15.0])
    queries = np.array([[44.0, 0, 0], [46, 0, 0], [1014, 0, 0], [1016, 0, 0]])
    assert _within_reach(queries, ref, reach).tolist() == [True, False, True, False]
    rng = np.random.default_rng(7)
    ref, reach = rng.uniform(0, 400, (300, 3)), rng.uniform(15, 120, 300)
    queries = rng.uniform(-50, 450, (2000, 3))
    brute = (np.linalg.norm(queries[:, None] - ref[None], axis=2) <= reach[None]).any(axis=1)
    assert 0.2 < brute.mean() < 0.95 and (_within_reach(queries, ref, reach) == brute).all()
    assert _within_reach(queries, ref[:0], reach[:0]).sum() == 0
    ref, reach = np.array([[0.0, 0, 0], [1000, 0, 0]]), np.array([45.0, 15.0])
    exact = np.array([[45.0, 0, 0], [1015, 0, 0], [0, 45.000001, 0]])  # exactly at the reach, and just beyond
    assert _within_reach(exact, ref, reach).tolist() == [True, True, False]


def test_score_radius_ratios_by_segment_for_both_rules(tmp_path: Path) -> None:
    """Per matched segment, the stored median radius (and the half-maximum one) over the hand radius at its
    matched samples; segments without the measure or without a match are left out."""
    measured = [
        trace((0, 10, 0), (100, 10, 0)) | {"measures": {"radius_median_um": 4.0, "radius_half_median_um": 3.0}},
        trace((100, 12, 0), (200, 12, 0)) | {"measures": {"radius_median_um": 6.0}},
        trace((0, 50, 0), (200, 50, 0)) | {"measures": {"radius_median_um": 9.0, "radius_half_median_um": 9.0}},
    ]  # the last one lies 50 um off the truth (radius 5): no match
    out = score(*straight_truth(tmp_path), measured, BOX)
    assert out["radius_ratio_by_segment"] == {"median": 1.0, "p10": 0.84, "p90": 1.16, "segments": 2}
    assert out["radius_half_ratio_by_segment"] == {"median": 0.6, "p10": 0.6, "p90": 0.6, "segments": 1}
    assert out["radius_ratio"]["median"] == pytest.approx(0.8)  # per point: radius 4 of the traces over 5
    empty = score(*straight_truth(tmp_path), [trace((0, 10, 0), (100, 10, 0))], BOX)
    assert empty["radius_half_ratio_by_segment"] == {"median": None, "p10": None, "p90": None, "segments": 0}


def test_score_checks_its_tolerance_and_skips_controls(tmp_path: Path) -> None:
    """The tolerance must be a finite positive distance; control dicts are left out of the traced length."""
    truth = straight_truth(tmp_path)
    for bad in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tolerance_um must be a finite positive distance"):
            score(*truth, TRACES, BOX, tolerance_um=bad)
    control = trace((0, 50, 0), (200, 50, 0)) | {"control": "false"}
    assert score(*truth, [*TRACES, control], BOX)["traced_length_um"] == pytest.approx(200.0)


def test_score_centre_error_p90_and_the_run_minimum(tmp_path: Path) -> None:
    """A trace drifting from 0 to 20 um off a wide truth line has centre errors spread evenly: median 10, p90 18; a
    27 um missed run is shorter than the 30 um minimum."""
    out = score(*straight_truth(tmp_path, radius=45.0), [trace((0, 0, 0), (200, 20, 0), 41)], BOX)
    assert out["centre_error_um"]["median"] == pytest.approx(10.0, abs=0.3)
    assert out["centre_error_um"]["p90"] == pytest.approx(18.0, abs=0.3)
    truth = write_truth(tmp_path, [(0, 0, 0, 3), (27, 0, 0, 3)], [(1, 2)], "short")
    assert score(*truth, [], BOX)["missed"] == []


def test_score_reaches_across_the_box_face_both_ways(tmp_path: Path) -> None:
    """A trace just outside the box finds truth inside it; truth outside the box by more than the tolerance but
    within its own radius confirms a trace inside."""
    truth = write_truth(tmp_path, [(0, 0, 55, 3), (200, 0, 55, 3)], [(1, 2)], "inside")
    assert score(*truth, [trace((0, 0, 65), (200, 0, 65))], BOX)["recall"] == pytest.approx(1.0)
    nodes = [(0, 0, 90, 40), (200, 0, 90, 40), (0, -50, 0, 3), (10, -50, 0, 3)]
    truth = write_truth(tmp_path, nodes, [(1, 2), (3, 4)], "wide")  # the wide vessel lies 30 um beyond z = 60
    out = score(*truth, [trace((0, 0, 55), (200, 0, 55))], BOX)
    assert out["truth_length_um"] == pytest.approx(10.0) and out["precision"] == pytest.approx(1.0)


def test_clip_pieces_on_an_axis_without_movement() -> None:
    """A piece that does not move along an axis is inside only when that coordinate lies within the box."""
    p0, p1 = np.array([[0.0, 20, 0], [0.0, 3, 0]]), np.array([[10.0, 20, 0], [10.0, 3, 0]])
    t0, t1 = clip_pieces(p0, p1, np.array([-5.0, -5, -5]), np.array([5.0, 5, 5]))
    assert t0[0] > t1[0] and (t0[1], t1[1]) == (0.0, 0.5)


@pytest.mark.slow
def test_score_of_the_real_tree_against_itself() -> None:
    """The hand-traced tree scored against its own pieces has recall and precision 1."""
    nodes_csv, segments_csv = TREE / "tree.nodes.csv", TREE / "tree.segments.csv"
    if not nodes_csv.is_file():
        pytest.skip("hand-traced tree not present")
    nodes = np.loadtxt(nodes_csv, delimiter=",", skiprows=1, usecols=(0, 1, 2, 3, 4))
    row = {int(n): i for i, n in enumerate(nodes[:, 0])}
    ends = np.loadtxt(segments_csv, delimiter=",", skiprows=1, usecols=(1, 2)).astype(int)
    traces = [
        {"points": nodes[[row[a], row[b]], 1:4], "radius_um": nodes[[row[a], row[b]], 4], "control": None}
        for a, b in ends
    ]
    centre = np.array([10500.0, 3890.0, 3240.0])
    out = score(nodes_csv, segments_csv, traces, (centre - 2000, centre + 2000))
    assert out["truth_length_um"] > 1000 and out["truth_length_um"] == pytest.approx(out["traced_length_um"])
    assert out["recall"] == 1.0 and out["precision"] == 1.0 and out["centre_error_um"]["p90"] <= 0.3
