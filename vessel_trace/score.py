"""Comparison of traced segments with the hand-traced tree inside a box.

Both line sets are cut to the box and cut into samples at most SAMPLE_UM long. A truth point p and a traced point q
match when |p - q| <= max(tolerance, radius of the truth at p) (a missing truth radius counts as 0). A truth sample is
found when some traced point matches it; a traced sample is confirmed when some truth point matches it (also truth
just outside the box). Distances are taken to points spaced REFERENCE_UM apart along the other lines, so they are
exact to REFERENCE_UM / 2. Because the hand-traced vessels are wide, the tolerance is forgiving; the centre error
(distance of confirmed traced samples to the nearest truth point) and the radius ratio (traced over truth radius
there) say how close the matches are. Unmatched samples that follow each other along a line (across the nodes of the
truth graph; within one traced segment) form runs; runs longer than RUN_MIN_UM are listed with their two most distant
points, longest first.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

SAMPLE_UM = 2.0
REFERENCE_UM = 0.5
RUN_MIN_UM = 30.0
REACH_SLACK = 1e-9  # relative widening of the tree queries in `_within_reach`; the final test is exact


def clip_pieces(p0: np.ndarray, p1: np.ndarray, low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Part of each straight piece p0 + t (p1 - p0), t in [0, 1], that lies in a box (faces included).

    Args:
        p0, p1: (m, 3) start and end points.
        low, high: (3,) box corners (may be infinite).

    Returns:
        (t0, t1), each (m,): the piece is inside for t in [t0, t1]; t0 > t1 when it misses the box.
    """
    step = p1 - p0
    with np.errstate(divide="ignore", invalid="ignore"):
        ta, tb = (low - p0) / step, (high - p0) / step
    flat, inside = step == 0, (p0 >= low) & (p0 <= high)
    lo = np.where(flat, -np.inf, np.minimum(ta, tb))  # a flat axis outside the box empties the interval through hi
    hi = np.where(flat, np.where(inside, np.inf, -np.inf), np.maximum(ta, tb))
    return np.maximum(lo.max(axis=1), 0.0), np.minimum(hi.min(axis=1), 1.0)


def _columns(path: Path, names: Sequence[str]) -> np.ndarray:
    """Read named numeric columns of a CSV table with a header line.

    Args:
        path: CSV file.
        names: column names.

    Returns:
        (rows, len(names)) float array.
    """
    lines = Path(path).read_text().splitlines()
    header = lines[0].strip().split(",") if lines else []
    missing = [n for n in names if n not in header]
    if missing:
        raise ValueError(f"{path} has no column {', '.join(missing)}")
    cols = [header.index(n) for n in names]
    rows = [line.split(",") for line in lines[1:] if line.strip()]
    try:
        return np.array([[float(r[c]) if r[c] else np.nan for c in cols] for r in rows], dtype=float).reshape(
            -1, len(cols)
        )
    except (ValueError, IndexError) as error:
        raise ValueError(f"{path}: a row of columns {', '.join(names)} is not numeric ({error})") from error


def _sample(pieces: dict, low: np.ndarray, high: np.ndarray, step: float) -> dict:
    """Cut the parts of the pieces inside a box into equal samples at most step long.

    Args:
        pieces: {"p0", "p1" (m, 3), "r0", "r1" (m,) radii, "n0", "n1" (m,) node ids at the two ends}.
        low, high: box corners.
        step: longest sample in um.

    Returns:
        {"point" (k, 3) sample midpoints, "weight" (k,) sample lengths, "radius" (k,), "piece" (k,),
        "node0", "node1" (k,): node id where the sample touches the piece's start or end node, else -1}.
    """
    t0, t1 = clip_pieces(pieces["p0"], pieces["p1"], low, high)
    span = np.where(t1 > t0, t1 - t0, 0.0)
    length = np.linalg.norm(pieces["p1"] - pieces["p0"], axis=1) * span
    count = np.where(length > 0, np.ceil(length / step), 0).astype(int)
    piece = np.repeat(np.arange(len(count)), count)
    j = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    t = t0[piece] + (j + 0.5) / count[piece] * span[piece]
    return {
        "point": pieces["p0"][piece] + t[:, None] * (pieces["p1"] - pieces["p0"])[piece],
        "weight": length[piece] / count[piece],
        "radius": pieces["r0"][piece] + t * (pieces["r1"] - pieces["r0"])[piece],
        "piece": piece,
        "node0": np.where((j == 0) & (t0[piece] == 0), pieces["n0"][piece], -1),
        "node1": np.where((j == count[piece] - 1) & (t1[piece] == 1), pieces["n1"][piece], -1),
    }


def _within_reach(points: np.ndarray, ref: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """Which points lie within the reach of some reference point (|q - p| <= reach_p), exactly.

    The reference points are binned by reach (bins 10 % wide); per bin one nearest-neighbour query settles almost every
    point, and only points between the bin's lowest and highest reach are checked one by one.

    Args:
        points: (k, 3) query points.
        ref: (m, 3) reference points.
        reach: (m,) positive reach of each reference point.

    Returns:
        (k,) bool.
    """
    hit = np.zeros(len(points), dtype=bool)
    if not len(points) or not len(ref):
        return hit
    low = float(reach.min())
    edges = low * 1.1 ** np.arange(int(np.ceil(np.log(reach.max() / low) / np.log(1.1))) + 2)
    which = np.searchsorted(edges, reach, side="left")
    for b in np.unique(which):
        todo = np.flatnonzero(~hit)
        if not len(todo):
            break
        members = np.flatnonzero(which == b)
        tree, top = cKDTree(ref[members]), edges[b]
        bottom = edges[b - 1] if b else top
        wide = top * (1.0 + REACH_SLACK)  # the tree's upper bound is strict: a point exactly at the reach must count
        dist, _ = tree.query(points[todo], distance_upper_bound=wide)
        hit[todo[dist <= bottom]] = True  # every point of the bin reaches at least as far as bottom
        unsure = todo[(dist > bottom) & (dist <= wide)]
        for i, near in zip(unsure, tree.query_ball_point(points[unsure], wide), strict=True):
            near = members[np.asarray(near, dtype=int)]
            if (np.linalg.norm(ref[near] - points[i], axis=1) <= reach[near]).any():
                hit[i] = True
    return hit


def _runs(samples: dict, unmatched: np.ndarray) -> list[dict]:
    """Runs of unmatched samples that follow each other along the lines, longer than RUN_MIN_UM.

    Args:
        samples: output of `_sample`.
        unmatched: (k,) bool.

    Returns:
        [{"ends": [(x, y, z), (x, y, z)] two most distant samples of the run, "length_um"}], longest first.
    """
    idx = np.flatnonzero(unmatched)
    if not len(idx):
        return []
    local = np.full(len(unmatched), -1)
    local[idx] = np.arange(len(idx))
    piece = samples["piece"]
    nxt = idx[(idx + 1 < len(piece))]
    nxt = nxt[unmatched[nxt + 1] & (piece[nxt] == piece[nxt + 1])]
    touch = np.concatenate([samples["node0"][idx], samples["node1"][idx]])
    who = np.concatenate([local[idx], local[idx]])
    nodes, node_vertex = np.unique(touch[touch >= 0], return_inverse=True)
    a = np.concatenate([local[nxt], who[touch >= 0]])
    b = np.concatenate([local[nxt + 1], len(idx) + node_vertex])
    size = len(idx) + len(nodes)
    _, comp = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(size, size)), directed=False)
    comp = comp[: len(idx)]
    length = np.bincount(comp, weights=samples["weight"][idx])
    runs = []
    for c in np.flatnonzero(length > RUN_MIN_UM):
        pts = samples["point"][idx[comp == c]]
        first = pts[np.argmax(np.linalg.norm(pts - pts[0], axis=1))]
        second = pts[np.argmax(np.linalg.norm(pts - first, axis=1))]
        runs.append(
            {"ends": [first.round(2).tolist(), second.round(2).tolist()], "length_um": round(float(length[c]), 2)}
        )
    return sorted(runs, key=lambda r: -r["length_um"])


def score(
    truth_nodes: Path, truth_segments: Path, segments: list[dict], box: Sequence, tolerance_um: float = 15.0
) -> dict:
    """Recall and precision of traced segments against the hand-traced tree inside a box.

    Args:
        truth_nodes: tree.nodes.csv (node_id, x_um, y_um, z_um, radius_um).
        truth_segments: tree.segments.csv (start_node, end_node).
        segments: the traces to score: the accepted ones from `Store.segments(status="accepted",
            reveal_controls=True)`, dicts with "points" (n, 3), "radius_um" (n,) and "control" (a dict without that key
            is refused; controls are left out).
        box: (low, high) corners (x, y, z) in um.
        tolerance_um: least distance that counts as matched.

    Returns:
        {"box", "tolerance_um", "truth_length_um", "traced_length_um", "recall" (None when the truth length is 0),
        "precision" (None when the traced or the truth length is 0: without hand tracing nothing is judged),
        "centre_error_um" {"median", "p90"} and "radius_ratio" {"median", "p10", "p90"} over the confirmed traced
        samples (the stored per-point radius, measure_line radius_um, over the hand radius at the nearest truth
        point), "radius_ratio_by_segment" and "radius_half_ratio_by_segment" {"median", "p10", "p90", "segments"}
        over the segments with confirmed samples: the segment's stored median radius (measures "radius_median_um",
        or "radius_half_median_um", half maximum; segments without it are left out) over the median hand
        radius at its confirmed samples (values None when there are none), "missed" (runs of truth not traced),
        "extra" (runs of traces not in the truth; the truth is incomplete, so these are to inspect, not errors)}.
        Reading the radius ratios: the hand tree's csv radii are skeletor's ray-cast mean, about pi/2 times the radius
        of the hand-traced surface, so a radius that matches the surface reads about 0.65 to 0.8 in all three.
    """
    low, high = np.asarray(box[0], dtype=float), np.asarray(box[1], dtype=float)
    if low.shape != (3,) or high.shape != (3,) or not (low < high).all():
        raise ValueError("box must be (low, high) corners (x, y, z) with low < high")
    if not (np.isfinite(tolerance_um) and tolerance_um > 0):
        raise ValueError(f"tolerance_um must be a finite positive distance, not {tolerance_um!r}")
    nodes = _columns(Path(truth_nodes), ("node_id", "x_um", "y_um", "z_um", "radius_um"))
    ends = _columns(Path(truth_segments), ("start_node", "end_node")).astype(int)
    row = {int(n): i for i, n in enumerate(nodes[:, 0])}
    if not set(ends.ravel()) <= row.keys():
        raise ValueError(f"{truth_segments} names nodes that {truth_nodes} does not hold")
    i0, i1 = [np.array([row[n] for n in ends[:, k]], dtype=int) for k in (0, 1)]
    truth = {
        "p0": nodes[i0, 1:4],
        "p1": nodes[i1, 1:4],
        "r0": nodes[i0, 4],
        "r1": nodes[i1, 4],
        "n0": ends[:, 0],
        "n1": ends[:, 1],
    }
    parts, kept, first = [], [], 0
    for s in segments:
        if "control" not in s:
            raise ValueError("every segment dict needs a 'control' key: pass Store.segments(..., reveal_controls=True)")
        if s["control"]:
            continue
        pts, r = np.asarray(s["points"], dtype=float), np.asarray(s["radius_um"], dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3 or r.shape != (len(pts),):
            raise ValueError("a segment needs points (n, 3) and radius_um (n,)")
        ids = first + np.arange(len(pts))
        first += len(pts)
        parts.append({"p0": pts[:-1], "p1": pts[1:], "r0": r[:-1], "r1": r[1:], "n0": ids[:-1], "n1": ids[1:]})
        kept.append(s)
    traced = {
        k: np.concatenate([p[k] for p in parts]) if parts else np.zeros((0, 3) if k[0] == "p" else 0) for k in truth
    }
    owner = np.repeat(np.arange(len(parts)), [len(p["r0"]) for p in parts]).astype(int)  # segment of each piece
    everywhere = np.full(3, np.inf)
    widest = float(np.nanmax(nodes[:, 4])) if len(nodes) and not np.isnan(nodes[:, 4]).all() else 0.0
    reach_max = max(tolerance_um, widest)
    truth_s, traced_s = _sample(truth, low, high, SAMPLE_UM), _sample(traced, low, high, SAMPLE_UM)
    truth_ref = _sample(truth, low - reach_max, high + reach_max, REFERENCE_UM)
    traced_ref = _sample(traced, -everywhere, everywhere, REFERENCE_UM)
    truth_reach = np.fmax(tolerance_um, truth_ref["radius"])  # fmax: a missing radius counts as the tolerance

    found = np.zeros(len(truth_s["point"]), dtype=bool)
    if len(truth_s["point"]) and len(traced_ref["point"]):
        dist, _ = cKDTree(traced_ref["point"]).query(truth_s["point"])
        found = dist <= np.fmax(tolerance_um, truth_s["radius"])
    confirmed = _within_reach(traced_s["point"], truth_ref["point"], truth_reach)
    centre, ratio, by_segment = np.zeros(0), np.zeros(0), {"radius_median_um": [], "radius_half_median_um": []}
    if confirmed.any():
        dist, nearest = cKDTree(truth_ref["point"]).query(traced_s["point"][confirmed])
        centre, hand = dist, truth_ref["radius"][nearest]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = traced_s["radius"][confirmed] / hand
        ratio = ratio[np.isfinite(ratio)]
        seg_of = owner[traced_s["piece"][confirmed]]
        for k in np.unique(seg_of):  # per segment: its stored median radius over the hand radius where it matched
            mine = hand[(seg_of == k) & (hand > 0)]
            measures = kept[k].get("measures") or {}
            for key, values in by_segment.items():
                value = measures.get(key)
                if len(mine) and isinstance(value, int | float) and np.isfinite(value):
                    values.append(value / float(np.median(mine)))

    def spread(values: np.ndarray, digits: int, quantiles: dict[str, float]) -> dict:
        """Named percentiles of values, rounded; None when there are no values.

        Args:
            values: (k,) numbers.
            digits: decimals to keep.
            quantiles: {name: percentile}.

        Returns:
            {name: value or None}.
        """
        return {
            k: round(float(np.percentile(values, q)), digits) if len(values) else None for k, q in quantiles.items()
        }

    deciles = {"median": 50, "p10": 10, "p90": 90}
    truth_length, traced_length = float(truth_s["weight"].sum()), float(traced_s["weight"].sum())
    return {
        "box": [low.tolist(), high.tolist()],
        "tolerance_um": tolerance_um,
        "truth_length_um": round(truth_length, 2),
        "traced_length_um": round(traced_length, 2),
        "recall": float(truth_s["weight"][found].sum() / truth_length) if truth_length else None,
        "precision": float(traced_s["weight"][confirmed].sum() / traced_length)
        if traced_length and truth_length
        else None,
        "centre_error_um": spread(centre, 2, {"median": 50, "p90": 90}),
        "radius_ratio": spread(ratio, 3, deciles),
        "radius_ratio_by_segment": spread(np.array(by_segment["radius_median_um"]), 3, deciles)
        | {"segments": len(by_segment["radius_median_um"])},
        "radius_half_ratio_by_segment": spread(np.array(by_segment["radius_half_median_um"]), 3, deciles)
        | {"segments": len(by_segment["radius_half_median_um"])},
        "missed": _runs(truth_s, ~found),
        "extra": _runs(traced_s, ~confirmed),
    }
