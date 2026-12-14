"""SQLite store of the vessel tracing toolkit: jobs, blocks, candidates, segments, ends, reviews, controls, the event
log and the exports.

One file `traces.sqlite` in the project folder holds every record. Several jobs may write at the same time: the
database runs in WAL mode and every write is one short IMMEDIATE transaction that also appends one row to `events`
(time, job, action, JSON arguments, JSON result summary). Refused writes change nothing and are not logged. Nothing is
deleted: records change status. Opening migrates older stores (new columns, stored lengths), so it writes: open copies
of old projects, never the originals.

Jobs: every writer is a registered job (`register_job`) with a fixed role. Workers trace: they claim blocks and make
every decision on candidates, segments and ends, and only in blocks they hold claimed (a join may name a segment of
any block). Verifiers review (`add_review`, `review_block`). The orchestrator sets up and supervises (`make_blocks`,
`add_candidates`, control segments, `retire_controls`, `void_reviews`, `reopen_block`, exports, releasing any block).

Records (all points in um, (x, y, z), in the frame of the image):
- blocks "b{ix}_{iy}_{iz}": cells [i, i + 1) * size_um of a lattice from the origin that hold at least one voxel
  centre of the chosen region labels, worked with overlap_um on every side. Status open -> claimed -> traced ->
  reviewed (`review_block`: every accepted segment of a chain that counts has a current verdict, which may be a
  rejection or "uncertain"; fragments are not judged; rework of rejected items goes through `reopen_block`). A
  reviewed block goes back to traced when a chain with a worker's segment in it starts to count later (a join or an
  anchor from a neighbour block, a re-accept) and that segment has no current verdict. Only open blocks are claimed:
  rework of a traced or reviewed block starts with the orchestrator's `reopen_block`. Release always gives open. A
  traced or reviewed block that gets work from outside (an end handed to it or open again, a candidate back to
  pending) is set back to open, except while it holds live controls: then its status stays, the handed-in work (and a
  chain that starts to count) waits, and retiring the controls opens the block or sends it back to traced.
  `void_reviews` takes a reviewed block back to traced.
- candidates "c1", "c2", ...: tube candidates of an open block, disposition pending, accepted (part of a segment that
  is not rejected) or dismissed (with a reason). Rejecting a segment returns its candidates to pending.
- segments "s1", "s2", ...: traced centre lines (points (n, 3), radius per point) with status proposed, accepted or
  rejected. Accepting needs a class, a confidence and at least one evidence file; rejecting needs a note.
- ends "s12:0" (first point) and "s12:1" (last point) of every accepted segment, state open, joined (to the nearest
  point of another accepted segment, at most max(25 um, 1.5 times the larger radius of the two) and at most 80 um
  away; within 5 um of an open end of it, end to end, both ends), leaves_block or closed (with a reason). An end
  that leaves its block is handed to the block whose lattice cell holds its point (or, for a point inside its own
  cell, to a neighbour block across a face within overlap_um + 10 um that the segment heads to: within 60 degrees of
  the face normal) and is open work there until it is joined or closed.
  When a segment stops being accepted, the ends joined to it are open.
- reviews "r1", "r2", ...: verdicts (confirmed, rejected, uncertain) of verifiers on accepted segments and disposed
  candidates. A review is current while it is newer than the record's latest decision (accept, change of class,
  confidence or note, disposal; for a segment with an open repair also a real change of one of its ends) and not
  voided. The latest current review gives `review`; a segment is verified when that is "confirmed" and no current
  review of the same decision is "rejected". A confirmed review may carry a repair, open until it goes stale.
- chains: accepted segments connected through joined ends (both segments accepted, both controls or both not). A
  chain is anchored when a member end is closed as leaves_nerve, leaves_volume or image_edge, and counts when it is
  anchored or at least CHAIN_MIN_UM (200 um) long; the segments of the other chains are fragments: stored and shown to
  the worker, never judged, never exported. Chains among the verified segments decide what is exported.
- controls: segments of known truth ("true" or "false") planted by the orchestrator in traced blocks to test the
  verifiers, a whole chain at a time (`add_control_chain`). They are stored like accepted segments of the block's
  worker, with evidence, class, confidence, note and their own joins and closed ends, so that nothing a verifier reads
  tells them apart; the truth lives in its own table. A worker's write that names a control gets the answer of an id
  that does not exist. Controls chain only among themselves, are never exported, never scored, never in an exported
  count, and `retire_controls` withdraws them after the review (hidden status "retired").
A block is finished only when it has no pending candidate, no proposed segment and no open end (`summary`), and
reviewed only when in addition every accepted segment of a chain that counts in it has a current review.

Exports write the accepted segments of chains that count, never controls or fragments; with `verified_only` (the
default) only the exported ones: verified segments whose chain among the verified segments counts. They form a graph
whose nodes are the trace points: a joined end shares the node of its join point on the other segment (inserted
there, or the existing point when one lies within 1 um).
"""

from __future__ import annotations

import json
import re
import secrets
import sqlite3
import time
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from vessel_trace.score import clip_pieces

ROLES = ("worker", "verifier", "orchestrator")
JOB_PATTERN = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
DISPOSITIONS = ("pending", "accepted", "dismissed")
SEGMENT_STATUS = ("proposed", "accepted", "rejected")
CLASSES = ("artery", "vein", "capillary", "lymphatic", "unknown")
CONFIDENCES = ("high", "medium", "low")
END_STATES = ("open", "joined", "leaves_block", "closed")
CLOSE_REASONS = ("fades", "leaves_volume", "leaves_nerve", "image_edge", "too_thin")
VERDICTS = ("confirmed", "rejected", "uncertain")
CHAIN_MIN_UM = 200.0  # a chain of accepted segments counts as a vessel from this length on (or when anchored)
ANCHOR_REASONS = ("leaves_nerve", "leaves_volume", "image_edge")  # a member end closed so anchors its chain
CONTROLS = (None, "true", "false")
JOIN_MAX_UM = 25.0  # farthest allowed distance from a joined end to the other segment's line, for thin vessels;
JOIN_RADII = 1.5  # for wide ones up to this many times the larger radius of the two (end and join point),
JOIN_CAP_UM = 80.0  # but never more than this
PARTNER_UM = 5.0  # a join point this close to an open end of the other segment joins that end back (end to end)
FACE_UM = 10.0  # an end within overlap_um + FACE_UM of a face of its own cell may leave to the neighbour across it,
FACE_AGREEMENT = 0.5  # when the segment heads to that face: cosine between its outward direction and the face normal
DIRECTION_UM = 10.0  # the outward direction at an end is taken from the first earlier point at least this far away
SNAP_UM = 1.0  # in exports a join point this close to an existing point of the other segment uses that point
SWC_TYPES = {"unknown": 0, "artery": 5, "vein": 6, "capillary": 7, "lymphatic": 8}  # custom codes, above SWC's 0-4
OPEN_RETRY_S = 60.0  # how long opening keeps retrying while another process holds the database locked
LIVE_CONTROL_BLOCKS = (  # blocks that hold controls not yet retired
    "SELECT segments.block FROM controls JOIN segments ON segments.id = controls.segment "
    "WHERE segments.status = 'accepted'"
)
ADDED_COLUMNS = (  # (table, column, type) added after the first stores were made
    ("blocks", "reopen_note", "TEXT"),
    ("blocks", "reviewed_by", "TEXT"),
    ("blocks", "sent_back_time", "TEXT"),
    ("blocks", "sent_back_job", "TEXT"),
    ("reviews", "repair", "TEXT DEFAULT ''"),
    ("segments", "candidate", "TEXT"),
    ("segments", "length_um", "REAL"),
)
ID_RANGE = 999_999  # segment ids are drawn from 1 .. ID_RANGE, one fixed range whatever the store's size, so an id
# drawn late (a control planted after the worker finished) looks like one drawn early
BY_ID_NUMBER = "CAST(substr(segments.id, 2) AS INTEGER)"  # listings follow the id, not creation
LATEST_REVIEWER = (  # the job of the latest review in the block, else of the latest review_block event (empty blocks)
    "COALESCE((SELECT job FROM reviews WHERE reviews.block = blocks.id AND void = 0 ORDER BY n DESC LIMIT 1), "
    "(SELECT job FROM events WHERE action = 'review_block' AND json_extract(args, '$.block') = blocks.id "
    "ORDER BY n DESC LIMIT 1))"
)
UNKNOWN_REVIEWER = f"status = 'reviewed' AND reviewed_by IS NULL AND ({LATEST_REVIEWER}) IS NOT NULL"
REVEALS = (  # a verifier saw the worker's notes and evidence of target; review_mark: reviews made before
    "CREATE TABLE IF NOT EXISTS reveals (n INTEGER PRIMARY KEY, job TEXT, target TEXT, block TEXT, "
    "review_mark INTEGER, time TEXT)"
)
JSON_COLUMNS = {"low", "high", "data", "points", "radius", "measures", "evidence", "point", "join_point", "join_at"}
SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, role TEXT, time TEXT);
CREATE TABLE IF NOT EXISTS blocks (id TEXT PRIMARY KEY, ix INTEGER, iy INTEGER, iz INTEGER, low TEXT, high TEXT,
    overlap_um REAL, status TEXT, job TEXT, note TEXT, reopen_note TEXT, reviewed_by TEXT, sent_back_time TEXT,
    sent_back_job TEXT);
CREATE TABLE IF NOT EXISTS candidates (n INTEGER PRIMARY KEY, id TEXT UNIQUE, block TEXT, channel TEXT, data TEXT,
    disposition TEXT, reason TEXT, segment TEXT, job TEXT, disposed_by TEXT, review_mark INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS candidates_block ON candidates (block);
CREATE TABLE IF NOT EXISTS segments (n INTEGER PRIMARY KEY, id TEXT UNIQUE, block TEXT, channel TEXT, points TEXT,
    radius TEXT, measures TEXT, status TEXT, class TEXT, confidence TEXT, note TEXT, evidence TEXT, job TEXT,
    accepted_by TEXT, review_mark INTEGER DEFAULT 0, candidate TEXT, length_um REAL);
CREATE TABLE IF NOT EXISTS ends (id TEXT PRIMARY KEY, segment TEXT, side INTEGER, point TEXT, block TEXT,
    handed_to TEXT, state TEXT, reason TEXT, other TEXT, join_point TEXT, join_at TEXT, job TEXT);
CREATE TABLE IF NOT EXISTS reviews (n INTEGER PRIMARY KEY, id TEXT UNIQUE, target TEXT, block TEXT, verdict TEXT,
    reason TEXT, evidence TEXT, job TEXT, time TEXT, void INTEGER DEFAULT 0, repair TEXT DEFAULT '');
CREATE INDEX IF NOT EXISTS reviews_target ON reviews (target);
CREATE TABLE IF NOT EXISTS controls (segment TEXT PRIMARY KEY, control TEXT, job TEXT);
CREATE TABLE IF NOT EXISTS events (n INTEGER PRIMARY KEY, time TEXT, job TEXT, action TEXT, args TEXT, result TEXT);
COMMIT;
"""


def _dumps(value: object) -> str:
    """Serialize to strict JSON: NumPy arrays and scalars become plain lists and numbers, NaN and infinities null.

    Args:
        value: JSON-like value that may hold NumPy arrays or scalars.

    Returns:
        JSON text.
    """

    def plain(v: object) -> object:
        """Replace NumPy types, tuples and non-finite floats by plain JSON values.

        Args:
            v: JSON-like value.

        Returns:
            The value made of dicts, lists, strings, numbers, booleans and None only.
        """
        if isinstance(v, np.ndarray | np.generic):
            v = v.tolist()
        if isinstance(v, dict):
            return {str(k): plain(x) for k, x in v.items()}
        if isinstance(v, list | tuple):
            return [plain(x) for x in v]
        if isinstance(v, float) and not np.isfinite(v):
            return None
        return v if v is None or isinstance(v, str | int | float | bool) else str(v)

    return json.dumps(plain(value), allow_nan=False)


def _check(value: object, allowed: Sequence, what: str) -> None:
    """Raise a ValueError unless value is one of the allowed values.

    Args:
        value: value to check.
        allowed: accepted values.
        what: name of the value for the message.
    """
    if value not in allowed:
        raise ValueError(f"{what} must be one of {', '.join(map(str, allowed))}, not {value!r}")


def _line(points: object, radius_um: object) -> tuple[np.ndarray, np.ndarray]:
    """Check a centre line and its radii as the store keeps them.

    Args:
        points: (n, 3) centre line, n >= 2, finite, consecutive points distinct.
        radius_um: (n,) finite positive radius per point.

    Returns:
        (points, radius) as float arrays; ValueError naming what is wrong otherwise.
    """
    points, radius = np.asarray(points, dtype=float), np.asarray(radius_um, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("points must be a finite (n, 3) array with n >= 2")
    if not (np.linalg.norm(np.diff(points, axis=0), axis=1) > 0).all():
        raise ValueError("consecutive points of a segment must be distinct")
    if radius.shape != (len(points),) or not (np.isfinite(radius) & (radius > 0)).all():
        raise ValueError("radius_um needs one finite positive value per point (fill gaps before storing)")
    return points, radius


def _nearest_on_line(points: np.ndarray, point: np.ndarray) -> tuple[int, float, np.ndarray, float]:
    """Nearest point of a polyline to a point.

    Args:
        points: (n, 3) polyline, n >= 2, consecutive points distinct.
        point: (3,) query point.

    Returns:
        (piece index k, fraction t in [0, 1] along piece k, nearest point (3,), distance).
    """
    step = points[1:] - points[:-1]
    t = np.clip(((point - points[:-1]) * step).sum(axis=1) / (step * step).sum(axis=1), 0.0, 1.0)
    near = points[:-1] + t[:, None] * step
    dist = np.linalg.norm(near - point, axis=1)
    k = int(np.argmin(dist))
    return k, float(t[k]), near[k], float(dist[k])


def _chains_of(segs: dict[str, tuple[str, float, bool]], ends: list[tuple], kept: Iterable[str]) -> dict[str, dict]:
    """The chains among a set of segments: connected through joined ends whose two segments are both in the set and
    are both controls or both not.

    Args:
        segs: {segment id: (block, centre-line length in um, is a control)} of every segment that may be in the set.
        ends: (end id, segment, side, state, reason, other) of the ends of those segments.
        kept: ids of the segments in the set.

    Returns:
        {segment id: its chain}, each chain a dict as `Store.chains` gives it plus "control" (a chain of controls).
    """
    kept = set(kept)
    root = {s: s for s in kept}

    def find(s: str) -> str:
        """Root of a segment's group, halving the path on the way."""
        while root[s] != s:
            root[s] = root[root[s]]
            s = root[s]
        return s

    for _, a, _, state, _, b in ends:
        if state == "joined" and a in kept and b in kept and segs[a][2] == segs[b][2]:
            root[find(a)] = find(b)
    groups: dict[str, list[str]] = {}
    for s in kept:
        groups.setdefault(find(s), []).append(s)
    ends_of: dict[str, list[tuple]] = {}
    for e in ends:
        ends_of.setdefault(e[1], []).append(e)
    by_segment = {}
    for members in groups.values():
        members.sort(key=lambda s: int(s[1:]))
        own = [e for s in members for e in sorted(ends_of.get(s, []), key=lambda e: e[2])]
        by_block: dict[str, float] = {}
        for s in members:
            by_block[segs[s][0]] = by_block.get(segs[s][0], 0.0) + segs[s][1]
        length = sum(by_block.values())
        anchored = any(state == "closed" and reason in ANCHOR_REASONS for _, _, _, state, reason, _ in own)
        counts = anchored or length >= CHAIN_MIN_UM - 1e-6  # exactly 200 um counts, whatever the float rounding
        chain = {
            "chain": members[0],
            "members": members,
            "blocks": sorted(by_block),
            "length_um": round(length, 3),
            "length_by_block": {b: round(v, 3) for b, v in sorted(by_block.items())},
            "anchored": anchored,
            "counts": counts,
            "short_by_um": 0.0 if counts else round(CHAIN_MIN_UM - length, 3),
            "open_ends": [] if segs[members[0]][2] else [e[0] for e in own if e[3] in ("open", "leaves_block")],
            "control": segs[members[0]][2],
        }
        by_segment.update(dict.fromkeys(members, chain))
    return by_segment


class Store:
    """The records of one tracing project in `traces.sqlite` (see the module docstring for the rules)."""

    def __init__(self, folder: Path | str) -> None:
        """Open (and on first use create) the store of a project folder; retries while another process holds a lock.

        Args:
            folder: existing project folder.
        """
        self.folder = Path(folder)
        if not self.folder.is_dir():
            raise ValueError(f"project folder {self.folder} does not exist")
        self._db = sqlite3.connect(self.folder / "traces.sqlite", timeout=60.0, isolation_level=None)
        self._db.execute("PRAGMA busy_timeout = 60000")
        deadline = time.monotonic() + OPEN_RETRY_S
        while True:
            try:
                if self._db.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                    self._db.execute("PRAGMA journal_mode = WAL")
                if not self._db.execute("SELECT 1 FROM sqlite_master WHERE name = 'events'").fetchone():
                    self._db.executescript(SCHEMA)
                if not self._db.execute("SELECT 1 FROM sqlite_master WHERE name = 'reveals'").fetchone():
                    self._db.execute(REVEALS)  # stores made before reveals were recorded
                for table, column, kind in ADDED_COLUMNS:  # stores made before these columns get them
                    if column not in [r[1] for r in self._db.execute(f"PRAGMA table_info({table})")]:
                        self._db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
                unmeasured = self._db.execute("SELECT id, points FROM segments WHERE length_um IS NULL").fetchall()
                if unmeasured:  # segments stored before their length was: measured once (their points never change)
                    self._db.executemany(
                        "UPDATE segments SET length_um = ? WHERE id = ?",
                        [
                            (float(np.linalg.norm(np.diff(np.asarray(json.loads(pts)), axis=0), axis=1).sum()), g)
                            for g, pts in unmeasured
                        ],
                    )
                if self._db.execute(f"SELECT 1 FROM blocks WHERE {UNKNOWN_REVIEWER} LIMIT 1").fetchone():
                    self._db.execute(  # blocks reviewed before reviewed_by existed: the job of their latest review
                        f"UPDATE blocks SET reviewed_by = ({LATEST_REVIEWER}) WHERE {UNKNOWN_REVIEWER}"
                    )
                break
            except sqlite3.OperationalError as error:
                if self._db.in_transaction:
                    self._db.execute("ROLLBACK")
                if "duplicate column" in str(error):  # another process added the column first
                    continue
                if "locked" not in str(error) or time.monotonic() > deadline:
                    raise
                time.sleep(0.05)

    def close(self) -> None:
        """Close the database connection."""
        self._db.close()

    @contextmanager
    def _transaction(self, job: str, action: str, args: dict, roles: Sequence[str]) -> Iterator[dict]:
        """One IMMEDIATE write transaction by a registered job of an allowed role, ending with its row in `events`;
        rolled back on any error.

        Args:
            job: id of the job that writes.
            action: name of the write.
            args: arguments to log.
            roles: roles allowed to make this write.

        Yields:
            Dict the caller fills with the result summary to log.
        """
        result: dict = {}
        self._db.execute("BEGIN IMMEDIATE")
        try:
            row = self._db.execute("SELECT role FROM jobs WHERE id = ?", (job,)).fetchone()
            if row is None:
                raise ValueError(f"job {job!r} is not registered (register_job first)")
            if row[0] not in roles:
                raise ValueError(f"job {job} has the role {row[0]}; {action} is for: {', '.join(roles)}")
            yield result
            self._db.execute(
                "INSERT INTO events (time, job, action, args, result) VALUES (?, ?, ?, ?, ?)",
                (datetime.now(UTC).isoformat(timespec="milliseconds"), job, action, _dumps(args), _dumps(result)),
            )
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise

    def _rows(self, sql: str, params: Sequence = ()) -> list[dict]:
        """Run a query and return its rows as dicts with the JSON columns decoded.

        Args:
            sql: SELECT statement.
            params: its parameters.

        Returns:
            One dict per row.
        """
        cursor = self._db.execute(sql, params)
        names = [d[0] for d in cursor.description]
        return [
            {k: json.loads(v) if k in JSON_COLUMNS and v is not None else v for k, v in zip(names, r, strict=True)}
            for r in cursor.fetchall()
        ]

    def _one(self, table: str, record: str, hide_controls: bool = False) -> dict:
        """Fetch one record by id; a retired control counts as absent, and with hide_controls any control does (a
        worker's write that names a control gets the answer of an id that does not exist).

        Args:
            table: blocks, candidates or segments.
            record: its id.
            hide_controls: treat a control segment as absent.

        Returns:
            The row as a dict; ValueError when there is none.
        """
        rows = self._rows(f"SELECT * FROM {table} WHERE id = ?", (record,))
        hidden = hide_controls and self._db.execute("SELECT 1 FROM controls WHERE segment = ?", (record,)).fetchone()
        if not rows or rows[0].get("status") == "retired" or hidden:
            raise ValueError(f"no {table[:-1]} {record!r} in the store")
        return rows[0]

    def _claimed(self, block: str, job: str) -> dict:
        """Check that a block is claimed by a job.

        Args:
            block: block id.
            job: the job that must hold the claim.

        Returns:
            The block row; ValueError naming its status otherwise.
        """
        row = self._one("blocks", block)
        if row["status"] != "claimed" or row["job"] != job:
            held = f" by job {row['job']}" if row["status"] == "claimed" else ""
            raise ValueError(f"block {block} is {row['status']}{held}; job {job} must claim it first")
        return row

    def _check_files(self, paths: Sequence[str]) -> None:
        """Raise a ValueError naming the evidence files that do not exist.

        Args:
            paths: files, absolute or relative to the project folder.
        """
        missing = [p for p in paths if not (self.folder / p).is_file()]
        if missing:
            raise ValueError(f"evidence files not found: {', '.join(missing)}")

    def _reopen(self, blocks: Iterable[str], result: dict) -> None:
        """Set traced or reviewed blocks that got new work back to open and list them in result; a block with live
        controls keeps its status (its review goes on; it opens when the controls are retired).

        Args:
            blocks: block ids.
            result: event result summary; "reopened_blocks" gets the ids of the blocks opened.
        """
        for block in dict.fromkeys(blocks):
            if self._db.execute(
                "UPDATE blocks SET status = 'open', sent_back_time = NULL, sent_back_job = NULL "
                "WHERE id = ? AND status IN ('traced', 'reviewed') "
                f"AND id NOT IN ({LIVE_CONTROL_BLOCKS})",
                (block,),
            ).rowcount:
                result.setdefault("reopened_blocks", []).append(block)

    def draw_segment_id(self) -> str:
        """A segment id that does not show the order of creation: "s" plus a number drawn at random (not
        predictably) among the unused numbers from 1 to ID_RANGE (999,999).
        add_segment draws one itself; the orchestrator draws one first when a control's evidence must name it.

        Returns:
            The new id (not reserved: add_segment refuses it if another writer took it in between).
        """
        used = {int(r[0][1:]) for r in self._db.execute("SELECT id FROM segments")}
        while (number := 1 + secrets.randbelow(ID_RANGE)) in used:
            pass
        return f"s{number}"

    def _repair_made(self, segment: str) -> None:
        """An end of a segment really changed: when the segment's latest current review asks for a repair, that
        review and the others of the decision go stale, so the verifier looks at the repaired segment again.

        Args:
            segment: segment id.
        """
        if self._review_state()[0].get(segment, (None, None, False, ""))[3]:
            self._db.execute("UPDATE segments SET review_mark = ? WHERE id = ?", (self._review_count(), segment))

    def _chain_data(self, statuses: Sequence[str]) -> tuple[dict[str, tuple[str, float, bool]], list[tuple]]:
        """What the chain rule needs of the segments with some statuses: block, length and control flag, and ends.

        Args:
            statuses: segment statuses to take.

        Returns:
            ({segment id: (block, centre-line length in um, is a control)}, [(end id, segment, side, state, reason,
            other)] of their ends).
        """
        marks = ", ".join("?" * len(statuses))
        segs = {
            seg: (block, length, control is not None)
            for seg, block, length, control in self._db.execute(
                "SELECT segments.id, segments.block, segments.length_um, controls.control FROM segments "
                f"LEFT JOIN controls ON controls.segment = segments.id WHERE segments.status IN ({marks})",
                tuple(statuses),
            )
        }
        ends = [
            tuple(e)
            for e in self._db.execute("SELECT id, segment, side, state, reason, other FROM ends")
            if e[1] in segs
        ]
        return segs, ends

    def _chain_maps(self, state: dict) -> tuple[dict[str, dict], dict[str, dict]]:
        """The chains of the accepted segments: among all of them, and among the verified ones.

        Args:
            state: the first output of `_review_state` (it holds the verified flag).

        Returns:
            ({segment id: chain} among the accepted, {segment id: chain} among the verified).
        """
        segs, ends = self._chain_data(("accepted",))
        verified = [g for g in segs if state.get(g, (None, None, False))[2]]
        return _chains_of(segs, ends, segs), _chains_of(segs, ends, verified)

    def chains(
        self, block: str | None = None, verified_only: bool = False, reveal_controls: bool = False
    ) -> list[dict]:
        """The chains among the accepted segments (the chain rule: a chain counts when it is anchored or at least
        CHAIN_MIN_UM long; the segments of the others are fragments).

        Args:
            block: only the chains with at least one member in this block when given.
            verified_only: chains among the verified segments only (a join counts when both segments are verified).
            reveal_controls: leave the chains of controls out (else they are listed like any chain).

        Returns:
            Chains in order of their id number, each {"chain" (the member id with the smallest number), "members"
            (ids in id-number order), "blocks", "length_um", "length_by_block", "anchored" (a member end closed as
            leaves_nerve, leaves_volume or image_edge), "counts", "short_by_um" (0 when it counts), "open_ends"
            (member ends in the state open or leaves_block)}.
        """
        every, verified = self._chain_maps(self._review_state()[0])
        found = {c["chain"]: c for c in (verified if verified_only else every).values()}
        return [
            {k: v for k, v in c.items() if k != "control"}
            for _, c in sorted(found.items(), key=lambda item: int(item[0][1:]))
            if (block is None or block in c["blocks"]) and not (reveal_controls and c["control"])
        ]

    def _join_point(
        self, end: dict, other: str, hide_controls: bool = True
    ) -> tuple[np.ndarray, int, float, np.ndarray, float]:
        """Where an end joins another accepted segment: the nearest point of its line, refused beyond the join limit
        (max(JOIN_MAX_UM, JOIN_RADII times the larger radius of the end and the join point), at most JOIN_CAP_UM).

        Args:
            end: the end's row (as in the ends table).
            other: id of the segment it joins.
            hide_controls: a control as the other segment counts as absent (a worker's join); False only when
                controls are planted.

        Returns:
            (the other segment's points, piece index k, fraction t along it, the join point, distance in um).
        """
        host = self._one("segments", other, hide_controls)
        if host["status"] != "accepted" or other == end["segment"]:
            raise ValueError(
                f"an end joins another accepted segment; {other} is {host['status']}"
                f"{' and its own segment' if other == end['segment'] else ''}"
            )
        host_points, host_radius = np.asarray(host["points"], dtype=float), np.asarray(host["radius"])
        k, t, near, dist = _nearest_on_line(host_points, np.asarray(end["point"], dtype=float))
        own_radius = float(self._one("segments", end["segment"])["radius"][-end["side"]])
        wider = max(own_radius, float(host_radius[k] + t * (host_radius[k + 1] - host_radius[k])))
        limit = min(JOIN_CAP_UM, max(JOIN_MAX_UM, JOIN_RADII * wider))  # ends on opposite walls of a wide vessel
        if dist > limit:
            raise ValueError(
                f"{end['id']} is {dist:.1f} um from the line of {other}; a join may be at most {round(limit, 1):g} um "
                f"away here ({JOIN_RADII:g} times the larger radius {wider:.1f} um, within {JOIN_MAX_UM:g} to "
                f"{JOIN_CAP_UM:g} um)"
            )
        return host_points, k, t, near, dist

    def _review_again(self, job: str, result: dict) -> None:
        """Send reviewed blocks back to traced when they now hold a worker's segment of a counting chain without a
        current verdict (a chain that started to count after the block's review, by a join or an anchor from a
        neighbour block, or a re-accept); a block with live controls keeps its status, as with any work handed in,
        and is checked again when its controls are retired. Logs one event per block sent back.

        Args:
            job: id of the job whose write caused it.
            result: event result summary; "review_again_blocks" gets the ids of the blocks sent back (sorted).
        """
        state = self._review_state()[0]
        every = self._chain_maps(state)[0]
        found = sorted(
            {
                block
                for seg, block in self._db.execute(
                    "SELECT segments.id, segments.block FROM segments JOIN blocks ON blocks.id = segments.block "
                    "WHERE segments.status = 'accepted' AND blocks.status = 'reviewed' "
                    "AND segments.id NOT IN (SELECT segment FROM controls) "
                    f"AND blocks.id NOT IN ({LIVE_CONTROL_BLOCKS})"
                )
                if every[seg]["counts"] and seg not in state
            }
        )
        for block in found:
            now = datetime.now(UTC).isoformat(timespec="milliseconds")
            self._db.execute(
                "UPDATE blocks SET status = 'traced', sent_back_time = ?, sent_back_job = ? WHERE id = ?",
                (now, job, block),
            )
            self._db.execute(
                "INSERT INTO events (time, job, action, args, result) VALUES (?, ?, 'review_again', ?, '{}')",
                (datetime.now(UTC).isoformat(timespec="milliseconds"), job, _dumps({"block": block})),
            )
        result["review_again_blocks"] = found

    def _hand_on(self, end: str, side: int, pts: np.ndarray, owner: str) -> str:
        """The block an end that leaves its block is handed to: the block whose cell holds the end point, or, for a
        point inside the owner's own cell, the neighbour block across a face within overlap_um + 10 um that the
        segment heads to (cos >= 0.5 to the face normal; the best such face with a block behind it).

        Args:
            end: end id, for the messages.
            side: 0 (first point) or 1 (last point).
            pts: (n, 3) the segment's points.
            owner: the block whose work the end is now.

        Returns:
            The block id; ValueError with what to do instead otherwise.
        """
        point = pts[-side]
        blocks = self.blocks()
        holder = next(
            (b for b in blocks if (np.asarray(b["low"]) <= point).all() and (point < np.asarray(b["high"])).all()),
            None,
        )
        if holder is not None and holder["id"] == owner:  # inside its own cell: only out through a face ahead
            earlier = pts[-2::-1] if side else pts[1:]  # the other points, from this end inwards
            far = np.flatnonzero(np.linalg.norm(earlier - point, axis=1) >= DIRECTION_UM)
            if not len(far):
                raise ValueError(
                    f"{end}: no point of its segment lies {DIRECTION_UM:g} um or more from the end, so it "
                    "shows no direction; trace on, or close the end with a reason"
                )
            ahead = point - earlier[far[0]]
            ahead = ahead / np.linalg.norm(ahead)  # outward direction of the segment at this end
            low, high = np.asarray(holder["low"]), np.asarray(holder["high"])
            gaps, normals = np.r_[point - low, high - point], np.r_[-np.eye(3), np.eye(3)]
            agree = np.where(gaps <= holder["overlap_um"] + FACE_UM, normals @ ahead, -np.inf)
            faces = [int(f) for f in np.argsort(-agree, kind="stable") if agree[f] >= FACE_AGREEMENT]
            if not faces:
                axis = int(np.argmax(np.abs(ahead)))
                with np.errstate(divide="ignore", invalid="ignore"):
                    exits = np.where(
                        ahead > 0, (high - point) / ahead, np.where(ahead < 0, (low - point) / ahead, np.inf)
                    )
                heading = f"{'-+'[int(ahead[axis] > 0)]}{'xyz'[axis]}"
                raise ValueError(
                    f"the end at {point.round(1).tolist()} heads along {heading}, where block {owner} "
                    f"continues for {exits.min():.0f} um: trace on from {end}, or close the end with a reason"
                )
            by_index = {tuple(b["index"]): b for b in blocks}
            cells = [list(holder["index"]) for _ in faces]
            for cell, face in zip(cells, faces, strict=True):
                cell[face % 3] += -1 if face < 3 else 1
            holder = next((by_index[tuple(c)] for c in cells if tuple(c) in by_index), None)
            if holder is None:  # at a corner the best face with a block behind it wins
                raise ValueError(
                    f"the cell {cells[0]} across the face of block {owner} that the end heads to is not a "
                    "block; close the end with a reason instead"
                )
        if holder is None:
            raise ValueError(
                f"no block holds the end point {point.round(1).tolist()}; close the end "
                "(leaves_nerve, leaves_volume or image_edge) instead"
            )
        return holder["id"]

    def _review_count(self) -> int:
        """Number of the latest review in the store (0 when none): a decision made now is newer than all of them."""
        return self._db.execute("SELECT COALESCE(MAX(n), 0) FROM reviews").fetchone()[0]

    def _review_state(self) -> tuple[dict[str, tuple[str, str, bool, str]], dict[int, bool]]:
        """Current reviews of every record.

        Returns:
            ({target id: (latest current verdict, its reason, verified, its repair text)}, {review n: current}).
        """
        marks = dict(
            self._db.execute("SELECT id, review_mark FROM segments UNION ALL SELECT id, review_mark FROM candidates")
        )
        state: dict[str, tuple] = {}
        current: dict[int, bool] = {}
        for n, target, verdict, reason, void, repair in self._db.execute(
            "SELECT n, target, verdict, reason, void, repair FROM reviews ORDER BY n"
        ):
            current[n] = not void and n > marks.get(target, 0)
            if current[n]:
                rejected = (target in state and state[target][2]) or verdict == "rejected"
                state[target] = (verdict, reason, rejected, repair or "")
        return {t: (v, r, v == "confirmed" and not rej, rep) for t, (v, r, rej, rep) in state.items()}, current

    # jobs

    def register_job(self, job: str, role: str) -> dict:
        """Register a job id with its role (fixed for good); registering the same pair again changes nothing.

        Args:
            job: id matching ^[a-z0-9][a-z0-9_.-]{0,63}$.
            role: worker, verifier or orchestrator.

        Returns:
            {"job", "role"}.
        """
        if not isinstance(job, str) or not JOB_PATTERN.fullmatch(job):
            raise ValueError(f"job id {job!r} must match ^[a-z0-9][a-z0-9_.-]{{0,63}}$")
        _check(role, ROLES, "role")
        self._db.execute("BEGIN IMMEDIATE")
        try:
            known = self._db.execute("SELECT role FROM jobs WHERE id = ?", (job,)).fetchone()
            if known is not None and known[0] != role:
                raise ValueError(f"job {job} is registered as {known[0]}; a job's role never changes")
            if known is None:
                now = datetime.now(UTC).isoformat(timespec="milliseconds")
                self._db.execute("INSERT INTO jobs (id, role, time) VALUES (?, ?, ?)", (job, role, now))
                self._db.execute(
                    "INSERT INTO events (time, job, action, args, result) VALUES (?, ?, 'register_job', ?, '{}')",
                    (now, job, _dumps({"role": role})),
                )
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        return {"job": job, "role": role}

    def jobs(self) -> dict[str, str]:
        """Registered jobs.

        Returns:
            {job id: role}.
        """
        return dict(self._db.execute("SELECT id, role FROM jobs ORDER BY id"))

    # blocks

    def make_blocks(
        self,
        job: str,
        mask: np.ndarray,
        voxel_size: Sequence[float],
        labels: Iterable[int],
        size_um: float,
        overlap_um: float,
    ) -> list[str]:
        """Create the blocks: lattice cells that hold at least one voxel centre with one of the labels (orchestrator).

        Args:
            job: id of the job that writes.
            mask: label array, axes (x, y, z), voxel i covering [i, i + 1) * voxel_size from the origin.
            voxel_size: um per voxel (x, y, z).
            labels: region labels that make a cell a block (e.g. (1, 2, 3) for the whole nerve).
            size_um: edge of the cubic cells.
            overlap_um: margin worked on every side of a block.

        Returns:
            The block ids, in lattice order (x slowest).
        """
        mask, voxel_size, labels = np.asarray(mask), np.asarray(voxel_size, dtype=float), [int(v) for v in labels]
        if mask.ndim != 3 or voxel_size.shape != (3,) or not (voxel_size > 0).all():
            raise ValueError("mask must be a 3-D label array (x, y, z) and voxel_size three positive um values")
        if not size_um > 0 or not overlap_um >= 0:
            raise ValueError("size_um must be positive and overlap_um not negative")
        inside, lattice = np.isin(mask, labels), []
        for axis in range(3):
            cell = np.floor((np.arange(mask.shape[axis]) + 0.5) * voxel_size[axis] / size_um).astype(int)
            starts = np.flatnonzero(np.r_[True, np.diff(cell) != 0])
            inside = np.logical_or.reduceat(inside, starts, axis=axis)
            lattice.append(cell[starts])
        cells = [tuple(int(lattice[a][i]) for a, i in enumerate(idx)) for idx in np.argwhere(inside)]
        args = {"labels": labels, "size_um": size_um, "overlap_um": overlap_um}
        with self._transaction(job, "make_blocks", args, ("orchestrator",)) as result:
            existing = self._db.execute("SELECT COUNT(*) FROM blocks").fetchone()[0]
            if existing:
                raise ValueError(f"the store holds {existing} blocks already; blocks are made once per project")
            ids = [f"b{ix}_{iy}_{iz}" for ix, iy, iz in cells]
            self._db.executemany(
                "INSERT INTO blocks (id, ix, iy, iz, low, high, overlap_um, status, job, note) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?, '')",
                [
                    (i, *c, _dumps([v * size_um for v in c]), _dumps([(v + 1) * size_um for v in c]), overlap_um, job)
                    for i, c in zip(ids, cells, strict=True)
                ],
            )
            result["count"] = len(ids)
        return ids

    def blocks(self, status: str | None = None) -> list[dict]:
        """List blocks in lattice order.

        Args:
            status: only blocks with this status (open, claimed, traced, reviewed) when given.

        Returns:
            Dicts with id, index (ix, iy, iz), low, high (the lattice cell), overlap_um, status, job (the last job
            that claimed it), note (the last finish or review note), reopen_note (the note of the last
            `reopen_block`, kept until the block is finished again; None otherwise) and reviewed_by (the verifier of
            the last `review_block`; for blocks reviewed before this field existed, the job of the block's latest
            review, or of its latest review_block event when it has no review; None when neither exists).
        """
        where = "WHERE status = ?" if status else ""
        rows = self._rows(f"SELECT * FROM blocks {where} ORDER BY ix, iy, iz", (status,) if status else ())
        keys = ("id", "low", "high", "overlap_um", "status", "job", "note", "reopen_note", "reviewed_by")
        return [{k: r[k] for k in keys} | {"index": [r["ix"], r["iy"], r["iz"]]} for r in rows]

    def sent_back(self, block: str | None = None) -> list[dict]:
        """The blocks sent back to traced because a chain started to count after their review (`review_again_blocks`
        of the write that did it) and still traced since: any other status change clears the mark.

        Args:
            block: only this block when given.

        Returns:
            [{"block", "time" (ISO, UTC), "job" (the job whose write sent it back)}] in lattice order.
        """
        where, params = ("AND id = ?", (block,)) if block else ("", ())
        rows = self._db.execute(
            "SELECT id, sent_back_time, sent_back_job FROM blocks WHERE status = 'traced' "
            f"AND sent_back_time IS NOT NULL {where} ORDER BY ix, iy, iz",
            params,
        )
        return [{"block": b, "time": t, "job": j} for b, t, j in rows]

    def claim_block(self, job: str, block: str | None = None) -> dict | None:
        """Claim the next open block (lattice order) or the named open one, atomically (worker). A traced or reviewed
        block is claimed again only after the orchestrator reopens it (`reopen_block`). (A block with live controls
        is always traced or reviewed: controls are planted in traced blocks and freeze their status.)

        Args:
            job: id of the claiming job.
            block: id of the open block to claim; None: the next open one.

        Returns:
            The claimed block (as in `blocks`), or None when block is None and no block is open.
        """
        with self._transaction(job, "claim_block", {"block": block}, ("worker",)) as result:
            if block is None:
                rows = self._rows("SELECT * FROM blocks WHERE status = 'open' ORDER BY ix, iy, iz LIMIT 1")
                if not rows:
                    result["block"] = None
                    return None
                row = rows[0]
            else:
                row = self._one("blocks", block)
                if row["status"] == "claimed":
                    raise ValueError(f"block {block} is claimed by job {row['job']}")
                if row["status"] != "open":
                    raise ValueError(
                        f"block {block} is {row['status']}; the orchestrator reopens it for rework with "
                        f"`blocks reopen {block}`"
                    )
            self._db.execute(
                "UPDATE blocks SET status = 'claimed', job = ?, sent_back_time = NULL, sent_back_job = NULL "
                "WHERE id = ?",
                (job, row["id"]),
            )
            result["block"] = row["id"]
        return next(b for b in self.blocks() if b["id"] == row["id"])

    def finish_block(self, job: str, block: str, note: str) -> dict:
        """Mark a block claimed by this worker traced; refused while work is left.

        Args:
            job: id of the job that claimed it.
            block: block id.
            note: what was done, for the record.

        Returns:
            The block's summary.
        """
        with self._transaction(job, "finish_block", {"block": block, "note": note}, ("worker",)):
            self._claimed(block, job)
            summary = self.summary(block)
            left = {k: v for k, v in summary["todo"].items() if v}
            if left:
                raise ValueError(
                    f"block {block} cannot be finished, work is left: "
                    + "; ".join(
                        f"{len(v)} {k} ({', '.join(v[:20])}{', ...' if len(v) > 20 else ''})" for k, v in left.items()
                    )
                )
            self._db.execute(
                "UPDATE blocks SET status = 'traced', note = ?, reopen_note = NULL, sent_back_time = NULL, "
                "sent_back_job = NULL WHERE id = ?",
                (note, block),
            )
        return summary

    def reopen_block(self, job: str, block: str, note: str) -> dict:
        """Open a traced or reviewed block again for rework (orchestrator); its current reviews stay as they are.

        Args:
            job: id of the orchestrator.
            block: block id; not claimed, not open already, and without live controls (retire them first).
            note: why, for the record (required).

        Returns:
            The block (as in `blocks`: "note" is the last finish or review note, "reopen_note" this note) plus "was"
            (the status before).
        """
        with self._transaction(job, "reopen_block", {"block": block, "note": note}, ("orchestrator",)) as result:
            row = self._one("blocks", block)
            if not note.strip():
                raise ValueError("reopening a block needs a note saying why")
            if row["status"] == "claimed":
                raise ValueError(f"block {block} is claimed by job {row['job']}; use release_block")
            if row["status"] == "open":
                raise ValueError(f"block {block} is open already")
            if self._db.execute(f"SELECT 1 FROM ({LIVE_CONTROL_BLOCKS}) WHERE block = ?", (block,)).fetchone():
                raise ValueError(f"block {block} holds live controls; retire the block's controls first")
            self._db.execute(
                "UPDATE blocks SET status = 'open', reopen_note = ?, sent_back_time = NULL, sent_back_job = NULL "
                "WHERE id = ?",
                (note, block),
            )
            result["was"] = row["status"]
        return next(b for b in self.blocks() if b["id"] == block) | {"was": row["status"]}

    def release_block(self, job: str, block: str) -> dict:
        """Give a claimed block back (the worker that holds the claim, or the orchestrator for any block); it becomes
        open (every claim starts from an open block).

        Args:
            job: id of the releasing job.
            block: block id.

        Returns:
            The block (as in `blocks`).
        """
        with self._transaction(job, "release_block", {"block": block}, ("worker", "orchestrator")) as result:
            row = self._one("blocks", block)
            if row["status"] != "claimed":
                raise ValueError(f"block {block} is {row['status']}, not claimed")
            role = self._db.execute("SELECT role FROM jobs WHERE id = ?", (job,)).fetchone()[0]
            if role == "worker" and row["job"] != job:
                raise ValueError(
                    f"block {block} is claimed by job {row['job']}; only it or the orchestrator releases it"
                )
            self._db.execute(
                "UPDATE blocks SET status = 'open', sent_back_time = NULL, sent_back_job = NULL WHERE id = ?", (block,)
            )
            result.update(status="open", claimed_by=row["job"])
        return next(b for b in self.blocks() if b["id"] == block)

    # candidates

    def add_candidates(self, job: str, block: str, channel: str, candidates: list[dict]) -> list[str]:
        """Store the tube candidates of one open block and channel (once per block and channel), all pending
        (orchestrator).

        Args:
            job: id of the job that writes.
            block: block id.
            channel: channel name.
            candidates: dicts as `geometry.candidates` returns them (at least a "point"). An optional "meets" (two
                lists, one per end, of positions in THIS list) is stored with the ids given in this call instead.

        Returns:
            Their ids, "c1", "c2", ... unique in the project, in input order.
        """
        args = {"block": block, "channel": channel, "count": len(candidates)}
        with self._transaction(job, "add_candidates", args, ("orchestrator",)) as result:
            if (status := self._one("blocks", block)["status"]) != "open":
                raise ValueError(f"block {block} is {status}; candidates are added to open blocks only")
            if any("point" not in c for c in candidates):
                raise ValueError("every candidate needs a 'point'")
            positions = range(len(candidates))
            for c in candidates:
                meets = c.get("meets", [[], []])
                whole = all(isinstance(i, int | np.integer) and not isinstance(i, bool) for end in meets for i in end)
                if len(meets) != 2 or not whole or any(i not in positions for end in meets for i in end):
                    raise ValueError("'meets' must be two lists of positions in the list given to add_candidates")
            known = self._db.execute(
                "SELECT COUNT(*) FROM candidates WHERE block = ? AND channel = ?", (block, str(channel))
            ).fetchone()[0]
            if known:
                raise ValueError(f"block {block} holds {known} candidates of channel {channel} already")
            first = self._db.execute("SELECT COALESCE(MAX(n), 0) + 1 FROM candidates").fetchone()[0]
            ids = [f"c{first + i}" for i in range(len(candidates))]
            candidates = [
                c | ({"meets": [[ids[int(i)] for i in end] for end in c["meets"]]} if "meets" in c else {})
                for c in candidates
            ]
            self._db.executemany(
                "INSERT INTO candidates (n, id, block, channel, data, disposition, reason, job) "
                "VALUES (?, ?, ?, ?, ?, 'pending', '', ?)",
                [(first + i, ids[i], block, str(channel), _dumps(c), job) for i, c in enumerate(candidates)],
            )
            result["ids"] = f"{ids[0]}..{ids[-1]}" if ids else ""
        return ids

    def candidates(self, block: str | None = None, disposition: str | None = None) -> list[dict]:
        """List candidates in id order.

        Args:
            block: only this block's when given.
            disposition: only those with this disposition when given.

        Returns:
            Dicts with the candidate's own fields plus id, block, channel, disposition, reason, segment, job (that
            added it), disposed_by, review and review_reason (latest current verdict and its reason, else None).
        """
        clauses = [(c, v) for c, v in (("block = ?", block), ("disposition = ?", disposition)) if v is not None]
        where = ("WHERE " + " AND ".join(c for c, _ in clauses)) if clauses else ""
        rows = self._rows(f"SELECT * FROM candidates {where} ORDER BY n", [v for _, v in clauses])
        state, _ = self._review_state()
        keys = ("id", "block", "channel", "disposition", "reason", "segment", "job", "disposed_by")
        return [
            r["data"]
            | {k: r[k] for k in keys}
            | dict(zip(("review", "review_reason"), state.get(r["id"], (None, None, False))[:2], strict=True))
            for r in rows
        ]

    def dispose_candidate(
        self, job: str, id: str, disposition: str, reason: str = "", segment: str | None = None
    ) -> dict:
        """Set a candidate's disposition (worker holding the candidate's block); earlier reviews of it go stale.

        The store keeps a candidate and its segments in step: it is accepted only onto an accepted segment and not
        while another accepted segment holds it, and it is not dismissed while a segment holds it. A segment holds
        the candidate when it is a proposed or accepted segment adopted from it, or the accepted segment it is
        accepted onto. Accepting it again onto the segment that holds it changes nothing.

        Args:
            job: id of the job that writes.
            id: candidate id.
            disposition: pending, accepted (segment required: an accepted segment) or dismissed (reason required).
            reason: why (required for dismissed).
            segment: the segment the candidate is part of (accepted only; any block).

        Returns:
            The candidate (as in `candidates`).
        """
        _check(disposition, DISPOSITIONS, "disposition")
        args = {"id": id, "disposition": disposition, "reason": reason, "segment": segment}
        with self._transaction(job, "dispose_candidate", args, ("worker",)):
            row = self._one("candidates", id)
            self._claimed(row["block"], job)
            if disposition == "dismissed" and not reason.strip():
                raise ValueError("dismissing a candidate needs a reason")
            if disposition != "accepted" and segment is not None:
                raise ValueError("a segment is given only when accepting a candidate")
            holders = dict(  # live segments that hold the candidate: adopted from it, or the one it is accepted onto
                self._db.execute(
                    "SELECT id, status FROM segments WHERE (candidate = ? AND status IN ('proposed', 'accepted')) "
                    "OR (id = ? AND ? = 'accepted' AND status = 'accepted')",
                    (id, row["segment"], row["disposition"]),
                )
            )
            if disposition == "accepted":
                if segment is None:
                    raise ValueError("accepting a candidate needs the id of the accepted segment it is part of")
                if (status := self._one("segments", segment, hide_controls=True)["status"]) != "accepted":
                    raise ValueError(f"{id} is accepted only onto an accepted segment; {segment} is {status}")
                other = next((h for h, st in holders.items() if st == "accepted" and h != segment), None)
                if other:
                    raise ValueError(
                        f"{id} is held by accepted segment {other}; a candidate belongs to one accepted segment: "
                        f"reject {other} first, or accept {id} onto {other}"
                    )
                if (row["disposition"], row["segment"]) == ("accepted", segment):
                    return next(c for c in self.candidates(row["block"]) if c["id"] == id)  # already so: no change
            if disposition == "dismissed" and holders:
                held, status = next(iter(sorted(holders.items())))
                raise ValueError(f"{id} is held by {status} segment {held}: reject {held} before dismissing {id}")
            self._db.execute(
                "UPDATE candidates SET disposition = ?, reason = ?, segment = ?, disposed_by = ?, review_mark = ? "
                "WHERE id = ?",
                (disposition, reason, segment, job, self._review_count(), id),
            )
        return next(c for c in self.candidates(row["block"]) if c["id"] == id)

    # segments

    def add_segment(
        self,
        job: str,
        block: str,
        channel: str,
        points: np.ndarray,
        radius_um: np.ndarray,
        measures: dict,
        control: str | None = None,
        evidence: Iterable[str] = (),
        vessel_class: str | None = None,
        confidence: str | None = None,
        note: str = "",
        end_reason: str = "fades",
        segment_id: str | None = None,
        candidate: str | None = None,
    ) -> str:
        """Store a traced centre line as a proposed segment (worker holding the block), or plant a control.

        A control (orchestrator, traced block only) is stored accepted, made and accepted in the name of the block's
        worker (the job that last claimed it), with the given evidence, class, confidence and note (all required) and
        two ends closed with end_reason; its truth is kept apart and never logged.

        Args:
            job: id of the job that writes.
            block: block it was traced in.
            channel: channel name it was traced on.
            points: (n, 3) centre line, n >= 2, finite, consecutive points distinct.
            radius_um: (n,) finite positive radius per point.
            measures: JSON-like measurements (contrast, tortuosity, ...) kept with the segment.
            control: None for a traced segment; "true" or "false" for a control of known truth.
            evidence: control only: evidence files (absolute or relative to the project folder) that must exist.
            vessel_class: control only: artery, vein, capillary, lymphatic or unknown.
            confidence: control only: high, medium or low.
            note: control only: the note a worker would have written.
            end_reason: control only: closing reason of its two ends.
            segment_id: control only: the id to store it under, drawn before with `draw_segment_id` (so that its
                evidence can name it); refused when taken.
            candidate: worker segments only: the pending candidate of the same block the segment was adopted from;
                refused while an earlier segment adopted from it is still proposed.

        Returns:
            The new id, "s1", "s2", ...
        """
        _check(control, CONTROLS, "control")
        if control is not None:
            if candidate is not None:
                raise ValueError("a control is not adopted from a candidate")
            member = {"channel": channel, "points": points, "radius_um": radius_um, "measures": measures}
            member |= {"evidence": evidence, "vessel_class": vessel_class, "confidence": confidence, "note": note}
            member |= {"segment_id": segment_id} if segment_id is not None else {}
            return self.add_control_chain(job, block, control, [member], [], [(end_reason, end_reason)])[0]
        points, radius = _line(points, radius_um)
        if evidence or vessel_class or confidence or note or segment_id:
            raise ValueError(
                "evidence, class, confidence and note are given with set_segment, not add_segment; segment_id goes "
                "with controls only"
            )
        args = {"block": block, "channel": channel, "points": len(points), "measures": measures}
        with self._transaction(job, "add_segment", args, ("worker",)) as res:
            self._claimed(block, job)
            if candidate is not None:
                source = self._one("candidates", candidate)
                if source["block"] != block or source["disposition"] != "pending":
                    raise ValueError(
                        f"{candidate} is a {source['disposition']} candidate of block {source['block']}; a segment "
                        f"of {block} is adopted from a pending candidate of its own block"
                    )
                earlier = self._db.execute(
                    "SELECT id FROM segments WHERE candidate = ? AND status = 'proposed'", (candidate,)
                ).fetchone()
                if earlier:
                    raise ValueError(f"{candidate} is adopted already as {earlier[0]}; accept or reject {earlier[0]}")
            seg = self._insert_segment(
                block, channel, points, radius, measures, ("proposed", None, None, None, "", "[]", job, 0), candidate
            )
            res["id"] = seg
        return seg

    def _insert_segment(
        self,
        block: str,
        channel: str,
        points: np.ndarray,
        radius: np.ndarray,
        measures: dict,
        decided: tuple,
        candidate: str | None = None,
        segment_id: str | None = None,
    ) -> str:
        """Insert one segment row under a new id (inside a transaction).

        Args:
            block: block id.
            channel: channel name.
            points: (n, 3) checked centre line.
            radius: (n,) checked radii.
            measures: JSON-like measurements.
            decided: (status, class, confidence, accepted_by, note, evidence JSON, job, review_mark).
            candidate: the candidate it was adopted from, if any.
            segment_id: the id to use (refused when taken); else one is drawn.

        Returns:
            The segment id.
        """
        seg = segment_id or self.draw_segment_id()
        if self._db.execute("SELECT 1 FROM segments WHERE id = ?", (seg,)).fetchone():
            raise ValueError(f"segment id {seg} is taken; draw another")
        n = self._db.execute("SELECT COALESCE(MAX(n), 0) + 1 FROM segments").fetchone()[0]
        self._db.execute(
            "INSERT INTO segments (n, id, block, channel, points, radius, measures, status, class, confidence, "
            "accepted_by, note, evidence, job, review_mark, candidate, length_um) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (n, seg, block, str(channel), _dumps(points), _dumps(radius), _dumps(measures), *decided, candidate)
            + (float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),),
        )
        return seg

    def add_control_chain(
        self,
        job: str,
        block: str,
        control: str,
        members: Sequence[dict],
        joins: Sequence[Sequence] = (),
        end_reasons: Sequence[Sequence[str]] | None = None,
    ) -> list[str]:
        """Plant the control segments of one chain and the joins among them in ONE transaction (orchestrator, traced
        block only): if any member or join is refused, nothing is stored. Each member is stored like a worker's
        accepted segment, in the name of the block's worker (the job that last claimed it); its truth is kept apart
        and never logged. Ends that are not joined are closed with their end reason (any closing reason, the anchoring
        ones included: a false copy of an anchored chain carries the source's reasons).

        Args:
            job: id of the orchestrator.
            block: the traced block.
            control: "true" or "false", for every member.
            members: per member a dict with "channel", "points" ((n, 3)), "radius_um" ((n,)), "measures", "evidence"
                (files that must exist), "vessel_class", "confidence", "note" (all required), and optionally
                "segment_id" (drawn before with `draw_segment_id`, so that its evidence can name it).
            joins: (member index, side, other member index) per join: end `side` (0 first point, 1 last) of the first
                member joins the other member's line at its nearest point, within the usual join limit; each end at
                most once, never to its own member. For an end-to-end pair name both ends.
            end_reasons: per member the closing reasons of its two ends, (side 0, side 1); None: "fades" for all.
                The reason of a joined end is not used. "leaves_block" (a copy cut at the work box) hands the end to
                the block across the face as `set_end` does, without reopening that block; a control's end is never
                open work there (not in todo, not in a chain's open_ends).

        Returns:
            The members' segment ids, in the order given.
        """
        _check(control, ("true", "false"), "control")
        if not members:
            raise ValueError("a control chain needs at least one member")
        reasons = [tuple(r) for r in end_reasons] if end_reasons is not None else [("fades", "fades")] * len(members)
        if len(reasons) != len(members) or any(len(r) != 2 for r in reasons):
            raise ValueError("end_reasons needs two closing reasons per member")
        for pair in reasons:
            for reason in pair:
                _check(reason, (*CLOSE_REASONS, "leaves_block"), "end reason")
        lines = []
        for i, m in enumerate(members):
            lines.append(_line(m["points"], m["radius_um"]))
            _check(m.get("vessel_class"), CLASSES, f"member {i} vessel_class")
            _check(m.get("confidence"), CONFIDENCES, f"member {i} confidence")
            if not list(m.get("evidence", ())) or not str(m.get("note", "")).strip():
                raise ValueError(f"member {i}: a control needs evidence files and a note, like an accepted segment")
            if m.get("segment_id") is not None and not re.fullmatch(r"s[1-9][0-9]*", m["segment_id"]):
                raise ValueError(f"segment_id {m['segment_id']!r} must be 's' and a number, as from draw_segment_id")
        joins = [(int(a), int(side), int(b)) for a, side, b in joins]
        if any(
            not (0 <= a < len(members) and 0 <= b < len(members) and side in (0, 1) and a != b) for a, side, b in joins
        ):
            raise ValueError(
                "a join is (member index, side 0 or 1, other member index) within the chain, never a member to itself"
            )
        if len({(a, side) for a, side, _ in joins}) != len(joins):
            raise ValueError("each end of a member is joined at most once")
        args = {"block": block, "members": len(members), "joins": len(joins)}
        with self._transaction(job, "add_segments", args, ("orchestrator",)) as result:
            row = self._one("blocks", block)
            if row["status"] != "traced":
                raise ValueError(f"block {block} is {row['status']}; controls are planted in traced blocks only")
            worker, mark, ids = row["job"], self._review_count(), []
            for m, (points, radius), pair in zip(members, lines, reasons, strict=True):
                evidence = list(dict.fromkeys(str(p) for p in m["evidence"]))
                self._check_files(evidence)
                decided = (
                    "accepted",
                    m["vessel_class"],
                    m["confidence"],
                    worker,
                    m["note"],
                    _dumps(evidence),
                    worker,
                    mark,
                )
                seg = self._insert_segment(
                    block, m["channel"], points, radius, m.get("measures") or {}, decided, None, m.get("segment_id")
                )
                self._db.execute("INSERT INTO controls (segment, control, job) VALUES (?, ?, ?)", (seg, control, job))
                for side in (0, 1):  # a cut end leaves the block like a worker's; its neighbour is not reopened
                    leaves = pair[side] == "leaves_block" and not any(a == len(ids) and e == side for a, e, _ in joins)
                    self._db.execute(
                        "INSERT INTO ends (id, segment, side, point, block, state, reason, job, handed_to) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            f"{seg}:{side}",
                            seg,
                            side,
                            _dumps(points[-side]),
                            block,
                            "leaves_block" if leaves else "closed",
                            "" if leaves else pair[side],
                            worker,
                            self._hand_on(f"{seg}:{side}", side, points, block) if leaves else None,
                        ),
                    )
                ids.append(seg)
            for a, side, b in joins:
                end = self._rows("SELECT * FROM ends WHERE id = ?", (f"{ids[a]}:{side}",))[0]
                _, k, t, near, _ = self._join_point(end, ids[b], hide_controls=False)
                self._db.execute(
                    "UPDATE ends SET state = 'joined', reason = '', other = ?, join_point = ?, join_at = ? "
                    "WHERE id = ?",
                    (ids[b], _dumps(near.tolist()), _dumps([k, t]), end["id"]),
                )
            result["ids"] = ids
        return ids

    def set_segment(
        self,
        job: str,
        id: str,
        status: str,
        vessel_class: str | None = None,
        confidence: str | None = None,
        note: str = "",
        evidence: Iterable[str] = (),
        measures: dict | None = None,
    ) -> dict:
        """Decide on a segment (worker holding its block). Class, confidence and note keep their stored values when
        not given; evidence adds up. Becoming accepted, or a new class, confidence or note while accepted, is a new
        decision: earlier reviews of the segment go stale. Accepting an accepted segment again with the same class,
        confidence and note (only evidence added) changes nothing else (reviews stay current, joins stay). Leaving
        accepted (or being rejected) opens the ends joined to it again and returns the candidates accepted onto it to
        pending, so that a candidate is accepted only while its segment is.

        Args:
            job: id of the job that writes.
            id: segment id.
            status: proposed, accepted (class, confidence and evidence needed) or rejected (a new note needed, the
                stored one does not count).
            vessel_class: artery, vein, capillary, lymphatic or unknown.
            confidence: high, medium or low.
            note: replaces the stored note when not empty.
            evidence: files (absolute or relative to the project folder) that must exist; added to the stored ones.
            measures: new measurements that replace the stored ones (taken again at accept, e.g. the overlap with
                other segments); only when the segment becomes accepted with this call (it is not accepted yet).

        Returns:
            The segment (as in `segments`), plus "reopened_ends" and "pending_candidates": the ends joined to it that
            are open again and the candidates returned to pending, and "reopened_blocks".
        """
        _check(status, SEGMENT_STATUS, "status")
        if vessel_class is not None:
            _check(vessel_class, CLASSES, "vessel_class")
        if confidence is not None:
            _check(confidence, CONFIDENCES, "confidence")
        evidence = [str(p) for p in evidence]
        args = {"id": id, "status": status, "class": vessel_class, "confidence": confidence, "note": note}
        args |= {"evidence": evidence, "measures": measures}
        with self._transaction(job, "set_segment", args, ("worker",)) as result:
            row = self._one("segments", id, hide_controls=True)
            self._claimed(row["block"], job)
            self._check_files(evidence)
            if measures is not None and not (status == "accepted" and row["status"] != "accepted"):
                raise ValueError(
                    f"measures are replaced only when the segment becomes accepted ({id} is "
                    f"{row['status']}, asked {status})"
                )
            if status == "rejected" and not note.strip():
                raise ValueError("rejecting a segment needs a new note saying why")
            source = self._one("candidates", row["candidate"]) if row["candidate"] and status != "rejected" else None
            if source and source["disposition"] == "dismissed":  # a dismissed candidate keeps no live adopted segment
                raise ValueError(
                    f"{id} was adopted from {source['id']}, which is dismissed: {id} cannot be {status} again; "
                    "trace the vessel anew if it is one"
                )
            if source and status == "accepted" and source["disposition"] == "accepted" and source["segment"] != id:
                raise ValueError(  # the candidate belongs to one accepted segment
                    f"{id} was adopted from {source['id']}, which is accepted with {source['segment']} now: reject {id}"
                )
            vessel_class, confidence = vessel_class or row["class"], confidence or row["confidence"]
            note = note or row["note"]
            evidence = row["evidence"] + [p for p in dict.fromkeys(evidence) if p not in row["evidence"]]
            if status == "accepted" and not (vessel_class and confidence and evidence):
                raise ValueError("accepting a segment needs vessel_class, confidence and at least one evidence file")
            new_accept = status == "accepted" and (
                row["status"] != "accepted"
                or (vessel_class, confidence, note) != (row["class"], row["confidence"], row["note"])
            )
            self._db.execute(
                "UPDATE segments SET status = ?, class = ?, confidence = ?, note = ?, evidence = ?, accepted_by = ?, "
                "review_mark = ?, measures = ? WHERE id = ?",
                (
                    status,
                    vessel_class,
                    confidence,
                    note,
                    _dumps(evidence),
                    job if new_accept else row["accepted_by"],
                    self._review_count() if new_accept else row["review_mark"],
                    _dumps(row["measures"] if measures is None else measures),
                    id,
                ),
            )
            if status == "accepted":
                self._db.executemany(
                    "INSERT OR IGNORE INTO ends (id, segment, side, point, block, state, reason, job) "
                    "VALUES (?, ?, ?, ?, ?, 'open', '', ?)",
                    [(f"{id}:{s}", id, s, _dumps(row["points"][-s]), row["block"], job) for s in (0, 1)],
                )
            result.update(reopened_ends=[], pending_candidates=[])
            if (row["status"] == "accepted" and status != "accepted") or status == "rejected":  # leaves accepted
                self._withdraw([id], result)
            self._review_again(job, result)
        return self.segments(ids=[id])[0] | result

    def _withdraw(self, segments: list[str], result: dict) -> None:
        """Undo what rests on segments that stop being accepted: the ends of other segments joined to them open again
        (joins among the withdrawn segments themselves stay, so retired control chains keep their shape) and the
        candidates accepted onto them return to pending, losing their reviews; the blocks concerned reopen.

        Args:
            segments: segment ids.
            result: event result summary; gets "reopened_ends", "pending_candidates" and "reopened_blocks".
        """
        marks = ", ".join("?" * len(segments))
        found = self._db.execute(
            "SELECT ends.id, COALESCE(ends.handed_to, ends.block), segments.status FROM ends "
            f"JOIN segments ON segments.id = ends.segment WHERE ends.other IN ({marks}) AND ends.state = 'joined' "
            f"AND ends.segment NOT IN ({marks}) ORDER BY ends.id",
            segments + segments,
        ).fetchall()
        self._db.executemany(
            "UPDATE ends SET state = 'open', reason = '', other = NULL, join_point = NULL, join_at = NULL WHERE id = ?",
            [(e,) for e, _, _ in found],
        )
        freed = self._db.execute(
            f"SELECT id, block FROM candidates WHERE segment IN ({marks}) AND disposition = 'accepted' ORDER BY n",
            segments,
        ).fetchall()
        self._db.executemany(
            "UPDATE candidates SET disposition = 'pending', segment = NULL, review_mark = ? WHERE id = ?",
            [(self._review_count(), c) for c, _ in freed],
        )
        result["reopened_ends"] = [e for e, _, _ in found]
        result["pending_candidates"] = [c for c, _ in freed]
        self._reopen([b for _, b, s in found if s == "accepted"] + [b for _, b in freed], result)

    def segments(
        self,
        block: str | None = None,
        status: str | None = None,
        box: Sequence | None = None,
        ids: Sequence[str] | None = None,
        reveal_controls: bool = False,
    ) -> list[dict]:
        """List segments in id order.

        Args:
            block: only those traced in this block when given.
            status: only those with this status when given.
            box: (low, high) corners in um: only segments whose line passes through or touches the box when given.
            ids: only these segment ids when given.
            reveal_controls: add the field "control" (None, "true" or "false") and list retired controls (status
                "retired"); without it controls look like any other accepted segment and retired ones are absent.

        Returns:
            Dicts with id, points (n, 3) and radius_um (n,) as arrays, status, class, confidence, note, evidence,
            channel, block, job, measures, candidate (the candidate it was adopted from, else None), review and
            review_reason (latest current verdict and its reason, None when
            there is none), verified (latest current review confirmed and no current rejection), repair (the repair
            text of the latest current review while it is open: None once the segment is no longer accepted or the
            review went stale, by a new decision or by a real change of an end's state, reason or other segment),
            chain, chain_length_um and counts (accepted segments: the chain among the accepted, see `chains`; else
            None, None, False), exported (verified, and its chain among the verified counts), and control when
            revealed.
        """
        if ids is not None and not ids:
            return []
        filters = (("segments.block = ?", block), ("segments.status = ?", status))
        clauses = [(c, v) for c, v in filters if v is not None]
        if ids is not None:
            clauses.append((f"segments.id IN ({', '.join('?' * len(ids))})", None))
        if not reveal_controls:
            clauses.append(("segments.status != 'retired'", None))
        params = [v for _, v in clauses if v is not None] + list(ids or [])
        where = ("WHERE " + " AND ".join(c for c, _ in clauses)) if clauses else ""
        keys = ("status", "class", "confidence", "note", "evidence", "channel", "block", "job", "measures", "candidate")
        keys += ("control",) if reveal_controls else ()
        state, out = self._review_state()[0], []
        sql = "SELECT segments.*, controls.control FROM segments LEFT JOIN controls ON controls.segment = segments.id"
        for r in self._rows(f"{sql} {where} ORDER BY {BY_ID_NUMBER}", params):
            points = np.asarray(r["points"], dtype=float)
            if box is not None:
                t0, t1 = clip_pieces(points[:-1], points[1:], np.asarray(box[0], float), np.asarray(box[1], float))
                if not (t1 >= t0).any():
                    continue
            review, reason, verified, repair = state.get(r["id"], (None, None, False, ""))
            out.append(
                {"id": r["id"], "points": points, "radius_um": np.asarray(r["radius"], dtype=float)}
                | {k: r[k] for k in keys}
                | {"review": review, "review_reason": reason, "verified": verified}
                | {"repair": repair if repair and r["status"] == "accepted" else None}
                | {"chain": None, "chain_length_um": None, "counts": False, "exported": False}
            )
        if any(row["status"] == "accepted" for row in out):  # the chains once per call, not per row
            every, verified = self._chain_maps(state)
            for row in out:
                if row["id"] in every:
                    chain = every[row["id"]]
                    row |= {"chain": chain["chain"], "chain_length_um": chain["length_um"], "counts": chain["counts"]}
                    row["exported"] = row["id"] in verified and verified[row["id"]]["counts"]
        return out

    # ends

    def set_end(self, job: str, end: str, state: str, reason: str = "", other: str | None = None) -> dict:
        """Set the state of a segment end (worker holding the end's owner block).

        Args:
            job: id of the job that writes.
            end: end id "s12:0" or "s12:1" of an accepted segment.
            state: open, joined (other = an accepted segment of any block within max(25 um, 1.5 times the larger
                radius of the end and the join point), at most 80 um; when the join point lies within 5 um of an
                open end of the other segment, the two ends are joined to each other end to end),
                leaves_block (handed to the block whose cell holds the point; for a point inside the cell of the
                block that owns the end, to the neighbour block across the face, among those within overlap_um + 10
                um whose outward normal agrees with the segment's outward direction there by cos >= 0.5, that agrees
                best and has a block behind it; the direction runs from the first earlier point at least 10 um from
                the end) or closed (reason one of fades, leaves_volume, leaves_nerve, image_edge, too_thin).
            reason: closing reason, or a free note for the other states.
            other: segment id for joined.

        Returns:
            The end (as in `ends`), plus "distance_um" for a join, "also_joined" for the other segment's end joined
            back, "handed_to", and "reopened_blocks" when a traced or reviewed block got the end.
        """
        _check(state, END_STATES, "state")
        args = {"end": end, "state": state, "reason": reason, "other": other}
        with self._transaction(job, "set_end", args, ("worker",)) as result:
            rows = self._rows(
                "SELECT ends.* FROM ends JOIN segments ON segments.id = ends.segment "
                "WHERE ends.id = ? AND segments.status = 'accepted' "
                "AND ends.segment NOT IN (SELECT segment FROM controls)",
                (end,),
            )
            if not rows:
                raise ValueError(f"no end {end!r}: ends exist only for accepted segments, as 's12:0' or 's12:1'")
            row, point = rows[0], np.asarray(rows[0]["point"], dtype=float)
            owner = row["handed_to"] or row["block"]
            self._claimed(owner, job)
            if (other is not None) != (state == "joined"):
                raise ValueError("other (a segment id) is given exactly when the state is joined")
            handed, join_point, join_at = row["handed_to"], None, None
            if state == "joined":
                host_points, k, t, near, dist = self._join_point(row, other)
                result["distance_um"] = round(dist, 3)
                side = int(np.argmin(np.linalg.norm(host_points[[0, -1]] - near, axis=1)))
                partner = self._rows("SELECT * FROM ends WHERE id = ? AND state = 'open'", (f"{other}:{side}",))
                if partner and np.linalg.norm(host_points[-side] - near) <= PARTNER_UM:  # end to end: join both
                    near, (k, t) = host_points[-side], ((0, 0.0) if side == 0 else (len(host_points) - 2, 1.0))
                    own_last = len(self._one("segments", row["segment"])["points"]) - 2
                    self._db.execute(
                        "UPDATE ends SET state = 'joined', reason = '', other = ?, join_point = ?, join_at = ?, "
                        "job = ? WHERE id = ?",
                        (
                            row["segment"],
                            _dumps(point),
                            _dumps((0, 0.0) if row["side"] == 0 else (own_last, 1.0)),
                            job,
                            partner[0]["id"],
                        ),
                    )
                    self._repair_made(other)  # the host's end changed from open to joined
                    result["also_joined"] = partner[0]["id"]
                join_point, join_at = near.tolist(), [k, t]
            elif state == "leaves_block":
                pts = np.asarray(self._one("segments", row["segment"])["points"], dtype=float)
                handed = self._hand_on(end, row["side"], pts, owner)
                result["handed_to"] = handed
                self._reopen([handed], result)
            elif state == "closed":
                _check(reason, CLOSE_REASONS, "closing reason")
            self._db.execute(
                "UPDATE ends SET state = ?, reason = ?, other = ?, join_point = ?, join_at = ?, handed_to = ?, "
                "job = ? WHERE id = ?",
                (
                    state,
                    reason,
                    other,
                    None if join_point is None else _dumps(join_point),
                    None if join_at is None else _dumps(join_at),
                    handed,
                    job,
                    end,
                ),
            )
            if (state, reason, other) != (row["state"], row["reason"], row["other"]):
                self._repair_made(row["segment"])
            self._review_again(job, result)
        return next(e for e in self.ends() if e["id"] == end) | result

    def ends(self, block: str | None = None, state: str | None = None, reveal_controls: bool = False) -> list[dict]:
        """List the ends of accepted segments.

        Args:
            block: only ends of segments traced in this block or handed to it when given.
            state: only ends in this state when given.
            reveal_controls: leave the ends of controls out (else they are listed like any end).

        Returns:
            Dicts with id, segment, side (0 first point, 1 last), point, block (of the segment), handed_to, owner
            (handed_to or else block: the block whose work the end is), state, reason, other, join_point, join_at
            ([piece index, fraction] on the other segment), job.
        """
        sql = "SELECT ends.* FROM ends JOIN segments ON segments.id = ends.segment WHERE segments.status = 'accepted'"
        params: list = []
        if block is not None:
            sql, params = sql + " AND (ends.block = ? OR ends.handed_to = ?)", params + [block, block]
        if state is not None:
            sql, params = sql + " AND ends.state = ?", params + [state]
        if reveal_controls:
            sql += " AND ends.segment NOT IN (SELECT segment FROM controls)"
        rows = self._rows(sql + f" ORDER BY {BY_ID_NUMBER}, ends.side", params)
        return [
            {k: v for k, v in r.items() if k != "review_mark"}  # a column of stores made in one earlier version
            | {"owner": r["handed_to"] or r["block"]}
            for r in rows
        ]

    def summary(self, block: str | None = None, reveal_controls: bool = False) -> dict:
        """Counts of a block (or of the whole project) and the work left before it can be finished.

        Args:
            block: block id, or None for the whole project.
            reveal_controls: leave the controls out of every count and length (else they count like any segment).

        Returns:
            {"block", "segments": count per status, "candidates": count per disposition, "ends": count per state
            (ends of segments traced here), "accepted_length_um": per class, "chains": {"counting", "fragments"
            (chains with an accepted segment here), "counting_segments", "fragment_segments" (accepted segments here),
            "counting_length_um", "fragment_length_um" (their length here)}, "reviews": accepted segments per latest
            current verdict, "unreviewed" (segments of chains that count without a current verdict), "verified" and
            "exported", "todo": {"pending_candidates", "proposed_segments", "open_ends" (open or handed here and not
            yet joined or closed)}: id lists}.
        """
        segments = [s for s in self.segments(block=block, reveal_controls=reveal_controls) if not s.get("control")]
        control_ids = {r[0] for r in self._db.execute("SELECT segment FROM controls")}
        candidates = self.candidates(block=block)
        ends = self.ends(block=block, reveal_controls=reveal_controls)
        own = [e for e in ends if block is None or e["block"] == block]
        accepted = [s for s in segments if s["status"] == "accepted"]
        pieces = {s["id"]: float(np.linalg.norm(np.diff(s["points"], axis=0), axis=1).sum()) for s in accepted}
        length: dict[str, float] = {}
        for s in accepted:
            length[s["class"]] = round(length.get(s["class"], 0.0) + pieces[s["id"]], 3)
        counting = [s for s in accepted if s["counts"]]
        fragment = [s for s in accepted if not s["counts"]]
        chains = {
            "counting": len({s["chain"] for s in counting}),
            "fragments": len({s["chain"] for s in fragment}),
            "counting_segments": len(counting),
            "fragment_segments": len(fragment),
            "counting_length_um": round(sum(pieces[s["id"]] for s in counting), 3),
            "fragment_length_um": round(sum(pieces[s["id"]] for s in fragment), 3),
        }
        return {
            "block": block,
            "segments": {k: sum(s["status"] == k for s in segments) for k in SEGMENT_STATUS},
            "candidates": {k: sum(c["disposition"] == k for c in candidates) for k in DISPOSITIONS},
            "ends": {k: sum(e["state"] == k for e in own) for k in END_STATES},
            "accepted_length_um": length,
            "chains": chains,
            "reviews": {k: sum(s["review"] == k for s in accepted) for k in VERDICTS}
            | {
                "unreviewed": sum(s["review"] is None and s["counts"] for s in accepted),
                "verified": sum(s["verified"] for s in accepted),
                "exported": sum(s["exported"] and s["id"] not in control_ids for s in accepted),
            },
            "todo": {
                "pending_candidates": [c["id"] for c in candidates if c["disposition"] == "pending"],
                "proposed_segments": [s["id"] for s in segments if s["status"] == "proposed"],
                "open_ends": [
                    e["id"]
                    for e in ends
                    if e["state"] in ("open", "leaves_block")
                    and (block is None or e["owner"] == block)
                    and e["segment"] not in control_ids  # a control's end is never open work
                ],
            },
        }

    # reviews and controls

    def add_review(
        self,
        job: str,
        target: str,
        verdict: str,
        reason: str = "",
        evidence: Iterable[str] = (),
        repair: str = "",
    ) -> dict:
        """Record a verifier's verdict on an accepted segment of a chain that counts, or on a disposed candidate
        (verifier). Fragments are not judged.

        Args:
            job: id of the reviewing job.
            target: segment id "s.." (accepted, of a chain that counts) or candidate id "c.." (accepted or dismissed).
            verdict: confirmed, rejected or uncertain (the last two need a reason).
            reason: why.
            evidence: files (absolute or relative to the project folder) that must exist.
            repair: with "confirmed" on a segment only: a repair the worker still has to make (e.g. join an end over
                a gap); the verdict stays a confirmation. See `segments` for when a repair counts as settled.

        Returns:
            The review (as in `reviews`).
        """
        return self._record_reviews(job, "add_review", [target], verdict, reason, evidence, repair)[0]

    def add_reviews(
        self, job: str, targets: Sequence[str], verdict: str, reason: str = "", evidence: Iterable[str] = ()
    ) -> list[dict]:
        """The same verdict on several segments (or candidates) in one transaction, all or none: the chain verdict
        (verifier). Each target as in `add_review`; no repair.

        Args:
            job: id of the reviewing job.
            targets: segment or candidate ids, each once.
            verdict: confirmed, rejected or uncertain (the last two need a reason).
            reason: why.
            evidence: files (absolute or relative to the project folder) that must exist.

        Returns:
            The reviews (as in `reviews`), in the order of targets.
        """
        return self._record_reviews(job, "add_reviews", list(targets), verdict, reason, evidence, "")

    def _record_reviews(
        self, job: str, action: str, targets: list[str], verdict: str, reason: str, evidence: Iterable[str], repair: str
    ) -> list[dict]:
        """Check and store verdicts for `add_review` and `add_reviews` in one transaction.

        Args:
            job: id of the reviewing job.
            action: name of the write for the event log.
            targets: segment or candidate ids.
            verdict: confirmed, rejected or uncertain.
            reason: why.
            evidence: evidence files.
            repair: repair text ("" for none).

        Returns:
            The stored reviews (as in `reviews`), in the order of targets.
        """
        _check(verdict, VERDICTS, "verdict")
        evidence = list(dict.fromkeys(str(p) for p in evidence))
        args = {"targets": targets} if action == "add_reviews" else {"target": targets[0]}
        args |= {"verdict": verdict, "reason": reason, "evidence": evidence, "repair": repair}
        with self._transaction(job, action, args, ("verifier",)) as result:
            if not targets or len(set(targets)) != len(targets):
                raise ValueError("name each target once, at least one")
            if repair.strip() and (verdict != "confirmed" or not targets[0].startswith("s")):
                raise ValueError("a repair goes with a confirmed segment verdict only")
            if verdict != "confirmed" and not reason.strip():
                raise ValueError(f"a {verdict} verdict needs a reason")
            self._check_files(evidence)
            segment_ids = [t for t in targets if t.startswith("s")]
            chained = {r["id"]: r for r in self.segments(ids=segment_ids)} if segment_ids else {}
            rows = []
            for target in targets:
                if target.startswith("s"):
                    row = self._one("segments", target)
                    decided = row["status"] == "accepted"
                else:
                    row = self._one("candidates", target)
                    decided = row["disposition"] != "pending"
                if not decided:
                    raise ValueError(
                        f"{target} is not decided yet: only accepted segments and disposed candidates are reviewed"
                    )
                if target.startswith("s") and not chained[target]["counts"]:
                    raise ValueError(
                        f"{target} is a fragment of a chain of {chained[target]['chain_length_um']:.0f} um; only "
                        f"chains of {CHAIN_MIN_UM:.0f} um or anchored ones are judged"
                    )
                rows.append(row)
            first = self._review_count() + 1
            self._db.executemany(
                "INSERT INTO reviews (n, id, target, block, verdict, reason, evidence, job, time, repair) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        first + i,
                        f"r{first + i}",
                        t,
                        row["block"],
                        verdict,
                        reason,
                        _dumps(evidence),
                        job,
                        datetime.now(UTC).isoformat(),
                        repair.strip(),
                    )
                    for i, (t, row) in enumerate(zip(targets, rows, strict=True))
                ],
            )
            result["ids"] = [f"r{first + i}" for i in range(len(targets))]
        return [self.reviews(t, reveal_controls=True)[-1] for t in targets]

    def reviews(self, target: str | None = None, block: str | None = None, reveal_controls: bool = False) -> list[dict]:
        """List reviews, oldest first.

        Args:
            target: only the reviews of this segment or candidate when given.
            block: only the reviews of records of this block when given.
            reveal_controls: also list the reviews of control segments (live or retired), hidden otherwise.

        Returns:
            Dicts with id, target, block, verdict, reason, evidence, job, time, repair ("" when none), void (voided
            by the orchestrator) and
            current (not void and newer than the target's latest decision, so it counts).
        """
        clauses = [(c, v) for c, v in (("target = ?", target), ("block = ?", block)) if v is not None]
        if not reveal_controls:
            clauses.append(("target NOT IN (SELECT segment FROM controls)", None))
        where = ("WHERE " + " AND ".join(c for c, _ in clauses)) if clauses else ""
        rows = self._rows(f"SELECT * FROM reviews {where} ORDER BY n", [v for _, v in clauses if v is not None])
        current = self._review_state()[1]
        return [
            {k: v for k, v in r.items() if k != "n"} | {"void": bool(r["void"]), "current": current[r["n"]]}
            for r in rows
        ]

    def review_block(self, job: str, block: str, note: str) -> dict:
        """Mark a traced block reviewed (verifier): every accepted segment of it in a chain that counts has a current
        verdict (fragments are not judged). A verdict may be a rejection or "uncertain": "reviewed" means reviewed,
        not approved; rejected items are reworked through `reopen_block`. Refused while such a segment has no
        current review, and while work is left (work handed
        in by other blocks while the block holds live controls waits and does not count). On a block that is reviewed
        already, the verifier who reviewed it may call it again to replace the note (nothing else changes); when the
        store knows no reviewer for it, any verifier may.

        Args:
            job: id of the reviewing job.
            block: block id.
            note: what the review found, for the record.

        Returns:
            The block's summary.
        """
        with self._transaction(job, "review_block", {"block": block, "note": note}, ("verifier",)):
            row = self._one("blocks", block)
            if row["status"] == "reviewed":
                if row["reviewed_by"] not in (None, job):  # None: no review left to tell who: any verifier
                    by = row["reviewed_by"]
                    raise ValueError(f"block {block} was reviewed by {by}; only {by} may replace its note")
                self._db.execute("UPDATE blocks SET note = ? WHERE id = ?", (note, block))
                return self.summary(block)
            if row["status"] != "traced":
                raise ValueError(f"block {block} is {row['status']}; only traced blocks are reviewed")
            live = self._db.execute(f"SELECT 1 FROM ({LIVE_CONTROL_BLOCKS}) WHERE block = ?", (block,)).fetchone()
            if not live and any(self.summary(block)["todo"].values()):
                raise ValueError(f"block {block} has work left: {self.summary(block)['todo']}")
            accepted = self.segments(block=block, status="accepted")
            left = [s["id"] for s in accepted if s["review"] is None and s["counts"]]  # fragments are not judged
            if left:
                raise ValueError(f"block {block} has {len(left)} accepted segments without a review: {', '.join(left)}")
            self._db.execute(
                "UPDATE blocks SET status = 'reviewed', note = ?, reviewed_by = ?, sent_back_time = NULL, "
                "sent_back_job = NULL WHERE id = ?",
                (note, job, block),
            )
            summary = self.summary(block)
        return summary

    def void_reviews(self, job: str, reviewer: str, block: str, reason: str) -> dict:
        """Make a reviewer's reviews of a block stop counting (orchestrator); a reviewed block goes back to traced.

        Args:
            job: id of the orchestrator.
            reviewer: the verifier job whose reviews are voided.
            block: block id.
            reason: why (for example: failed the controls).

        Returns:
            {"voided": count, "block_status"}.
        """
        args = {"reviewer": reviewer, "block": block, "reason": reason}
        with self._transaction(job, "void_reviews", args, ("orchestrator",)) as result:
            row = self._one("blocks", block)
            if not reason.strip():
                raise ValueError("voiding reviews needs a reason")
            if self._db.execute("SELECT role FROM jobs WHERE id = ?", (reviewer,)).fetchone() != ("verifier",):
                raise ValueError(f"{reviewer!r} is not a registered verifier")
            count = self._db.execute(
                "UPDATE reviews SET void = 1 WHERE job = ? AND block = ? AND void = 0", (reviewer, block)
            ).rowcount
            status = "traced" if row["status"] == "reviewed" else row["status"]
            self._db.execute("UPDATE blocks SET status = ? WHERE id = ?", (status, block))
            result.update(voided=count, block_status=status)
        return dict(result)

    def retire_controls(self, job: str, block: str) -> dict:
        """Withdraw the live controls of a block after its review (orchestrator): they become "retired", the ends
        joined to them open again and the candidates accepted onto them return to pending, with the usual reopening.
        The block itself keeps its status unless work is waiting in it (handed in while the controls were live, or
        freed now): then it opens.

        Args:
            job: id of the orchestrator.
            block: block id.

        Returns:
            {"retired": segment ids, "reopened_ends", "pending_candidates", "reopened_blocks"}.
        """
        with self._transaction(job, "retire_controls", {"block": block}, ("orchestrator",)) as result:
            self._one("blocks", block)
            ids = [
                r[0]
                for r in self._db.execute(
                    "SELECT segments.id FROM segments JOIN controls ON controls.segment = segments.id "
                    f"WHERE segments.block = ? AND segments.status = 'accepted' ORDER BY {BY_ID_NUMBER}",
                    (block,),
                )
            ]
            self._db.executemany("UPDATE segments SET status = 'retired' WHERE id = ?", [(i,) for i in ids])
            result.update(retired=ids, reopened_ends=[], pending_candidates=[])
            if ids:
                self._withdraw(ids, result)
            if any(self.summary(block)["todo"].values()):
                self._reopen([block], result)
            self._review_again(job, result)
        return {"reopened_blocks": []} | dict(result)

    def record_reveal(self, job: str, target: str) -> None:
        """Record that a verifier was shown the worker's notes and evidence of a segment or candidate (verifier).
        Repeats are kept; `control_report` uses the first reveal of each job in each block.

        Args:
            job: id of the verifier.
            target: segment id "s.." (any stored segment: rejected and retired ones too, since a verifier may
                reveal what it judged whatever became of it) or candidate id "c..".
        """
        with self._transaction(job, "record_reveal", {"target": target}, ("verifier",)) as result:
            table = "segments" if target.startswith("s") else "candidates"
            found = self._db.execute(f"SELECT block FROM {table} WHERE id = ?", (target,)).fetchone()
            if found is None:
                raise ValueError(f"no {table[:-1]} {target!r} in the store")
            row = {"block": found[0]}
            self._db.execute(
                "INSERT INTO reveals (job, target, block, review_mark, time) VALUES (?, ?, ?, ?, ?)",
                (job, target, row["block"], self._review_count(), datetime.now(UTC).isoformat(timespec="milliseconds")),
            )
            result["block"] = row["block"]

    def control_report(self, block: str | None = None) -> dict:
        """How each reviewing job did on the controls. Per job and control it counts the verdict the job HELD when it
        was first shown the notes and evidence of anything in the control's block (`record_reveal`): its latest
        verdict on the control made before that reveal; when the job never had a reveal there, its latest verdict.
        A job that reveals before giving a verdict counts as seen without a verdict (a miss). Voided reviews count:
        a void discards a verifier's verdicts for the block, not the record of how it did. So a change after a reveal
        never improves the score; such changes are listed apart.

        Args:
            block: only the controls of this block when given.

        The headline numbers count control CHAINS, by the chain's verdict from the counted verdicts of its members:
        "confirmed" when every member is, "rejected" when at least one is and none is confirmed, "mixed" when some
        are confirmed and some rejected, else "uncertain" (a member without a verdict included). A true chain is a
        hit only when "confirmed"; a false chain is caught when "rejected" and passed (a false alarm) when
        "confirmed"; "mixed" and "uncertain" are counted on their own, never as a hit or a catch.

        Returns:
            {job: {"chains_seen", "true_chains", "true_confirmed", "true_rejected", "true_mixed", "true_uncertain",
            "false_chains", "false_rejected" (caught), "false_confirmed" (passed), "false_mixed", "false_uncertain",
            "hit_rate" (true confirmed / true chains), "false_alarm_rate" (false confirmed / false chains; None when
            there were none), "misses": [{"chain", "control", "verdict"}] (true chains not confirmed, false chains
            not rejected), "chains": [{"chain", "control", "members", "verdict"}] per control chain the job judged,
            "changed_after_reveal": [{"id", "control", "before", "after"}] per segment (the latest verdict differs
            from the counted one), "by_segment": {"controls_seen", "true_seen", "true_confirmed", "false_seen",
            "false_rejected", "false_confirmed", "hit_rate", "false_alarm_rate", "misses": [{"id", "control",
            "verdict"}]} (the same counted per control segment, None for a missing verdict)}}.
        """
        segments = {s["id"]: s for s in self.segments(block=block, reveal_controls=True) if s["control"]}
        first_reveal = {  # (job, block) -> number of the last review made before the job's first reveal there
            (j, b): mark
            for j, b, mark in self._db.execute(
                "SELECT job, block, review_mark FROM reveals "
                "WHERE n IN (SELECT MIN(n) FROM reveals GROUP BY job, block)"
            )
        }
        held: dict[str, dict[str, str | None]] = {}
        latest: dict[str, dict[str, str]] = {}
        for r in self.reviews(block=block, reveal_controls=True):  # oldest first
            if r["target"] not in segments:
                continue
            latest.setdefault(r["job"], {})[r["target"]] = r["verdict"]
            mark = first_reveal.get((r["job"], segments[r["target"]]["block"]))
            if mark is None or int(r["id"][1:]) <= mark:
                held.setdefault(r["job"], {})[r["target"]] = r["verdict"]
        for job, judged in latest.items():  # a control first judged after the reveal: seen without a verdict
            for target in judged:
                held.setdefault(job, {}).setdefault(target, None)
        controls = {k: s["control"] for k, s in segments.items()}
        segs, ends = self._chain_data(("accepted", "retired"))  # retired controls keep their chains
        groups = {c["chain"]: c["members"] for c in _chains_of(segs, ends, [g for g in segs if g in controls]).values()}
        report = {}
        for job, seen in sorted(held.items()):
            chains = []
            for chain, members in sorted(groups.items(), key=lambda item: int(item[0][1:])):
                if not any(m in seen for m in members):
                    continue
                verdicts = [seen.get(m) for m in members]
                rejected, confirmed = "rejected" in verdicts, "confirmed" in verdicts
                verdict = (
                    "confirmed"
                    if verdicts.count("confirmed") == len(verdicts)
                    else "mixed"
                    if rejected and confirmed
                    else "rejected"
                    if rejected
                    else "uncertain"
                )
                chains.append({"chain": chain, "control": controls[chain], "members": members, "verdict": verdict})
            report[job] = {"chains_seen": len(chains)}
            for kind in ("true", "false"):
                mine = [c["verdict"] for c in chains if c["control"] == kind]
                report[job][f"{kind}_chains"] = len(mine)
                report[job] |= {f"{kind}_{v}": mine.count(v) for v in ("confirmed", "rejected", "mixed", "uncertain")}
            true_n, false_n = report[job]["true_chains"], report[job]["false_chains"]
            true = [v for c, v in seen.items() if controls[c] == "true"]
            false = [v for c, v in seen.items() if controls[c] == "false"]
            report[job] |= {
                "hit_rate": report[job]["true_confirmed"] / true_n if true_n else None,
                "false_alarm_rate": report[job]["false_confirmed"] / false_n if false_n else None,
                "misses": [
                    {"chain": c["chain"], "control": c["control"], "verdict": c["verdict"]}
                    for c in chains
                    if c["verdict"] != ("confirmed" if c["control"] == "true" else "rejected")
                ],
                "chains": chains,
                "changed_after_reveal": [
                    {"id": c, "control": controls[c], "before": v, "after": latest[job][c]}
                    for c, v in seen.items()
                    if latest[job][c] != v
                ],
                "by_segment": {
                    "controls_seen": len(seen),
                    "true_seen": len(true),
                    "true_confirmed": true.count("confirmed"),
                    "false_seen": len(false),
                    "false_rejected": false.count("rejected"),
                    "false_confirmed": false.count("confirmed"),
                    "hit_rate": true.count("confirmed") / len(true) if true else None,
                    "false_alarm_rate": false.count("confirmed") / len(false) if false else None,
                    "misses": [
                        {"id": c, "control": controls[c], "verdict": v}
                        for c, v in seen.items()
                        if v != ("confirmed" if controls[c] == "true" else "rejected")
                    ],
                },
            }
        return report

    # exports

    def _graph(self, verified_only: bool) -> tuple[np.ndarray, np.ndarray, list[str], list[tuple[int, int, dict]]]:
        """Graph of the exported segments: trace points as nodes, joined ends merged with their join points.

        Args:
            verified_only: only the exported segments (verified, and their chain among the verified counts); else
                the accepted segments of chains that count. Fragments and controls are always left out.

        Returns:
            (node positions (N, 3), node radii (N,), class of each node (of the segment its position comes from),
            edges (node a, node b, segment dict) in segment and point order); nodes ordered by first use.
        """
        segments = [
            s
            for s in self.segments(status="accepted", reveal_controls=True)
            if s["control"] is None and (s["exported"] if verified_only else s["counts"])
        ]
        if not segments:
            return np.zeros((0, 3)), np.zeros(0), [], []
        known = {s["id"] for s in segments}
        joins = [e for e in self.ends(state="joined") if e["segment"] in known and e["other"] in known]
        inserts: dict[str, list] = {}
        for e in joins:
            inserts.setdefault(e["other"], []).append((e["join_at"][0], e["join_at"][1], e["id"]))
        pos, rad, owner, vertices, host_vertex = [], [], [], {}, {}
        for s in segments:
            pts, r = s["points"], s["radius_um"]
            entries = {float(i): (pts[i], r[i]) for i in range(len(pts))}
            attach = []
            for k, t, end in sorted(inserts.get(s["id"], [])):
                piece = float(np.linalg.norm(pts[k + 1] - pts[k]))
                param = float(k) if t * piece <= SNAP_UM else float(k + 1) if (1 - t) * piece <= SNAP_UM else k + t
                entries.setdefault(param, (pts[k] + t * (pts[k + 1] - pts[k]), r[k] + t * (r[k + 1] - r[k])))
                attach.append((param, end))
            params = sorted(entries)
            index = {p: len(pos) + i for i, p in enumerate(params)}
            pos += [entries[p][0] for p in params]
            rad += [entries[p][1] for p in params]
            owner += [s] * len(params)
            vertices[s["id"]] = [index[p] for p in params]
            host_vertex.update({end: index[p] for p, end in attach})
        merged = [(vertices[e["segment"]][-e["side"]], host_vertex[e["id"]]) for e in joins]
        a = np.array([m[0] for m in merged], dtype=int)
        b = np.array([m[1] for m in merged], dtype=int)
        _, group = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(pos), len(pos))))
        joined_ends = set(a.tolist())
        rep: dict[int, int] = {}
        for v in range(len(pos)):  # a group sits where its first member that is not a joined end sits
            g = int(group[v])
            if g not in rep or (rep[g] in joined_ends and v not in joined_ends):
                rep[g] = v
        node: dict[int, int] = {}
        for v in range(len(pos)):  # nodes numbered in the order of their representatives, in one pass
            if rep[int(group[v])] == v:
                node[int(group[v])] = len(node)
        reps = [rep[g] for g in sorted(node, key=node.__getitem__)]
        edges = [
            (node[int(group[u])], node[int(group[v])], s)
            for s in segments
            for u, v in zip(vertices[s["id"]][:-1], vertices[s["id"]][1:], strict=True)
            if group[u] != group[v]
        ]
        positions = np.array([pos[v] for v in reps], dtype=float).reshape(-1, 3)
        return positions, np.array([rad[v] for v in reps], dtype=float), [owner[v]["class"] for v in reps], edges

    def export_tables(
        self, job: str, nodes_csv: Path | str, segments_csv: Path | str, verified_only: bool = True
    ) -> dict:
        """Write the segments as node and segment tables in the layout of tree.nodes.csv / tree.segments.csv
        (orchestrator).

        Args:
            job: id of the exporting job.
            nodes_csv: output nodes table (node_id, x_um, y_um, z_um, radius_um, degree).
            segments_csv: output segments table, one row per straight piece (segment_id, start_node, end_node,
                diameter_um = sum of the two node radii (the stored per-point radius), length_um, branch_id = number
                of the trace "s12" -> 12, vessel_class, confidence, channel, radius_median_um and
                radius_half_median_um = the trace's median of the stored radius and by half maximum, from its
                measures; empty when not measured).
            verified_only: only the exported segments; else the accepted segments of chains that count (fragments
                and controls never).

        Returns:
            {"nodes": count, "segments": count}.
        """
        args = {"nodes_csv": str(nodes_csv), "segments_csv": str(segments_csv), "verified_only": verified_only}
        with self._transaction(job, "export_tables", args, ("orchestrator",)) as result:
            positions, radius, _, edges = self._graph(verified_only)
            degree = np.bincount(
                np.array([n for a, b, _ in edges for n in (a, b)], dtype=int), minlength=len(positions)
            )
            with open(nodes_csv, "w", newline="") as f:
                f.write("node_id,x_um,y_um,z_um,radius_um,degree\n")
                f.writelines(
                    f"{i + 1},{p[0]:.6f},{p[1]:.6f},{p[2]:.6f},{r:.6f},{degree[i]}\n"
                    for i, (p, r) in enumerate(zip(positions, radius, strict=True))
                )
            with open(segments_csv, "w", newline="") as f:
                f.write(
                    "segment_id,start_node,end_node,diameter_um,length_um,branch_id,vessel_class,confidence,channel,"
                    "radius_median_um,radius_half_median_um\n"
                )
                for i, (a, b, s) in enumerate(edges):
                    length = float(np.linalg.norm(positions[a] - positions[b]))
                    medians = [(s["measures"] or {}).get(k) for k in ("radius_median_um", "radius_half_median_um")]
                    f.write(
                        f"{i + 1},{a + 1},{b + 1},{radius[a] + radius[b]:.6f},{length:.6f},{s['id'][1:]},"
                        f"{s['class']},{s['confidence']},{s['channel']},"
                        + ",".join(f"{m:.6f}" if isinstance(m, int | float) else "" for m in medians)
                        + "\n"
                    )
            result.update(nodes=len(positions), segments=len(edges))
        return dict(result)

    def export_swc(self, job: str, path: Path | str, verified_only: bool = True) -> dict:
        """Write the segments as SWC, one tree per connected piece rooted at its first node (orchestrator).

        A loop cannot be expressed in SWC: each edge that closes one is written as a copy of one of its nodes whose
        parent is the other, so all geometry is kept. Type codes are custom, above the standard 0-4 so that neuron
        readers do not misread them: unknown 0, artery 5, vein 6, capillary 7, lymphatic 8 (in the header).

        Args:
            job: id of the exporting job.
            path: output file.
            verified_only: only the exported segments; else the accepted segments of chains that count (fragments
                and controls never).

        Returns:
            {"nodes": rows written, "trees": count, "loop_copies": count}.
        """
        with self._transaction(
            job, "export_swc", {"path": str(path), "verified_only": verified_only}, ("orchestrator",)
        ) as result:
            positions, radius, classes, edges = self._graph(verified_only)
            neighbours: list[list[int]] = [[] for _ in positions]
            for a, b, _ in edges:
                neighbours[a].append(b)
                neighbours[b].append(a)
            swc_id = np.zeros(len(positions), dtype=int)
            rows, used, trees = [], set(), 0
            for root in range(len(positions)):
                if swc_id[root]:
                    continue
                trees += 1
                queue = deque([root])
                swc_id[root] = len(rows) + 1
                rows.append((root, -1))
                while queue:
                    u = queue.popleft()
                    for v in neighbours[u]:
                        edge = (min(u, v), max(u, v))
                        if edge in used:
                            continue
                        used.add(edge)
                        rows.append((v, swc_id[u]))
                        if not swc_id[v]:
                            swc_id[v] = len(rows)
                            queue.append(v)
            with open(path, "w", newline="") as f:
                f.write("# vessel_trace export; type: " + ", ".join(f"{k} {v}" for k, v in SWC_TYPES.items()) + "\n")
                f.write("# id type x y z radius parent\n")
                for i, (n, parent) in enumerate(rows):
                    p = positions[n]
                    f.write(
                        f"{i + 1} {SWC_TYPES.get(classes[n], 0)} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                        f"{radius[n]:.6f} {parent}\n"
                    )
            result.update(nodes=len(rows), trees=trees, loop_copies=len(rows) - len(positions))
        return dict(result)
