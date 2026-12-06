"""Command line of the vessel tracing toolkit: `python -m vessel_trace COMMAND ... [--project DIR] [--job ID]
[--role worker|verifier|orchestrator]` (defaults from VT_PROJECT, VT_JOB, VT_ROLE).

It ties volume.py, views.py, geometry.py, store.py and score.py together for three roles (docs/vessel_trace_spec.md,
"Roles and verification"; options in docs/agent_briefs/vessel_trace_cli.md). Every command prints exactly one strict
JSON object on standard output (numbers rounded to 0.1 above 100, else to 3 significant digits) with the key `images`
(absolute paths of the PNGs it wrote); a failure prints {"error": "...", "images": []} and exits with code 2.
Pictures go to `views/<job>/` in the project folder (`v1.png`, ... with JSON sidecars; `sN_evidence.png`).

Wherever a point is expected a reference is accepted: `x,y,z` in um, `cN` (middle of candidate N), `cN:0`, `cN:1`
(its ends), `sN:0`, `sN:1` (ends of segment N), `vN:PX,PY` (pixel of view N of this job; depth of the brightest voxel
along the ray).

`prepare` caches per block (cache/BLOCK.npz, compressed) for each channel the 3 um isotropic image as uint16 counts
(rounded to whole counts: at most 0.5 count error), the tube filter response and the vessel body depth map
(geometry.body) as float16 (relative error below 0.05 %), with origin, spacing and threshold.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import math
import os
import re
import sys
import time
import warnings
from collections.abc import Callable, Iterator
from functools import cached_property
from pathlib import Path

import numpy as np

ROLES = ("worker", "verifier", "orchestrator")
ALLOWED = {  # command -> roles that may run it
    **dict.fromkeys(
        (
            "init",
            "blocks make",
            "blocks list",
            "blocks release",
            "blocks reopen",
            "prepare",
            "control add",
            "control report",
            "control retire",
            "review void",
            "job add",
            "export",
            "score",
        ),
        ("orchestrator",),
    ),
    **dict.fromkeys(("claim", "finish", "dismiss", "trace", "adopt", "accept", "reject", "end"), ("worker",)),
    **dict.fromkeys(
        ("view", "look", "click", "profile", "snap", "candidates", "summary", "trace --dry-run"),
        ("worker", "verifier", "orchestrator"),
    ),
    **dict.fromkeys(("review evidence", "review verdict", "review reveal", "review finish"), ("verifier",)),
    **dict.fromkeys(("review list",), ("verifier", "orchestrator")),  # the orchestrator: --as JOB, read only
    **dict.fromkeys(("chains",), ("worker", "orchestrator")),  # a verifier sees only chains that count (review list)
}
STAINS = {"sma": "SMA-488", "endomucin": "endomucin-568", "lyve1": "LYVE1-647"}
PREPARE_SPACING_UM, PREPARE_MARGIN_UM = 3.0, 60.0
CANDIDATE_RED, END_COLOR = [255, 60, 60], [0, 200, 255]
SNAP_RADII_UM = (10.0, 25.0, 50.0)  # snap search radii, tried in turn
MOVED_WARN_UM = 15.0  # a waypoint snapped farther than this is named in a warning
PIXEL_BODY_MIN_UM, PIXEL_BODY_NEAR_UM = 3.0, 15.0  # a pixel goes to the vessel body only if this deep or this near
LOCK_WAIT_S = 120.0  # longest wait for the segment lock
GAP_WARN_UM = 15.0  # a stretch of path outside the vessel body longer than this is named in a warning
NEAREST_BODY_UM = 150.0  # how far a refused snap looks for the nearest vessel body
CACHE_VERSION = 2  # 2: the body of geometry.body(..., image=image), closing 0; older caches are rebuilt
MIN_INSIDE_UM = 40.0  # a path with less than this inside its block's work box belongs to the neighbour
WORK_SLACK_UM = 5.0  # a trace may leave its block's work box by this much
# a candidate whose middle point lies this close to an accepted line (or within its radius there) lies on it
ON_SEGMENT_UM = 15.0
NETWORK_CHANNELS: tuple[str, ...] = ("endomucin",)  # default of project.json's network_channels

CANDIDATE_PAGE = 24  # rows of a worker's `candidates` answer (`--offset`, `--all`)
# closing an end as fades: tube response beyond the end over this reach, at least this share of the line's own, or a
# candidate line within this distance going on (check_fades)
FADES_REACH_UM, FADES_SHARE, FADES_CANDIDATE_UM = 30.0, 0.5, 15.0
TRACE_STEP_UM = 8.0  # point spacing of a traced line (geometry.path's step_um); adopted lines are resampled to it
ADOPT_MAX, ADOPT_ROW_WIDTH = 4, 1200  # `adopt`: candidates per call, width of a row of its picture
WIDE_UM = 30.0  # a network line in a bright structure wider than this (width_um) is accepted after thin views
THIN_VIEW_UM = 25.0  # thickest slab of such a view (per tile)
HELD_SHARE = 0.9  # share of a segment's points the worker's views must hold
CONFIRMED_WITHDRAWN = "confirmed vessel withdrawn"  # the note of a reject of a segment a review confirmed
MIN_LINE_UM = 40.0  # a line shorter than this trips the length warning; a control is never shorter
# chain rule (spec, "The chain rule"): ends this close that continue each other are joined by the tool; a join across
# more than this needs the stain to go on between the ends (the measure of check_fades on the straight connection)
CHAIN_JOIN_UM = 25.0
CONTINUE_COS = -0.5  # two ends continue each other when their outward directions have at most this cosine
# continuations of an open end of a fragment: pending candidates of its stain with an end this close, ahead of it
CONTINUE_REACH_UM, CONTINUE_AHEAD_COS, CONTINUE_NEAR_UM, CONTINUE_MAX = 60.0, 0.5, 10.0, 3
DIRECTION_UM = 10.0  # the outward direction at an end runs from the first earlier point this far away (as the store's)
SEEN_WIDTH_UM, SEEN_THICK_UM = 330.0, 60.0  # a verifier's views that count for a confirmed verdict: at most this
SEEN_ABOVE_DEG, SEEN_SIDE_DEG = 15.0, 70.0  # from above: normal within this of z; from the side: at least this
SEEN_CHUNK_UM, SEEN_PLAN_MAX_UM = 220.0, 290.0  # views planned for a verifier: chunks this far across in x, y / z
SEEN_PLAN_SLAB_UM, SEEN_PLAN_MARGIN_UM = 40.0, 6.0  # their tiles' thickness and the room around a chunk
CONTROL_PIECE_UM = (60.0, 150.0)  # control pieces when the block has too few members of counting chains to draw from
PIECE_SOURCE_MIN = (
    5  # members (joins) of the worker's counting chains a block needs to give control pieces (gaps) their lengths
)
CONTROL_GAP_UM = (0.0, 20.0)  # stretches left out between control pieces when the block has too few joins to draw from
FALSE_GAP_MAX_UM = 25.0  # the longest stretch left out between the pieces of a false control
TRUTH_STRETCH_UM = 400.0  # a true control takes at most this much of an uncovered hand-traced piece
TRIM_MARGIN_UM = 5.0  # a shifted copy is trimmed only as far as CHAIN_MIN_UM + this remains (205 um)
SHIFT_TRIES = 8  # places and draws a shifted copy tries before it is refused
CLOSE_FACE_UM = 10.0  # image_edge and leaves_volume close an end only this close to the image's face (or no data ahead)
NERVE_MARGIN_UM = 50.0  # candidates and lines are kept within this distance of a labelled voxel (sheath, gap, core)
EVIDENCE_DEPTH_SMOOTH_UM = 20.0  # evidence projections: how smoothly the slab follows the line's depth
EVIDENCE_DEPTH_UM = 15.0  # evidence projections: only this far from the line's own depth
EVIDENCE_CUT_UM = (120.0, 4.0, 300.0)
VERIFIER_LATTICE_UM = 5.0  # segment ends and points echoed from them are shown to a verifier on this lattice
VERIFIER_CUT_UM = 120.0  # the verifier's evidence: one cut width for every segment (no measured radius in it)  # evidence cuts: at least, times the median radius, at most (um)
MAX_CONTROLS = 6  # live control chains per block
FALSE_BODY_SHARE = 0.15  # a shifted (false) control has at most this share of its points inside a vessel body
FALSE_OVERLAP_SHARE = 0.1  # ... and at most this share on another segment
TRUTH_WAYPOINT_UM = 60.0  # waypoint spacing along a hand-traced piece for a true control
REVERSED_ARC_UM = 16.0  # a point near one at least this far back, running the other way, is reversed
SELF_OVERLAP_ARC_UM, SELF_OVERLAP_MIN_UM = 40.0, 8.0  # a path point near one this far back turns back
LOOK_MAX, LOOK_SLAB_UM, LOOK_PANEL_PX = 4, 40.0, 320  # `look`: 4 rows fit in ~1700 px
LOOK_SLAB_MAX_UM = 150.0  # `look` from above: slab the candidate's z extent plus 20 um, from LOOK_SLAB_UM to this
LOOK_WINDOW_PERCENTILES = (50.0, 99.9)  # `look`: one window per picture, these percentiles of the block's projections
LOOK_FIELD_UM = (200.0, 1.4, 500.0)  # `look` panel width: at least, times the candidate's extent, at most
AUTO_MARKS = 12  # most marks a view carries by default (the vision model stalls on about 40)
REFERENCE_FORMS = (
    "x,y,z in um, cN, cN:0, cN:1 (candidate middle or ends), sN (segment middle), sN:0, sN:1 (segment ends) or vN:PX,PY"
)


def plain(value: object) -> object:
    """Turn a result into strict JSON values: arrays to lists, non-finite floats to None, floats rounded.

    Floats of magnitude 100 or more are rounded to 0.1, smaller ones to 3 significant digits.

    Args:
        value: Nested dicts, lists, tuples, NumPy arrays and scalars, paths and plain values.

    Returns:
        The same structure made of dict, list, str, int, float, bool and None.
    """
    if isinstance(value, np.ndarray | np.generic):
        value = value.tolist()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        if value == 0 or abs(value) >= 100:
            return round(value, 1)
        return round(value, 2 - math.floor(math.log10(abs(value))))
    return value


class Parser(argparse.ArgumentParser):
    """Argument parser that raises ValueError with the usage instead of printing and exiting."""

    def error(self, message: str) -> None:
        """Raise the parse error as a ValueError naming the usage.

        Args:
            message: argparse's message.

        Raises:
            ValueError: Always.
        """
        raise ValueError(f"{message}; usage: {self.format_usage().strip().removeprefix('usage: ')}")

    def unknown(self, extra: list[str]) -> None:
        """Refuse arguments this command does not know, suggesting the option meant where one is close.

        Args:
            extra: The arguments argparse could not place.

        Raises:
            ValueError: Always.
        """
        import difflib

        if self.prog.split()[-1] == "claim" and any(token.split("=")[0] == "--block" for token in extra):
            raise ValueError("claim takes the block as a plain argument: claim B")
        identity = ("--project", "--job", "--role")  # never suggested: they choose who acts, not how
        options = [name for action in self._actions for name in action.option_strings if name not in identity]
        hints = [
            f"{token}: did you mean {close[0]}?"
            for token in extra
            if token.startswith("--") and (close := difflib.get_close_matches(token.split("=")[0], options, 1, 0.6))
        ]
        self.error(f"unrecognized arguments: {' '.join(extra)}" + (f" ({' '.join(hints)})" if hints else ""))


def number(
    low: float = 0.0, strict: bool = True, high: float = math.inf, integer: bool = False
) -> Callable[[str], float | int]:
    """An argparse type for a finite number in a range, refusing with a sentence the model can act on.

    Args:
        low: Smallest allowed value.
        strict: The value must lie above low (else at least low).
        high: Largest allowed value.
        integer: Whole numbers only.

    Returns:
        The converter (str -> float or int).
    """

    def convert(text: str) -> float | int:
        """Parse and check one option value.

        Args:
            text: The value as given.

        Returns:
            The number.

        Raises:
            argparse.ArgumentTypeError: Saying what is allowed.
        """
        kind = "a whole number" if integer else "a finite number"
        bound = f"{'above' if strict else 'at least'} {low:g}" + (f" and at most {high:g}" if high < math.inf else "")
        try:
            value = int(text) if integer else float(text)
        except ValueError:
            value = math.nan
        if not (math.isfinite(value) and (value > low if strict else value >= low) and value <= high):
            raise argparse.ArgumentTypeError(f"must be {kind} {bound}, not {text!r}")
        return value

    return convert


def build_parser() -> Parser:
    """The argument parser of every command (options as in docs/agent_briefs/vessel_trace_cli.md).

    Returns:
        The parser; the leaf command is in `key` (such as "blocks make").
    """
    common = Parser(add_help=False, allow_abbrev=False)
    common.add_argument("--project", default=os.environ.get("VT_PROJECT"))
    common.add_argument("--job", default=os.environ.get("VT_JOB"))
    common.add_argument("--role", default=os.environ.get("VT_ROLE"))
    root = Parser(prog="python -m vessel_trace", add_help=False, allow_abbrev=False)
    root.leaves = {}  # command key -> its parser (for refusing unknown arguments with a suggestion)
    commands = root.add_subparsers(dest="command", required=True, parser_class=Parser)

    def leaf(group: argparse._SubParsersAction, name: str, key: str) -> Parser:
        """Add one leaf command that carries the common options.

        Args:
            group: Subparsers to add to.
            name: Command word.
            key: Full command name stored in `key`.

        Returns:
            The new parser.
        """
        parser = group.add_parser(name, parents=[common], add_help=False, allow_abbrev=False)
        parser.set_defaults(key=key)
        root.leaves[key] = parser
        return parser

    p = leaf(commands, "init", "init")
    p.add_argument("--image", required=True)
    p.add_argument("--channels", default="sma:0,endomucin:1,lyve1:2")
    p.add_argument("--regions")
    p.add_argument("--truth-nodes")
    p.add_argument("--truth-segments")
    p.add_argument("--block-size", type=number(), default=500.0)
    p.add_argument("--overlap", type=number(strict=False), default=40.0)
    p.add_argument("--network-channels")  # channels whose candidates vessel_trace.network makes (comma separated)
    blocks = commands.add_parser("blocks", add_help=False).add_subparsers(
        dest="sub", required=True, parser_class=Parser
    )
    leaf(blocks, "make", "blocks make").add_argument("--labels", required=True)
    leaf(blocks, "list", "blocks list").add_argument("--status")
    leaf(blocks, "release", "blocks release").add_argument("block")
    p = leaf(blocks, "reopen", "blocks reopen")
    p.add_argument("block")
    p.add_argument("--note", required=True)
    p = leaf(commands, "prepare", "prepare")
    p.add_argument("block")
    p.add_argument("--channels", default="sma,endomucin")
    p.add_argument("--percentile", type=number(strict=False, high=100.0), default=99.5)
    p.add_argument("--min-length", default=None)
    p.add_argument("--faint-min-length", type=number(40.0, strict=False), default=80.0)
    p.add_argument("--no-faint", action="store_true")
    control = commands.add_parser("control", add_help=False).add_subparsers(
        dest="sub", required=True, parser_class=Parser
    )
    p = leaf(control, "add", "control add")
    p.add_argument("--block", required=True)
    kind = p.add_mutually_exclusive_group(required=True)
    kind.add_argument("--truth", action="store_true")
    kind.add_argument("--shift", metavar="SEGMENT")  # a member of the chain that counts whose copy is planted
    kind.add_argument("--blob", metavar="CANDIDATE")  # refused since the chain rule (kept to say why)
    leaf(control, "report", "control report").add_argument("--block")
    leaf(control, "retire", "control retire").add_argument("block")
    job = commands.add_parser("job", add_help=False).add_subparsers(dest="sub", required=True, parser_class=Parser)
    p = leaf(job, "add", "job add")
    p.add_argument("name")
    p.add_argument("--as", dest="as_role", required=True, choices=ROLES)
    p = leaf(commands, "export", "export")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--swc")
    target.add_argument("--tables", nargs=2, metavar=("NODES", "SEGMENTS"))
    p.add_argument("--all-accepted", action="store_true")
    p = leaf(commands, "score", "score")
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--block")
    where.add_argument("--box")
    p.add_argument("--tolerance", type=number(), default=15.0)
    p.add_argument("--verified", action="store_true")
    leaf(commands, "claim", "claim").add_argument("block", nargs="?")
    p = leaf(commands, "finish", "finish")
    p.add_argument("block")
    p.add_argument("--note", required=True)
    p = leaf(commands, "dismiss", "dismiss")
    p.add_argument("candidates", nargs="+")
    p.add_argument("--reason", required=True)
    p.add_argument("--note", default="")  # added to the reason
    p = leaf(commands, "trace", "trace")
    p.add_argument("points", nargs="+")
    p.add_argument("--channel", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-snap", action="store_true")
    p.add_argument("--faint", action="store_true")  # follow the tube response of a faint thin vessel (geometry)
    p.add_argument("--points", dest="points_out", action="store_true")
    p = leaf(commands, "adopt", "adopt")
    p.add_argument("candidates", nargs="+")
    p.add_argument("--full", action="store_true")  # every measure of each line (the short answer has what to decide)
    p = leaf(commands, "accept", "accept")
    p.add_argument("segment")
    p.add_argument("--class", dest="vessel_class", required=True)
    p.add_argument("--confidence", required=True)
    p.add_argument("--note", required=True)
    p.add_argument("--candidates", default="")
    p.add_argument("--evidence", default="")
    p = leaf(commands, "reject", "reject")
    p.add_argument("segment")
    p.add_argument("--note", required=True)
    p.add_argument("--dismiss", action="store_true")  # an adopted segment: dismiss its candidate with the note too
    p.add_argument("--replaced-by")  # a segment confirmed by a review: the accepted segment that takes its place
    p.add_argument("--withdraw-confirmed", action="store_true")  # or: reject a confirmed vessel all the same
    p = leaf(commands, "end", "end")
    p.add_argument("end")
    p.add_argument("--state", required=True, choices=("joined", "leaves_block", "closed"))
    p.add_argument("--other")
    p.add_argument("--reason", default="")
    p.add_argument("--note", default="")  # another name for --reason (a closed end keeps only its closing reason)
    p = leaf(commands, "view", "view")
    p.add_argument("--centre")
    p.add_argument("--block")
    p.add_argument("--normal", default="z")
    p.add_argument("--width", type=number())
    p.add_argument("--height", type=number())
    p.add_argument("--thickness", type=number(strict=False))
    p.add_argument("--tiles", type=number(1, strict=False, high=36, integer=True))
    p.add_argument("--channels")
    p.add_argument("--window", default="auto")
    p.add_argument("--smooth", type=number(strict=False, high=50.0), default=2.5)
    p.add_argument("--size", type=number(16, strict=False, high=4096, integer=True), default=768)
    p.add_argument("--outline", action="store_true")
    p.add_argument("--marks", default="auto")
    p.add_argument("--traces", action=argparse.BooleanOptionalAction, default=True)
    leaf(commands, "look", "look").add_argument("candidates", nargs="+")
    p = leaf(commands, "click", "click")
    p.add_argument("view")
    p.add_argument("px", type=number(-math.inf))
    p.add_argument("py", type=number(-math.inf))
    p.add_argument("--channel")
    p = leaf(commands, "profile", "profile")
    p.add_argument("channel")
    p.add_argument("a")
    p.add_argument("b")
    p = leaf(commands, "snap", "snap")
    p.add_argument("point")
    p.add_argument("--channel", required=True)
    p.add_argument("--radius", type=number(high=150.0))
    p = leaf(commands, "candidates", "candidates")
    p.add_argument("--block")
    p.add_argument("--disposition", choices=("pending", "accepted", "dismissed"))
    p.add_argument("--offset", type=number(0, strict=False, integer=True), default=0)  # rows skipped
    p.add_argument("--all", action="store_true")  # every row (a worker gets CANDIDATE_PAGE rows otherwise)
    p.add_argument("--counts", action="store_true")  # numbers only
    p = leaf(commands, "summary", "summary")
    p.add_argument("--block")
    p.add_argument("--counts", action="store_true")  # numbers only: the id lists as their lengths
    leaf(commands, "chains", "chains").add_argument("--block")
    review = commands.add_parser("review", add_help=False).add_subparsers(
        dest="sub", required=True, parser_class=Parser
    )
    p = leaf(review, "list", "review list")
    p.add_argument("--block", required=True)
    p.add_argument("--as", dest="as_job")  # the orchestrator reads a verifier's list and reasons (read only)
    p = leaf(review, "evidence", "review evidence")
    p.add_argument("segment", nargs="?")
    p.add_argument("--chain")  # the whole chain of this member in one picture
    p = leaf(review, "verdict", "review verdict")
    p.add_argument("target", nargs="?")
    p.add_argument("--chain")  # one verdict for every member of the chain in the block that has none of yours
    p.add_argument("--verdict", required=True, choices=("confirmed", "rejected", "uncertain"))
    p.add_argument("--repair", default="")  # with confirmed: a defect of the line the worker is to repair
    p.add_argument("--reason", default="")
    p.add_argument("--evidence", default="")
    leaf(review, "reveal", "review reveal").add_argument("target")
    p = leaf(review, "void", "review void")
    p.add_argument("reviewer")
    p.add_argument("--block", required=True)
    p.add_argument("--reason", required=True)
    p = leaf(review, "finish", "review finish")
    p.add_argument("block")
    p.add_argument("--note", required=True)
    return root


class WorkerStore:
    """The store as a worker sees it: live controls (and their ends and chains) are absent from `segments`, `ends` and
    `chains`; everything else is the store's own (its writes already answer for a control as for a missing id). A call
    with reveal_controls=True (the segment lock's clean-up) gets the store's own answer."""

    def __init__(self, store: object) -> None:
        """Wrap a store.

        Args:
            store: The Store.
        """
        self._store = store

    def __getattr__(self, name: str) -> object:
        """Every other attribute is the store's.

        Args:
            name: Attribute name.

        Returns:
            The store's attribute.
        """
        return getattr(self._store, name)

    def controls(self) -> set[str]:
        """Ids of the live controls.

        Returns:
            The ids.
        """
        return {t["id"] for t in self._store.segments(status="accepted", reveal_controls=True) if t["control"]}

    def segments(self, *args: object, **kwargs: object) -> list[dict]:
        """Store.segments without live controls (unless reveal_controls is asked for).

        Args:
            *args: As Store.segments.
            **kwargs: As Store.segments.

        Returns:
            The rows.
        """
        if kwargs.get("reveal_controls"):
            return self._store.segments(*args, **kwargs)
        hidden = self.controls()
        return [t for t in self._store.segments(*args, **kwargs) if t["id"] not in hidden]

    def ends(self, *args: object, **kwargs: object) -> list[dict]:
        """Store.ends without the ends of live controls.

        Args:
            *args: As Store.ends.
            **kwargs: As Store.ends.

        Returns:
            The ends.
        """
        hidden = self.controls()
        return [e for e in self._store.ends(*args, **kwargs) if e["segment"] not in hidden]

    def chains(self, *args: object, **kwargs: object) -> list[dict]:
        """Store.chains without the chains of live controls (a control chain is all controls).

        Args:
            *args: As Store.chains.
            **kwargs: As Store.chains.

        Returns:
            The chains.
        """
        hidden = self.controls()
        return [c for c in self._store.chains(*args, **kwargs) if not set(c["members"]) <= hidden]


class Session:
    """One command's context: the project folder, the job and its role, with the store and project opened on use."""

    def __init__(self, args: argparse.Namespace) -> None:
        """Check the project, job and role of a parsed command and the role's right to run it.

        Args:
            args: Parsed arguments with project, job, role and key.

        Raises:
            ValueError: If the project, job or role is missing or the role may not run the command.
        """
        for name in ("project", "job", "role"):
            if not getattr(args, name):
                raise ValueError(f"no {name}: give --{name} or set VT_{name.upper()}")
        if args.role not in ROLES:
            raise ValueError(f"role must be one of {', '.join(ROLES)}, not {args.role!r}")
        key = "trace --dry-run" if args.key == "trace" and args.dry_run else args.key
        if args.role not in ALLOWED[key]:
            raise ValueError(f"`{key}` is for the {' or '.join(ALLOWED[key])} role; this job runs as {args.role}")
        self.folder, self.job, self.role, self.images = Path(args.project).resolve(), args.job, args.role, []
        self.spots: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # view pixel -> (brightest voxel, view normal)
        if args.key == "init":
            return
        if not (self.folder / "project.json").is_file():
            raise ValueError(f"{self.folder} holds no project.json; the orchestrator creates it with `init`")
        registered = self.store.jobs().get(self.job)  # the role is the registered one, so no job can see more
        if registered is None:
            raise ValueError(f"job {self.job} is not registered; the orchestrator runs `job add {self.job} --as ROLE`")
        if registered != self.role:
            raise ValueError(f"job {self.job} is registered as {registered}, not {self.role}")

    @cached_property
    def project(self):
        """The project (volume.Project), opened on first use.

        Returns:
            The Project.
        """
        from vessel_trace.volume import Project

        return Project(self.folder)

    @cached_property
    def store(self):
        """The record store (store.Store), opened on first use; for a worker seen through WorkerStore, so that no live
        control reaches a worker by any path (offers, chains, listings, views, overlaps, point references).

        Returns:
            The Store (or a WorkerStore around it).
        """
        from vessel_trace.store import Store

        store = Store(self.folder)
        return WorkerStore(store) if self.role == "worker" else store

    def close(self) -> None:
        """Close the store and the image if they were opened.

        Returns:
            None.
        """
        if "store" in self.__dict__:
            self.store.close()
        if "project" in self.__dict__:
            self.project.close()

    def block(self, block: str) -> dict:
        """A block by id, with its work box.

        Args:
            block: Block id.

        Returns:
            The block dict of Store.blocks plus "work" [low, high] (the cell grown by the overlap).

        Raises:
            ValueError: If there is no such block.
        """
        for b in self.store.blocks():
            if b["id"] == block:
                low, high = np.asarray(b["low"], float), np.asarray(b["high"], float)
                return b | {"work": [low - b["overlap_um"], high + b["overlap_um"]]}
        raise ValueError(f"no block {block!r}; the orchestrator lists them with `blocks list`")

    def held(self, required: bool = True) -> dict | None:
        """The block this job holds (claimed by it).

        Args:
            required: Raise when the job holds none.

        Returns:
            The block (as in `block`), or None when none is held and required is False.

        Raises:
            ValueError: If required and the job holds no block.
        """
        mine = [b for b in self.store.blocks("claimed") if b["job"] == self.job]
        if not mine:
            if required:
                raise ValueError(f"job {self.job} holds no block; run `claim` first")
            return None
        return self.block(mine[0]["id"])

    def block_at(self, point: np.ndarray) -> dict | None:
        """The block whose cell holds a point.

        Args:
            point: (x, y, z) in um.

        Returns:
            The block (as in `block`) or None.
        """
        for b in self.store.blocks():
            if np.all(np.asarray(b["low"]) <= point) and np.all(point < np.asarray(b["high"])):
                return self.block(b["id"])
        return None

    def cache(self, block: str, channel: str) -> dict:
        """The cached arrays of one channel of a prepared block.

        Args:
            block: Block id.
            channel: Channel name.

        Returns:
            {"image", "tube", "depth" (body depth map in um) float32 (z, y, x), "origin", "spacing" (3,), "low",
            "high" (corners of the voxel centres), "block", "channel"}.

        Raises:
            ValueError: If the block is not prepared for that channel.
        """
        path = self.folder / "cache" / f"{block}.npz"
        if not path.is_file():
            raise ValueError(f"block {block} is not prepared; the orchestrator runs `prepare {block}`")
        with np.load(path) as data:
            prepared = [str(c) for c in data["channels"]]
            if (int(data["version"]) if "version" in data.files else 1) != CACHE_VERSION:
                raise ValueError(
                    f"block {block}'s cache was made by an older geometry; the orchestrator runs `prepare {block}` again"
                )
            if channel not in prepared:
                raise ValueError(
                    f"block {block} is prepared for {', '.join(prepared)} only, not {channel!r}: trace the tube in the "
                    f"prepared channel where it shows best ({' or '.join(prepared)}) and give it the class it shows"
                    + (" (lymphatic for a lyve1 tube)" if channel == "lyve1" else "")
                )
            out = {
                "image": data[f"{channel}_image"].astype(np.float32),
                "tube": data[f"{channel}_tube"].astype(np.float32),
                "depth": data[f"{channel}_depth"].astype(np.float32),
                "origin": data["origin"].astype(float),
                "spacing": data["spacing"].astype(float),
                "block": block,
                "channel": channel,
            }
        out["low"] = out["origin"]
        out["high"] = out["origin"] + (np.array(out["image"].shape[::-1]) - 1) * out["spacing"]
        return out

    def cache_for(self, channel: str, points: np.ndarray) -> dict:
        """The cached arrays to work on: the held block's for a worker; for the other roles the first prepared block
        (the one holding the first point first) whose arrays hold every point.

        Args:
            channel: Channel name.
            points: (k, 3) points in um that must lie inside the arrays.

        Returns:
            As `cache`.

        Raises:
            ValueError: If a point lies outside the arrays (worker) or no prepared block holds them all (verifier).
        """
        points = np.atleast_2d(points)
        held = self.held(required=self.role == "worker")
        if held is not None:
            data = self.cache(held["id"], channel)
            outside = [p for p in points if np.any(p < data["low"]) or np.any(p > data["high"])]
            if outside:
                raise ValueError(
                    f"point {np.round(outside[0], 1).tolist()} lies outside the cached arrays of block {held['id']} "
                    f"({np.round(data['low'], 1).tolist()} to {np.round(data['high'], 1).tolist()} um); stay inside "
                    "the block or mark the end with `end sN:K --state leaves_block`"
                )
            return data
        first = self.block_at(points[0])
        order = sorted(
            (p.stem for p in (self.folder / "cache").glob("*.npz")), key=lambda b: b != (first or {}).get("id")
        )
        for block in order:
            with np.load(self.folder / "cache" / f"{block}.npz") as meta:
                origin, spacing, shape = meta["origin"], meta["spacing"], meta["shape"]
                current = "version" in meta.files and int(meta["version"]) == CACHE_VERSION
                if not current or channel not in [str(c) for c in meta["channels"]]:
                    continue
            high = origin + (np.asarray(shape[::-1]) - 1) * spacing
            if np.all(points >= origin) and np.all(points <= high):
                return self.cache(block, channel)
        raise ValueError(
            f"no prepared block of channel {channel} holds all of these points; use points closer together"
        )

    def resolve(self, ref: str, channel: str | None = None, body: dict | None = None) -> np.ndarray:
        """A point from a reference (forms in the module docstring).

        The depth of a view pixel is that of the brightest voxel along its ray through the view's slab; with body
        (cached arrays) it is the sample of the ray deepest inside the vessel body (ties: nearest the slab middle),
        and the brightest voxel only when the ray meets no body (a click on a wide vessel lands on its middle).

        Args:
            ref: The reference.
            channel: Channel for the depth search of a view pixel (the view's first channel when None).
            body: Cached arrays (Session.cache) whose depth map places a view pixel, or None.

        Returns:
            (3,) point in um.

        Raises:
            ValueError: If the reference is malformed or names nothing.
        """
        ref = ref.strip()
        if match := re.fullmatch(r"(c\d+)(?::([01]))?", ref):
            held = self.held(required=False)
            found = [c for c in self.store.candidates(held["id"]) if c["id"] == match[1]] if held else []
            found = self.screened(found or [c for c in self.store.candidates() if c["id"] == match[1]])
            if not found:
                raise ValueError(f"no candidate {match[1]}; `candidates` lists them")
            return np.asarray(found[0]["point"] if match[2] is None else found[0]["ends"][int(match[2])], float)
        if match := re.fullmatch(r"(s\d+)(?::([01]))?", ref):
            found = self.store.segments(ids=[match[1]])
            if not found:
                raise ValueError(f"no segment {match[1]}")
            points = found[0]["points"]
            if match[2] is not None:
                return points[-int(match[2])]
            arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
            return np.array([np.interp(arc[-1] / 2, arc, points[:, a]) for a in range(3)])  # the middle of its length
        if match := re.fullmatch(r"(v\d+):(-?[\d.]+),(-?[\d.]+)", ref):
            side = self.sidecar(match[1], float(match[2]), float(match[3]))
            brightest = np.asarray(self.click(side, float(match[2]), float(match[3]), channel)["point"])
            self.spots[ref] = (brightest, np.asarray(side["normal"], float))
            thickness = float(side["thickness_um"])  # per tile: the ray stays in the slab of the tile under the pixel
            if body is None or thickness <= 0:
                return brightest
            x, y = float(match[2]), float(match[3])
            tile = next(
                t
                for t in side["tiles"]  # click succeeded, so the pixel lies in one tile
                if -0.5 <= x - t["left"] <= t["width"] - 0.5 and -0.5 <= y - t["top"] <= t["height"] - 0.5
            )
            middle = (
                np.asarray(tile["origin_um"])
                + (x - tile["left"]) * np.asarray(side["u_um"])
                + (y - tile["top"]) * np.asarray(side["v_um"])
            )
            offsets = np.arange(-thickness / 2, thickness / 2 + 1e-9, float(body["spacing"].min()) / 2)
            ray = middle + offsets[:, None] * np.asarray(side["normal"])
            depth = np.nan_to_num(sample_array(body["depth"], body["origin"], body["spacing"], ray))
            if not depth.max() > 0:
                return brightest
            best = np.flatnonzero(depth == depth.max())
            inside = ray[best[np.argmin(np.abs(offsets[best]))]]
            # a body sliver far from what the eye sees under the pixel is not what was meant
            if depth.max() >= PIXEL_BODY_MIN_UM or np.linalg.norm(inside - brightest) <= PIXEL_BODY_NEAR_UM:
                return inside
            return brightest
        try:
            values = [float(v) for v in ref.split(",")]
        except ValueError:
            values = []
        if len(values) != 3 or not all(math.isfinite(v) for v in values):
            raise ValueError(f"unknown point reference {ref!r}; use {REFERENCE_FORMS}")
        return np.asarray(values)

    def sidecar(self, view: str, x: float, y: float) -> dict:
        """The sidecar of one of this job's views for a pixel: for a `look` picture, that of the panel under the
        pixel (its tiles placed in the picture's pixels).

        Args:
            view: View id "vN".
            x: Pixel column of the PNG.
            y: Pixel row of the PNG.

        Returns:
            A sidecar as views.render writes it.

        Raises:
            ValueError: If the view does not exist or (for a look picture) the pixel lies on no panel.
        """
        path = self.folder / "views" / self.job / f"{view}.json"
        if not re.fullmatch(r"v\d+", view) or not path.is_file():
            raise ValueError(f"job {self.job} has no view {view}; make one with `view` or `look`")
        side = json.loads(path.read_text(encoding="utf-8"))
        for panel in side.get("panels", []):
            tile = panel["tiles"][0]
            if -0.5 <= x - tile["left"] <= tile["width"] - 0.5 and -0.5 <= y - tile["top"] <= tile["height"] - 0.5:
                return panel
        if "panels" in side:
            raise ValueError(f"pixel ({x:g}, {y:g}) lies on no picture panel of {view}")
        return side

    def click(self, side: dict, x: float, y: float, channel: str | None) -> dict:
        """views.click on a view's sidecar, with the depth in a slab from ray_depth (the middle of the bright run along
        the ray, not the brightest voxel); a pixel outside the image area is refused with the area's pixel range.

        Args:
            side: The view's sidecar (of the panel, for a look picture).
            x: Pixel column of the PNG.
            y: Pixel row of the PNG.
            channel: Channel for the depth search (the view's first when None).

        Returns:
            {"point", "value"}, and for a slab "runs", "run_um" and, with several runs on the ray, "note".

        Raises:
            ValueError: If the pixel lies outside the image area, naming its columns and rows.
        """
        from vessel_trace import views

        try:
            hit = views.click(self.project, side, (x, y), channel)
        except ValueError as error:
            areas = "; ".join(
                f"columns {t['left']} to {t['left'] + t['width'] - 1}, rows {t['top']} to {t['top'] + t['height'] - 1}"
                for t in side["tiles"]
            )
            raise ValueError(f"{error}; the image area is {areas}") from None
        thickness = float(side["thickness_um"])
        if thickness <= 0:
            return hit
        tile = next(  # views.click succeeded, so the pixel lies in one tile
            t
            for t in side["tiles"]
            if -0.5 <= x - t["left"] <= t["width"] - 0.5 and -0.5 <= y - t["top"] <= t["height"] - 0.5
        )
        middle = (
            np.asarray(tile["origin_um"])
            + (x - tile["left"]) * np.asarray(side["u_um"])
            + (y - tile["top"]) * np.asarray(side["v_um"])
        )
        found = ray_depth(self.project, channel or side["channels"][0], middle, np.asarray(side["normal"]), thickness)
        return found or hit

    def picture(self, name: str) -> Path:
        """Path of a picture of this job (folder created); the next free view id for name None.

        Args:
            name: File name in views/<job>/, or "" for the next view "vN.png".

        Returns:
            The absolute path.
        """
        folder = self.folder / "views" / self.job
        folder.mkdir(parents=True, exist_ok=True)
        if not name:
            used = [int(p.stem[1:]) for p in folder.glob("v*.png") if p.stem[1:].isdigit()]
            name = f"v{max(used, default=0) + 1}.png"
        return folder / name

    def evidence_paths(self, ids: str) -> list[str]:
        """Project-relative paths of this job's pictures named in a comma list: view ids ("v3,v7"), dry runs ("dry2")
        and evidence pictures ("s12_evidence"); a file name or path of such a picture in this job's views folder
        ("v3.png", "views/<job>/s12_evidence.png") is taken for its id.

        Args:
            ids: Comma-separated ids (may be empty).

        Returns:
            Paths "views/<job>/<name>.png".

        Raises:
            ValueError: If a value names no picture of this job, naming the value and the form wanted.
        """
        paths, folder = [], (self.folder / "views" / self.job).resolve()
        for value in filter(None, (v.strip() for v in ids.split(","))):
            given = Path(value)
            name = given.name.removesuffix(".png").removesuffix(".json")
            name = f"{name}_evidence" if re.fullmatch(r"dry\d+", name) else name  # dryN: a dry run's picture
            inside = (
                given.parent == Path(".")
                or (self.folder / given).resolve().parent == folder
                or (given.is_absolute() and given.resolve().parent == folder)
            )
            path = f"views/{self.job}/{name}.png"
            if not (
                inside
                and re.fullmatch(r"v\d+|dry\d+_evidence|s\d+(_chain)?_evidence", name)
                and (self.folder / path).is_file()
            ):
                raise ValueError(
                    f"{value!r} is no picture of job {self.job}: give view ids such as v37 (dry2 for a dry run, s12_evidence "
                    "for an evidence picture you made), comma separated"
                )
            paths.append(path)
        return paths

    def todo(self, block: str) -> dict:
        """Counts of the work left in a block, rework after a review included.

        Args:
            block: Block id.

        Returns:
            {"pending_candidates", "proposed_segments", "open_ends", "rework_segments", "rework_candidates",
            "rework_repair"} counts.
        """
        return {k: len(v) for k, v in self.standing(block)["todo"].items()}

    def standing(self, block: str) -> dict:
        """Where a block stands, as a worker needs it: the store's summary with the rework a review asks for added to
        the todo (accepted segments whose current review is rejected or uncertain, dismissed candidates whose current
        review is rejected; who reviewed is not said), accepted segments with a current rejected review counted apart
        ("accepted, disputed"), and one line of true counts the worker can quote.

        Args:
            block: Block id.

        Returns:
            Store.summary of the block, led by "task" ("rework: NOTE") after a reopen, plus todo "rework_segments",
            "rework_candidates" and "rework_repair" ("sN: what to repair"), segments "accepted, disputed", and
            "in_short".
        """
        summary = self.store.summary(block)
        task = self.block(block).get("reopen_note")
        if task:  # the reason the block was reopened comes first: it is the worker's task
            summary = {"task": f"rework: {task}"} | summary
        accepted = self.store.segments(block=block, status="accepted")
        candidates = self.store.candidates(block)
        disputed = [t["id"] for t in accepted if t["review"] == "rejected"]
        summary["todo"]["rework_segments"] = [t["id"] for t in accepted if t["review"] in ("rejected", "uncertain")]
        summary["todo"]["rework_candidates"] = [
            c["id"] for c in candidates if c["disposition"] == "dismissed" and c["review"] == "rejected"
        ]
        # a confirmed vessel whose line has a defect to repair (settled by the store when the worker retraces,
        # re-accepts or settles one of its ends)
        summary["todo"]["rework_repair"] = [f"{t['id']}: {t['repair']}" for t in accepted if t.get("repair")]
        summary["segments"]["accepted"] -= len(disputed)
        summary["segments"]["accepted, disputed"] = len(disputed)
        if withdrawn := withdrawn_confirmed(self, block):  # shown when it happened
            summary["segments"]["confirmed by a review, then rejected by the worker"] = withdrawn
        length = sum(summary["accepted_length_um"].values())
        counts, chains = summary["candidates"], summary["chains"]
        summary["in_short"] = (
            f"block {block}: {len(accepted)} segments accepted ({len(disputed)} of them disputed by a review), "
            f"{length:.0f} um in all; chains: {chains['counting']} count ({chains['counting_length_um']:.0f} um), "
            f"{chains['fragments']} are fragments ({chains['fragment_length_um']:.0f} um, `chains` shows how to grow "
            f"them); candidates: {counts['accepted']} accepted, {counts['dismissed']} dismissed, {counts['pending']} "
            "pending"
        )
        return summary

    def screened(self, candidates: list[dict]) -> list[dict]:
        """The candidates a verifier may see, in id-number order: none whose middle point lies on an accepted segment
        (within max(ON_SEGMENT_UM, the segment's radius there) of its line); ends do not count, so a side branch that
        ends on a traced vessel stays visible. A control is planted on a dismissed candidate or traced from one,
        while a worker's segment lies on accepted ones; leaving out every candidate on any accepted segment, control
        or not, keeps the two alike. Other roles get the list unchanged.

        Args:
            candidates: Candidate dicts (Store.candidates).

        Returns:
            The candidates the role may see.
        """
        if self.role != "verifier":
            return candidates
        kept = [c for c in candidates if not self.on_accepted(c["point"])]
        return sorted(kept, key=lambda c: id_number(c["id"]))

    def on_accepted(self, point: list[float]) -> bool:
        """Whether a point lies within max(ON_SEGMENT_UM, the radius there) of an accepted line (accepted_lines).

        Args:
            point: (x, y, z) in um.

        Returns:
            True when on a line.
        """
        if self.accepted_lines is None:
            return False
        tree, reach = self.accepted_lines
        near = tree.query_ball_point(point, float(reach.max()))
        gaps = np.linalg.norm(tree.data[near] - np.asarray(point, float), axis=1) if near else np.zeros(0)
        return bool(np.any(gaps <= reach[near]))

    @cached_property
    def accepted_lines(self):
        """The lines of every accepted segment (live controls included) sampled every um, with the reach of each
        sample: max(ON_SEGMENT_UM, the segment's radius there); None when there is none.

        Returns:
            (scipy.spatial.cKDTree of the samples, (m,) reach in um) or None.
        """
        from scipy.spatial import cKDTree

        samples, reach = [], []
        for t in self.store.segments(status="accepted"):
            radius = np.maximum(np.nan_to_num(np.asarray(t["radius_um"], float), nan=0.0), ON_SEGMENT_UM)
            for (a, b), (ra, rb) in zip(itertools.pairwise(t["points"]), itertools.pairwise(radius), strict=True):
                share = np.linspace(0.0, 1.0, max(2, math.ceil(np.linalg.norm(b - a)) + 1))
                samples.append(a + share[:, None] * (b - a))
                reach.append(ra + share * (rb - ra))
        return (cKDTree(np.concatenate(samples)), np.concatenate(reach)) if samples else None

    def reviewable(self, block: str) -> tuple[list[dict], list[dict]]:
        """What a verifier judges in a block: its accepted segments of chains that count (fragments are neither judged
        nor shown) and the sample of dismissed candidates (reexamined, screened), both in id-number order.

        Args:
            block: Block id.

        Returns:
            (segments as Store.segments gives them, candidates as Store.candidates gives them).
        """
        segments = [t for t in self.store.segments(block=block, status="accepted") if t["counts"]]
        return sorted(segments, key=lambda t: id_number(t["id"])), self.screened(reexamined(self, block))

    def under_rework(self, segment: str | None) -> bool:
        """Whether an accepted segment is under rework: its current review rejected or uncertain, or a repair open.

        Args:
            segment: Segment id (None: no segment).

        Returns:
            True when under rework.
        """
        found = self.store.segments(ids=[segment]) if segment else []
        return (
            bool(found)
            and found[0]["status"] == "accepted"
            and (found[0]["review"] in ("rejected", "uncertain") or bool(found[0].get("repair")))
        )


def withdrawn_confirmed(s: Session, block: str) -> int:
    """How many segments of a block a review confirmed and the worker then rejected (`reject --withdraw-confirmed`).

    Args:
        s: The session.
        block: Block id.

    Returns:
        The count.
    """
    rejected = s.store.segments(block=block, status="rejected")
    return sum(t["note"].startswith(CONFIRMED_WITHDRAWN) for t in rejected)


def holders(s: Session, candidate: dict, but: str | None = None) -> list[tuple[str, str]]:
    """The live segments that hold a candidate: proposed or accepted segments adopted from it, and the accepted
    segment it was accepted onto (`accept --candidates` or an adopt).

    Args:
        s: The session.
        candidate: Store.candidates dict.
        but: A segment id left out (the one being decided).

    Returns:
        [(segment id, status)], each once.
    """
    found = {
        t["id"]: t["status"]
        for t in s.store.segments(block=candidate["block"])
        if t.get("candidate") == candidate["id"] and t["status"] in ("proposed", "accepted")
    }
    if candidate["disposition"] == "accepted" and candidate.get("segment"):
        held = s.store.segments(ids=[candidate["segment"]])
        if held and held[0]["status"] == "accepted":
            found[held[0]["id"]] = "accepted"
    return [(seg, status) for seg, status in found.items() if seg != but]


def as_shown(s: Session, point: np.ndarray) -> list[float]:
    """A point as a verifier is shown it: on the VERIFIER_LATTICE_UM lattice (an adopted or faint line's ends sit on
    the 3 um cache grid and a control's never do; at 5 um no such residue is left); other roles get it exact.

    Args:
        s: The session.
        point: (3,) point in um.

    Returns:
        [x, y, z].
    """
    point = np.asarray(point, float)
    if s.role == "verifier":
        point = np.round(point / VERIFIER_LATTICE_UM) * VERIFIER_LATTICE_UM
    return point.tolist()


def distinct(ids: list[str], what: str) -> list[str]:
    """Refuse an id named more than once in one call.

    Args:
        ids: The ids as given.
        what: What they are, for the message ("candidates").

    Returns:
        The ids.

    Raises:
        ValueError: If one is named twice.
    """
    twice = sorted({i for i in ids if ids.count(i) > 1}, key=id_number)
    if twice:
        raise ValueError(f"{', '.join(twice)} named more than once among the {what}; name each once")
    return ids


def id_number(item: str) -> int:
    """The number in a segment or candidate id ("s12" -> 12), for listing in id order rather than creation order.

    Args:
        item: The id.

    Returns:
        Its number (0 when it has none).
    """
    digits = re.sub(r"\D", "", item)
    return int(digits) if digits else 0


@contextlib.contextmanager
def segment_lock(s: Session) -> Iterator[None]:
    """Hold the project's segment lock while a segment id is taken.

    Every segment the command line stores is added under it, so `control add` can draw its id, name its evidence
    picture after it and store it without another segment taking the id in between. The lock is an operating-system
    lock on the first byte of segments.lock (msvcrt on Windows, flock elsewhere): it dies with its holder, so a
    crashed holder never blocks anyone, and two waiters can never both get it. The file holds "holding PID" while
    held and "free" after a clean release; a new holder that finds "holding" (the last holder died inside) removes
    what that one may have left: hidden control pictures and evidence pictures of segment ids that were never stored.

    Args:
        s: The session.

    Yields:
        None, while the lock is held.

    Raises:
        ValueError: If another process holds the lock for LOCK_WAIT_S.
    """
    path, deadline = s.folder / "segments.lock", time.monotonic() + LOCK_WAIT_S
    handle, waited = os.open(path, os.O_RDWR | os.O_CREAT), False
    try:
        while True:
            os.lseek(handle, 0, os.SEEK_SET)
            try:
                if sys.platform == "win32":
                    import msvcrt

                    msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if not waited:  # on standard error, so that an operator (and a test) sees why the command waits
                    print(f"waiting for {path.name}: another job is storing a segment", file=sys.stderr, flush=True)
                    waited = True
                if time.monotonic() > deadline:
                    raise ValueError(
                        f"another job has held {path.name} for over {LOCK_WAIT_S:g} s; try again"
                    ) from None
                time.sleep(0.05)
        os.lseek(handle, 0, os.SEEK_SET)
        if os.read(handle, 64).startswith(b"holding"):  # the last holder died inside: clear what it left
            stored = {t["id"] for t in s.store.segments(reveal_controls=True)}
            for stray in (s.folder / "views").glob("*/.s*_control.png"):
                stray.unlink(missing_ok=True)
            for picture in (s.folder / "views").glob("*/s*_evidence.png"):
                name = picture.name.split("_")[0]
                if name[1:].isdigit() and name not in stored:  # drawn for a control that was never stored
                    picture.unlink(missing_ok=True)
        os.lseek(handle, 0, os.SEEK_SET)
        os.ftruncate(handle, 0)
        os.write(handle, f"holding {os.getpid()}".encode())
        try:
            yield
        finally:
            os.lseek(handle, 0, os.SEEK_SET)
            os.ftruncate(handle, 0)
            os.write(handle, b"free")
            os.lseek(handle, 0, os.SEEK_SET)
            if sys.platform == "win32":
                msvcrt.locking(handle, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)
    finally:
        os.close(handle)


def sample_array(array: np.ndarray, origin: np.ndarray, spacing: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Trilinear samples of a (z, y, x) array at um points (nan outside).

    Args:
        array: (z, y, x) array.
        origin: um position (x, y, z) of voxel [0, 0, 0].
        spacing: um per voxel (x, y, z).
        points: (n, 3) points (x, y, z) in um.

    Returns:
        (n,) float64.
    """
    from scipy import ndimage

    index = ((np.atleast_2d(points) - origin) / spacing)[:, ::-1].T
    return ndimage.map_coordinates(array, index, order=1, mode="constant", cval=np.nan)


def control_line(data: dict, points: np.ndarray) -> dict:
    """Measures of a fixed control line on cached arrays (geometry.measure_line), refused when no worker's `trace`
    could have stored it (no point with a measurable radius: a control must look like a traced segment).

    Args:
        data: Cached arrays (Session.cache).
        points: (n, 3) centre line in um.

    Returns:
        {"points"} plus the keys of geometry.measure_line.

    Raises:
        ValueError: If no point of the line has a measurable radius ("plant the control elsewhere").
    """
    from vessel_trace import geometry

    try:
        line = geometry.measure_line(data["image"], data["depth"], data["origin"], data["spacing"], points)
    except ValueError as error:
        if "no measurable tube" not in str(error):
            raise
        raise ValueError(
            "no point of this control line has a measurable radius, so no worker's trace could have stored it; "
            "plant the control elsewhere"
        ) from None
    return {"points": points} | line


def measure(project, line: dict) -> dict:
    """The stored measures of a traced line.

    `brightness` per project channel is the mean level 0 value along the line over the median of a shell at 3 to
    5 radii around it (12 directions perpendicular to the line at each point). `self_overlap_share` is the share of
    points that lie within max(their radius, 8 um) of a point more than 40 um earlier along the line: the path turns
    back on itself (waypoints out of order).

    Args:
        project: The project.
        line: Output of `geometry.path` or `control_line`.

    Returns:
        Measures length_um, tortuosity, contrast_mean, contrast_min, weakest {index, point, contrast},
        radius_mean_um, radius_measured (share of points with their own radius), in_body_share, self_overlap_share,
        reversed_points (points within max(radius, 8 um) of a point at least REVERSED_ARC_UM back along the line whose
        direction is opposed, dot product below -0.5),
        longest_gap_um and gap_at (the longest stretch outside the vessel body and its middle point),
        z_angle_deg, along_z_share, brightness {channel: ratio}, radius_median_um, and when the geometry gives them
        radius_half_median_um and radius_spread_median_um.
    """
    points, radius = np.asarray(line["points"], float), np.asarray(line["radius_um"], float)
    tangents = np.gradient(points, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    helper = np.eye(3)[np.argmin(np.abs(tangents), axis=1)]
    e1 = helper - np.sum(helper * tangents, axis=1, keepdims=True) * tangents
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(tangents, e1)
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    circle = np.cos(angles)[None, :, None] * e1[:, None] + np.sin(angles)[None, :, None] * e2[:, None]  # (n, 12, 3)
    shell = (
        points[:, None, None]
        + np.array([3.0, 4.0, 5.0])[None, :, None, None] * radius[:, None, None, None] * (circle[:, None])
    )
    brightness = {}
    for channel in project.channels:
        along = project.sample(channel["name"], points)
        around = project.sample(channel["name"], shell.reshape(-1, 3))
        with warnings.catch_warnings():  # all-nan samples (outside the image) give nan, not a warning
            warnings.simplefilter("ignore", RuntimeWarning)
            brightness[channel["name"]] = float(np.nanmean(along) / max(float(np.nanmedian(around)), 1.0))
    contrast = np.asarray(line["contrast"], float)
    weakest = line["weakest"]["index"]
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    apart = np.linalg.norm(points[:, None] - points[None], axis=2)
    earlier = arc[:, None] - arc[None] > SELF_OVERLAP_ARC_UM
    near = apart <= np.maximum(radius, SELF_OVERLAP_MIN_UM)[:, None]
    overlap = float(np.any(earlier & near, axis=1).mean())
    behind = arc[:, None] - arc[None] >= REVERSED_ARC_UM  # a point near an earlier one, running against it
    reversed_points = int(np.any(behind & near & (tangents @ tangents.T < -0.5), axis=1).sum())
    if "longest_gap_um" in line:  # the geometry's own, from a finer sampling
        gap, gap_at = float(line["longest_gap_um"]), line.get("gap_at")
        gap_at = None if gap_at is None else np.asarray(gap_at, float).tolist()
    else:  # the longest stretch outside the body, from the last point inside to the next one
        outside = ~np.asarray(line["in_body"], bool)
        gap, gap_at = 0.0, None
        for run in np.split(np.flatnonzero(outside), np.flatnonzero(np.diff(np.flatnonzero(outside)) > 1) + 1):
            if len(run):
                span = arc[min(run[-1] + 1, len(arc) - 1)] - arc[max(run[0] - 1, 0)]
                if span > gap:
                    gap, gap_at = float(span), points[run[len(run) // 2]].tolist()
    widths = {
        f"{key[:-3]}_median_um": float(np.nanmedian(np.asarray(line[key], float)))
        for key in ("radius_half_um", "radius_spread_um")
        if key in line and np.isfinite(np.asarray(line[key], float)).any()
    }  # radius_half_median_um and radius_spread_median_um, when the geometry gives them
    return {
        "length_um": line["length_um"],
        "tortuosity": line["tortuosity"],
        "contrast_mean": float(np.nanmean(contrast)) if np.isfinite(contrast).any() else float("nan"),
        "contrast_min": line["weakest"]["contrast"],
        "weakest": {"index": weakest, "point": points[weakest].tolist(), "contrast": line["weakest"]["contrast"]},
        "radius_mean_um": float(radius.mean()),
        "radius_measured": line["radius_measured"],
        "in_body_share": line["in_body_share"],
        "self_overlap_share": overlap,
        "reversed_points": reversed_points,
        "longest_gap_um": gap,
        "gap_at": gap_at,
        "z_angle_deg": line["z_angle_deg"],
        "along_z_share": line["along_z_share"],
        "brightness": brightness,
        "radius_median_um": float(np.median(radius)),
    } | widths


def overlap(s: Session, points: np.ndarray, radius: np.ndarray, exclude: str | None = None) -> dict:
    """How much of a line lies on a segment already traced (accepted or proposed, any block; live controls count like
    the accepted segments they look like, so that a control is never singled out by a missing warning).

    Args:
        s: The session.
        points: (n, 3) line in um.
        radius: (n,) radius in um per point.
        exclude: Segment id left out (the segment itself, when its overlap is judged again at accept).

    Returns:
        {"overlap_share": share of the line's points within max(their radius, SELF_OVERLAP_MIN_UM) of the segment
        that holds most of them, "overlap_with": its id (None when no segment is near)}.
    """
    from scipy.spatial import cKDTree

    points, reach = np.asarray(points, float), np.maximum(np.asarray(radius, float), SELF_OVERLAP_MIN_UM)
    found = {"overlap_share": 0.0, "overlap_with": None}
    margin = float(reach.max()) + 1.0
    for t in s.store.segments(box=(points.min(axis=0) - margin, points.max(axis=0) + margin)):
        if t["status"] not in ("accepted", "proposed") or t["id"] == exclude:
            continue
        line = t["points"]
        dense = np.concatenate(  # the segment's line every um
            [np.linspace(a, b, max(2, math.ceil(np.linalg.norm(b - a)) + 1)) for a, b in itertools.pairwise(line)]
        )
        share = float(np.mean(cKDTree(dense).query(points)[0] <= reach))
        if share > found["overlap_share"]:
            found = {"overlap_share": share, "overlap_with": t["id"]}
    return found


def alerts(measures: dict, rework: bool = False) -> list[str]:
    """The warnings a line's measures trip (shown after a trace and, to a verifier, after its verdict).

    Args:
        measures: Measures as `measure` gives them (or as stored with a segment).
        rework: Whether the segment the line overlaps is under rework (Session.under_rework): then the overlap
            warning tells the worker to reject that one first when this trace replaces it.

    Returns:
        Plain sentences, one per tripped rule.
    """
    found = []
    weakest = measures["weakest"]

    def value(key: str) -> float:
        """A measure as a float; nan when missing or stored as null (a nan), so that every rule below trips on it.

        Args:
            key: Measure name.

        Returns:
            The value.
        """
        number = measures.get(key)
        return float("nan") if number is None else float(number)

    if (measures.get("self_overlap_share") or 0) > 0.1 or (measures.get("reversed_points") or 0) >= 2:
        found.append(
            f"The path turns back on itself ({measures['self_overlap_share']:.0%} of its points lie on an earlier "
            f"part of it, {measures.get('reversed_points', 0)} run back against it): give the waypoints in order "
            "along the tube."
        )
    if measures["along_z_share"] > 0.5:
        found.append(
            f"{measures['along_z_share']:.0%} of the path runs within 25 degrees of z: that is how the z-stretched "
            "blobs look, not a vessel."
        )
    if measures["length_um"] < MIN_LINE_UM:
        found.append(f"The path is only {measures['length_um']:.0f} um long; a vessel runs on for at least 40 um.")
    if value("radius_spread_median_um") > 0.5 * value("radius_median_um"):
        found.append(
            f"The width jumps along the path: the radius varies by {value('radius_spread_median_um'):.1f} um around "
            f"a median of {value('radius_median_um'):.1f} um; the path may run through several structures."
        )
    if value("overlap_share") > 0.5:
        other = measures["overlap_with"]
        found.append(
            f"{measures['overlap_share']:.0%} of this path lies on {other}. {other} is under rework: if this trace "
            f"replaces it, `reject {other} --note ...` first, then accept this one."
            if rework
            else f"{measures['overlap_share']:.0%} of this path lies on {other}: that tube is already traced; reject "
            f"this one, or trace only the part beyond {other}'s end."
        )
    if value("longest_gap_um") > GAP_WARN_UM:
        found.append(
            f"The path leaves the vessel body for {measures['longest_gap_um']:.0f} um around "
            f"{np.round(measures['gap_at']).tolist()}: it bridges a gap between two tubes or two pieces of one."
        )
    if not value("in_body_share") >= 0.8:
        found.append(
            f"Only {value('in_body_share'):.0%} of the path runs inside the vessel body: the path bridges gaps or "
            "runs beside the tube."
        )
    if not value("radius_measured") >= 0.7:
        found.append(
            f"Only {value('radius_measured'):.0%} of the path points have a measurable radius: the path crosses "
            "stretches without a tube."
        )
    if not value("contrast_min") >= 1.5:
        found.append(
            f"The weakest point (index {weakest['index']}, at {np.round(weakest['point'], 1).tolist()}) has contrast "
            f"{value('contrast_min'):.2f}: the path leaves the tube there or crosses a gap."
        )
    return found


def line_depth(points: np.ndarray, columns: np.ndarray, rows: np.ndarray, axis: int) -> np.ndarray:
    """The line's depth under each pixel of a picture looking along an axis, as a smooth field: the mean depth of the
    line (sampled every um) weighted by exp(-(d^2 - dmin^2) / (2 s^2)), d the distance in the picture plane, dmin the
    nearest one, s = EVIDENCE_DEPTH_SMOOTH_UM. It follows the line without steps where the nearest line point
    changes (a climbing line, a line that doubles back).

    Args:
        points: (n, 3) line in um.
        columns: Pixel centres in um along the picture's column axis (the lower remaining axis).
        rows: Pixel centres in um along the row axis (the higher remaining axis).
        axis: 0, 1 or 2: the axis (x, y, z) looked along.

    Returns:
        (rows, columns) depth in um.
    """
    row_axis, col_axis = [a for a in (2, 1, 0) if a != axis]
    plane = np.stack(np.meshgrid(columns, rows), axis=-1).reshape(-1, 2)
    points = np.asarray(points, float)
    dense = np.concatenate(
        [np.linspace(a, b, max(2, math.ceil(np.linalg.norm(b - a)) + 1))[:-1] for a, b in itertools.pairwise(points)]
        + [points[-1:]]
    )  # the line every um
    depth = np.empty(len(plane))
    for start in range(0, len(plane), 4096):  # in chunks: pixels x line points
        squared = ((plane[start : start + 4096, None, :] - dense[None, :, [col_axis, row_axis]]) ** 2).sum(axis=-1)
        weight = np.exp(-(squared - squared.min(axis=1, keepdims=True)) / (2 * EVIDENCE_DEPTH_SMOOTH_UM**2))
        depth[start : start + 4096] = (weight @ dense[:, axis]) / weight.sum(axis=1)
    return depth.reshape(len(rows), len(columns))


def near_projection(
    data: np.ndarray, origin: np.ndarray, spacing: np.ndarray, points: np.ndarray, axis: int, depth_um: float
) -> np.ndarray:
    """Maximum projection of a box along one axis, taken only within depth_um of the line's own depth there
    (line_depth), so that a vessel above or below the line does not cover it.

    Args:
        data: (z, y, x) image.
        origin: um position (x, y, z) of voxel [0, 0, 0].
        spacing: um per voxel (x, y, z).
        points: (n, 3) line in um.
        axis: 0, 1 or 2: the axis (x, y, z) looked along.
        depth_um: How far from the line's depth a voxel counts.

    Returns:
        2D array in data's order of the two remaining axes (rows first: y for axis 2, z for 0 and 1); where no voxel
        lies within depth_um, the box median.
    """
    from scipy import ndimage

    grid = [origin[a] + np.arange(data.shape[2 - a]) * spacing[a] for a in range(3)]  # voxel centres (x, y, z)
    row_axis, col_axis = [a for a in (2, 1, 0) if a != axis]  # data's order: the higher axis gives the rows
    centre = line_depth(points, grid[col_axis], grid[row_axis], axis)
    # sampled (linearly) at fixed offsets from the smooth depth, half a voxel apart: the slab moves continuously
    # with the line instead of taking or dropping whole voxel layers (which leaves streaks)
    offsets = np.arange(-depth_um, depth_um + 1e-9, spacing[axis] / 2)
    index = np.empty((3, *centre.shape, len(offsets)))  # (z, y, x) voxel coordinates
    index[2 - axis] = ((centre[..., None] + offsets) - origin[axis]) / spacing[axis]
    index[2 - row_axis] = np.arange(len(grid[row_axis]))[:, None, None]
    index[2 - col_axis] = np.arange(len(grid[col_axis]))[None, :, None]
    inside = (index[2 - axis] >= -0.5) & (index[2 - axis] <= data.shape[2 - axis] - 0.5)
    values = ndimage.map_coordinates(data, index.reshape(3, -1), order=1, mode="nearest").reshape(inside.shape)
    projected = np.where(inside, values, -np.inf).max(axis=-1)
    return np.where(np.isfinite(projected), projected, float(np.median(data)))


def block_window(s: Session, block: str, channel: str) -> tuple[float, float]:
    """The grey window of a block and channel for evidence pictures: the median to the 99.9th percentile of the
    maximum projections along z, over slabs of twice EVIDENCE_DEPTH_UM, of the block's cached image (as the verifier's
    views of the block show it). The same for every segment of the block.

    Args:
        s: The session.
        block: Block id.
        channel: Channel name.

    Returns:
        (low, high) in counts.
    """
    data = s.cache(block, channel)
    step = max(1, round(2 * EVIDENCE_DEPTH_UM / float(data["spacing"][2])))
    image = data["image"]
    projected = np.maximum.reduceat(image, np.arange(0, image.shape[0], step), axis=0).astype(np.float32)
    low, high = (float(v) for v in np.percentile(projected, (50.0, 99.9)))
    return low, max(high, low + 1.0)


def evidence(
    project,
    channel: str,
    points: np.ndarray,
    radius: np.ndarray,
    weakest: int,
    out: Path,
    title: str,
    window: tuple[float, float] | None = None,
    across_um: float | None = None,
) -> None:
    """Draw the evidence PNG of a centre line from level 0 data smoothed by 2.5 um.

    The straightened planes and the cross-sections are 2h wide: at least 4 times the median radius and at least 120 um,
    at most 300 um (EVIDENCE_CUT_UM), so that a wide band shows its edges and a shifted line its neighbour. The picture
    is at least 1200 px wide; every panel title is wrapped to the width of its own panel.

    Panels: maximum projections of the neighbourhood (line box plus h + 10 um) along z (x right, y down) and from the
    side, along x (y right, z down) when the line extends farther in y than in x, else along y (x right, z down), each
    only within EVIDENCE_DEPTH_UM of the line's own depth (that of the line point nearest in the picture plane), so
    that a brighter vessel above or below does not cover the line's own; with
    the line as orange dots, the 8 cross-section positions numbered and the weakest point
    marked "w"; the two straightened planes through the line (path on the middle row, start on the left); the 8
    cross-sections (centre on the line, ticks at the edges). One window for all panels: the block's own for the channel
    (block_window), the same for every segment of the block, so that a faint line looks faint beside a bright one and
    a very bright vessel saturates; without it, the median to the 99.9th percentile of the neighbourhood.

    Args:
        project: The project (volume.Project).
        channel: Channel name.
        points: (n, 3) centre line in um.
        radius: (n,) radius in um per point.
        weakest: Index of the weakest point.
        out: PNG path.
        title: Caption.
        window: The grey window (low, high): the block's (block_window).
        across_um: A fixed width of the cuts in place of the radius rule (the verifier's: VERIFIER_CUT_UM).

    Returns:
        None.
    """
    from PIL import Image, ImageDraw, ImageFont
    from scipy import ndimage

    from vessel_trace import geometry, views

    points = np.asarray(points, float)
    half = float(np.clip(max(EVIDENCE_CUT_UM[1] * np.median(radius), EVIDENCE_CUT_UM[0]), 0, EVIDENCE_CUT_UM[2])) / 2
    half = half if across_um is None else across_um / 2
    data, origin, spacing = project.read(channel, points.min(axis=0) - half - 10, points.max(axis=0) + half + 10)
    data = ndimage.gaussian_filter(data, 2.5 / spacing[::-1], mode="nearest")
    low, high = window if window is not None else (float(np.median(data)), float(np.percentile(data, 99.9)))
    planes = geometry.straighten(data, origin, spacing, points, half_width_um=half, step_um=1.5)
    high = high if high > low else low + 1.0

    def shade(array: np.ndarray) -> Image.Image:
        """Grey picture of an array in the shared window (gamma 0.6; nan in the no-data colour).

        Args:
            array: 2D array.

        Returns:
            RGB image.
        """
        level = np.clip((np.nan_to_num(array, nan=low) - low) / (high - low), 0, 1) ** 0.6 * 255
        rgb = np.repeat(level[..., None], 3, axis=2)
        rgb[~np.isfinite(array)] = views.NO_DATA
        return Image.fromarray(rgb.astype(np.uint8))

    font, small = ImageFont.load_default(size=13), ImageFont.load_default(size=11)
    orange, white = views.STATUS_COLORS["proposed"], (235, 235, 235)
    extent = np.array(data.shape[::-1]) * spacing
    pixel = float(extent.max()) / 580.0  # each projection at most 580 px on a side
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    sections_at = np.array(
        [[np.interp((k + 0.5) / 8 * arc[-1], arc, points[:, a]) for a in range(3)] for k in range(8)]
    )
    rows = []
    projections = []
    # from above (along z: x right, y down), and from the side along x when the line runs farther in y than in x (y
    # right, z down; looking along y would stack such a line on itself), along y otherwise (x right, z down)
    side = (0, 1, 2) if np.ptp(points[:, 1]) > np.ptp(points[:, 0]) else (1, 0, 2)
    depth_um = EVIDENCE_DEPTH_UM
    for axis, col_axis, row_axis in ((2, 0, 1), side):
        panel = shade(near_projection(data, origin, spacing, points, axis, depth_um))
        panel = panel.resize((round(extent[col_axis] / pixel), round(extent[row_axis] / pixel)), Image.BICUBIC)
        pen = ImageDraw.Draw(panel)

        def at(p: np.ndarray, col_axis: int = col_axis, row_axis: int = row_axis) -> tuple[float, float]:
            """Panel pixel of a point.

            Args:
                p: (x, y, z) in um.
                col_axis: Coordinate axis of the panel columns.
                row_axis: Coordinate axis of the panel rows.

            Returns:
                (column, row).
            """
            corner = origin - spacing / 2
            return (p[col_axis] - corner[col_axis]) / pixel, (p[row_axis] - corner[row_axis]) / pixel

        for p in points:
            x, y = at(p)
            pen.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=orange)
        for k, p in enumerate(sections_at):
            x, y = at(p)
            pen.text((x + 5, y - 14), str(k + 1), fill=white, font=small, stroke_width=2, stroke_fill=(0, 0, 0))
        x, y = at(points[weakest])
        pen.text((x - 12, y + 3), "w", fill=(255, 80, 80), font=small, stroke_width=2, stroke_fill=(0, 0, 0))
        names = "xyz"
        corner_low, corner_high = origin - spacing / 2, origin - spacing / 2 + extent
        label = (
            f"max along {names[axis]} within {depth_um:.0f} um of the line: {names[col_axis]} {corner_low[col_axis]:.0f}-{corner_high[col_axis]:.0f} right, "
            f"{names[row_axis]} "
            f"{corner_low[row_axis]:.0f}-{corner_high[row_axis]:.0f} down"
        )
        projections.append((panel, label))
    rows.append(projections)
    along = across = min(4.0, 580.0 / planes[0].shape[1], 200.0 / planes[0].shape[0])  # same scale both ways
    rows.append(
        [
            (
                shade(plane).resize(
                    (max(1, round(plane.shape[1] * along)), round(plane.shape[0] * across)), Image.BICUBIC
                ),
                f"plane {k + 1}: {arc[-1]:.0f} um along (start left), {2 * half:.0f} um across",
            )
            for k, plane in enumerate(planes)
        ]
    )
    sections = geometry.cross_sections(data, origin, spacing, points, count=8, half_width_um=half, step_um=1.5)
    size = 138  # 8 sections fill 1200 px
    rows.append(
        [
            (
                shade(s).resize((size, size), Image.BICUBIC),
                f"{k + 1}" + (f" ({2 * half:.0f} um across)" if not k else ""),
            )
            for k, s in enumerate(sections)
        ]
    )
    gap = 10
    # per row: the panels with their labels broken into lines no wider than the panel, and the width each takes; a
    # straightened plane keeps its label on one line and takes the label's width when its panel is narrower
    wrapped, slots = [], []
    for index, row in enumerate(rows):
        entries = []
        for panel, label in row:
            lines = [""]
            for word in label.split(" "):
                joined = f"{lines[-1]} {word}".strip()
                if lines[-1] and index != 1 and small.getlength(joined) > max(panel.width, 60):
                    lines.append(word)
                else:
                    lines[-1] = joined
            entries.append((panel, "\n".join(lines), 13 * len(lines) + 4))
        wrapped.append(entries)
        slots.append([max(p.width, round(small.getlength(lb)) if index == 1 else 0) for p, lb, _ in entries])
    width = max(sum(row) + gap * (len(row) + 1) for row in slots)
    height = 22 + sum(max(p.height + h for p, _, h in row) + gap for row in wrapped)
    canvas = Image.new("RGB", (max(width, 1200), height), views.BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 4), f"{title} | window {low:.0f}-{high:.0f} | smoothed 2.5 um", fill=white, font=font)
    top = 22
    for index, row in enumerate(wrapped):
        left, label_h = gap, max(h for _, _, h in row)
        for (panel, label, _), slot in zip(row, slots[index], strict=True):
            draw.multiline_text((left, top), label, fill=white, font=small, spacing=2)
            canvas.paste(panel, (left, top + label_h))
            box = [left - 1, top + label_h - 1, left + panel.width, top + label_h + panel.height]
            draw.rectangle(box, outline=(90, 90, 100))
            middle_y, middle_x = top + label_h + panel.height / 2, left + panel.width / 2
            if index:  # ticks at the path (planes: the middle row; sections: the centre) outside the picture
                draw.line([left - 6, middle_y, left - 2, middle_y], fill=orange, width=2)
                draw.line([left + panel.width + 1, middle_y, left + panel.width + 5, middle_y], fill=orange, width=2)
            if index == 2:
                draw.line([middle_x, top + label_h - 5, middle_x, top + label_h - 2], fill=orange, width=2)
            left += slot + gap
        top += max(p.height for p, _, _ in row) + label_h + gap
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)


def run(args: argparse.Namespace, s: Session) -> dict:
    """Run one parsed command.

    Args:
        args: Parsed arguments.
        s: The command's session.

    Returns:
        The JSON-like result (without `images`, which the session collects).

    Raises:
        ValueError: With a message saying what to do instead, when the command is refused.
    """
    key = args.key
    if key == "init":
        from vessel_trace.volume import Project, create_project

        channels = []
        for item in filter(None, (c.strip() for c in args.channels.split(","))):
            name, _, index = item.partition(":")
            if not index.strip().isdigit():
                raise ValueError(f"--channels takes name:index pairs such as sma:0,endomucin:1, not {item!r}")
            channels.append({"index": int(index), "name": name.strip(), "stain": STAINS.get(name.strip(), name)})
        chosen = None if args.network_channels is None else [c.strip() for c in args.network_channels.split(",")]
        chosen = None if chosen is None else [name for name in chosen if name]  # "" chooses none
        unknown = [name for name in chosen or [] if name not in [c["name"] for c in channels]]
        if unknown:  # checked before the project folder is written
            raise ValueError(
                f"--network-channels names unknown channel {', '.join(map(repr, unknown))}; the project has "
                + ", ".join(c["name"] for c in channels)
            )
        project = create_project(
            s.folder,
            args.image,
            channels,
            args.regions,
            args.truth_nodes,
            args.truth_segments,
            args.block_size,
            args.overlap,
        )
        s.store.register_job(s.job, "orchestrator")  # the job that creates the project is its first orchestrator
        if chosen is not None:  # kept in project.json; without it the code's default applies
            path = s.folder / "project.json"
            stored = json.loads(path.read_text(encoding="utf-8")) | {"network_channels": chosen}
            path.write_text(json.dumps(stored, indent=2), encoding="utf-8")
        return {
            "project": s.folder,
            "channels": project.channels,
            "network_channels": network_channels(Project(s.folder)),
            "extent_um": project.extent,
            "registered": s.job,
        }
    if key == "blocks make":
        regions = s.project.regions
        if regions is None:
            raise ValueError("the project has no regions file; `init` it with --regions")
        if np.any(regions["origin"] != 0):
            raise ValueError(f"the regions grid starts at {regions['origin'].tolist()}; blocks need a grid from 0")
        labels = [int(v) for v in args.labels.split(",")]
        config = s.project.config
        ids = s.store.make_blocks(
            s.job, regions["labels"], regions["voxel_size"], labels, config["block_size_um"], config["block_overlap_um"]
        )
        return {"blocks": len(ids), "first": ids[:5]}
    if key == "blocks list":
        blocks = s.store.blocks(args.status)
        prepared = {p.stem for p in (s.folder / "cache").glob("*.npz")}
        return {
            "blocks": [
                {k: b[k] for k in ("id", "status", "job", "low", "high", "note")} | {"prepared": b["id"] in prepared}
                for b in blocks
            ]
        }
    if key == "blocks release":
        return {"block": s.store.release_block(s.job, args.block)}
    if key == "blocks reopen":
        out = s.store.reopen_block(s.job, args.block, args.note)
        return {  # the block's task now, not its old finishing note
            "block": {k: v for k, v in out.items() if k not in ("reopen_note", "was", "note")},
            "task": f"rework: {out.get('reopen_note') or args.note}",
            "was": out.get("was"),
        }
    if key == "prepare":
        return prepare(args, s)
    if key == "control add":
        return control(args, s)
    if key == "control report":
        from vessel_trace.store import CHAIN_MIN_UM

        block = s.block(args.block)["id"] if args.block else None
        listed = {}  # the known residual tell: control chains never branch, so a branching listed chain is a worker's
        for b in [block] if block else [b["id"] for b in s.store.blocks() if b["status"] in ("traced", "reviewed")]:
            worker = [c for c in s.store.chains(block=b, reveal_controls=True) if c["counts"]]
            branching = 0
            for c in worker:
                path, _, _, trimmed = chain_path(s, c, b)
                inside = [t for t in s.store.segments(ids=c["members"]) if t["block"] == b]
                branching += len(path) < len(inside) or bool(trimmed)
            short = sum(c["length_by_block"].get(b, 0.0) < CHAIN_MIN_UM for c in worker)  # the other residual tell
            listed[b] = {"worker_chains": len(worker), "branching": branching, "counting_under_200_um_in_block": short}
        return {"report": s.store.control_report(block), "listed_worker_chains": listed}
    if key == "control retire":
        return {"block": args.block} | s.store.retire_controls(s.job, args.block)
    if key == "review void":
        return {"reviewer": args.reviewer, "block": args.block} | s.store.void_reviews(
            s.job, args.reviewer, args.block, args.reason
        )
    if key == "job add":
        return s.store.register_job(args.name, args.as_role)
    if key == "export":
        if args.swc:
            return {"swc": str(Path(args.swc).resolve())} | s.store.export_swc(s.job, args.swc, not args.all_accepted)
        return {"tables": [str(Path(p).resolve()) for p in args.tables]} | s.store.export_tables(
            s.job, *args.tables, verified_only=not args.all_accepted
        )
    if key == "score":
        from vessel_trace.score import score

        config = s.project.config
        if not (config.get("truth_nodes") and config.get("truth_segments")):
            raise ValueError("the project has no hand-traced tree; `init` it with --truth-nodes and --truth-segments")
        if args.block:
            cell = s.block(args.block)
            box = [cell["low"], cell["high"]]  # the cell: truth in the overlap strip is the neighbour's
        else:
            values = [float(v) for v in args.box.split(",")]
            if len(values) != 6:
                raise ValueError("--box takes x0,y0,z0,x1,y1,z1 in um")
            box = [values[:3], values[3:]]
        segments = s.store.segments(
            status="accepted", reveal_controls=True
        )  # all: score clips and matches near the box
        if args.verified:
            segments = [t for t in segments if t["verified"]]
        return score(config["truth_nodes"], config["truth_segments"], segments, box, args.tolerance)
    if key == "claim":
        session = os.environ.get("VT_BLOCK")  # a worker session's block, fixed by the runner (vessel_trace.worker)
        if session and args.block not in (None, session):
            raise ValueError(f"this session works on block {session} only")
        args.block = args.block or session
        held = s.held(required=False)
        if held is not None:
            raise ValueError(f"job {s.job} holds block {held['id']}; `finish {held['id']} --note ...` it first")
        prepared = {p.stem for p in (s.folder / "cache").glob("*.npz")}
        if args.block is not None:
            if args.block not in prepared:
                raise ValueError(f"block {args.block} is not prepared yet; ask the orchestrator or claim another")
            claimed = s.store.claim_block(s.job, args.block)
        else:
            claimed = None
            for b in s.store.blocks("open"):
                if b["id"] in prepared:
                    with contextlib.suppress(ValueError):  # claimed by another job in the meantime
                        claimed = s.store.claim_block(s.job, b["id"])
                        break
            if claimed is None:
                raise ValueError("no open prepared block is left; report that you are done")
        block = s.block(claimed["id"])
        standing = s.standing(block["id"])
        rework = {k: v for k, v in standing["todo"].items() if k.startswith("rework_") and v}
        return {
            **({"task": standing["task"]} if "task" in standing else {}),  # the reopen note comes first
            "block": block["id"],
            "cell": [block["low"], block["high"]],
            "work_box": block["work"],
            **({"rework": rework} if rework else {}),
            "in_short": standing["in_short"],
            "todo": s.todo(block["id"]),
            "next": f"view --block {block['id']} to see the candidates, then trace, accept or dismiss each",
        }
    if key == "finish":
        held = s.held()
        if held["id"] != args.block:
            raise ValueError(f"job {s.job} holds block {held['id']}, not {args.block}")
        standing = s.standing(args.block)
        rework = {k: v for k, v in standing["todo"].items() if k.startswith("rework_") and v}
        if rework:
            raise ValueError(
                f"block {args.block} has rework left from its review: "
                + "; ".join(f"{k.removeprefix('rework_')} {', '.join(v)}" for k, v in rework.items())
                + ". For such a segment: retrace it, or accept it again with a note that says what in the picture "
                "shows it (and a lower confidence if a doubt remains), or reject it; trace such a candidate, or "
                "dismiss it again with a new reason; for a repair, fix the line as asked (retrace it, or trace on and "
                "join or settle its end)."
            )
        summary = s.store.finish_block(s.job, args.block, args.note)
        return {
            "block": args.block,
            "status": "traced",
            "accepted_length_um": summary["accepted_length_um"],
            "chains": s.store.summary(args.block)["chains"],  # fragments stay accepted, but only chains that count do
            "in_short": s.standing(args.block)["in_short"],
        } | (
            {"next": f"this session's work is done: block {args.block} is finished; end the session"}
            if os.environ.get("VT_BLOCK")
            else {}
        )
    if key == "dismiss":
        held = s.held()
        own = {c["id"]: c for c in s.store.candidates(held["id"])}
        foreign = [c for c in distinct(args.candidates, "candidates") if c not in own]
        if foreign:
            raise ValueError(f"{', '.join(foreign)} not candidates of block {held['id']}; `candidates` lists them")
        for c in args.candidates:  # a candidate under a live segment goes with that segment, not on its own
            live = holders(s, own[c])
            if live:
                seg, status = live[0]
                raise ValueError(
                    f"{c} is held by {status} segment {seg}: "
                    + (
                        f"`reject {seg} --note ... --dismiss` instead (rejects the line and dismisses {c})"
                        if status == "proposed"
                        else f"reject {seg} first if it is no vessel"
                    )
                )
        reason = f"{args.reason}; {args.note}" if args.note.strip() else args.reason
        for c in args.candidates:
            s.store.dispose_candidate(s.job, c, "dismissed", reason)
        return {"dismissed": args.candidates, "todo": s.todo(held["id"])}
    if key == "trace":
        return trace(args, s)
    if key == "adopt":
        return adopt(args, s)
    if key in ("accept", "reject"):
        held = s.held()
        found = s.store.segments(ids=[args.segment])
        if not found or found[0]["block"] != held["id"]:
            raise ValueError(f"no segment {args.segment} in block {held['id']}; trace one first")
        if key == "reject":
            adopted = found[0].get("candidate")
            if args.dismiss and not adopted:
                raise ValueError(
                    f"{args.segment} was traced, not adopted from a candidate: `--dismiss` goes with an adopted "
                    f"segment; reject it without --dismiss and `dismiss` candidates by their ids"
                )
            if args.dismiss:  # only a candidate that no other live segment holds goes with this line
                candidate = next(c for c in s.store.candidates(held["id"]) if c["id"] == adopted)
                live = holders(s, candidate, but=args.segment)
                if live:
                    raise ValueError(
                        f"{adopted} is held by {live[0][1]} segment {live[0][0]}: it is not dismissed with "
                        f"{args.segment}; reject {args.segment} without --dismiss"
                    )
            confirmed = any(
                r["current"] and not r["void"] and r["verdict"] == "confirmed" for r in s.store.reviews(args.segment)
            )
            note = args.note
            if confirmed:  # a vessel a review confirmed is not lost unseen: replaced on the same place, or withdrawn
                if args.replaced_by:
                    other = s.store.segments(ids=[args.replaced_by])  # proposed is fine: it is accepted after this
                    if not other or other[0]["status"] not in ("proposed", "accepted"):
                        raise ValueError(f"{args.replaced_by} is no proposed or accepted segment")
                    on = overlap(s, found[0]["points"], found[0]["radius_um"], exclude=args.segment)
                    if on["overlap_with"] != args.replaced_by or on["overlap_share"] < 0.5:
                        raise ValueError(
                            f"{args.replaced_by} does not lie on the place of {args.segment} ({on['overlap_share']:.0%} "
                            f"of {args.segment} lies on {on['overlap_with'] or 'no accepted segment'}); name the "
                            "segment that replaces it"
                        )
                    note = f"replaced by {args.replaced_by}: {args.note}"
                elif args.withdraw_confirmed:
                    note = f"{CONFIRMED_WITHDRAWN}: {args.note}"
                else:
                    raise ValueError(
                        f"{args.segment} is confirmed by a review: reject it only with `--replaced-by sK` (the segment "
                        "you traced on the same place, then accept that one) or with `--withdraw-confirmed` and a "
                        "--note that says why the confirmed vessel is not one"
                    )
            was = chain_of(s, args.segment)  # the chain it leaves: what is left of it may fall apart
            out = s.store.set_segment(s.job, args.segment, "rejected", note=note)
            if args.dismiss:  # nothing to trace by hand there: the candidate goes with its line
                s.store.dispose_candidate(s.job, adopted, "dismissed", args.note)
            left = {
                c["chain"]: c for m in (was or {}).get("members", []) if m != args.segment and (c := chain_of(s, m))
            }
            nexts = [f"{adopted} is pending again: trace the tube by hand, or `dismiss {adopted} --reason ...`"] * bool(
                adopted and not args.dismiss
            ) + [grow(s, c) for c in left.values() if not c["counts"]]
            return (
                {
                    "segment": args.segment,
                    "status": "rejected",
                    "candidates_pending_again": [
                        c for c in out["pending_candidates"] if not args.dismiss or c != adopted
                    ],
                }
                | ({"dismissed": [adopted]} if args.dismiss else {})
                | ({"chains": [brief(c) for c in left.values()]} if was and len(was["members"]) > 1 else {})
                | ({"next": " ".join(nexts)} if nexts else {})
            )
        if found[0]["status"] == "accepted" and (found[0]["class"], found[0]["confidence"], found[0]["note"]) == (
            args.vessel_class,
            args.confidence,
            args.note,
        ):
            raise ValueError(
                f"nothing changed: {args.segment} is accepted with this class, confidence and note already. After a "
                "review, accept it again with a note that says what in the picture shows it (and a lower confidence "
                "if a doubt remains), or reject it"
            )
        # the overlap as it is now: a segment rejected since the trace no longer counts (a worker's own first try)
        found[0]["measures"] |= overlap(s, found[0]["points"], found[0]["radius_um"], exclude=args.segment)
        replaces = s.under_rework(found[0]["measures"].get("overlap_with"))
        tripped = alerts(found[0]["measures"], replaces)
        if tripped and args.confidence != "low":
            replacing = replaces and (found[0]["measures"].get("overlap_share") or 0) > 0.5
            raise ValueError(
                f"{args.segment} trips {len(tripped)} warning(s): {' '.join(tripped)}"
                + (
                    ""  # the retrace of a segment under rework: its warning says what to do
                    if replacing
                    else f" Instead: trace the parts on each side of a gap as separate segments, or `reject "
                    f"{args.segment} --note ...`, or accept with --confidence low and say in the note why the warning "
                    "is wrong."
                )
            )
        own_candidates = {c["id"]: c for c in s.store.candidates(held["id"])}
        if found[0].get("candidate") in own_candidates:  # a wide or low-contrast line: the worker's thin views first
            check_thin_views(s, found[0], own_candidates[found[0]["candidate"]])
        own = set(own_candidates)
        candidates = distinct([c.strip() for c in args.candidates.split(",") if c.strip()], "--candidates")
        foreign = [c for c in candidates if c not in own]
        if foreign:
            raise ValueError(f"{', '.join(foreign)} not candidates of block {held['id']}")
        taken = [  # a candidate belongs to one accepted segment
            f"{c} (accepted with {own_candidates[c]['segment']})"
            for c in candidates
            if any(status == "accepted" for _, status in holders(s, own_candidates[c], but=args.segment))
        ]
        if taken:
            raise ValueError(f"{', '.join(taken)} belong to another accepted segment; leave them out of --candidates")
        # an adopted segment whose candidate went elsewhere (dismissed, or accepted onto another segment) is refused
        # by the store's set_segment ("sK was adopted from cN, which is ... now: reject sK")
        adopted = found[0].get("candidate")
        proof = f"views/{found[0]['job']}/{args.segment}_evidence.png"
        if not (s.folder / proof).is_file():
            proof = f"views/{s.job}/{args.segment}_evidence.png"
            line = found[0]
            evidence(
                s.project,
                line["channel"],
                line["points"],
                line["radius_um"],
                line["measures"]["weakest"]["index"],
                s.folder / proof,
                f"{args.segment} evidence | {line['channel']} | length {line['measures']['length_um']:.0f} um",
                block_window(s, line["block"], line["channel"]),
            )
            s.images.append(s.folder / proof)
        s.store.set_segment(
            s.job,
            args.segment,
            "accepted",
            args.vessel_class,
            args.confidence,
            args.note,
            [proof, *s.evidence_paths(args.evidence)],
            # the overlap as judged now is stored with it (the store takes measures only when it becomes accepted)
            measures=found[0]["measures"] if found[0]["status"] != "accepted" else None,
        )
        if adopted and adopted not in candidates and own_candidates[adopted]["disposition"] == "pending":
            candidates.append(adopted)  # the candidate it was adopted from is done with it
        for c in candidates:
            s.store.dispose_candidate(s.job, c, "accepted", segment=args.segment)
        joins = adopted_joins(s, args.segment, own_candidates.get(adopted)) if adopted else {}
        chain = chain_of(s, args.segment)
        return (
            {
                "segment": args.segment,
                "status": "accepted",
                "ends": [f"{args.segment}:0", f"{args.segment}:1"],
                "candidates_accepted": candidates,
            }
            | joins
            | {"chain": brief(chain), "todo": s.todo(held["id"])}
            | ({} if chain["counts"] else {"next": grow(s, chain)})
        )
    if key == "end":
        held = s.held()
        if args.state == "joined" and not args.other:
            raise ValueError(f"give --other SEGMENT: the segment that {args.end} joins")
        if args.state != "joined" and args.other:
            raise ValueError("--other goes with --state joined only")
        reason = args.reason or args.note
        dropped = args.state == "closed" and args.reason and args.note  # only the closing reason is kept there
        before = next((e for e in s.store.ends() if e["id"] == args.end), None)
        if args.state == "closed" and before is not None:  # every closing reason answers for itself
            check_close(s, before, reason.strip().split(";")[0].strip())
        if args.state == "joined" and before is not None:  # across more than CHAIN_JOIN_UM only where the stain goes on
            check_gap(s, before, args.other)
        out = s.store.set_end(s.job, args.end, args.state, reason, args.other)
        chain = chain_of(s, out["segment"])
        keys = ("id", "state", "reason", "other", "distance_um", "also_joined", "handed_to")
        same = before is not None and all(before.get(k) == out.get(k) for k in ("state", "reason", "other"))
        notes = (["not stored: a closed end keeps only its closing reason"] if dropped else []) + (
            [  # setting an end as it is changes nothing, so it settles no repair either
                f"{args.end} was "
                + (
                    f"joined with {before['other']} already"
                    if before["state"] == "joined"
                    else f"{before['state']} already"
                )
                + "; nothing changed"
            ]
            if same
            else []
        )
        return (
            {k: out[k] for k in keys if out.get(k) not in (None, "")}
            | ({"note": "; ".join(notes)} if notes else {})
            | {"chain": brief(chain), "todo": s.todo(held["id"])}
            | ({} if chain["counts"] else {"next": grow(s, chain)})
        )
    if key == "chains":
        held = s.held(required=False)
        block = s.block(args.block)["id"] if args.block else (held or {}).get("id")
        if block is None:
            raise ValueError("give --block B")
        found = sorted(s.store.chains(block=block), key=lambda c: (c["counts"], -c["length_um"]))
        controls = (  # the orchestrator counts control chains apart (a worker's store has none)
            {t["id"] for t in s.store.segments(status="accepted", reveal_controls=True) if t["control"]}
            if s.role == "orchestrator"
            else set()
        )
        planted = [c for c in found if controls and set(c["members"]) <= controls]
        found = [c for c in found if c not in planted]
        rows = [
            brief(c)
            | {"anchored": c["anchored"]}
            | ({} if c["counts"] else {"open_ends": continuations(s, c), "next": grow(s, c, short=True)})
            for c in found
        ]
        counting = [c for c in found if c["counts"]]
        from vessel_trace.store import CHAIN_MIN_UM

        # the verifier is shown a chain's length in the block only: one that counts with less than CHAIN_MIN_UM there
        # (through another block or an anchor) can only be a worker's, since a control never is (the accepted tell)
        short = sum(c["length_by_block"].get(block, 0.0) < CHAIN_MIN_UM for c in counting)
        return {
            "block": block,
            "counting": len(counting),
            "counting_length_um": sum(c["length_um"] for c in counting),
            "fragments": len(found) - len(counting),
            **(
                {"counting_under_200_um_in_block": short, "control_chains": len(planted)}
                if s.role == "orchestrator"
                else {}
            ),
            "chains": rows,  # fragments first, longest first: grow them; then the chains that count
        }
    if key == "view":
        return view(args, s)
    if key == "look":
        return look(args, s)
    if key == "click":
        from vessel_trace import views

        side = s.sidecar(args.view, args.px, args.py)
        hit = s.click(side, args.px, args.py, args.channel)
        return {"view": args.view} | hit
    if key == "profile":
        from vessel_trace import views

        a, b = s.resolve(args.a, args.channel), s.resolve(args.b, args.channel)
        return {"channel": args.channel, "from": as_shown(s, a), "to": as_shown(s, b)} | views.profile(
            s.project, args.channel, a, b
        )
    if key == "snap":
        point = s.resolve(args.point, args.channel)
        data = s.cache_for(args.channel, point)
        if args.point.strip().startswith("v"):
            point = s.resolve(args.point, args.channel, data)
        hit = snap_point(data, point, args.point, SNAP_RADII_UM if args.radius is None else (args.radius,))
        return {"from": as_shown(s, point)} | hit
    if key == "candidates":
        held = s.held(required=False)
        block = s.block(args.block)["id"] if args.block else (held or {}).get("id")
        if block is None:
            raise ValueError("give --block B")
        hidden = {  # no job ids for workers and verifiers; the verifier is blind to the worker's decisions
            "worker": {"job", "disposed_by"},
            "verifier": {
                "reason",
                "disposed_by",
                "review",
                "review_reason",
                "job",
                "segment",
                "disposition",
                "meets",
                "ends",
            },
            "orchestrator": set(),
        }[s.role] | {"line"}  # a candidate's centre line is for adopt, too long to list
        if s.role == "verifier" and args.disposition:
            raise ValueError(
                "a verifier lists candidates without --disposition: the review is blind to the worker's decisions"
            )
        found = s.screened(s.store.candidates(block, args.disposition))
        if args.counts:  # numbers only
            counts = {}
            for c in found:
                by = counts.setdefault(c["channel"], {})
                key = c["disposition"] if s.role != "verifier" else "listed"  # a verifier is told no disposition
                by[key] = by.get(key, 0) + 1
            return {"block": block, "counts": counts, "total": len(found)}
        if s.role == "worker":  # short: only what the worker decides on, blob-like ones last, longest first
            found.sort(key=lambda c: (bool(c.get("along_z")), -c.get("length_um", 0.0), c["id"]))
            listed = [
                {"id": c["id"], "channel": c["channel"], "length_um": round(c.get("length_um", 0.0)),
                 "along_z": bool(c.get("along_z")), "point": [round(v) for v in c["point"]],
                 "disposition": c["disposition"]}
                | ({"prominence": c["prominence"]} if c.get("prominence") is not None else {})
                | ({"width_um": c["width_um"]} if c.get("width_um") is not None else {})
                | {k: c[k] for k in ("low_contrast", "faint", "reason", "segment", "review", "review_reason") if c.get(k)}
                for c in found
            ]  # fmt: skip
        else:
            listed = [{k: v for k, v in c.items() if k not in hidden} for c in found]
        total, offset = len(listed), int(args.offset)
        if s.role != "worker" or args.all:  # the orchestrator and the verifier get every row unless --offset
            shown = listed[offset:]
            return {"block": block, "candidates": shown} | ({"shown": len(shown), "total": total} if offset else {})
        shown = listed[offset : offset + CANDIDATE_PAGE]  # a long list is too much for the worker's model at once
        out = {"block": block, "candidates": shown, "shown": len(shown), "total": total}
        if offset + len(shown) < total:
            out["more"] = (
                f"these are rows {offset + 1} to {offset + len(shown)} of {total}; decide them, then call `candidates "
                f"--disposition pending` again for the next ones (or `--offset {offset + len(shown)}`)"
            )
        return out
    if key == "summary":
        held = s.held(required=False)
        block = s.block(args.block)["id"] if args.block else (held or {}).get("id")
        if s.role == "worker" and block is not None:
            summary = s.standing(block)
            if args.counts:
                summary["todo"] = {k: len(v) for k, v in summary["todo"].items()}
            return summary
        summary = s.store.summary(block)
        task = s.block(block).get("reopen_note") if block else None
        if task and s.role == "orchestrator":
            summary = {"task": f"rework: {task}"} | summary
        if s.role == "orchestrator" and block:
            summary["segments"]["confirmed by a review, then rejected by the worker"] = withdrawn_confirmed(s, block)
        if s.role == "orchestrator":  # blocks a worker's write sent back to review (never told to the worker)
            summary["sent_back_to_review"] = s.store.sent_back(block)
        if s.role == "verifier":  # blind: no verdicts, no worker decisions, no end states or id lists that could
            # single out a control (planted with both ends closed, never on an accepted candidate)
            # and no fragment: only the chains that count
            summary = {"block": summary["block"]} | {
                k: summary["chains"][k] for k in ("counting", "counting_segments", "counting_length_um")
            }
        elif args.counts and "todo" in summary:  # numbers only: the id lists as their lengths
            summary["todo"] = {k: len(v) for k, v in summary["todo"].items()}
        return summary
    return review(args, s)


def network_channels(project) -> list[str]:
    """The channels whose candidates vessel_trace.network makes: project.json's `network_channels`, else
    NETWORK_CHANNELS.

    Args:
        project: The project (volume.Project).

    Returns:
        Channel names.
    """
    return list(project.config.get("network_channels", NETWORK_CHANNELS))


def prepare(args: argparse.Namespace, s: Session) -> dict:
    """`prepare BLOCK`: tube filter and candidates per channel, stored, and the arrays cached (module docstring).

    Args:
        args: Parsed arguments (block, channels, percentile).
        s: The session.

    Returns:
        {"block", "channels": {name: {"candidates", "along_z", "threshold", ..., "outside_nerve" (with a regions
        file: candidates left out because their middle lies more than NERVE_MARGIN_UM from the nerve)}}, "cache",
        "cache_mb", "seconds"}.
    """
    from vessel_trace import geometry

    started = time.perf_counter()
    block = s.block(args.block)
    channels = [c.strip() for c in args.channels.split(",") if c.strip()]
    for name in channels:
        s.project.channel(name)
    # per channel the min_length_um of geometry.candidates; channels not named get 40 um. Without the option:
    # endomucin 80 um where the project has that channel (it is mostly speckle), the rest 40 um
    shortest = {"endomucin": 80.0} if args.min_length is None and "endomucin" in channels else {}
    for item in filter(None, (v.strip() for v in (args.min_length or "").split(","))):
        name, _, value = item.partition(":")
        try:
            length = float(value)
        except ValueError:
            length = math.nan
        if not (math.isfinite(length) and length >= 20.0):
            raise ValueError(
                f"--min-length takes channel:um pairs of at least 20 um, such as sma:40,endomucin:80, not {item!r}"
            )
        shortest[name.strip()] = length
    unknown = [name for name in shortest if name not in [c["name"] for c in s.project.channels]]
    if unknown:
        raise ValueError(f"--min-length names unknown channels {', '.join(unknown)}")
    path = s.folder / "cache" / f"{args.block}.npz"
    known = {c["channel"] for c in s.store.candidates(args.block)}
    if path.is_file():
        with np.load(path) as data:
            cached = [str(c) for c in data["channels"]]
            current = "version" in data.files and int(data["version"]) == CACHE_VERSION
        if current and set(channels) <= set(cached):  # the candidates were stored before the cache was written
            counts = {}
            for name in channels:
                found = [c for c in s.store.candidates(args.block) if c["channel"] == name]
                counts[name] = {"candidates": len(found), "along_z": sum(bool(c.get("along_z")) for c in found)}
            return {"block": args.block, "already_prepared": True, "channels": counts, "cache": path}
        known |= set(cached)  # a cached channel had its candidates stored, even when there were none
    work_low, work_high = block["work"]
    arrays, report = {}, {}
    for name in channels:
        image, origin, spacing = s.project.read(
            name, work_low - PREPARE_MARGIN_UM, work_high + PREPARE_MARGIN_UM, PREPARE_SPACING_UM
        )
        tube, direction = geometry.tubeness(image, spacing)
        axes = [origin[a] + np.arange(image.shape[2 - a]) * spacing[a] for a in range(3)]
        inside = [(v >= work_low[a]) & (v <= work_high[a]) for a, v in enumerate(axes)]
        threshold = float(np.percentile(tube[np.ix_(inside[2], inside[1], inside[0])], args.percentile))
        depth = geometry.body(tube, spacing, threshold, image=image)
        if name in network_channels(s.project):  # a dense network of thin tubes: its own generator, never both
            from vessel_trace import network

            minimum = shortest.get(name, 40.0) if args.min_length else 40.0
            try:
                found = network.network(image, origin, spacing, min_length_um=minimum)  # its own filter, not tube
            except RuntimeError as error:  # a runaway track: the generator does not know where it was
                raise ValueError(f"block {args.block}, channel {name}: {error}") from None
        else:
            minimum = shortest.get(name, 40.0)
            found = geometry.candidates(
                tube, direction, image, origin, spacing, threshold, min_length_um=minimum, depth=depth,
                faint=not args.no_faint,
            )  # fmt: skip
        for k, c in enumerate(found):  # its place in the generator's list, which "meets" refers to
            c["_index"] = k
        # the faint pass finds the thin vessels the first one misses, and much texture: only its long pieces count
        found = [c for c in found if not c.get("faint") or c["length_um"] >= args.faint_min_length]
        cell_low, cell_high = np.asarray(block["low"], float), np.asarray(block["high"], float)
        # one block per candidate: only those whose point lies in the block's own cell (the overlap strip belongs
        # to the neighbour as well, and its candidates are the neighbour's)
        found = [c for c in found if np.all(np.asarray(c["point"]) >= cell_low) and np.all(c["point"] < cell_high)]
        # with a regions file only candidates whose middle lies on or near the nerve (owner's decision)
        distance = nerve_distance(s.project, np.array([c["point"] for c in found])) if found else None
        outside = 0
        if distance is not None:
            outside = int((distance > NERVE_MARGIN_UM).sum())
            found = [c for c, d in zip(found, distance, strict=True) if d <= NERVE_MARGIN_UM]
        place = {c.pop("_index"): k for k, c in enumerate(found)}
        for (
            c
        ) in found:  # "meets" re-indexed to the kept list (the store turns the places into ids); dropped partners go
            if "meets" in c:
                c["meets"] = [[place[j] for j in side if j in place] for side in c["meets"]]
        if name not in known:
            s.store.add_candidates(s.job, args.block, name, found)
        arrays.update(
            {
                f"{name}_image": np.clip(np.rint(image), 0, 65535).astype(np.uint16),
                f"{name}_tube": np.clip(tube, 0, 65504).astype(np.float16),
                f"{name}_depth": np.clip(depth, 0, 65504).astype(np.float16),
                f"{name}_threshold": np.float64(threshold),
            }
        )
        report[name] = {
            "generator": "network" if name in network_channels(s.project) else "candidates",
            "candidates": len(found),
            "min_length_um": minimum,
            "faint": sum(bool(c.get("faint")) for c in found),
            "along_z": sum(c["along_z"] for c in found),
            "threshold": threshold,
            "stored": name not in known,
        } | ({"outside_nerve": outside} if s.project.regions is not None else {})
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.npz")
    np.savez_compressed(
        partial,
        channels=np.array(channels),
        origin=origin,
        spacing=spacing,
        shape=np.array(image.shape),
        version=np.int64(CACHE_VERSION),
        **arrays,
    )
    partial.replace(path)
    return {
        "block": args.block,
        "channels": report,
        "cache": path,
        "cache_mb": path.stat().st_size / 2**20,
        "grid": {"origin": origin, "spacing_um": PREPARE_SPACING_UM, "shape_zyx": list(image.shape)},
        "seconds": time.perf_counter() - started,
    }


def bright_runs(values: np.ndarray, offsets: np.ndarray) -> tuple[float, list[float], list[list[float]]]:
    """The depth of a click: the centre of the bright run along the ray, not its brightest sample.

    Level: median + 0.5 x (largest - median) of the samples. A run is a maximal stretch of samples at or above the
    level, its ends interpolated linearly to the level. The run taken has the largest integral of (value - level) over
    its samples times the step; on a tie, the one nearer the slab's mid-plane (offset 0).

    Args:
        values: (n,) smoothed samples along the ray (nan where there is no image).
        offsets: (n,) their offsets in um from the slab's mid-plane, increasing.

    Returns:
        (centre offset of the run taken, its [start, end] offsets, every run's [start, end] in ray order); the
        brightest sample's offset as both ends and the only run when the ray is flat.
    """
    filled = np.nan_to_num(values, nan=float(np.nanmin(values)))
    median, largest = float(np.median(filled)), float(filled.max())
    if largest <= median:
        best = float(offsets[int(np.argmax(filled))])
        return best, [best, best], [[best, best]]
    level = median + 0.5 * (largest - median)
    above = filled >= level
    step = float(offsets[1] - offsets[0]) if len(offsets) > 1 else 1.0
    runs, scores = [], []
    for run in np.split(np.arange(len(filled)), np.flatnonzero(np.diff(above.astype(int))) + 1):
        if not above[run[0]]:
            continue
        i, j = int(run[0]), int(run[-1])

        def edge(inside: int, outside: int) -> float:
            """Offset where the profile crosses the level between an inside and an outside sample.

            Args:
                inside: Index at or above the level.
                outside: Neighbouring index below it (or out of range).

            Returns:
                The interpolated offset (the inside sample's offset at the ray's end).
            """
            if not 0 <= outside < len(filled):
                return float(offsets[inside])
            share = (filled[inside] - level) / (filled[inside] - filled[outside])
            return float(offsets[inside] + share * (offsets[outside] - offsets[inside]))

        runs.append([edge(i, i - 1), edge(j, j + 1)])
        scores.append(float((filled[i : j + 1] - level).sum() * step))
    chosen = max(range(len(runs)), key=lambda k: (round(scores[k], 9), -abs(sum(runs[k]) / 2)))
    return sum(runs[chosen]) / 2, runs[chosen], runs


def ray_depth(project, channel: str, middle: np.ndarray, normal: np.ndarray, thickness: float) -> dict:
    """The point of a click in a slab view: the centre of the bright run (bright_runs) along the ray through the slab,
    on the channel smoothed by a Gaussian of one voxel, sampled every half of the smallest voxel.

    Args:
        project: The project (volume.Project).
        channel: Channel name.
        middle: The pixel's point on the slab's mid-plane (x, y, z) in um.
        normal: Unit normal of the view.
        thickness: Slab thickness in um.

    Returns:
        {"point", "value" (the counts there, unsmoothed), "runs" (number of bright runs on the ray), "run_um" (the
        run taken, [start, end] in um along the normal from the slab's mid-plane)} plus "note" when several runs lie
        on the ray; None when the ray lies outside the image.
    """
    from scipy import ndimage

    voxel = project.voxel_um
    count = max(2, math.ceil(thickness / (float(voxel.min()) / 2)) + 1)
    offsets = np.linspace(-thickness / 2, thickness / 2, count)
    ray = middle + offsets[:, None] * normal
    try:
        data, origin, spacing = project.read(channel, ray.min(axis=0) - 4 * voxel, ray.max(axis=0) + 4 * voxel)
    except ValueError:
        return None
    smooth = ndimage.gaussian_filter(data.astype(np.float32), 1.0, mode="nearest")
    inside = np.all((ray >= origin - spacing / 2) & (ray <= origin + spacing * (np.array(data.shape[::-1]) - 0.5)), 1)
    if not inside.any():
        return None
    index = ((ray - origin) / spacing)[:, ::-1].T
    values = np.where(inside, ndimage.map_coordinates(smooth, index, order=1, mode="nearest"), np.nan)
    centre, run, runs = bright_runs(values, offsets)
    point = middle + centre * normal
    out = {
        "point": point.tolist(),
        "value": float(project.sample(channel, point[None])[0]),
        "runs": len(runs),
        "run_um": [round(run[0], 1), round(run[1], 1)],
    }
    if len(runs) > 1:
        others = ", ".join(f"{a:+.0f} to {b:+.0f}" for a, b in runs if [a, b] != run)
        out["note"] = (
            f"{len(runs)} bright runs lie on this ray: the point is the middle of the strongest ({run[0]:+.0f} to "
            f"{run[1]:+.0f} um from the slab's middle); another structure lies at {others} um. Click in a thinner "
            "slab or a side view to take the other."
        )
    return out


def snap_point(data: dict, point: np.ndarray, label: str, radii: tuple[float, ...] = SNAP_RADII_UM) -> dict:
    """Snap a point to the middle of the nearest vessel body, trying the search radii in turn.

    Args:
        data: Cached arrays (Session.cache).
        point: (3,) point in um.
        label: How the point was given (for the refusal).
        radii: Search radii in um, tried in order.

    Returns:
        geometry.snap's result for the first radius that finds a ridge.

    Raises:
        ValueError: When no radius finds one: says how far the nearest vessel middle is and where (when one lies within
            NEAREST_BODY_UM in the cached arrays) and that a faint thin tube can be traced with --faint.
    """
    from vessel_trace import geometry

    for radius in radii:
        with contextlib.suppress(ValueError):
            return geometry.snap(data["image"], data["depth"], data["origin"], data["spacing"], point, radius)
    # say where the nearest vessel MIDDLE is (what snap looks for), not merely the nearest body voxel: the edge of
    # a wide body can lie within the last radius while its middle lies beyond it
    try:
        hit = geometry.snap(data["image"], data["depth"], data["origin"], data["spacing"], point, NEAREST_BODY_UM)
        where = f"the nearest vessel middle is {hit['moved_um']:.0f} um away at {np.round(hit['point']).tolist()}"
    except ValueError:
        low = np.maximum(np.floor((point - NEAREST_BODY_UM - data["origin"]) / data["spacing"]).astype(int), 0)
        high = np.ceil((point + NEAREST_BODY_UM - data["origin"]) / data["spacing"]).astype(int) + 1
        inside = np.argwhere(data["depth"][low[2] : high[2], low[1] : high[1], low[0] : high[0]] > 0)
        where = f"no vessel middle lies within {NEAREST_BODY_UM:g} um in the cached arrays"
        if len(inside):
            bodies = data["origin"] + (inside[:, ::-1] + low) * data["spacing"]
            distance = np.linalg.norm(bodies - point, axis=1)
            nearest = bodies[int(np.argmin(distance))]
            where += (
                f"; a speck of vessel body too small to have a middle is {distance.min():.0f} um away at "
                f"{np.round(nearest).tolist()}"
            )
    raise ValueError(
        f"{label}: no vessel middle within {radii[-1]:g} um ({where}); give a point on the vessel, or, for a faint "
        "thin tube without a vessel body, trace with --faint"
    )


def traced_line(
    data: dict,
    waypoints: np.ndarray,
    labels: list[str],
    snap: bool = True,
    spots: list[tuple[np.ndarray, np.ndarray] | None] | None = None,
    faint: bool = False,
) -> tuple[dict, list[float], list[str]]:
    """The centre line a worker's `trace` makes: each waypoint snapped to the middle of the vessel body (unless snap
    is False; search radii SNAP_RADII_UM in turn), then geometry.path through them on the cached arrays. In faint
    mode geometry.path follows the tube response itself (no body threshold) and moves each waypoint to the local
    ridge on its own.

    Args:
        data: Cached arrays (Session.cache).
        waypoints: (k, 3) points in um.
        labels: How each waypoint was given (for messages).
        snap: Snap the waypoints first.
        spots: Per waypoint given as a view pixel, (the brightest voxel under the pixel, the view's normal): the move
            is then measured from that voxel, which is what the eye saw, so a jump in depth is reported.
        faint: Trace a faint tube along the tube response (geometry.path with tube=), without snapping here.

    Returns:
        (geometry.path result, how far each waypoint moved in um (empty without snapping), warnings for waypoints
        moved more than MOVED_WARN_UM).

    Raises:
        ValueError: If a waypoint finds no vessel middle (see snap_point) or the path cannot be traced.
    """
    from vessel_trace import geometry

    given = np.asarray(waypoints, float)
    if faint:
        try:
            line = geometry.path(
                data["image"], data["depth"], data["origin"], data["spacing"], given, tube=data["tube"]
            )
        except ValueError as error:  # geometry counts waypoints from 0; the worker counts them from 1 and by name
            raise ValueError(
                re.sub(r"^waypoint (\d+) ", lambda m: f"waypoint {int(m[1]) + 1} ({labels[int(m[1])]}) ", str(error))
                + "; give a point on the faint tube, or trace without --faint"
            ) from None
        used = np.asarray(line["waypoints_used"], float)
    else:
        used = given
        if snap:
            used = np.array(
                [snap_point(data, p, f"waypoint {k + 1} ({labels[k]})")["point"] for k, p in enumerate(given)]
            )
        line = geometry.path(data["image"], data["depth"], data["origin"], data["spacing"], used)
    moved, notes = [], []
    if snap or faint:
        for k, (label, point, final) in enumerate(zip(labels, given, used, strict=True)):
            origin, normal = spots[k] if spots and spots[k] is not None else (point, None)
            shift = final - origin
            moved.append(float(np.linalg.norm(shift)))
            depth = abs(float(shift @ normal)) if normal is not None else 0.0
            if depth > MOVED_WARN_UM:
                notes.append(
                    f"waypoint {k + 1} ({label}) lies {depth:.0f} um {'deeper' if shift @ normal > 0 else 'higher'} "
                    "than the brightest spot under that pixel; use a thinner slab or check the evidence"
                )
            elif moved[-1] > MOVED_WARN_UM:
                notes.append(
                    f"waypoint {k + 1} ({label}) was moved {moved[-1]:.0f} um to the middle of the nearest vessel; "
                    "check in the evidence that this is the tube you meant"
                )
    return line, moved, notes


def nerve_distance(project, points: np.ndarray) -> np.ndarray | None:
    """Distance in um from each point to the nearest labelled voxel of the regions grid (label 1, 2 or 3: sheath, gap
    or core), between voxel centres; 0 inside a labelled voxel.

    Args:
        project: The project (volume.Project).
        points: (n, 3) points in um.

    Returns:
        (n,) distances (inf where no labelled voxel lies within NERVE_MARGIN_UM plus two voxels), or None without a
        regions file.
    """
    from scipy import ndimage

    regions = project.regions
    if regions is None:
        return None
    points = np.asarray(points, float).reshape(-1, 3)
    if not len(points):
        return np.zeros(0)
    size, origin, grid = regions["voxel_size"], regions["origin"], regions["labels"]
    pad = np.ceil(NERVE_MARGIN_UM / size).astype(int) + 2
    voxel = np.floor((points - origin) / size).astype(int)
    low = np.maximum(voxel.min(axis=0) - pad, 0)
    high = np.minimum(voxel.max(axis=0) + pad + 1, grid.shape)
    out = np.full(len(points), np.inf)
    if np.any(high <= low):
        return out
    labelled = grid[low[0] : high[0], low[1] : high[1], low[2] : high[2]] > 0
    if not labelled.any():
        return out
    distance = ndimage.distance_transform_edt(~labelled, sampling=size)
    local = voxel - low
    inside = np.all((local >= 0) & (local < labelled.shape), axis=1)
    out[inside] = distance[local[inside, 0], local[inside, 1], local[inside, 2]]
    return out


def cut_at_face(s: Session, data: dict, line: dict) -> tuple[dict, list[tuple[int, list[float], str]]]:
    """Keep the part of a traced path inside its block's work box (with WORK_SLACK_UM) and, with a regions file,
    within NERVE_MARGIN_UM of the nerve: the longest run of consecutive points inside both, measured again with
    geometry.measure_line on the body the path itself used (its "body_depth": for a faint path the faint tube's own
    body) when anything was cut.

    Args:
        s: The session.
        data: Cached arrays of the block (Session.cache).
        line: geometry.path result.

    Returns:
        (the kept line in the form of geometry.path, [(end 0 or 1, cut point, "leaves_block" or "leaves_nerve")] for
        each end that was cut: leaves_nerve when the first point dropped beyond that end lies outside the nerve
        margin).

    Raises:
        ValueError: If the path lies wholly outside the nerve margin, if less than MIN_INSIDE_UM of it lies inside,
            or the kept part has no measurable radius.
    """
    from vessel_trace import geometry

    low, high = s.block(data["block"])["work"]
    points = np.asarray(line["points"], float)
    distance = nerve_distance(s.project, points)
    in_nerve = np.ones(len(points), bool) if distance is None else distance <= NERVE_MARGIN_UM
    if not in_nerve.any():
        raise ValueError(
            f"the line lies outside the nerve: every point is more than {NERVE_MARGIN_UM:g} um from the labelled "
            "sheath, gap and core; it is no vessel of the nerve"
        )
    in_box = np.all((points >= low - WORK_SLACK_UM) & (points <= high + WORK_SLACK_UM), axis=1)
    inside = in_box & in_nerve
    if inside.all():
        return line, []
    best, start = (0, 0), None  # the longest run of consecutive points inside: [first, last + 1)
    for k, flag in enumerate([*inside, False]):
        if flag and start is None:
            start = k
        elif not flag and start is not None:
            best, start = max(best, (start, k), key=lambda run: run[1] - run[0]), None
    kept = points[best[0] : best[1]]
    length = float(np.linalg.norm(np.diff(kept, axis=0), axis=1).sum()) if len(kept) > 1 else 0.0
    if length < MIN_INSIDE_UM:
        if (in_box & ~in_nerve).sum() >= (in_nerve & ~in_box).sum():
            raise ValueError(
                f"only {length:.0f} um of the line lies within {NERVE_MARGIN_UM:g} um of the nerve: it runs outside "
                "the nerve"
            )
        raise ValueError(
            f"the tube lies outside block {data['block']} (only {length:.0f} um of the path inside its work box): it "
            "belongs to the neighbouring block"
        )
    beyond = {0: best[0] - 1, 1: best[1]}  # the first point dropped beyond each end
    cut = [
        (side, kept[-side].tolist(), "leaves_nerve" if not in_nerve[beyond[side]] else "leaves_block")
        for side, end in ((0, best[0] > 0), (1, best[1] < len(points)))
        if end
    ]
    try:
        depth = line.get("body_depth", data["depth"])  # the body the path used: in faint mode the faint tube's own
        measured = geometry.measure_line(data["image"], depth, data["origin"], data["spacing"], kept)
    except ValueError as error:
        raise ValueError(
            f"the part of the path inside block {data['block']} has no measurable tube ({error})"
        ) from None
    return {"points": kept} | measured, cut


def cut_notes(cut: list[tuple[int, list[float], str]], segment: str | None, block: str) -> dict:
    """The answer's notes for the ends cut_at_face cut.

    Args:
        cut: cut_at_face's list of (end, point, reason).
        segment: Segment id (None for a dry run).
        block: Block id.

    Returns:
        {"cut_at_block_face": [...]} and/or {"cut_at_nerve": [...]}, each {"end", "point", "note"}; empty without cuts.
    """
    name, out = segment or "the segment", {}
    for side, point, reason in cut:
        if reason == "leaves_nerve":
            note = (
                f"the line was cut where it leaves the nerve (more than {NERVE_MARGIN_UM:g} um from the labelled "
                f"tissue) at {np.round(point).tolist()}; close that end with `end {name}:{side} --state closed "
                "--reason leaves_nerve`"
            )
            key = "cut_at_nerve"
        else:
            note = (
                f"the path was cut where it leaves block {block} at {np.round(point).tolist()}; mark that end with "
                f"`end {name}:{side} --state leaves_block`"
            )
            key = "cut_at_block_face"
        out.setdefault(key, []).append({"end": f"{name}:{side}", "point": point, "note": note})
    return out


def radius_summary(radius: np.ndarray) -> dict:
    """Median, smallest and largest radius of a line.

    Args:
        radius: (n,) radius in um per point.

    Returns:
        {"median", "min", "max"} in um.
    """
    radius = np.asarray(radius, float)
    return {"median": float(np.median(radius)), "min": float(radius.min()), "max": float(radius.max())}


def trace(args: argparse.Namespace, s: Session) -> dict:
    """`trace POINT POINT ... --channel NAME [--dry-run [--points]] [--no-snap]`: every waypoint snapped to the middle
    of the vessel body (unless --no-snap), the path along the body, measures, warnings and the evidence PNG.

    Args:
        args: Parsed arguments (points, channel, dry_run, points_out, no_snap).
        s: The session.

    Returns:
        {"segment" (None for a dry run), "stored", "measures", "warnings", "waypoints_snapped_um" (how far each
        waypoint moved), "ends", "n_points", "radius_um" {"median", "min", "max"}}; with --dry-run --points also
        "points" and "radius_per_point".
    """
    if len(args.points) < 2:
        raise ValueError("trace needs at least two points (start and end, waypoints between)")
    if args.points_out and not args.dry_run:
        raise ValueError("--points goes with --dry-run only")
    s.project.channel(args.channel)
    given = np.array([s.resolve(p, args.channel) for p in args.points])
    data = s.cache_for(args.channel, given)
    given = np.array(
        [
            s.resolve(p, args.channel, data) if p.strip().startswith("v") else g
            for p, g in zip(args.points, given, strict=True)
        ]
    )
    try:
        spots = [s.spots.get(ref.strip()) for ref in args.points]
        if args.faint and args.no_snap:
            raise ValueError("--faint moves each waypoint to the tube's ridge itself; leave out --no-snap")
        line, moved, notes = traced_line(data, given, args.points, not args.no_snap, spots, faint=args.faint)
    except ValueError as error:
        channels = {c["id"]: c["channel"] for c in s.store.candidates()}
        other = [
            f"{ref.split(':')[0]} is a candidate of channel {channels[ref.split(':')[0]]}; you are tracing in {args.channel}"
            for ref in args.points
            if channels.get(ref.strip().split(":")[0], args.channel) != args.channel
        ]
        faint = {c["id"] for c in s.store.candidates() if c.get("faint")}
        if not args.faint and "no vessel middle" in str(error):
            other += [
                f"{ref.split(':')[0]} is a faint candidate: trace it with --faint, which follows faint thin tubes"
                for ref in args.points
                if ref.strip().split(":")[0] in faint
            ]
        raise ValueError("; ".join([str(error), *dict.fromkeys(other)])) from None
    line, cut = cut_at_face(s, data, line)
    measures = measure(s.project, line) | overlap(s, line["points"], line["radius_um"]) | {"faint": args.faint}
    segment = None
    if args.dry_run:
        used = [int(p.stem[3:].split("_")[0]) for p in (s.folder / "views" / s.job).glob("dry*_evidence.png")]
        out = s.picture(f"dry{max(used, default=0) + 1}_evidence.png")
    else:
        with segment_lock(s):  # a control being planted reserves its id under the same lock
            segment = s.store.add_segment(
                s.job, data["block"], args.channel, line["points"], line["radius_um"], measures
            )
        out = s.picture(f"{segment}_evidence.png")
    title = f"{segment or 'dry run'} evidence | {args.channel} | length {line['length_um']:.0f} um"
    evidence(
        s.project,
        args.channel,
        line["points"],
        line["radius_um"],
        line["weakest"]["index"],
        out,
        title,
        block_window(s, data["block"], args.channel),
    )
    s.images.append(out)
    if s.role == "verifier":  # the verifier judges from its own pictures first: no numbers, no warnings
        return {"segment": None, "stored": False, "dry_run": out.stem.removesuffix("_evidence")}
    result = {
        "segment": segment,
        "stored": not args.dry_run,
        "measures": measures,
        "warnings": notes + alerts(measures, s.under_rework(measures.get("overlap_with"))),
    }
    if moved:
        result["waypoints_snapped_um"] = moved
    result |= cut_notes(cut, segment, data["block"])
    result |= {
        "ends": [line["points"][0], line["points"][-1]],
        "n_points": len(line["points"]),
        "radius_um": radius_summary(line["radius_um"]),
    }
    if args.points_out:
        result |= {"points": line["points"], "radius_per_point": line["radius_um"]}
    if segment:
        result["next"] = f"look at the evidence, then `accept {segment} ...` or `reject {segment} --note ...`"
    return result


def view_traces(s: Session, centre: np.ndarray, reach: float) -> list[dict]:
    """The segments a view draws: for a verifier the accepted ones of chains that count (no fragment), all drawn
    alike; for the others all but the rejected ones, with their status.

    Args:
        s: The session.
        centre: (3,) view centre in um.
        reach: Half edge in um of the cube around the centre that holds every segment the view can show.

    Returns:
        Traces {"id", "points", "status"} for views.render.
    """
    traces = []
    for t in s.store.segments(box=(centre - reach, centre + reach)):
        if s.role == "verifier" and t["status"] == "accepted" and t["counts"]:
            traces.append({"id": t["id"], "points": t["points"], "status": "accepted"})
        elif s.role != "verifier" and t["status"] != "rejected":
            traces.append({"id": t["id"], "points": t["points"], "status": t["status"]})
    return sorted(traces, key=lambda t: id_number(t["id"]))  # never in creation order: a late id could be a control


def adopt(args: argparse.Namespace, s: Session) -> dict:
    """`adopt CANDIDATE [CANDIDATE ...]` (up to ADOPT_MAX): one pending segment per candidate from the candidate's own
    centre line, cut at the block face and the nerve margin, measured and warned about like a trace of its channel
    (a faint or network candidate on the faint tube's own body, as `trace --faint`), each with its evidence picture
    sN_evidence.png; the picture shown holds each of them under a heading (stack_pictures).

    Args:
        args: Parsed arguments (candidates).
        s: The session.

    Returns:
        {"view" (the picture), "segments": [{"candidate", "segment", "line" (length, radius and body share in words),
        "warnings" (when any)} plus cut notes, or {"candidate", "segment": None, "refused": why} for a line that cannot
        be measured or lies outside the nerve (the others are adopted all the same)], "next"}; with --full each row
        holds "measures", "ends", "n_points" and "radius_um" in place of "line".

    Raises:
        ValueError: If a candidate is unknown, not pending or has no line (nothing is adopted then), or no candidate
            could be adopted.
    """
    from vessel_trace import geometry

    held = s.held()
    if len(args.candidates) > ADOPT_MAX:
        raise ValueError(f"adopt takes at most {ADOPT_MAX} candidates at a time; split them into several calls")
    own = {c["id"]: c for c in s.store.candidates(held["id"])}
    for cid in distinct(args.candidates, "candidates"):  # before anything is stored
        c = own.get(cid)
        if c is None:
            raise ValueError(f"{cid} is no candidate of block {held['id']}; `candidates` lists them")
        if c["disposition"] != "pending":
            raise ValueError(
                f"{cid} is {c['disposition']}; only a pending candidate is adopted (trace the tube by hand when its "
                "line is wrong)"
            )
        if not c.get("line"):
            raise ValueError(
                f"{cid} has no centre line of its own (its block was prepared before candidates kept them); trace it "
                f"with `trace {cid}:0 {cid}:1 --channel {c['channel']}`"
            )
    rows, pictures = [], []
    for cid in args.candidates:
        c = own[cid]
        data = s.cache(held["id"], c["channel"])
        # resampled at the step of a trace (geometry.path's), so that an adopted line has the point spacing of a traced
        # one and of a control: the spacing (its dots in the pictures, its length over n_points) tells nothing
        given = np.asarray(c["line"], float)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(given, axis=0), axis=1))])
        at = np.linspace(0.0, arc[-1], max(2, round(arc[-1] / TRACE_STEP_UM) + 1))
        points = np.stack([np.interp(at, arc, given[:, a]) for a in range(3)], axis=1)
        faint = bool(c.get("faint") or c.get("network"))
        depth = (
            geometry.faint_body_along(data["tube"], data["origin"], data["spacing"], points) if faint else data["depth"]
        )
        try:
            line = {"points": points, "body_depth": depth} | geometry.measure_line(
                data["image"], depth, data["origin"], data["spacing"], points
            )
            line, cut = cut_at_face(s, data, line)
        except ValueError as error:  # this one only: the others are adopted all the same
            rows.append(
                {"candidate": cid, "segment": None, "refused": f"{error}; trace the tube by hand or dismiss {cid}"}
            )
            continue
        measures = measure(s.project, line) | overlap(s, line["points"], line["radius_um"]) | {"faint": faint}
        with segment_lock(s):
            segment = s.store.add_segment(
                s.job, held["id"], c["channel"], line["points"], line["radius_um"], measures, candidate=cid
            )
        out = s.picture(f"{segment}_evidence.png")
        title = f"{segment} evidence | {c['channel']} | length {line['length_um']:.0f} um"
        evidence(
            s.project,
            c["channel"],
            line["points"],
            line["radius_um"],
            line["weakest"]["index"],
            out,
            title,
            block_window(s, held["id"], c["channel"]),
        )
        pictures.append((out, f"{cid} adopted as {segment}"))
        record = s.folder / "views" / s.job / ".adopted.json"  # when: the thin views of item 107 must come after it
        adopted = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
        record.write_text(json.dumps(adopted | {segment: time.time()}), encoding="utf-8")
        rows.append(
            {
                "candidate": cid,
                "segment": segment,
                "measures": measures,
                "warnings": alerts(measures, s.under_rework(measures.get("overlap_with")))
                + low_contrast([c])
                + wide([c]),
                "width_um": c.get("width_um"),
                "ends": [line["points"][0], line["points"][-1]],
                "n_points": len(line["points"]),
                "radius_um": radius_summary(line["radius_um"]),
            }
            | cut_notes(cut, segment, held["id"])
        )
    if not pictures:
        raise ValueError("; ".join(f"{r['candidate']}: {r['refused']}" for r in rows))
    view = s.picture("")
    stack_pictures(pictures, view)
    s.images.append(view)
    if not args.full:  # one line per segment: what the worker decides on; every number with --full
        rows = [
            {k: v for k, v in r.items() if k in ("candidate", "segment", "refused")}
            | {k: [cut["note"] for cut in v] for k, v in r.items() if k.startswith("cut_at")}  # the note names the end
            | (
                {
                    "line": f"{r['measures']['length_um']:.0f} um long, radius {r['radius_um']['median']:.1f} um "
                    f"({r['radius_um']['min']:.1f} to {r['radius_um']['max']:.1f}), "
                    f"{r['measures']['in_body_share']:.0%} in the vessel body"
                    + (", faint" if r["measures"].get("faint") else "")
                    + (f", in a bright structure {r['width_um']:.0f} um wide" if r.get("width_um") is not None else "")
                }
                if r.get("segment")
                else {}
            )
            | ({"warnings": r["warnings"]} if r.get("warnings") else {})
            for r in rows
        ]
    ids = " ".join(r["segment"] for r in rows if r["segment"])
    return {
        "view": view.stem,
        "segments": rows,
        "next": f"look at the evidence ({view.stem}: one panel per candidate, headed with its segment), then `accept` "
        f"or `reject` each of {ids}; when there is no tube at all, `reject sK --note WHY --dismiss` also dismisses "
        "the candidate",
    }


def adopted_joins(s: Session, segment: str, candidate: dict | None) -> dict:
    """Join at the branch points of an accepted adopted segment, both ways ("meets" is one-way where an end meets the
    middle of another piece, and the partner may be accepted before or after): each uncut end of this segment whose
    candidate meets an accepted candidate there is joined to that one's segment; and each open, uncut end of an
    accepted adopted segment whose candidate meets THIS candidate there is joined to this segment (Store.set_end
    joined; the store joins the partner's end back where it does that). Only open ends are joined: an end the worker
    set (also before a re-accept) keeps its state. An end cut at the block face or the nerve margin, or without such a
    partner, stays open; one join per end; never to the segment itself (a piece that meets itself, a loop).

    Args:
        s: The session.
        segment: The accepted segment's id.
        candidate: The candidate it was adopted from (Store.candidates dict), with "line" and "meets".

    Returns:
        {"joined": [{"end", "other", "distance_um"[, "also_joined"]}], "join_refused": [{"end", "other", "reason"}]},
        each key only when not empty; "end" is the end that was set (this segment's or the partner's).
    """
    if not candidate:
        return {}
    partners = {c["id"]: c for c in s.store.candidates()}
    lines = {t["id"]: t for t in s.store.segments(status="accepted")}
    joined, refused = [], []

    def uncut(seg: str, given: dict, side: int) -> bool:
        """Whether an end of an adopted segment is still its candidate's end (not cut at a face or the margin).

        Args:
            seg: Segment id.
            given: The candidate it was adopted from.
            side: 0 or 1.

        Returns:
            True when uncut.
        """
        return bool(given.get("line")) and np.linalg.norm(lines[seg]["points"][-side] - given["line"][-side]) <= 1.0

    def join(end: str, other: str) -> bool:
        """Join an end to a segment, noting the outcome in joined or refused.

        Args:
            end: End id "sN:K".
            other: Segment id.

        Returns:
            True when joined.
        """
        try:
            check_gap(s, next(e for e in s.store.ends() if e["id"] == end), other)
            out = s.store.set_end(s.job, end, "joined", "", other)
        except ValueError as error:
            refused.append({"end": end, "other": other, "reason": str(error)})
            return False
        joined.append(
            {"end": end, "other": other, "distance_um": out.get("distance_um")}
            | ({"also_joined": out["also_joined"]} if out.get("also_joined") else {})
        )
        return True

    state = {e["id"]: e["state"] for e in s.store.ends() if e["segment"] == segment}
    for side in (0, 1):  # this segment's open ends (a re-accept leaves the worker's own end states), to partners
        if (
            not candidate.get("meets")
            or not uncut(segment, candidate, side)
            or state.get(f"{segment}:{side}") != "open"
        ):
            continue
        others = [
            partners[p]["segment"]
            for p in candidate["meets"][side]
            if p in partners and partners[p]["disposition"] == "accepted" and partners[p].get("segment") in lines
        ]
        for other in dict.fromkeys(o for o in others if o != segment):
            if join(f"{segment}:{side}", other):
                break
    state = {e["id"]: e["state"] for e in s.store.ends()}  # after the joins above (the store may join back)
    for c in partners.values():  # the open ends of earlier adopted segments whose candidates meet this one
        seg = c.get("segment")
        if (
            c["disposition"] != "accepted"
            or seg not in lines
            or seg == segment
            or lines[seg].get("candidate") != c["id"]
        ):
            continue
        for side, names in enumerate(c.get("meets") or []):
            end = f"{seg}:{side}"
            if candidate["id"] in names and state.get(end) == "open" and uncut(seg, c, side):
                join(end, segment)
    # ends that continue each other (chain rule): an open, uncut end of this segment and an open end of another
    # accepted segment within CHAIN_JOIN_UM whose outward directions are opposed (cosine at most CONTINUE_COS) and
    # that lie ahead of each other; both ends are joined, end to end
    state = {e["id"]: e for e in s.store.ends()}
    for side in (0, 1):
        mine = f"{segment}:{side}"
        if state[mine]["state"] != "open" or not uncut(segment, candidate, side):
            continue
        point, ahead = outward(lines[segment]["points"], side)
        best = None
        for e in state.values():
            if e["state"] != "open" or e["segment"] == segment or e["segment"] not in lines:
                continue
            given = partners.get(lines[e["segment"]].get("candidate") or "")
            if given is not None and not uncut(e["segment"], given, e["side"]):
                continue  # an adopted end cut at the block face or the nerve margin goes on elsewhere
            there, back = outward(lines[e["segment"]]["points"], e["side"])
            gap = float(np.linalg.norm(there - point))
            if continues(point, ahead, there, back) and (best is None or gap < best[0]):
                best = (gap, e)
        if best is not None and join(mine, best[1]["segment"]):
            back_end = next(e for e in s.store.ends() if e["id"] == best[1]["id"])
            if back_end["state"] == "open":  # the store joins it back only within 5 um of this end
                join(best[1]["id"], segment)
    return ({"joined": joined} if joined else {}) | ({"join_refused": refused} if refused else {})


def stack_pictures(pictures: list[tuple[Path, str]], out: Path) -> None:
    """One picture of several evidence pictures, each under its own heading at ADOPT_ROW_WIDTH px: one column for one
    or two (a picture about as tall as two is still read at a fair scale), two columns for three or four (one column of
    four would be over 4000 px tall and shrink every label out of reach), filled row by row.

    Args:
        pictures: (PNG path, heading) per candidate.
        out: Output PNG path.

    Returns:
        None.
    """
    from PIL import Image, ImageDraw, ImageFont

    from vessel_trace import views

    font, heading, gap = ImageFont.load_default(size=16), 26, 12
    cells = []
    for path, text in pictures:
        with Image.open(path) as picture:
            scale = ADOPT_ROW_WIDTH / picture.width
            cells.append((picture.convert("RGB").resize((ADOPT_ROW_WIDTH, round(picture.height * scale))), text))
    columns = 1 if len(cells) <= 2 else 2
    rows = [cells[k : k + columns] for k in range(0, len(cells), columns)]
    heights = [max(p.height for p, _ in row) + heading + gap for row in rows]
    width = columns * ADOPT_ROW_WIDTH + (columns - 1) * gap
    canvas = Image.new("RGB", (width, sum(heights)), views.BACKGROUND)
    draw, top = ImageDraw.Draw(canvas), 0
    for row, height in zip(rows, heights, strict=True):
        for k, (picture, text) in enumerate(row):
            left = k * (ADOPT_ROW_WIDTH + gap)
            draw.text((left + 6, top + 4), text, fill=(255, 200, 80), font=font)
            canvas.paste(picture, (left, top + heading))
        top += height
    canvas.save(out)


def look(args: argparse.Namespace, s: Session) -> dict:
    """`look CANDIDATE [CANDIDATE ...]`: up to LOOK_MAX candidates in one picture, one row each: from above (normal z)
    and from the side (normal y or x, whichever is farther from the candidate's axis), as wide as LOOK_FIELD_UM says,
    slab from above the candidate's z extent plus 20 um (LOOK_SLAB_UM to LOOK_SLAB_MAX_UM), from the side
    LOOK_SLAB_UM, one grey window for all rows from the first candidate's block cache, centred on the candidate's point, sma and endomucin together when both are prepared, the candidate
    marked, traces drawn; both panels of a row at the same scale, each with its own ticks and a caption.

    The picture is one view: its sidecar holds every panel's sidecar placed in the picture's pixels, so `vN:PX,PY`
    and `click` work on any panel.

    Args:
        args: Parsed arguments (candidates).
        s: The session.

    Returns:
        {"view", "shows", "candidates": [{"id", "channel", "length_um", "along_z", "z_angle_deg", "row"}]}.
    """
    from PIL import Image, ImageDraw, ImageFont

    from vessel_trace import views

    if len(args.candidates) > LOOK_MAX:
        raise ValueError(f"look takes at most {LOOK_MAX} candidates at a time; split them into several calls")
    distinct(args.candidates, "candidates")
    known = {c["id"]: c for c in s.screened(s.store.candidates())}
    unknown = [c for c in args.candidates if c not in known]
    if unknown:
        raise ValueError(f"no candidate {', '.join(unknown)}; `candidates` lists them")
    out = s.picture("")
    rows, listed = [], []
    aboves = {}  # from above, the slab holds the candidate's whole climb through z: a slanting thin tube stays one line
    for cid in args.candidates:
        reach = np.array([*known[cid].get("ends", []), known[cid]["point"]], float)
        aboves[cid] = round(float(np.clip(np.ptp(reach[:, 2]) + 20.0, LOOK_SLAB_UM, LOOK_SLAB_MAX_UM)) / 5) * 5
    # one grey window for the whole picture, so that the rows compare (a faint row stays faint instead of being
    # stretched into structure): from maximum projections along z, over the thickest slab of the picture, of the cached
    # image of the first candidate's block, the projections the views show
    window_block = known[args.candidates[0]]["block"]
    windows = {}
    cache = s.folder / "cache" / f"{window_block}.npz"
    if cache.is_file():
        with np.load(cache) as data:
            step = max(1, round(max(aboves.values()) / float(data["spacing"][2])))
            for name in (str(n) for n in data["channels"]):
                volume = data[f"{name}_image"]
                projected = np.maximum.reduceat(volume, np.arange(0, volume.shape[0], step), axis=0).astype(np.float32)
                low, high = np.percentile(projected, LOOK_WINDOW_PERCENTILES)
                windows[name] = [float(low), float(max(high, low + 1.0))]
    for row, cid in enumerate(args.candidates):
        c = known[cid]
        centre = np.asarray(c["point"], float)
        cache = s.folder / "cache" / f"{c['block']}.npz"
        prepared = []
        if cache.is_file():
            with np.load(cache) as data:
                prepared = [str(name) for name in data["channels"]]
        channels = [name for name in ("sma", "endomucin") if name in prepared] or [c["channel"]]
        axis = np.abs(np.asarray(c.get("axis", (1.0, 0.0, 0.0)), float))
        side = "y" if axis[1] <= axis[0] else "x"  # the side view looks along the axis least aligned with the tube
        mark = {"label": cid, "point": c["point"]} | ({"color": CANDIDATE_RED} if c.get("along_z") else {})
        reach = np.array([*c.get("ends", []), c["point"]], float)
        field = float(np.clip(LOOK_FIELD_UM[1] * np.ptp(reach, axis=0).max(), LOOK_FIELD_UM[0], LOOK_FIELD_UM[2]))
        field = round(field / 10) * 10  # a round width reads better in the caption
        above = aboves[cid]
        traces = view_traces(s, centre, field + above)
        panels = []
        across = "x" if side == "y" else "y"
        for normal, slab, caption in (
            ("z", above, f"{cid} from above, {field:.0f} um, slab {above:.0f} um: x right, y down"),
            (
                side,
                LOOK_SLAB_UM,
                f"{cid} from the side, {field:.0f} um, slab {LOOK_SLAB_UM:.0f} um: {across} right, z down",
            ),
        ):
            spec = {
                "centre": centre.tolist(), "normal": normal, "width_um": field, "height_um": field,
                "thickness_um": slab, "channels": channels, "size_px": LOOK_PANEL_PX, "marks": [mark],
                "traces": bool(traces),
            } | ({"window": {name: windows[name] for name in channels if name in windows}} if windows else {})  # fmt: skip
            temporary = out.with_name(f".{out.stem}_{row}_{normal}.png")
            try:
                sidecar = views.render(s.project, spec, temporary, traces)
                with Image.open(temporary) as picture:  # without views' own caption line (too long for a panel)
                    caption_h = views.CAPTION_H + (len(sidecar.get("caption_lines", [""])) - 1) * views.CAPTION_LINE_H
                    panel = picture.convert("RGB").crop((0, caption_h, picture.width, picture.height))
                for tile in sidecar["tiles"]:
                    tile["top"] -= caption_h
                for m in sidecar["marks"]:
                    if m.get("pixel"):
                        m["pixel"][1] -= caption_h
                panels.append((panel, sidecar, caption))
            finally:
                temporary.unlink(missing_ok=True)
                temporary.with_suffix(".json").unlink(missing_ok=True)
        rows.append(panels)
        listed.append(
            {key: c.get(key) for key in ("id", "channel", "length_um", "along_z", "z_angle_deg")}
            | {"row": row + 1, "field_um": field, "slab_above_um": above, "windows": panels[0][1]["windows"]}
        )
    font = ImageFont.load_default(size=15)
    gap, caption_h, title_h = 12, 22, 28
    width = gap + max(sum(p.width + gap for p, _, _ in row) for row in rows)
    height = title_h + sum(caption_h + max(p.height for p, _, _ in row) + gap for row in rows)
    canvas = Image.new("RGB", (width, height), views.BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    window_text = ", ".join(f"{k} {lo:.0f}-{hi:.0f}" for k, (lo, hi) in windows.items()) or "per row"
    draw.text((gap, 6), f"{out.stem}: from above (left) and from the side (right); one window for all rows from block "
              f"{window_block}: {window_text}", fill=(235, 235, 235), font=font)  # fmt: skip
    placed, top = [], title_h
    for row in rows:
        left = gap
        for picture, sidecar, caption in row:
            draw.text((left, top + 3), caption, fill=(235, 235, 235), font=font)
            canvas.paste(picture, (left, top + caption_h))
            for tile in sidecar["tiles"]:  # the panel's pixels within the whole picture
                tile["left"] += left
                tile["top"] += top + caption_h
            for m in sidecar["marks"]:
                if m.get("pixel"):
                    m["pixel"] = [m["pixel"][0] + left, m["pixel"][1] + top + caption_h]
            placed.append(sidecar | {"caption": caption, "png": str(out)})
            left += picture.width + gap
        top += caption_h + max(p.height for p, _, _ in row) + gap
    canvas.save(out)
    out.with_suffix(".json").write_text(json.dumps({"png": str(out), "panels": placed}, indent=1), encoding="utf-8")
    s.images.append(out)
    return {
        "view": out.stem,
        "shows": f"one row per candidate: left from above (normal z, slab the candidate's z extent plus 20 um, 40 to "
        f"150 um), right from the side (slab {LOOK_SLAB_UM:.0f} um); each row 200 to 500 um wide (1.4 times the "
        f"candidate, see field_um), centred on the candidate (marked); one grey window for all rows from block "
        f"{window_block}'s cached image, so brightness compares between rows; pixels of either panel work as "
        f"{out.stem}:PX,PY",
        "captions": [caption for row in rows for _, _, caption in row],
        "candidates": listed,
    }


def view(args: argparse.Namespace, s: Session) -> dict:
    """`view`: render a view with marks and traces.

    Marks: the block's open ends and its pending candidates (verifier and orchestrator: all not accepted). --marks auto
    (default) draws at most AUTO_MARKS of those in the field: open ends first, then candidates that are not along_z,
    longest first, then along_z ones, and says which were left out; all, candidates, ends, none, or a comma list of
    labels or point references. Traces: verifier accepted segments only, drawn alike; others all but rejected.

    Args:
        args: Parsed view options.
        s: The session.

    Returns:
        {"view", "block", "shows" (a sentence), "centre", "normal", "size_um", "slab", "pixel_um", "channels",
        "windows", "marks" (drawn: label and pixel), "marks_outside_slab",
        "marks_not_drawn" (a sentence, when auto left candidates out), "traces"}.
    """
    from vessel_trace import views

    given = args.channels or s.project.channels[0]["name"]
    channels = [c.strip() for c in re.split(r"[,/;+ ]", given) if c.strip()]  # a comma; "/" and the like read so too
    held = s.held(required=False)
    if args.centre:
        centre = np.asarray(as_shown(s, s.resolve(args.centre, channels[0])))  # a verifier's view moves by up to 2.5 um
        block = s.block(args.block) if args.block else held or s.block_at(centre)
    elif args.block:
        block = s.block(args.block)
        centre = (np.asarray(block["low"]) + np.asarray(block["high"])) / 2
    else:
        raise ValueError("give --centre POINT or --block B")
    work = (block["work"][1] - block["work"][0]) if block and not args.centre else None
    width = args.width or (float(work[0]) if work is not None else 300.0)
    height = args.height or (float(work[1]) if work is not None else width)
    normal = args.normal
    if normal not in ("x", "y", "z"):
        try:
            normal = [float(v) for v in args.normal.split(",")]
        except ValueError:
            normal = []
        if len(normal) != 3 or not all(math.isfinite(v) for v in normal) or not any(normal):
            raise ValueError(
                f"--normal takes x, y, z or three numbers a,b,c that are not all zero, not {args.normal!r}"
            )
    if args.window == "auto":
        window = "auto"
    else:
        pairs = [[float(v) for v in pair.split(",")] for pair in args.window.split("/")]
        if any(len(p) != 2 for p in pairs) or len(pairs) != len(channels):
            raise ValueError("--window takes auto or low,high per channel, separated by / (such as 20,400/10,300)")
        window = pairs
    n, u, v = (np.asarray(x) for x in views.view_frame(normal, None))
    if work is not None and args.thickness is None and args.tiles is None:  # the whole block in 6 slabs
        tiles, thickness = 6, round(float(np.abs(n) @ work) / 6, 1)  # rounded: it reaches the caption
    else:
        tiles, thickness = args.tiles or 1, 40.0 if args.thickness is None else args.thickness
    candidates, ends = [], []
    if block:
        for c in s.screened(s.store.candidates(block["id"])):
            wanted = {"worker": c["disposition"] == "pending", "verifier": True}  # a verifier sees every one alike
            if wanted.get(s.role, c["disposition"] != "accepted"):
                candidates.append(
                    {"label": c["id"], "point": c["point"], "length": c.get("length_um", 0.0), "z": c.get("along_z")}
                )
        todo = set(s.store.summary(block["id"])["todo"]["open_ends"]) if s.role != "verifier" else set()
        ends = [{"label": e["id"], "point": e["point"]} for e in s.store.ends(block["id"]) if e["id"] in todo]

    def in_view(point: list[float]) -> bool:
        """Whether a point lies in the slab (all tiles) and inside the image field of the view.

        Args:
            point: (x, y, z) in um.

        Returns:
            True when inside.
        """
        rel = np.asarray(point, float) - centre
        return in_field(point) and abs(rel @ n) <= thickness * tiles / 2 + 1.5  # 1.5 um: plane views keep near marks

    def in_field(point: list[float]) -> bool:
        """Whether a point lies inside the image field of the view, whatever its depth.

        Args:
            point: (x, y, z) in um.

        Returns:
            True when inside.
        """
        rel = np.asarray(point, float) - centre
        return abs(rel @ u) <= width / 2 and abs(rel @ v) <= height / 2

    def mark(item: dict, color: list[int] | None = None) -> dict:
        """A views mark of a candidate or an end (along_z candidates red, ends cyan).

        Args:
            item: Candidate or end entry.
            color: Colour to use instead.

        Returns:
            The mark.
        """
        color = color or (CANDIDATE_RED if item.get("z") else None)
        return {"label": item["label"], "point": item["point"]} | ({"color": color} if color else {})

    note, beyond = "", ""
    if args.marks == "auto":
        deeper = [c["label"] for c in candidates if in_field(c["point"]) and not in_view(c["point"])]
        if deeper:
            beyond = (
                f"{len(deeper)} candidates of the block lie in this field but outside the slab's depth "
                f"({', '.join(deeper[:6])}{', ...' if len(deeper) > 6 else ''}); reach them with view --centre "
                f"{deeper[0]}, a thicker slab or --tiles"
            )
        shown_ends = [e for e in ends if in_view(e["point"])]
        inside = sorted(
            (c for c in candidates if in_view(c["point"])), key=lambda c: (bool(c["z"]), -c["length"], c["label"])
        )
        room = max(0, AUTO_MARKS - len(shown_ends))
        marks = [mark(e, END_COLOR) for e in shown_ends[:AUTO_MARKS]] + [mark(c) for c in inside[:room]]
        left = [c["label"] for c in inside[room:]]
        if left:
            note = (
                f"{len(left)} more candidates in this slab are not marked ({', '.join(left)}); see them with "
                "--marks all, with --marks and a list such as --marks " + ",".join(left[:3]) + ", or with a smaller "
                "field (--width, --thickness)"
            )
    elif args.marks in ("all", "candidates", "ends", "none"):
        marks = [mark(c) for c in candidates] if args.marks in ("all", "candidates") else []
        marks += [mark(e, END_COLOR) for e in ends] if args.marks in ("all", "ends") else []
    else:
        wanted = [w.strip() for w in args.marks.split(",") if w.strip()]
        known = {c["label"]: c for c in candidates} | {e["label"]: e for e in ends}
        marks = [
            mark(known[w], END_COLOR if ":" in w and w.startswith("s") else None)
            if w in known
            else {"label": w, "point": s.resolve(w, channels[0]).tolist()}
            for w in wanted
        ]
    traces = view_traces(s, centre, max(width, height) / 2 + thickness * tiles / 2 + 1.0) if args.traces else []
    spec = {
        "centre": centre.tolist(),
        "normal": normal,
        "width_um": width,
        "height_um": height,
        "thickness_um": thickness,
        "channels": channels,
        "window": window,
        "smooth_um": args.smooth,
        "size_px": args.size,
        "outline": args.outline,
        "marks": marks,
        "traces": bool(traces),
    }
    if tiles > 1:
        spec["tiles"] = tiles
    if block:
        spec["box"] = [block["low"], block["high"]]
    out = s.picture("")
    side = views.render(s.project, spec, out, traces)
    s.images.append(out)
    if isinstance(normal, str):
        axis = "xyz".index(normal)
        depth = sorted(centre[axis] + np.array([-1, 1]) * thickness * tiles / 2)
        slab = f"{normal} {depth[0]:.0f} to {depth[1]:.0f} um"
        layout = f"{'xyz'[int(np.argmax(np.abs(u)))]} to the right, {'xyz'[int(np.argmax(np.abs(v)))]} downwards"
    else:
        slab = f"{-thickness * tiles / 2:+.0f} to {thickness * tiles / 2:+.0f} um along the normal"
        layout = f"right = {(np.round(u, 2) + 0.0).tolist()}, down = {(np.round(v, 2) + 0.0).tolist()}"
    projection = "a plane" if thickness == 0 else f"the maximum over {slab}"
    if tiles > 1:
        projection += (
            f" in {tiles} tiles of {thickness:g} um each; all tiles cover the same x and y range and differ only"
            " in depth (each tile is labelled with its depth range)"
        )
    drawn = [m for m in side["marks"] if m["drawn"]]
    return {
        "view": out.stem,
        "block": (block or {}).get("id"),
        "shows": f"{', '.join(channels)}: {projection}, {width:.0f} x {height:.0f} um around "
        f"{np.round(centre, 1).tolist()}, {layout}; block cell drawn blue",
        "centre": centre,
        "normal": n,
        "size_um": [width, height],
        "slab": slab,
        "pixel_um": side["pixel_um"],
        "channels": channels,
        "windows": side["windows"],
        "marks": [{"label": m["label"], "pixel": m["pixel"]} for m in drawn],
        "marks_outside_slab": len(side["marks"]) - len(drawn),
        **({"marks_not_drawn": note} if note else {}),
        **({"candidates_outside_slab": beyond} if beyond else {}),
        "traces": [t["id"] for t in side["traces"] if t["tiles"]],
    }


def control_pools(s: Session, block: str) -> tuple[list[float], list[float]]:
    """What a control chain takes its shape from: the lengths of the members of the block worker's chains that count,
    and the gaps of their end-to-end joins (end to the partner's end it joins), both sorted (segment ids are random:
    no draw may depend on their order).

    Args:
        s: The session.
        block: Block id.

    Returns:
        (member lengths in um, join gaps in um).
    """
    lines = {
        t["id"]: t
        for t in s.store.segments(block=block, status="accepted", reveal_controls=True)
        if not t["control"] and t["counts"]
    }
    lengths = sorted(float(np.linalg.norm(np.diff(t["points"], axis=0), axis=1).sum()) for t in lines.values())
    gaps = {}
    for e in s.store.ends(block):
        if e["state"] != "joined" or e["segment"] not in lines or e.get("other") not in lines:
            continue
        other, point = lines[e["other"]]["points"], np.asarray(e["point"], float)
        at = np.asarray(e.get("join_point") or e["point"], float)
        if min(np.linalg.norm(other[0] - at), np.linalg.norm(other[-1] - at)) <= 1.0:  # end to end, not a branch
            gaps[tuple(sorted((e["segment"], e["other"])))] = float(np.linalg.norm(at - point))
    return lengths, sorted(gaps.values())


def slice_line(line: dict, first: float, last: float) -> dict:
    """A piece of a measured line from arc length first to last, resampled at TRACE_STEP_UM like an adopted line, with
    the whole line's per-point values at its points (the radius filled along the whole line, as a worker's line is
    filled where a point has no reading of its own, interpolated; the other values of the nearest point) and the
    summary values of the piece.

    Args:
        line: A measured line (control_line result), its points at a trace's step.
        first: Arc length of the piece's first point, um.
        last: Arc length of its last point, um (> first).

    Returns:
        The piece in the form of control_line (no "longest_gap_um": `measure` takes it from "in_body").
    """
    from vessel_trace import geometry

    whole = np.asarray(line["points"], float)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(whole, axis=0), axis=1))])
    at = np.linspace(first, last, max(2, round((last - first) / TRACE_STEP_UM) + 1))
    points = np.stack([np.interp(at, arc, whole[:, a]) for a in range(3)], axis=1)
    nearest = np.clip(np.searchsorted(arc, at), 1, len(arc) - 1)
    nearest -= (at - arc[nearest - 1]) < (arc[nearest] - at)  # the nearer of the two points around each
    part = {
        k: np.asarray(line[k])[nearest]
        for k in ("radius_point_um", "radius_half_um", "radius_spread_um", "radius_valid", "in_body", "contrast",
                  "radius_resolved")
        if k in line
    } | {"radius_um": np.interp(at, arc, np.asarray(line["radius_um"], float))}  # fmt: skip
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    weight = np.r_[steps, 0.0] / 2 + np.r_[0.0, steps] / 2  # the length each point stands for
    contrast = np.asarray(part["contrast"], float)
    weakest = int(np.nanargmin(contrast)) if np.isfinite(contrast).any() else 0
    straight = float(np.linalg.norm(points[-1] - points[0]))
    vertical = np.array([geometry._z_angle(p) <= 25.0 for p in np.diff(points, axis=0)])
    return part | {
        "points": points,
        "radius_measured": float(np.mean(part["radius_valid"])) if "radius_valid" in part else 1.0,
        "in_body_share": float(weight[np.asarray(part["in_body"], bool)].sum() / weight.sum()),
        "length_um": float(steps.sum()),
        "weakest": {"index": weakest, "contrast": float(contrast[weakest])},
        "tortuosity": float(steps.sum()) / straight if straight > 0 else float("nan"),
        "z_angle_deg": geometry._z_angle(points[-1] - points[0]),
        "along_z_share": float(steps[vertical].sum() / steps.sum()),
    }


def cut_pieces(
    line: dict, rng: np.random.Generator, pools: tuple[list[float], list[float]], gap_cap: float
) -> list[tuple[float, float]]:
    """Cut a measured control line into the pieces of a chain: piece lengths drawn with replacement from the block
    worker's member lengths, and between two pieces a stretch left out whose length is drawn from its end-to-end join
    gaps (control_pools; 60 to 150 um and 0 to 20 um when fewer than PIECE_SOURCE_MIN of either), at most the store's
    join limit there and gap_cap; the last piece takes the rest when it is at least MIN_LINE_UM, else the rest goes
    to the piece before (with no stretch left out).

    Args:
        line: A measured line.
        rng: The seeded draw.
        pools: (member lengths, join gaps) from control_pools.
        gap_cap: Largest stretch left out between two pieces, um.

    Returns:
        [(first arc length, last arc length)] per piece, in order, um.
    """
    from vessel_trace.store import JOIN_CAP_UM, JOIN_MAX_UM, JOIN_RADII

    lengths, gaps = pools
    points, radius = np.asarray(line["points"], float), np.asarray(line["radius_um"], float)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    total = float(arc[-1])
    piece = lambda: (
        float(rng.choice(lengths)) if len(lengths) >= PIECE_SOURCE_MIN else float(rng.uniform(*CONTROL_PIECE_UM))
    )
    gap = lambda: float(rng.choice(gaps)) if len(gaps) >= PIECE_SOURCE_MIN else float(rng.uniform(*CONTROL_GAP_UM))
    out, start = [], 0.0
    while True:
        end = start + piece()
        if end >= total:  # the last piece: the rest
            out.append((start, total))
            break
        limit = min(gap_cap, JOIN_CAP_UM, max(JOIN_MAX_UM, JOIN_RADII * float(np.interp(end, arc, radius))))
        following = end + min(gap(), limit)
        out.append((start, end))
        if total - following < MIN_LINE_UM:  # a short rest: to the piece before
            out[-1] = (start, total)
            break
        start = following
    return out


def counting_cut(
    line: dict, rng: np.random.Generator, pools: tuple[list[float], list[float]], gap_cap: float, anchored: bool
) -> list[tuple[float, float]]:
    """cut_pieces until the pieces of a chain that is not anchored add up to CHAIN_MIN_UM (the stretches left out
    between them do not count), at most SHIFT_TRIES draws.

    Args:
        line: A measured line.
        rng: The seeded draw (drawn on from draw to draw).
        pools: (member lengths, join gaps) from control_pools.
        gap_cap: Largest stretch left out between two pieces, um.
        anchored: The chain is anchored (it counts at any length).

    Returns:
        [(first arc length, last arc length)] per piece, um.

    Raises:
        ValueError: If no draw reaches CHAIN_MIN_UM.
    """
    from vessel_trace.store import CHAIN_MIN_UM

    total = float(np.linalg.norm(np.diff(line["points"], axis=0), axis=1).sum())
    for _ in range(SHIFT_TRIES):
        cuts = cut_pieces(line, rng, pools, gap_cap)
        if anchored or sum(b - a for a, b in cuts) >= CHAIN_MIN_UM - 1e-6:
            return cuts
    raise ValueError(
        f"the control line is {total:.0f} um long, and in {SHIFT_TRIES} draws its pieces never add up to "
        f"{CHAIN_MIN_UM:.0f} um once the stretches between them are left out; plant another control"
    )


def control(args: argparse.Namespace, s: Session) -> dict:
    """`control add --block B (--truth | --shift SEGMENT)`: plant one control chain in a traced block (spec, "The
    chain rule": controls are chains too, at most MAX_CONTROLS chains per block), each member with an evidence PNG at
    the place of the block worker's own, a class and confidence drawn from the worker's accepted segments of the block
    and a note of the worker's.

    --truth traces the longest uncovered piece of the hand-traced tree (at most TRUTH_STRETCH_UM of it, the stretch a
    seeded choice) with the worker's own tools (waypoints every TRUTH_WAYPOINT_UM, snapped, geometry.path); a piece
    whose trace trips a warning, leaves the hand-traced line by more than its radius or keeps less than CHAIN_MIN_UM
    inside the block is refused and its halves (down to CHAIN_MIN_UM) and the next longest are tried. --shift copies
    the longest path of the chain of SEGMENT (one that counts, all of it in the block), as `review evidence --chain`
    draws it: its bends mirrored about its axis, turned 5 to 12 degrees, 1 to 3 points cut off each end (as far as
    CHAIN_MIN_UM + TRIM_MARGIN_UM remain), resampled at a trace's step and moved 60 um or more to the emptiest place where it is
    measurable, off every vessel body and segment; a copy cut at the work box or the nerve margin is kept when
    CHAIN_MIN_UM remain (its cut end leaves the block, or the nerve, like a worker's line). A place that fails gives way
    to the next quiet one, then to a new draw, at most SHIFT_TRIES in all. The measured line of either kind is cut into
    joined pieces (cut_pieces), with stretches left out between them like the worker's join gaps (at most
    FALSE_GAP_MAX_UM for a false control). --blob is refused: a blob path cannot reach CHAIN_MIN_UM.

    Args:
        args: Parsed arguments.
        s: The session.

    Returns:
        {"chain" (its first member), "segments", "control" ("true" or "false"), "source", "length_um", "tries",
        "piece_lengths" ("block" or "default"), "gap_lengths" ("block" or "default"), "pieces_from", "members":
        [{"segment", "class", "confidence", "length_um", "measures", "warnings"}]}.
    """
    from vessel_trace.store import ANCHOR_REASONS, CHAIN_MIN_UM

    block = s.block(args.block)
    work_low, work_high = block["work"]
    if args.blob is not None:
        raise ValueError(
            "blob paths are no longer planted: a blob cannot reach the 200 um a chain needs to count, so the chain "
            "rule keeps it out by itself; plant `control add --block B --truth` or `--shift sK` instead"
        )
    if args.shift is not None and not args.shift.strip():
        raise ValueError("--shift is empty: give a member of a chain that counts (--shift sK)")
    if block["status"] != "traced":
        raise ValueError(f"block {args.block} is {block['status']}; controls are planted in traced blocks only")
    planted_here = s.store.segments(block=args.block, status="accepted", reveal_controls=True)
    workers = [t for t in planted_here if not t["control"]]
    real = [(t["class"], t["confidence"]) for t in workers]
    live = {t["chain"] for t in planted_here if t["control"]}  # control chains of the block
    if len(live) >= MAX_CONTROLS:
        raise ValueError(f"the block has {len(live)} control chains already (at most {MAX_CONTROLS} per block)")
    if not real:
        raise ValueError(
            f"block {args.block} has no accepted segment of its worker: a control would be the only segment of the "
            "block; plant it in another block"
        )
    pools = control_pools(s, args.block)
    tries = 1
    if args.truth:
        import networkx as nx
        from scipy.spatial import cKDTree

        config = s.project.config
        if not (config.get("truth_nodes") and config.get("truth_segments")):
            raise ValueError("the project has no hand-traced tree; `init` it with --truth-nodes and --truth-segments")
        nodes, edges = (
            read_columns(config["truth_nodes"], ("node_id", "x_um", "y_um", "z_um", "radius_um")),
            read_columns(config["truth_segments"], ("start_node", "end_node")).astype(int),
        )
        row = {int(n): i for i, n in enumerate(nodes[:, 0])}
        inside = np.all((nodes[:, 1:4] >= work_low) & (nodes[:, 1:4] <= work_high), axis=1)
        covered = [dense(t["points"]) for t in s.store.segments(status="accepted", box=block["work"])]
        tree = cKDTree(np.concatenate(covered)) if covered else None
        graph = nx.Graph()
        for a, b in edges:
            i, j = row[a], row[b]
            if not (inside[i] and inside[j]):
                continue
            p, q = nodes[i, 1:4], nodes[j, 1:4]
            reach = max(15.0, nodes[i, 4], nodes[j, 4])
            if tree is not None and tree.query((p + q) / 2)[0] <= reach:
                continue
            graph.add_edge(i, j, weight=float(np.linalg.norm(q - p)))
        pieces = []  # the longest path of every uncovered piece, longest first
        for part in nx.connected_components(graph):
            sub = graph.subgraph(part)
            far = max(nx.single_source_dijkstra_path_length(sub, next(iter(part))).items(), key=lambda kv: kv[1])[0]
            lengths, paths = nx.single_source_dijkstra(sub, far)
            end = max(lengths, key=lengths.get)
            if lengths[end] >= CHAIN_MIN_UM:
                pieces.append((lengths[end], paths[end]))
        if not pieces:
            raise ValueError(
                f"block {args.block} holds no uncovered piece of the hand-traced tree of {CHAIN_MIN_UM:.0f} um or more "
                "(a true control is a chain that counts); plant one in another block"
            )
        channel, kind = s.project.channels[0]["name"], "true"
        data, refused_pieces, line = s.cache(args.block, channel), [], None
        # longest first; a refused piece is tried again as its two halves (down to CHAIN_MIN_UM), so a piece that
        # turns back or crosses a hole still gives its clean parts
        queue = []
        for length, best in sorted(pieces, key=lambda piece: -piece[0]):
            polyline, radius = nodes[best, 1:4], nodes[best, 4]
            label = f"hand-traced nodes {nodes[best[0], 0]:.0f} to {nodes[best[-1], 0]:.0f}"
            if length > TRUTH_STRETCH_UM:  # a stretch of it, its place drawn with a seed made from the piece
                arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(polyline, axis=0), axis=1))])
                seed = hashlib.sha256(np.round(polyline, 3).tobytes() + args.block.encode()).hexdigest()
                begin = float(np.random.default_rng(int(seed, 16) % 2**32).uniform(0.0, length - TRUTH_STRETCH_UM))
                along = np.unique(
                    np.r_[begin, arc[(arc > begin) & (arc < begin + TRUTH_STRETCH_UM)], begin + TRUTH_STRETCH_UM]
                )
                polyline = np.stack([np.interp(along, arc, polyline[:, a]) for a in range(3)], axis=1)
                radius, length = np.interp(along, arc, radius), TRUTH_STRETCH_UM
                label += f", {TRUTH_STRETCH_UM:.0f} um of it from {begin:.0f} um on"
            queue.append((length, polyline, radius, label))
        tried, source = 0, None
        while queue:
            length, polyline, radius, label = queue.pop(0)
            tried += 1
            name = f"{label} ({length:.0f} um)"
            arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(polyline, axis=0), axis=1))])
            if length >= 2 * CHAIN_MIN_UM:  # its halves, queued in case this piece is refused
                cut = np.array([np.interp(arc[-1] / 2, arc, polyline[:, a]) for a in range(3)])
                r_cut = float(np.interp(arc[-1] / 2, arc, radius))
                first = arc < arc[-1] / 2
                halves = [
                    (np.vstack([polyline[first], cut]), np.append(radius[first], r_cut), f"{label}, first half"),
                    (np.vstack([cut, polyline[~first]]), np.insert(radius[~first], 0, r_cut), f"{label}, second half"),
                ]
            else:
                halves = []
            at = np.linspace(0, arc[-1], max(2, math.ceil(arc[-1] / TRUTH_WAYPOINT_UM) + 1))
            waypoints = np.stack([np.interp(at, arc, polyline[:, a]) for a in range(3)], axis=1)
            try:
                line = traced_line(data, waypoints, [f"hand-traced point {k + 1}" for k in range(len(waypoints))])[0]
            except ValueError as error:
                refused_pieces.append(f"{name}: the tools cannot trace it ({error})")
                queue += [(arc[-1] / 2, *half) for half in halves]
                continue
            hand = dense(polyline)
            distance, nearest = cKDTree(hand).query(line["points"])
            spread = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(hand, axis=0), axis=1))])
            allowed = np.interp(spread, arc, radius)[nearest]
            tripped = alerts(measure(s.project, line))
            outside = ~np.asarray(line["in_body"], bool)
            hole = bool(outside.any()) and float(
                np.nanmedian(sample_array(data["image"], data["origin"], data["spacing"], line["points"][outside]))
            ) >= float(np.percentile(data["image"], 95))
            if tripped or np.any(distance > allowed):  # refused: its halves may do
                queue += [(arc[-1] / 2, *half) for half in halves]
            if tripped:
                refused_pieces.append(
                    f"{name}: the trace trips warnings ({' '.join(tripped)})"
                    + (
                        # the image stays bright where the path leaves the body: a hole in the body of a wide vessel
                        '; this piece lies in a wide vessel whose body has holes (known limit, spec "Known limit: '
                        'wide vessels"): take another piece or another block'
                        if hole
                        else ""
                    )
                )
                continue
            if np.any(distance > allowed):
                worst = int(np.argmax(distance - allowed))
                refused_pieces.append(
                    f"{name}: the trace leaves the hand-traced line (by {distance[worst]:.1f} um where its radius is "
                    f"{allowed[worst]:.1f} um)"
                )
                continue
            try:  # what a worker's trace of it would keep: the cut at the work box and the nerve margin
                line = cut_at_face(s, data, line)[0]
                if line["length_um"] < CHAIN_MIN_UM:
                    raise ValueError(f"only {line['length_um']:.0f} um of it lie inside block {args.block}")
            except ValueError as error:
                refused_pieces.append(f"{name}: {error}")
                queue += [(arc[-1] / 2, *half) for half in halves]
                continue
            source = f"{name}, the {tried}. of the pieces tried"
            break
        if source is None:
            raise ValueError(
                f"no uncovered piece of the hand-traced tree makes a true control ({tried} pieces and halves tried): "
                + "; ".join(refused_pieces[:6])
                + (f"; and {len(refused_pieces) - 6} more" if len(refused_pieces) > 6 else "")
            )
        # resampled at a trace's step and measured once as a whole, like the shifted copy: the pieces take its values
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line["points"], axis=0), axis=1))])
        at = np.linspace(0.0, arc[-1], max(2, round(arc[-1] / TRACE_STEP_UM) + 1))
        line = control_line(data, np.stack([np.interp(at, arc, line["points"][:, a]) for a in range(3)], axis=1))
        seed = hashlib.sha256(np.round(line["points"], 3).tobytes() + args.block.encode() + b"pieces").hexdigest()
        cuts = counting_cut(line, np.random.default_rng(int(seed, 16) % 2**32), pools, math.inf, False)
        reasons = {(0, 0): "fades", (len(cuts) - 1, 1): "fades"}  # where the uncovered piece ends
    else:
        found = s.store.segments(ids=[args.shift], reveal_controls=True)
        if not found or found[0]["status"] != "accepted" or found[0]["control"] or not found[0]["counts"]:
            raise ValueError(f"{args.shift} is no member of a worker's chain that counts; shift a member of one")
        chain = chain_of(s, args.shift)
        if set(chain["blocks"]) != {args.block}:
            raise ValueError(
                f"the chain of {args.shift} reaches another block ({', '.join(sorted(chain['blocks']))}); shift a chain "
                f"that lies in block {args.block} only"
            )
        path, along, _, _ = chain_path(s, chain, args.block)  # its longest path, as the verifier's evidence draws it
        sources = {t["id"]: t for t in s.store.segments(ids=chain["members"])}
        channel = sources[max(path, key=lambda m: len(sources[m]["points"]))]["channel"]
        anchors = [e["reason"] for e in s.store.ends() if e["segment"] in sources and e["state"] == "closed"
                   and e["reason"] in ANCHOR_REASONS]  # fmt: skip
        anchor = anchors[0] if anchors else None  # an anchored chain stays anchored in its copy
        data = s.cache(args.block, channel)
        axis = np.linalg.svd(along - along.mean(axis=0))[2][0]
        helper = np.eye(3)[int(np.argmin(np.abs(axis)))]
        e1 = helper - (helper @ axis) * axis
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(axis, e1)
        own = float(np.nanmean(sample_array(data["tube"], data["origin"], data["spacing"], along)))
        distance = max(60.0, 3 * float(np.mean([np.mean(sources[m]["radius_um"]) for m in path])))
        middle = along.mean(axis=0)
        span = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(along, axis=0), axis=1))])
        # no translated copy: its bends mirrored about its own axis, turned 5 to 12 degrees about its middle, 1 to 3
        # points cut off each end (as far as CHAIN_MIN_UM + TRIM_MARGIN_UM remain); repeatably: seeded by the line itself (ids are random)
        seed = hashlib.sha256(np.round(along, 3).tobytes() + args.block.encode()).hexdigest()
        rng = np.random.default_rng(int(seed, 16) % 2**32)
        line, why, on_vessel, tries, places = None, [], 0, 0, []
        while tries < SHIFT_TRIES and line is None:
            if not places:  # a new draw of the copy: its turn, its trim, its quiet places
                turn, around = np.radians(rng.uniform(5.0, 12.0)), rng.uniform(0.0, 2 * np.pi)
                cut = rng.integers(1, 4, size=2)
                keep = min(CHAIN_MIN_UM + TRIM_MARGIN_UM, span[-1])
                while cut.sum() and span[len(along) - 1 - cut[1]] - span[cut[0]] < keep:
                    cut[int(np.argmax(cut))] -= 1  # trimmed only as far as CHAIN_MIN_UM + TRIM_MARGIN_UM remain
                k = np.cos(around) * e1 + np.sin(around) * e2  # rotation axis, perpendicular to the path's axis
                rel = along[cut[0] : len(along) - cut[1]] - middle
                rel = 2 * np.outer(rel @ axis, axis) - rel  # sideways deviations from the axis reversed
                turned = (
                    middle
                    + rel * np.cos(turn)
                    + np.cross(k, rel) * np.sin(turn)
                    + np.outer(rel @ k, k) * (1 - np.cos(turn))
                )
                arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(turned, axis=0), axis=1))])
                at = np.linspace(0.0, arc[-1], max(2, round(arc[-1] / TRACE_STEP_UM) + 1))  # a trace's step
                turned = np.stack([np.interp(at, arc, turned[:, a]) for a in range(3)], axis=1)
                options = []
                for angle in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                    moved = turned + distance * (np.cos(angle) * e1 + np.sin(angle) * e2)
                    response = sample_array(data["tube"], data["origin"], data["spacing"], moved)
                    if np.all(np.isfinite(response)):
                        options.append((float(response.mean()), angle, moved))
                places = sorted((o for o in options if o[0] <= own / 2), key=lambda o: o[0])
                if not places:
                    tries += 1
                    why.append(f"no quiet place {distance:.0f} um away inside the cached arrays")
                    continue
            mean, _, moved = places.pop(0)  # the emptiest place left
            tries += 1
            try:
                tried = control_line(data, moved)  # measured once, as a whole
                # low response against a very bright source proves nothing: the copy must also lie outside every
                # vessel body and off every other segment, or it is a trace of a real, fainter tube
                if (
                    tried["in_body_share"] > FALSE_BODY_SHARE
                    or overlap(s, moved, tried["radius_um"])["overlap_share"] > FALSE_OVERLAP_SHARE
                ):
                    on_vessel += 1
                    continue
                kept, face = cut_at_face(s, data, tried)  # cut at the work box like a worker's line
                if kept["length_um"] < CHAIN_MIN_UM and anchor is None:
                    raise ValueError(f"only {kept['length_um']:.0f} um of the copy lie inside block {args.block}")
                line = kept
            except ValueError as error:
                why.append(str(error))
        if line is None:
            raise ValueError(
                f"none of {tries} tries at a {distance:.0f} um shifted copy of the chain of {args.shift} can be planted: "
                + "; ".join(
                    [f"{on_vessel} lie in a vessel body or on another segment, so they are not known to be false"]
                    * bool(on_vessel)
                    + list(dict.fromkeys(why))
                )
                + "; shift another segment's chain"
            )
        kind = "false"
        source = (
            f"chain of {args.shift} ({len(path)} members on its longest path) moved {distance:.0f} um, turned "
            f"{np.degrees(turn):.1f} degrees, {cut[0]} and {cut[1]} points cut off ({mean:.3g} against {own:.3g} mean "
            f"filter response), {tries} tries"
        )
        seed = hashlib.sha256(np.round(line["points"], 3).tobytes() + args.block.encode() + b"pieces").hexdigest()
        cut_ends = {side: reason for side, _, reason in face}  # the copy's ends cut like a worker's line
        anchored = bool(anchor) or "leaves_nerve" in cut_ends.values()
        cuts = counting_cut(line, np.random.default_rng(int(seed, 16) % 2**32), pools, FALSE_GAP_MAX_UM, anchored)
        reasons = {
            (0, 0): cut_ends.get(0, anchor or "fades"),
            (len(cuts) - 1, 1): cut_ends.get(1, "fades"),
        }
    members = [{"line": slice_line(line, a, b), "channel": channel} for a, b in cuts]
    for member in members:  # the overlap and keys of a trace
        member["measures"] = (
            measure(s.project, member["line"])
            | overlap(s, member["line"]["points"], member["line"]["radius_um"])
            | {"faint": False}
        )
    length = sum(m["line"]["length_um"] for m in members)
    if length < CHAIN_MIN_UM and not set(reasons.values()) & set(ANCHOR_REASONS):
        raise ValueError(
            f"the control chain is only {length:.0f} um long inside block {args.block} once cut into pieces and not "
            "anchored, so it would not count; plant another control"
        )
    joins = [((k, 1), k + 1) for k in range(len(members) - 1)]  # member k's end 1 joins member k + 1's end 0
    joins += [((k + 1, 0), k) for k in range(len(members) - 1)]  # and back, end to end
    enough = lambda pool: "block" if len(pool) >= PIECE_SOURCE_MIN else "default"
    pieces_from = (
        f"piece lengths from the {len(pools[0])} members of the worker's chains that count in {args.block}"
        if enough(pools[0]) == "block"
        else f"piece lengths 60 to 150 um (block {args.block} holds only {len(pools[0])} members of the worker's "
        f"chains that count, fewer than {PIECE_SOURCE_MIN})"
    ) + (
        f"; gaps from its {len(pools[1])} end-to-end joins"
        if enough(pools[1]) == "block"
        else f"; gaps 0 to 20 um (only {len(pools[1])} end-to-end joins there)"
    )
    # it must look like the block worker's own: evidence where theirs lies, class and confidence drawn from their
    # accepted segments, a note of theirs. The ids are reserved under the lock every segment is added under, so no
    # worker's segment can take one (and overwrite or borrow its picture) in between.
    with segment_lock(s):
        ids = []
        while len(ids) < len(members):  # random like every id, so that no id shows the order of creation
            drawn = s.store.draw_segment_id()
            if drawn not in ids:
                ids.append(drawn)
        planted, pictures = [], []
        try:
            for expected, member in zip(ids, members, strict=True):
                channel, line = member["channel"], member["line"]
                vessel_class, confidence = real[int(hashlib.sha256(expected.encode()).hexdigest(), 16) % len(real)]
                proof = f"views/{block['job']}/{expected}_evidence.png"
                final = s.folder / proof
                if final.exists():
                    raise ValueError(f"{proof} exists already although {expected} is not stored; remove the stray file")
                temporary = final.with_name(f".{expected}_control.png")
                title = f"{expected} evidence | {channel} | length {line['length_um']:.0f} um"
                # a note the block's worker wrote on a line of the same channel (a template only when there is none):
                # one that names no id and no coordinates, which would be wrong for the control
                usable = sorted({t["note"].strip() for t in workers if t["channel"] == channel and t["note"].strip()
                                 and not re.search(r"\b[sc]\d+\b|\d{3,}", t["note"])})  # fmt: skip
                along = int(np.argmax(np.ptp(line["points"], axis=0)))
                where = ", ".join(
                    f"{'xyz'[a]}~{5 * round(line['points'][len(line['points']) // 2][a] / 5):.0f}"
                    for a in range(3)
                    if a != along
                )
                note = (
                    usable[int(hashlib.sha256(f"{expected}:note".encode()).hexdigest(), 16) % len(usable)]
                    if usable
                    else f"{channel} band along {'xyz'[along]} at {where}, about {10 * round(line['length_um'] / 10):.0f} "
                    "um long, followed in the views and checked in the evidence"
                )
                pictures += [temporary, final]
                evidence(s.project, channel, line["points"], line["radius_um"], line["weakest"]["index"], temporary,
                         title, block_window(s, args.block, channel))  # fmt: skip
                os.replace(temporary, final)
                planted.append(
                    {
                        "segment_id": expected,
                        "channel": channel,
                        "points": line["points"],
                        "radius_um": line["radius_um"],
                        "measures": member["measures"],
                        "evidence": [proof],
                        "vessel_class": vessel_class,
                        "confidence": confidence,
                        "note": note,
                    }
                )
            # one call, all or none: every member and every join, or nothing (Store.add_control_chain)
            stored = s.store.add_control_chain(
                s.job,
                args.block,
                kind,
                planted,
                [(a, side, b) for (a, side), b in joins],
                [(reasons.get((k, 0), "fades"), reasons.get((k, 1), "fades")) for k in range(len(planted))],
            )
        except BaseException:
            for path in pictures:  # nothing was stored: no picture stays
                path.unlink(missing_ok=True)
            raise
    s.images += [s.folder / p["evidence"][0] for p in planted]
    return {
        "chain": min(stored, key=id_number),
        "segments": stored,
        "control": kind,
        "source": source,
        "length_um": length,
        "tries": tries,
        "piece_lengths": enough(pools[0]),
        "gap_lengths": enough(pools[1]),
        "pieces_from": pieces_from,
        "members": [
            {
                "segment": p["segment_id"],
                "class": p["vessel_class"],
                "confidence": p["confidence"],
                "length_um": m["line"]["length_um"],
                "measures": m["measures"],
                "warnings": alerts(m["measures"]),
            }
            for p, m in zip(planted, members, strict=True)
        ],
    }


def read_columns(path: str, names: tuple[str, ...]) -> np.ndarray:
    """Read named numeric columns of a CSV table with a header line.

    Args:
        path: CSV file.
        names: Column names.

    Returns:
        (rows, len(names)) float array.

    Raises:
        ValueError: If a column is missing.
    """
    with open(path, encoding="utf-8") as handle:
        header = handle.readline().strip().split(",")
    missing = [n for n in names if n not in header]
    if missing:
        raise ValueError(f"{path} has no column {', '.join(missing)}")
    return np.loadtxt(path, delimiter=",", skiprows=1, usecols=[header.index(n) for n in names], ndmin=2)


def reexamined(s: Session, block: str) -> list[dict]:
    """The dismissed candidates of a block that a verifier re-examines: every one with a score in the top quarter of
    the block's candidates, a fifth of the rest chosen by a hash of the id (repeatable), and every one whose reason
    starts with "uncertain".

    Args:
        s: The session.
        block: Block id.

    Returns:
        The candidates (as Store.candidates gives them), in id order.
    """
    candidates = s.store.candidates(block)
    top = np.quantile([c.get("score", 0.0) for c in candidates], 0.75) if candidates else 0.0
    return [
        c
        for c in candidates
        if c["disposition"] == "dismissed"
        and (
            c.get("score", 0.0) >= top
            or int(hashlib.sha256(c["id"].encode()).hexdigest(), 16) % 5 == 0
            or c["reason"].strip().lower().startswith("uncertain")
        )
    ]


def lying_on(s: Session, line: dict) -> list[dict]:
    """The candidates whose middle lies on a segment's line (within max(ON_SEGMENT_UM, its largest radius)), as for
    Session.screened: the same for a control and a worker's segment, whatever it was adopted from.

    Args:
        s: The session.
        line: Store.segments dict.

    Returns:
        Candidate dicts of its block.
    """
    from scipy.spatial import cKDTree

    reach = float(np.maximum(np.nan_to_num(np.asarray(line["radius_um"], float)), ON_SEGMENT_UM).max())
    dense = np.concatenate(
        [np.linspace(a, b, max(2, math.ceil(np.linalg.norm(b - a)) + 1)) for a, b in itertools.pairwise(line["points"])]
    )
    found = s.store.candidates(line["block"])
    gaps = cKDTree(dense).query([c["point"] for c in found])[0] if found else []
    return [c for c, gap in zip(found, gaps, strict=True) if gap <= reach]


def low_contrast(candidates: list[dict]) -> list[str]:
    """The warning for network pieces that do not stand out from their surroundings ("low_contrast" from
    vessel_trace.network), once.

    Args:
        candidates: Candidate dicts.

    Returns:
        [the warning] when any of them is low_contrast, else [].
    """
    flagged = [c for c in candidates if c.get("low_contrast")]
    if not flagged:
        return []
    values = ", ".join(f"{c['prominence']:.1f}" for c in flagged if c.get("prominence") is not None) or "unknown"
    warning = (
        f"The line does not stand out from its surroundings (prominence {values}; tubes read 6 to 24): accept it only "
        "if the cuts show a band of its own."
    )
    return [warning]


def wide(candidates: list[dict]) -> list[str]:
    """The warning for network pieces in a bright structure wider than WIDE_UM ("width_um" from vessel_trace.network).

    Args:
        candidates: Candidate dicts.

    Returns:
        [the warning] when any of them is that wide, else [].
    """
    widths = [c["width_um"] for c in candidates if (c.get("width_um") or 0.0) > WIDE_UM]
    if not widths:
        return []
    return [
        (
            f"The line lies in a bright structure about {max(widths):.0f} um wide: accept only if your own thin views "
            "show a band of its own with a dark margin on both sides."
        )
    ]


def held_by(sidecar: dict, points: np.ndarray) -> np.ndarray:
    """Which points a view holds: inside the image area of one of its tiles and within that tile's slab.

    Args:
        sidecar: The view's sidecar (views.render), with one panel or "panels".
        points: (n, 3) points, um.

    Returns:
        (n,) bool.
    """
    held = np.zeros(len(points), bool)
    for panel in sidecar.get("panels") or [sidecar]:
        u, v, n = (np.asarray(panel[k], float) for k in ("u_um", "v_um", "normal"))
        depth = (points - np.asarray(panel["centre"], float)) @ n
        for tile in panel["tiles"]:
            rel = points - np.asarray(tile["origin_um"], float)
            i, j = rel @ u / (u @ u), rel @ v / (v @ v)
            held |= (
                (i >= -0.5)
                & (i <= tile["width"] - 0.5)
                & (j >= -0.5)
                & (j <= tile["height"] - 0.5)
                & (depth >= tile["depth_um"][0] - 1.0)
                & (depth <= tile["depth_um"][1] + 1.0)
            )
    return held


def check_thin_views(s: Session, segment: dict, candidate: dict) -> None:
    """Refuse the accept of an adopted line whose candidate is wider than WIDE_UM or low_contrast until this job has
    made, after the adopt, views of its own without traces, at most THIN_VIEW_UM thick, that hold HELD_SHARE of the
    segment: from above (normal z) and from the side (a horizontal normal). The accept then keeps the worker's own
    confidence.

    Args:
        s: The session.
        segment: The segment (Store.segments dict).
        candidate: The candidate it was adopted from.

    Raises:
        ValueError: With the two `view` commands to run, centred on the segment, and which of them is still missing.
    """
    from vessel_trace import views

    width = candidate.get("width_um") or 0.0
    if width <= WIDE_UM and not candidate.get("low_contrast"):
        return
    points = np.asarray(segment["points"], float)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    dense = np.array([np.interp(np.arange(0.0, arc[-1] + 1e-9, 2.0), arc, points[:, k]) for k in range(3)]).T
    record = s.folder / "views" / segment["job"] / ".adopted.json"
    since = json.loads(record.read_text(encoding="utf-8")).get(segment["id"], 0.0) if record.is_file() else 0.0
    looked = {"z": np.zeros(len(dense), bool), "side": np.zeros(len(dense), bool)}
    for side in (s.folder / "views" / s.job).glob("v*.json"):
        if side.stat().st_mtime <= since:
            continue
        sidecar = json.loads(side.read_text(encoding="utf-8"))
        spec = sidecar.get("spec") or {}
        thin = 0.0 < float(sidecar.get("thickness_um") or 0.0) <= THIN_VIEW_UM + 0.01
        if not thin or spec.get("traces") or sidecar.get("panels"):
            continue
        n_z = abs(float(np.asarray(sidecar["normal"], float)[2]))
        kind = "z" if n_z > 0.9 else "side" if n_z < 0.2 else None
        if kind:
            looked[kind] |= held_by(sidecar, dense)
    missing = [kind for kind, held in looked.items() if held.mean() < HELD_SHARE]
    if not missing:
        return
    low, high = dense.min(0), dense.max(0)
    centre = ",".join(f"{v:.0f}" for v in (low + high) / 2)
    extent = high - low
    side = "y" if extent[0] >= extent[1] else "x"  # the side view looks across the line
    commands = []
    for normal in ("z", side):
        n, u, v = (np.abs(np.asarray(x, float)) for x in views.view_frame(normal, None))
        # room for the margins: the line plus 20 um each way, and at least the structure's width on each side of it
        size = [math.ceil(max(float(a @ extent) + 40.0, 3 * width + 20.0, 120.0) / 10.0) * 10 for a in (u, v)]
        tiles = min(36, math.ceil((float(n @ extent) + 6.0) / THIN_VIEW_UM))
        commands.append(
            f"`view --centre {centre} --normal {normal} --width {size[0]} --height {size[1]} --thickness "
            f"{THIN_VIEW_UM:g}" + (f" --tiles {tiles}" if tiles > 1 else "") + " --no-traces`"
        )
    what = (
        f"lies in a bright structure about {width:.0f} um wide"
        if width > WIDE_UM
        else "does not stand out from its surroundings (low_contrast)"
    )
    names = {"z": "the view from above", "side": "the view from the side"}
    raise ValueError(
        f"{segment['id']} {what}: before you accept it, look at it in two thin views of your own without the stored "
        f"traces, made after the adopt: {commands[0]} and {commands[1]} (each holds the whole line"
        + (", in tiles of 25 um along the depth" if "--tiles" in " ".join(commands) else "")
        + "). Accept it, with your own confidence, if they show a band of its own with a dark margin on both sides; "
        f"otherwise reject it; still missing: {' and '.join(names[k] for k in missing)}"
    )


def check_close(s: Session, end: dict, reason: str) -> None:
    """Check a closing reason against the end: fades and too_thin with check_fades (the tube must not go on, unless the
    worker has looked); image_edge and leaves_volume only within CLOSE_FACE_UM of the image's face or with no data
    ahead; leaves_nerve only outside the labelled nerve (with a regions file).

    Args:
        s: The session.
        end: The end (Store.ends dict).
        reason: The closing reason.

    Raises:
        ValueError: When the reason does not fit the end, saying why and what fits.
    """
    point = np.asarray(end["point"], float)
    if reason in ("fades", "too_thin"):
        check_fades(s, end, reason)
        return
    distance = nerve_distance(s.project, point[None])
    outside = distance is not None and float(distance[0]) > 0.0
    if reason in ("image_edge", "leaves_volume"):
        low, high = (np.asarray(v, float) for v in s.project.extent)
        face = float(min((point - low).min(), (high - point).min()))
        seg = s.store.segments(ids=[end["segment"]])[0]
        pts = seg["points"] if end["side"] == 1 else seg["points"][::-1]
        ahead = pts[-1] + CLOSE_FACE_UM * 2 * (pts[-1] - pts[-2]) / max(float(np.linalg.norm(pts[-1] - pts[-2])), 1e-9)
        if face <= CLOSE_FACE_UM or np.any(ahead < low) or np.any(ahead > high):  # at the face, or no data ahead
            return
        raise ValueError(
            f"{end['id']} lies {face:.0f} um from the image's face: it does not leave the image"
            + ("; it lies outside the labelled nerve: close it with leaves_nerve" if outside else "")
            + "; otherwise close it as fades or too_thin, or trace on"
        )
    if reason == "leaves_nerve" and distance is not None and not outside:
        raise ValueError(
            f"{end['id']} lies inside the labelled nerve: it does not leave it; close it as fades or too_thin, or "
            "trace on"
        )


def check_fades(s: Session, end: dict, reason: str = "fades") -> None:
    """Refuse to close an end as "fades" (or "too_thin") while the tube seems to go on, until this job has looked at
    that end.

    It goes on when (a) the cached tube response 5 to FADES_REACH_UM beyond the end, along the direction of the line's
    last 10 um, is at least FADES_SHARE of that of the line's last 20 um, or the vessel body covers at least half of
    that stretch; or (b) a candidate line, not one of the segment's own, comes within FADES_CANDIDATE_UM of the end
    and goes on ahead of it (more than 5 um beyond it along that direction). After a refusal the close is accepted
    once a view of this job made after the refusal holds the end (image area and slab).

    Known cases (pilot5, batch 3): it fires on 4 of the 6 ends the verifiers named and misses b23_7_9 s392352:0
    (response 0.20, body 0.36) and b15_3_6 s598756:1 (response 0.45, body 0.00); it fires on 20 of 45 and 14 of 60
    "fades" ends of b13_11_8 and b23_7_9. The response is geometry's tube filter from the cache, not the network's own
    filter (vessel_trace.network), so a mesh tube the network sees may not register under (a).

    Args:
        s: The session.
        end: The end (Store.ends dict).
        reason: The closing reason, for the message.

    Raises:
        ValueError: When the tube seems to go on and no view of this job made since the refusal holds the end.
    """
    from scipy.spatial import cKDTree

    seg = s.store.segments(ids=[end["segment"]])[0]
    data = s.cache(seg["block"], seg["channel"])
    pts = seg["points"] if end["side"] == 1 else seg["points"][::-1]  # the end last
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    back = pts[np.searchsorted(arc, max(arc[-1] - 10.0, 0.0))]
    direction = (pts[-1] - back) / max(float(np.linalg.norm(pts[-1] - back)), 1e-9)
    beyond = pts[-1] + np.arange(5.0, FADES_REACH_UM + 0.1, 2.5)[:, None] * direction
    sample = lambda name, at: sample_array(data[name], data["origin"], data["spacing"], at)
    ahead, own_tube = sample("tube", beyond), sample("tube", pts[arc >= arc[-1] - 20.0])
    ahead, own_tube = ahead[np.isfinite(ahead)], own_tube[np.isfinite(own_tube)]  # beyond the cached arrays: unknown
    ratio = float(np.median(ahead)) / max(float(np.median(own_tube)), 1e-9) if ahead.size and own_tube.size else 0.0
    body = float(np.nanmean(sample("depth", beyond) > 0))
    signals = []
    if ratio >= FADES_SHARE or body >= 0.5:
        signals.append(
            f"the tube response goes on beyond {end['id']} ({ratio:.0%} of its own over the next {FADES_REACH_UM:.0f} um, "
            f"vessel body on {body:.0%} of it): continue it, or look at that end and close it again"
        )
    own = cKDTree(pts)
    for c in s.store.candidates(seg["block"]):
        line = np.asarray(c.get("line") or [c["point"], *c["ends"]], float)
        if c.get("segment") == seg["id"] or np.median(own.query(line)[0]) < 5.0:  # one of the segment's own
            continue
        if np.linalg.norm(line - pts[-1], axis=1).min() <= FADES_CANDIDATE_UM and np.any(
            (line - pts[-1]) @ direction > 5.0
        ):
            other = c.get("segment") if c["disposition"] == "accepted" else None
            signals.append(
                f"segment {other} (candidate {c['id']}) goes on from here: join the end to it (`end {end['id']} --state "
                f"joined --other {other}`), or look at it and close again"
                if other
                else f"candidate {c['id']} goes on from here: adopt it, or look at it and close again"
            )
            break
    if not signals:
        return
    record = s.folder / "views" / s.job / ".fades_checked.json"
    refused = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
    if end["id"] in refused:
        for side in (s.folder / "views" / s.job).glob("v*.json"):
            sidecar = json.loads(side.read_text(encoding="utf-8")) if side.stat().st_mtime > refused[end["id"]] else {}
            if sidecar and held_by(sidecar, np.asarray([end["point"]], float))[0]:
                return  # looked at since the refusal
    else:
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(refused | {end["id"]: time.time()}), encoding="utf-8")
    raise ValueError(
        f"{end['id']} is not closed as {reason}: "
        + "; and ".join(signals)
        + f". To close it after all, make a view that "
        f"holds the end first (`view --centre {end['id']}`), then close it again"
    )


def end_states(s: Session, segment: str) -> list[str]:
    """The state of both ends of a segment in words, as a verifier reads them.

    Args:
        s: The session.
        segment: Segment id.

    Returns:
        One line per end: "sK:0 joined", "sK:1 leaves the block to bN", "sK:1 closed (fades)", "sK:0 open"; no other
        segment is named.
    """
    out = []
    for e in sorted((e for e in s.store.ends() if e["segment"] == segment), key=lambda e: e["side"]):
        if e["state"] == "joined":  # not with which segment: every one named would be a worker's, never a control
            out.append(f"{e['id']} joined")
        elif e["state"] == "leaves_block":
            out.append(f"{e['id']} leaves the block" + (f" to {e['handed_to']}" if e.get("handed_to") else ""))
        elif e["state"] == "closed":
            out.append(f"{e['id']} closed ({e['reason']})")
        else:
            out.append(f"{e['id']} {e['state']}")
    return out


def outward(points: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    """An end of a line and the line's outward direction there (from the first earlier point DIRECTION_UM away, as
    the store takes it).

    Args:
        points: (n, 3) line in um.
        side: 0 or 1.

    Returns:
        (end point (3,), unit direction (3,) pointing out of the line; zeros for a line shorter than that).
    """
    pts = np.asarray(points, float)
    pts = pts if side == 1 else pts[::-1]  # the end last
    far = np.flatnonzero(np.linalg.norm(pts - pts[-1], axis=1) >= DIRECTION_UM)
    ahead = pts[-1] - (pts[far[-1]] if len(far) else pts[0])
    length = float(np.linalg.norm(ahead))
    return pts[-1], ahead / length if length > 0 else np.zeros(3)


def continues(point: np.ndarray, ahead: np.ndarray, there: np.ndarray, back: np.ndarray) -> bool:
    """Whether two ends continue each other, so that the tool joins them (adopted_joins): at most CHAIN_JOIN_UM apart,
    outward directions opposed (cosine at most CONTINUE_COS) and, beyond CONTINUE_NEAR_UM, each lying ahead of the
    other (cosine at least CONTINUE_AHEAD_COS).

    Args:
        point: One end.
        ahead: Its outward unit direction.
        there: The other end.
        back: Its outward unit direction.

    Returns:
        True when they continue each other.
    """
    gap = float(np.linalg.norm(there - point))
    facing = gap <= CONTINUE_NEAR_UM or (
        (there - point) @ ahead / gap >= CONTINUE_AHEAD_COS and (point - there) @ back / gap >= CONTINUE_AHEAD_COS
    )
    return gap <= CHAIN_JOIN_UM and float(ahead @ back) <= CONTINUE_COS and facing


def chain_of(s: Session, segment: str) -> dict | None:
    """The chain (Store.chains) an accepted segment belongs to.

    Args:
        s: The session.
        segment: Segment id.

    Returns:
        The chain dict, or None when the segment is not accepted.
    """
    found = s.store.segments(ids=[segment])
    if not found or found[0]["status"] != "accepted":
        return None
    return next(c for c in s.store.chains(block=found[0]["block"]) if segment in c["members"])


def brief(chain: dict) -> dict:
    """A chain as the worker's answers give it.

    Args:
        chain: Store.chains dict.

    Returns:
        {"id", "members", "length_um", "counts", "short_by_um"}.
    """
    return {"id": chain["chain"]} | {k: chain[k] for k in ("members", "length_um", "counts", "short_by_um")}


def continuations(s: Session, chain: dict) -> dict:
    """What may continue each open end of a chain: pending candidates of the end's stain with an end within
    CONTINUE_REACH_UM that lie ahead (cosine at least CONTINUE_AHEAD_COS between the end's outward direction and the
    offset when it exceeds CONTINUE_NEAR_UM, and the candidate's own direction away from that end), none lying on an
    accepted segment (dismissed ones are not pending), nearest first, at most CONTINUE_MAX; and accepted segments of
    other chains whose line lies within the store's join limit of the end.

    Args:
        s: The session.
        chain: Store.chains dict.

    Returns:
        {end id: [{"adopt": cN, "gap_um"} | {"join": sK, "gap_um"}] or a sentence for an end that left the block}.
    """
    from vessel_trace.store import JOIN_CAP_UM, JOIN_MAX_UM, JOIN_RADII

    ends = {e["id"]: e for e in s.store.ends()}
    lines = {t["id"]: t for t in s.store.segments(status="accepted")}
    # a candidate whose adopted line this job rejected is not offered again: it says so instead
    turned_down = {
        t["candidate"] for t in s.store.segments(status="rejected") if t.get("candidate") and t["job"] == s.job
    }
    out = {}
    for end_id in chain["open_ends"]:
        end = ends[end_id]
        seg = lines[end["segment"]]
        if end["state"] == "leaves_block":
            out[end_id] = f"leaves the block to {end.get('handed_to')}: its worker continues it there"
            continue
        point, ahead = outward(seg["points"], end["side"])
        found = []
        for c in s.store.candidates(end["block"], "pending"):
            if c["channel"] != seg["channel"] or s.on_accepted(c["point"]):
                continue
            line = np.asarray(c.get("line") or [c["ends"][0], c["point"], c["ends"][1]], float)
            for side in (0, 1):
                start, away = outward(line, side)
                gap = float(np.linalg.norm(start - point))
                if gap > CONTINUE_REACH_UM or -away @ ahead < CONTINUE_AHEAD_COS:
                    continue
                if gap > CONTINUE_NEAR_UM and (start - point) @ ahead / gap < CONTINUE_AHEAD_COS:
                    continue
                found.append({"rejected" if c["id"] in turned_down else "adopt": c["id"], "gap_um": round(gap, 1)})
                break
        found = sorted(found, key=lambda f: f["gap_um"])[:CONTINUE_MAX]
        radius = float(seg["radius_um"][-end["side"]])
        for t in lines.values():
            if t["id"] in chain["members"]:
                continue
            gaps = np.linalg.norm(dense(t["points"]) - point, axis=1)
            limit = min(JOIN_CAP_UM, max(JOIN_MAX_UM, JOIN_RADII * max(radius, float(np.max(t["radius_um"])))))
            if gaps.min() <= limit:
                found.append({"join": t["id"], "gap_um": round(float(gaps.min()), 1)})
        out[end_id] = found
    return out


def grow(s: Session, chain: dict, short: bool = False) -> str:
    """The `next` text for a chain that does not count: how long it is, how much is missing, and per open end what
    continues it.

    Args:
        s: The session.
        chain: Store.chains dict of a chain that does not count.
        short: Leave out the per-end list (`chains` gives it as "open_ends").

    Returns:
        One paragraph.
    """
    head = (
        f"chain {chain['chain']} is {chain['length_um']:.0f} um long, {chain['short_by_um']:.0f} um short of "
        "counting (a vessel counts from 200 um, or when an end leaves the nerve or the image): it is a fragment"
    )
    if not chain["open_ends"]:
        return head + "; all its ends are closed, so it stays a fragment"
    if short:
        return head + "; grow it from its open ends"
    parts = []
    for end, found in continuations(s, chain).items():
        if isinstance(found, str):
            parts.append(f"{end} {found}")
        elif found:
            parts.append(
                f"{end}: "
                + " or ".join(
                    f"`adopt {f['adopt']}` ({f['gap_um']:.0f} um ahead)"
                    if "adopt" in f
                    else f"{f['rejected']}: you rejected its line: dismiss it or trace by hand"
                    if "rejected" in f
                    else f"`end {end} --state joined --other {f['join']}` ({f['gap_um']:.0f} um)"
                    for f in found
                )
            )
        else:
            parts.append(
                f"{end}: nothing offered; look (`view --centre {end} --width 150 --thickness 25`), then trace on from "
                f"{end} or close it if the tube ends there"
            )
    return head + "; grow it from its open ends: " + "; ".join(parts)


def dense(points: np.ndarray, step: float = 1.0) -> np.ndarray:
    """A line resampled every `step` um (its own points kept).

    Args:
        points: (n, 3) line in um.
        step: Largest spacing in um.

    Returns:
        (m, 3) points.
    """
    points = np.asarray(points, float)
    return np.concatenate(
        [np.linspace(a, b, max(2, math.ceil(np.linalg.norm(b - a) / step) + 1)) for a, b in itertools.pairwise(points)]
    )


def check_gap(s: Session, end: dict, other: str) -> None:
    """Refuse a join of an end to a segment whose line lies more than CHAIN_JOIN_UM away unless the stain goes on
    between them: on the straight connection from the end to the nearest point of the other line, the measure of
    check_fades (tube response at least FADES_SHARE of the line's own over its last 20 um, or the vessel body on at
    least half of it).

    Args:
        s: The session.
        end: The end (Store.ends dict).
        other: Segment id it is to join.

    Raises:
        ValueError: When the gap is wider and the stain does not go on, saying to trace between the ends.
    """
    seg = s.store.segments(ids=[end["segment"]])[0]
    host = s.store.segments(ids=[other])
    if not host:
        return  # the store names the missing segment
    line = dense(host[0]["points"])
    point = np.asarray(end["point"], float)
    gaps = np.linalg.norm(line - point, axis=1)
    gap, near = float(gaps.min()), line[int(np.argmin(gaps))]
    from vessel_trace.store import JOIN_CAP_UM, JOIN_MAX_UM, JOIN_RADII

    nearest = int(np.argmin(np.linalg.norm(host[0]["points"] - near, axis=1)))  # the host's radius there, as the store
    wider = max(float(seg["radius_um"][-end["side"]]), float(host[0]["radius_um"][nearest]))
    if gap <= CHAIN_JOIN_UM or gap > min(JOIN_CAP_UM, max(JOIN_MAX_UM, JOIN_RADII * wider)):
        return  # near enough, or so far that the store refuses it with its own limit
    data = s.cache(seg["block"], seg["channel"])
    pts = seg["points"] if end["side"] == 1 else seg["points"][::-1]
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    between = point + np.linspace(0.0, 1.0, max(3, math.ceil(gap / 2.5) + 1))[1:-1, None] * (near - point)
    sample = lambda name, at: sample_array(data[name], data["origin"], data["spacing"], at)
    ahead, own = sample("tube", between), sample("tube", pts[arc >= arc[-1] - 20.0])
    ahead, own = ahead[np.isfinite(ahead)], own[np.isfinite(own)]
    if not ahead.size or not own.size:
        return  # beyond the cached arrays (a join into a neighbour block): not measured here
    ratio = float(np.median(ahead)) / max(float(np.median(own)), 1e-9)
    body = float(np.nanmean(sample("depth", between) > 0))
    if ratio >= FADES_SHARE or body >= 0.5:
        return
    raise ValueError(
        f"{end['id']} lies {gap:.0f} um from {other}: a join across more than {CHAIN_JOIN_UM:.0f} um needs the stain "
        f"to go on between them, and on the straight connection it does not (tube response {ratio:.0%} of the line's "
        f"own, vessel body on {body:.0%}). Trace between them: `trace {end['id']} "
        f"{','.join(f'{v:.0f}' for v in near)} --channel {seg['channel']}`, accept it and join its ends; or close "
        f"{end['id']} if the tube ends there"
    )


def seen_kind(side: dict) -> str | None:
    """Which kind of view a verifier's view counts as for a confirmed verdict (check_seen): "from above" (normal within
    SEEN_ABOVE_DEG of z), "from the side" (normal at least SEEN_SIDE_DEG from z), or None (tilted between them, a
    `look` picture, wider or higher than SEEN_WIDTH_UM, or thicker than SEEN_THICK_UM per tile).

    Args:
        side: The view's sidecar (views.render).

    Returns:
        The kind, or None.
    """
    spec = side.get("spec") or {}
    if side.get("panels") or float(side.get("thickness_um") or 0.0) > SEEN_THICK_UM + 0.01:
        return None
    if max(float(spec.get("width_um") or 0.0), float(spec.get("height_um") or 0.0)) > SEEN_WIDTH_UM + 0.01:
        return None
    n_z = abs(float(np.asarray(side["normal"], float)[2])) / max(float(np.linalg.norm(side["normal"])), 1e-12)
    if n_z >= math.cos(math.radians(SEEN_ABOVE_DEG)) - 1e-9:
        return "from above"
    return "from the side" if n_z <= math.cos(math.radians(SEEN_SIDE_DEG)) + 1e-9 else None


def planned_view(centre: np.ndarray, normal: str | list[float], size: tuple[int, int], tiles: int) -> dict:
    """The sidecar a `view --centre X,Y,Z --normal N --width W --height H --thickness SEEN_PLAN_SLAB_UM --tiles T
    --no-traces` of a verifier will have (views.render's frame, pixels and slabs), so that check_seen's own holding
    function can test a view before the verifier is told to make it.

    Args:
        centre: (3,) centre on the verifier's 5 um lattice.
        normal: "z" or a horizontal normal [a, b, 0] as the command gives it.
        size: (width, height) in um.
        tiles: Number of depth tiles.

    Returns:
        A sidecar-like dict for held_by and seen_kind.
    """
    from vessel_trace import views

    n, u, v = (np.asarray(a, float) for a in views.view_frame(normal, None))
    cols = min(tiles, math.ceil(math.sqrt(tiles)))
    rows = math.ceil(tiles / cols)
    pixel = max(cols * size[0], rows * size[1]) / 768
    nx, ny = max(1, round(size[0] / pixel)), max(1, round(size[1] / pixel))
    origin = centre - u * pixel * (nx - 1) / 2 - v * pixel * (ny - 1) / 2
    slab = SEEN_PLAN_SLAB_UM
    return {
        "centre": centre.tolist(), "normal": n.tolist(), "u_um": (u * pixel).tolist(), "v_um": (v * pixel).tolist(),
        "thickness_um": slab, "spec": {"width_um": size[0], "height_um": size[1], "traces": False},
        "tiles": [{"width": nx, "height": ny, "origin_um": origin.tolist(),
                   "depth_um": [(k - (tiles - 1) / 2) * slab - slab / 2, (k - (tiles - 1) / 2) * slab + slab / 2]}
                  for k in range(tiles)],
    }  # fmt: skip


def seen_cover(points: np.ndarray, kinds: list[str], seen: list[dict]) -> list[tuple[str, dict]]:
    """Views that hold a walk of points (one member, or a chain's members one after the other): greedy chunks along
    the walk at most SEEN_CHUNK_UM across in x and y and SEEN_PLAN_MAX_UM in z, each seen from above and from the side
    across its own chord (a horizontal normal), as wide and high as the chunk plus SEEN_PLAN_MARGIN_UM and stepped in
    depth by tiles of SEEN_PLAN_SLAB_UM; only points not held yet (by `seen`, the views planned so far) start a chunk.

    Args:
        points: (n, 3) walk, um.
        kinds: The kinds wanted ("from above", "from the side").
        seen: Planned sidecars so far (extended in place).

    Returns:
        [(command, sidecar)] of the new views.
    """
    out = []
    for kind in kinds:
        held = np.zeros(len(points), bool)
        for side in seen:
            if seen_kind(side) == kind:
                held |= held_by(side, points)
        while not held.all():
            first = int(np.flatnonzero(~held)[0])
            last = first
            while last + 1 < len(points):  # the chunk grows along the walk while it fits one view
                box = np.ptp(points[first : last + 2], axis=0)
                if box[0] > SEEN_CHUNK_UM or box[1] > SEEN_CHUNK_UM or box[2] > SEEN_PLAN_MAX_UM:
                    break
                last += 1
            chunk = points[first : last + 1]
            if kind == "from above":
                normal, label = "z", "z"
            else:
                chord = chunk[-1, :2] - chunk[0, :2]
                if np.linalg.norm(chord) < 5.0:  # a chunk along z: across its spread in x and y, else across x
                    spread = chunk[:, :2] - chunk[:, :2].mean(axis=0)
                    chord = np.linalg.svd(spread)[2][0] if np.ptp(spread, axis=0).max() > 1.0 else np.array([0.0, 1.0])
                across = np.array([-chord[1], chord[0]]) / np.linalg.norm(chord)
                normal = [round(float(across[0]), 3), round(float(across[1]), 3), 0.0]
                label = f"{normal[0]:.3f},{normal[1]:.3f},0"
            from vessel_trace import views

            n, u, v = (np.asarray(a, float) for a in views.view_frame(normal, None))
            local = chunk @ np.stack([u, v, n], axis=1)
            middle = (local.min(axis=0) + local.max(axis=0)) / 2
            centre = np.round((middle @ np.stack([u, v, n])) / VERIFIER_LATTICE_UM) * VERIFIER_LATTICE_UM
            rel = (chunk - centre) @ np.stack([u, v, n], axis=1)
            size = tuple(
                int(math.ceil((2 * np.abs(rel[:, a]).max() + 2 * SEEN_PLAN_MARGIN_UM) / 10.0) * 10) for a in (0, 1)
            )
            depth = 2 * np.abs(rel[:, 2]).max() + 2 * SEEN_PLAN_MARGIN_UM
            tiles = max(1, math.ceil(depth / SEEN_PLAN_SLAB_UM))
            side = planned_view(centre, normal, size, tiles)
            hit = held_by(side, points)
            if not hit[first : last + 1].all():  # the same holding function as the check: never print a view that fails
                raise RuntimeError(f"a planned view does not hold its own chunk ({kind}, {size}, {tiles} tiles)")
            held |= hit
            seen.append(side)
            command = (
                f"view --centre {','.join(f'{c:.0f}' for c in centre)} --normal {label} --width {size[0]} --height "
                f"{size[1]} --thickness {SEEN_PLAN_SLAB_UM:.0f}"
                + (f" --tiles {tiles}" if tiles > 1 else "")
                + " --no-traces"
            )
            out.append((command, side))
    return out


def check_seen(s: Session, segments: list[dict]) -> None:
    """Refuse a confirmed verdict until this verifier's own views hold each segment: (a) the union of its views from
    above (seen_kind) holds HELD_SHARE of the segment's points, (b) so does the union of its views from the side, and
    (c) so does the union of the views of (a) and (b) made with --no-traces. Whether the verifier opened them is a rule
    of the verifier brief: the tools cannot know it. The refusal names what each segment lacks and gives views that
    make up for it (seen_cover), checked with the same holding function, so that making them as given always passes.

    Args:
        s: The session.
        segments: Store.segments dicts to be confirmed (a chain's members in path order, for one cover along it).

    Raises:
        ValueError: Naming each segment, what it lacks, and the `view` commands to make.
    """
    looks = []
    for path in (s.folder / "views" / s.job).glob("v*.json"):
        side = json.loads(path.read_text(encoding="utf-8"))
        if kind := seen_kind(side):
            looks.append((kind, bool((side.get("spec") or {}).get("traces")), side))
    lacking, walks = [], []
    for t in segments:
        points = dense(t["points"], 2.0)
        held = {k: np.zeros(len(points), bool) for k in ("from above", "from the side", "without traces")}
        for kind, traces, side in looks:
            hit = held_by(side, points)
            held[kind] |= hit
            if not traces:
                held["without traces"] |= hit
        missing = [k for k, v in held.items() if v.mean() < HELD_SHARE]
        if missing:
            lacking.append(f"{t['id']} lacks a view {' and one '.join(missing)}")
            # views of the kinds it lacks; a lack of views without traces alone is made up by views from above
            walks.append((points, [k for k in ("from above", "from the side") if k in missing] or ["from above"]))
    if not lacking:
        return
    planned, commands = [side for kind, traces, side in looks if not traces], []
    for points, kinds in walks:  # members one after the other: a view made for one may hold the next
        commands += [command for command, _ in seen_cover(points, kinds, planned)]
    raise ValueError(
        f"a confirmed verdict needs views of your own that hold each segment: from above (normal within "
        f"{SEEN_ABOVE_DEG:.0f} degrees of z) and from the side (normal at least {SEEN_SIDE_DEG:.0f} degrees from z), "
        f"each at most {SEEN_WIDTH_UM:.0f} um wide and high and {SEEN_THICK_UM:.0f} um thick per tile, together "
        f"holding {HELD_SHARE:.0%} of each segment, and among them views made with --no-traces; "
        + "; ".join(lacking)
        + ". These views make up for it: "
        + " ".join(f"`{c}`" for c in commands)
        + ". Make them, open them, then give the verdict again; without them the verdict is uncertain"
    )


def chain_path(s: Session, chain: dict, block: str) -> tuple[list[str], np.ndarray, np.ndarray, list[str]]:
    """The longest path through a chain's members in a block (by length, along their joins), each member turned to
    run on from the one before; the others are side branches.

    Args:
        s: The session.
        chain: Store.chains dict.
        block: Block id.

    Returns:
        (member ids in path order, points (n, 3) of the members put end to end, radius (n,), the members on the path
        whose part beyond a branch point is left out).
    """
    import networkx as nx

    lines = {t["id"]: t for t in s.store.segments(ids=chain["members"]) if t["block"] == block}
    graph = nx.Graph()
    graph.add_nodes_from(lines)
    for e in s.store.ends():
        if e["segment"] in lines and e["state"] == "joined" and e.get("other") in lines:
            graph.add_edge(e["segment"], e["other"])
    length = {k: float(np.linalg.norm(np.diff(t["points"], axis=0), axis=1).sum()) for k, t in lines.items()}
    for u, v in graph.edges:  # a member's length split over its joins: path length = sum of its members' lengths
        graph.edges[u, v]["weight"] = (length[u] + length[v]) / 2
    best = [min(lines, key=id_number)]
    for part in nx.connected_components(graph):  # the block's members of one chain may meet outside the block
        start = min(part, key=id_number)
        if len(part) > 1:  # two sweeps: the longest path of a tree (a ring: a long one)
            far = max(nx.single_source_dijkstra_path_length(graph, start).items(), key=lambda kv: (kv[1], kv[0]))[0]
            reach, paths = nx.single_source_dijkstra(graph, far)
            path = paths[max(reach, key=lambda k: (reach[k], k))]
        else:
            path = [start]
        if sum(length[m] for m in path) > sum(length[m] for m in best):
            best = path
    if len(best) > 1:  # one direction for the same chain whatever its ids: from the free end nearer the origin
        free = lambda m, n: max((lines[m]["points"][0], lines[m]["points"][-1]),
                                key=lambda p: float(np.linalg.norm(lines[n]["points"] - p, axis=1).min()))  # fmt: skip
        if np.linalg.norm(free(best[-1], best[-2])) < np.linalg.norm(free(best[0], best[1])):
            best = best[::-1]
    near = lambda line, point: int(np.argmin(np.linalg.norm(line - point, axis=1)))
    joined = {  # (segment, other) -> (side, join point): where an end of segment joins other's line
        (e["segment"], e["other"]): (e["side"], np.asarray(e.get("join_point") or e["point"], float))
        for e in s.store.ends()
        if e["state"] == "joined" and e["segment"] in lines and e.get("other") in lines
    }

    def longer_from(pts: np.ndarray, rad: np.ndarray, i: int) -> tuple[np.ndarray, np.ndarray]:
        """A line from point i on along its longer part.

        Args:
            pts: (n, 3) line.
            rad: (n,) radius.
            i: Index to start at.

        Returns:
            (points, radius) from i on, turned when the part before i is longer.
        """
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        return (pts[i:], rad[i:]) if arc[-1] - arc[i] >= arc[i] else (pts[: i + 1][::-1], rad[: i + 1][::-1])

    points, radius, trimmed = [], [], []
    for k, member in enumerate(best):
        pts, rad = lines[member]["points"], lines[member]["radius_um"]
        following = best[k + 1] if k + 1 < len(best) else None
        if not points:  # the first member runs towards the second: its end joined to it last, or the join on it
            if (member, following) in joined:
                if joined[member, following][0] == 0:
                    pts, rad = pts[::-1], rad[::-1]
            elif (following, member) in joined:
                pts, rad = longer_from(pts[::-1], rad[::-1], len(pts) - 1 - near(pts, joined[following, member][1]))
                pts, rad = pts[::-1], rad[::-1]  # ends at the join point
                if len(pts) < len(lines[member]["points"]) - 1:
                    trimmed.append(member)
            elif following is not None:
                ahead = lines[following]["points"]
                if np.linalg.norm(ahead - pts[0], axis=1).min() < np.linalg.norm(ahead - pts[-1], axis=1).min():
                    pts, rad = pts[::-1], rad[::-1]
        else:
            before = best[k - 1]
            if (member, before) in joined:  # this one's end joins the last member: from that end on, and the last
                side, at = joined[member, before]  # member cut at the join (a T: its rest is left out)
                if side == 1:
                    pts, rad = pts[::-1], rad[::-1]
                j = near(points[-1], at)
                if j < len(points[-1]) - 2:
                    trimmed.append(before)
                points[-1], radius[-1] = points[-1][: j + 1], radius[-1][: j + 1]
            elif (before, member) in joined:  # the last member's end joins this one's middle: on along its longer part
                pts, rad = longer_from(pts, rad, near(pts, joined[before, member][1]))
                if len(pts) < len(lines[member]["points"]) - 1:
                    trimmed.append(member)
        points.append(pts)
        radius.append(rad)
    points, radius = np.concatenate(points), np.concatenate(radius)
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 0.5]  # a joint drawn once
    return best, points[keep], radius[keep], trimmed


def review(args: argparse.Namespace, s: Session) -> dict:
    """The verifier's `review list | evidence | verdict | reveal | finish` (blind review, spec).

    `review list` gives per segment only id, channel, block, ends, length and point count: the verifier judges from
    pictures first. `review reveal` (after the job's own verdict) adds the worker's class, confidence, note and
    evidence, the measures, the warnings they trip and the radius summary; a second verdict after it is allowed (the
    control report counts the first).

    Args:
        args: Parsed arguments.
        s: The session.

    Returns:
        The command's result.
    """
    if args.key == "review list":
        s.block(args.block)
        if (s.role == "orchestrator") != bool(args.as_job):
            raise ValueError("--as JOB goes with the orchestrator role only (to read that verifier's list and reasons)")
        whose = args.as_job or s.job
        if args.as_job and s.store.jobs().get(whose) != "verifier":
            raise ValueError(f"{whose} is no verifier job of this project")
        reviews = [r for r in s.store.reviews(block=args.block, reveal_controls=True) if r["job"] == whose]
        mine = {r["target"] for r in reviews if r["current"]}
        accepted, sample = s.reviewable(args.block)
        by_chain = {}
        for t in accepted:
            if t["id"] not in mine:
                by_chain.setdefault(t["chain"], []).append(
                    {
                        "id": t["id"],
                        "channel": t["channel"],
                        "block": t["block"],
                        "ends": [as_shown(s, t["points"][0]), as_shown(s, t["points"][-1])],
                        "length_um": float(np.linalg.norm(np.diff(t["points"], axis=0), axis=1).sum()),
                        "n_points": len(t["points"]),
                    }
                )
        # the length in this block only: no "elsewhere" (a control chain never reaches another block, so a length
        # elsewhere would mark a worker's chain)
        inside, named = {}, {}  # named by its first member in this block (the store's name may lie in another)
        for t in accepted:
            inside[t["chain"]] = inside.get(t["chain"], 0.0) + float(
                np.linalg.norm(np.diff(t["points"], axis=0), axis=1).sum()
            )
            named[t["chain"]] = min(named.get(t["chain"], t["id"]), t["id"], key=id_number)
        chains = [
            {"chain": named[chain], "length_um": inside[chain], "members": members}
            for chain, members in sorted(by_chain.items(), key=lambda kv: id_number(named[kv[0]]))
        ]
        chosen = [
            {k: c.get(k) for k in ("id", "point", "channel", "length_um", "score")}
            for c in sample
            if c["id"] not in mine
        ]
        listed = {"block": args.block, "chains": chains, "dismissed_candidates": chosen}
        if args.as_job:  # read only: what that verifier said, for the rework note
            listed["reviews"] = [
                {k: r[k] for k in ("target", "verdict", "reason", "repair", "current")}
                for r in reviews
                if not r["void"]
            ]
        return listed
    if args.key in ("review evidence", "review verdict") and bool(args.chain) == bool(
        args.segment if args.key == "review evidence" else args.target
    ):
        raise ValueError(f"give a segment (`{args.key} sN`) or a chain (`{args.key} --chain sN`), one of the two")
    if args.key == "review evidence" and args.chain:
        found = s.store.segments(ids=[args.chain])
        if not found or found[0]["status"] != "accepted" or not found[0]["counts"]:
            raise ValueError(f"{args.chain} is no member of a chain `review list --block B` gives you; name a member")
        block = found[0]["block"]
        chain = chain_of(s, args.chain)
        path, points, radius, trimmed = chain_path(s, chain, block)
        members = [t for t in s.store.segments(ids=chain["members"]) if t["block"] == block]
        length = {t["channel"]: 0.0 for t in members}
        for t in members:  # the stain of most of its length
            length[t["channel"]] += float(np.linalg.norm(np.diff(t["points"], axis=0), axis=1).sum())
        channel = max(length, key=lambda k: (length[k], k))
        data = s.cache(block, channel)
        from vessel_trace import geometry

        try:  # the weakest point as for one segment: the same geometry for every line
            weakest = geometry.measure_line(data["image"], data["depth"], data["origin"], data["spacing"], points)[
                "weakest"
            ]["index"]
        except ValueError:
            weakest = 0
        name = min((t["id"] for t in members), key=id_number)
        out = s.picture(f"{name}_chain_evidence.png")
        evidence(s.project, channel, points, radius, weakest, out, f"chain {name} | {channel}",
                 window=block_window(s, block, channel), across_um=VERIFIER_CUT_UM)  # fmt: skip
        s.images.append(out)
        return {
            "chain": name,
            "path": path,  # the members drawn, in order along the picture's line
            "side_branches": sorted((t["id"] for t in members if t["id"] not in path), key=id_number),
            # members whose part beyond a branch point is not drawn (`review evidence sK` shows the whole member)
            "cut_at_branch": trimmed,
            "channel": channel,
        }
    if args.key == "review evidence":
        # a segment this verifier has judged stays reachable whatever became of it (rejected by the worker in rework,
        # or a control retired after the review): refusing it would answer differently for a retired control
        mine = any(r["job"] == s.job and not r["void"] for r in s.store.reviews(args.segment, reveal_controls=True))
        found = s.store.segments(ids=[args.segment], reveal_controls=True)
        if not found or (not (found[0]["status"] == "accepted" and found[0]["counts"]) and not mine):
            raise ValueError(f"{args.segment} is no segment `review list --block B` gives you; judge only those")
        line = found[0]
        out = s.picture(f"{args.segment}_evidence.png")
        weakest = (line["measures"].get("weakest") or {}).get("index", 0)
        evidence(
            s.project,
            line["channel"],
            line["points"],
            line["radius_um"],
            weakest,
            out,
            f"{args.segment} | {line['channel']}",
            window=block_window(s, line["block"], line["channel"]),  # the block's: brightness compares across segments
            across_um=VERIFIER_CUT_UM,  # one width for all: a control's radius, measured on empty ground, can be large
        )
        s.images.append(out)
        # the ends only once this verifier has judged the segment (a verdict of its own, stale or not, never voided):
        # before that they would tell a worker's segment (joined ends) from a control (planted with closed ends)
        judged = any(r["job"] == s.job and not r["void"] for r in s.store.reviews(args.segment, reveal_controls=True))
        # before its verdict the verifier gets pictures and nothing the tools concluded about the segment (the ends
        # and the warnings come with its own verdict: review reveal)
        return {"segment": args.segment} | ({"ends": end_states(s, args.segment)} if judged else {})
    if args.key == "review verdict" and args.chain:
        found = s.store.segments(ids=[args.chain])
        block = found[0]["block"] if found else None
        allowed = set()
        if block is not None and s.block(block)["status"] in ("traced", "reviewed"):
            allowed = {t["id"] for t in s.reviewable(block)[0]}
        if args.chain not in allowed:
            raise ValueError(f"{args.chain} is no member of a chain `review list --block B` gives you; name a member")
        if args.repair:
            raise ValueError(
                "--repair goes with one segment: give the chain's verdict without it, then `review verdict sK "
                "--verdict confirmed --repair TEXT` for the member to repair"
            )
        members = set(chain_of(s, args.chain)["members"])
        mine = {r["target"] for r in s.store.reviews(block=block, reveal_controls=True)
                if r["job"] == s.job and r["current"]}  # fmt: skip
        targets = [t for t in s.reviewable(block)[0] if t["id"] in members and t["id"] not in mine]
        if not targets:
            raise ValueError(
                f"every member of the chain of {args.chain} in block {block} holds a verdict of yours; change one with "
                "`review verdict sK ...`"
            )
        if args.verdict == "confirmed":  # the members along the chain's path, so that one view can serve the next
            order = chain_path(s, chain_of(s, args.chain), block)[0]
            check_seen(s, sorted(targets, key=lambda t: order.index(t["id"]) if t["id"] in order else len(order)))
        out = s.store.add_reviews(
            s.job, [t["id"] for t in targets], args.verdict, args.reason, s.evidence_paths(args.evidence)
        )
        return {"chain": args.chain, "targets": [r["target"] for r in out], "verdict": args.verdict,
                "reason": args.reason}  # fmt: skip
    if args.key in ("review verdict", "review reveal"):  # only what `review list` gives this verifier for the block
        if args.target.startswith("s"):
            found = s.store.segments(ids=[args.target])
            block = found[0]["block"] if found else None
        else:
            found = [c for c in s.store.candidates() if c["id"] == args.target]
            block = found[0]["block"] if found else None
        allowed = set()
        if block is not None and s.block(block)["status"] in ("traced", "reviewed"):
            accepted, sample = s.reviewable(block)
            allowed = {t["id"] for t in accepted} | {c["id"] for c in sample}
        judged = args.key == "review reveal" and any(
            r["job"] == s.job and not r["void"] for r in s.store.reviews(args.target, reveal_controls=True)
        )
        if args.target not in allowed and not judged:  # a reveal of its own verdict works whatever became of the line
            raise ValueError(
                f"{args.target} is not among the segments and candidates `review list --block B` gives you; judge "
                "only those"
            )
    if args.key == "review verdict":
        if args.verdict == "confirmed" and args.target.startswith("s"):
            check_seen(s, found)
        out = s.store.add_review(
            s.job, args.target, args.verdict, args.reason, s.evidence_paths(args.evidence), repair=args.repair
        )
        return {k: out[k] for k in ("id", "target", "verdict", "reason")} | (
            {"repair": args.repair} if args.repair else {}
        )
    if args.key == "review reveal":
        if not any(r["job"] == s.job and r["current"] for r in s.store.reviews(args.target, reveal_controls=True)):
            raise ValueError(f"record your verdict on {args.target} first (`review verdict {args.target} ...`)")
        # no reveal before every segment of the block is judged: a reveal cannot inform a first verdict on another
        if block is not None:
            listed = [t["id"] for t in s.reviewable(block)[0]]
            held = {r["target"] for r in s.store.reviews(block=block, reveal_controls=True)
                    if r["job"] == s.job and r["current"]}  # fmt: skip
            left = [sid for sid in listed if sid not in held]
            if left:
                raise ValueError(
                    f"judge all {len(listed)} segments of block {block} first: {len(left)} are left; `review list "
                    f"--block {block}` shows them"
                )
        s.store.record_reveal(s.job, args.target)  # the control report counts the verdicts held before the first
        if args.target.startswith("s"):
            t = s.store.segments(ids=[args.target], reveal_controls=True)[0]  # also a retired control (its kind unsaid)
            paths = [str((s.folder / p).resolve()) for p in t["evidence"]]
            return {
                "target": args.target,
                "class": t["class"],
                "confidence": t["confidence"],
                "note": t["note"],
                "evidence": paths,
                # no other segment named: the overlap is "another accepted segment"
                "measures": {k: v for k, v in t["measures"].items() if k != "overlap_with"},
                "warnings": alerts(t["measures"] | {"overlap_with": "another accepted segment"})
                + low_contrast(lying_on(s, t)),
                "radius_um": radius_summary(t["radius_um"]),
                "ends": end_states(s, args.target),
                "next": f"if your repair asks for a join that `ends` shows already, withdraw it: give `review verdict "
                f"{args.target} --verdict confirmed` again without --repair (or with a new --repair TEXT to change it); "
                "a confirmed verdict stays confirmed",
            }
        c = next(c for c in s.store.candidates() if c["id"] == args.target)
        return {"target": args.target, "disposition": c["disposition"], "reason": c["reason"], "segment": c["segment"]}
    was_reviewed = s.block(args.block)["status"] == "reviewed"  # then only the same verifier's note is replaced
    mine = {
        r["target"]
        for r in s.store.reviews(block=args.block, reveal_controls=True)
        if r["job"] == s.job and r["current"]
    }
    left = [c["id"] for c in s.reviewable(args.block)[1] if c["id"] not in mine]
    if left:
        raise ValueError(
            f"{len(left)} dismissed candidates selected for you have no verdict yet ({', '.join(left)}); "
            "`review list` shows them"
        )
    summary = s.store.review_block(s.job, args.block, args.note)
    verdicts = [c["review"] for c in s.store.candidates(args.block) if c["review"]]
    return {
        "block": args.block,
        "status": "reviewed",
        "reviews": summary["reviews"],
        "candidate_reviews": {v: verdicts.count(v) for v in ("confirmed", "rejected", "uncertain")},
    } | ({"note": "replaced your earlier finishing note"} if was_reviewed else {})


def main(argv: list[str] | None = None) -> int:
    """Run one command and print its JSON result on standard output.

    Anything a library prints during the command goes to standard error, so that standard output holds exactly one
    JSON object.

    Args:
        argv: Arguments without the program name (sys.argv[1:] when None).

    Returns:
        0 on success, 2 on failure (the JSON then holds "error").
    """
    out = sys.stdout
    s = None
    try:
        with contextlib.redirect_stdout(sys.stderr):
            parser = build_parser()
            given, joined = list(sys.argv[1:] if argv is None else argv), []
            while given:  # `--normal -0.6,0.7,0`: a value that starts with a minus sign is the option's value
                token = given.pop(0)
                if token in ("--normal", "--centre") and given and re.match(r"-\.?\d", given[0]):
                    token = f"{token}={given.pop(0)}"
                joined.append(token)
            args, extra = parser.parse_known_args(joined)
            if extra:
                parser.leaves[args.key].unknown(extra)
            s = Session(args)
            result = run(args, s) | {"images": [str(Path(p).resolve()) for p in s.images]}
        code = 0
    except Exception as error:  # noqa: BLE001 - every failure is reported as JSON, never as a traceback on standard output
        message = str(error) if isinstance(error, ValueError) else f"{type(error).__name__}: {error}"
        result = {"error": message, "images": [str(Path(p).resolve()) for p in (s.images if s else [])]}
        code = 2
    finally:
        if s is not None:
            s.close()
    try:
        print(json.dumps(plain(result), allow_nan=False), file=out)
        out.flush()
    except OSError:  # the reader closed the pipe (`... | head`): the work is done, there is nobody to tell
        with contextlib.suppress(OSError, ValueError):  # keep the interpreter's own flush at exit quiet as well
            os.dup2(os.open(os.devnull, os.O_WRONLY), out.fileno())
    return code
