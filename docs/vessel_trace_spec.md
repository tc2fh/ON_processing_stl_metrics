# Vessel tracing toolkit (`vessel_trace/`): spec

Status: approved to build by the project owner on 2026-11-29 ("yes please go ahead"). Written by the lead.

## Purpose
A vision-capable local LLM (DeepSeek V4.1 Flash on the owner's DGX Sparks, driven by the pi coding agent), watched by
a Claude orchestrator, traces the vessels of the optic nerve that the hand segmentation does not hold, above all the
vessels INSIDE the nerve, working like an expert who traces by hand with a semi-automatic tracer: the agent looks at
rendered views and decides (is this a vessel, where does it go, where does it branch, where does it end), the tools
do the geometry (centre line, radius, path between two points) and keep the records. Every vessel record must carry
its evidence, so that a second agent and the owner can check it.

The toolkit is one Python package with a command line. Nothing in it knows about any LLM or harness.

## Data (measured by the lead on 2026-11-29)
- Image: `E:\LivingEye\F29_74_1_5X_all_6um__singleViewStitch_Sbg_Dcv_imaris_p_0.ims` (background subtracted and
  deconvolved by the collaborator). uint16, level 0 size (z, y, x) = (1864, 5111, 11487), voxel 6.0 x 2.571 x 2.571 um,
  extent x 0 to 29537.7, y 0 to 13142.4, z 0 to 11184 um, 7 pyramid levels (factor 2 per level and axis), chunks
  (32, 128, 128). Reader: `scripts/ims_io.py` (`ImsFile`, lazy, cached, thread safe); a 32 x 512 x 512 read takes 35 ms.
- Channels (collaborator, through the owner): 0 green = SMA-488 (smooth muscle of vessel walls), 1 red =
  endomucin-568 (endothelium), 2 = LYVE1-647 (lymphatic vessels). The file carries no channel names.
- Coordinates everywhere in this toolkit: um in the frame of that file, written (x, y, z). The hand-traced tree
  (`Harvard_Manual_Optic_decimated_1mfaces/netflow_largest_tree/tree.nodes.csv` columns x_um, y_um, z_um, radius_um;
  `tree.segments.csv` columns segment_id, start_node, end_node, diameter_um, length_um, branch_id) is in the same frame:
  at 500 random tree nodes the image is bright (median 1798 in channel 0 against 18 a few voxels away). The other image
  file (F24_76) is a different sample and must not be used with this tree.
- Nerve regions: `Harvard_Manual_Optic_decimated_1mfaces/nerve_regions.npz`: `labels` uint8, axes (x, y, z), shape
  (717, 638, 466), `voxel_size` (41.196, 20.599, 24.0) um, origin 0; 0 surroundings, 1 sheath, 2 gap, 3 core. The nerve
  runs along x (from about x = 3000 um to the end of the volume) and is 3 to 4 mm across.
- What the nerve interior looks like (600 um cubes at x = 6000, 10500, 20000, maximum projections): real tubular
  vessels are present, mostly in channel 0 and fainter in channel 1: curved tubes 10 to 30 um wide that run for
  hundreds of um and branch. They sit in a dense field of bright blobs (stronger in channel 1) a few um across and
  stretched ALONG Z by the microscope's blur, which are not vessels. Interior signal is weak: channel medians 25 to 56
  counts, 99.9th percentile 110 to 820 counts in the core, against thousands of counts in the sheath. A capillary mesh
  is not visible. Telling tubes (continuous over many tens of um in a direction other than z) from blobs is the central
  judgment of the task.

## Design rules
- The agent never has to give exact coordinates from an image. Views carry labelled marks (candidate points found by
  the tools, existing trace ends) and the agent refers to marks by label. For a place without a mark there is `click`
  (pixel of a named view to um, depth from the brightest voxel along the ray) followed by `snap`.
- Geometry is deterministic and repeatable: the same command on the same data gives the same answer.
- Completeness is a checklist, not a hope: the nerve is cut into blocks; in each block every candidate the tools find
  gets an explicit disposition (accepted as part of segment N, or dismissed with a reason), every vessel end is
  either joined, marked as leaving the block (it becomes an open end for the neighbour) or closed with a reason.
- Every write is logged with the job that made it. Nothing is deleted: records change status.
- One project folder outside the repository holds all state (`project.json`, `traces.sqlite`, `views/`, `cache/`,
  `jobs/`). Several jobs write at the same time (SQLite in WAL mode, short transactions).

## Roles and verification (owner decision 2026-11-29)
Three roles, each with its own job id in every record:
1. Worker: the local model through pi. Traces one block: disposes of every candidate, proposes and accepts segments,
   settles every end.
2. Verifier: a Claude (Fable) subagent that did not see the worker's reasoning. For every accepted segment it renders
   its OWN views with the same tools (the segment's notes and the worker's evidence pictures are shown only after its
   first verdict) and records a verdict: confirmed, rejected or uncertain, with a reason. It also re-examines
   dismissed candidates (all with a score in the top quarter of the block, and a random fifth of the rest), because a
   wrongly dismissed vessel is as much an error as an accepted blob. Blob test it must apply and state: a vessel is
   continuous over at least 40 um in a direction other than z, is a ridge in BOTH directions across its axis, and
   stays in place from one slab to the next; a blob is short, stretched along z and ends on both sides.
3. Orchestrator: a Claude (Fable) subagent that hands out blocks, starts workers and verifiers, sends rejected and
   uncertain items back to a fresh worker with the verifier's reason, and reports to the lead.
Rules the store enforces: a job cannot review its own records; only segments whose latest review is "confirmed"
count as verified, and exports take verified segments only unless asked otherwise.
Control segments measure the verifier itself: the orchestrator plants segments whose truth is known (true: pieces of
the hand-traced tree in blocks where it exists; false: copies of real segments moved 60 um sideways into tissue
without a tube, and short paths along z through a blob). A verifier cannot tell a control from a worker's segment.
`control_report` gives the verifier's hit and false-alarm rates; a verifier that fails the controls of a block has
its verdicts for that block discarded.

## Package layout and owners
| File | Content | Writer |
|---|---|---|
| `vessel_trace/volume.py` | `Project`: project file, image access in um, region lookup | A |
| `vessel_trace/views.py` | rendering of views to PNG with overlays; probes | A |
| `vessel_trace/geometry.py` | pure functions on arrays: tube filter, candidates, snap, path, radius, straightening | C |
| `vessel_trace/store.py` | SQLite store: segments, joins, open ends, candidates, blocks, events; exports | B |
| `vessel_trace/score.py` | comparison of accepted traces with the hand-traced tree | B |
| `vessel_trace/cli.py`, `vessel_trace/__main__.py` | command line that ties the modules together | D (after A, B, C) |
| `tests/test_vessel_trace_*.py` | one test file per module | each writer |

Writers A, B and C work at the same time and must not edit each other's files. The interfaces below are fixed; a
writer who needs a change reports it to the lead instead of editing another module.

## Interfaces

Shared conventions: points are float arrays in um with columns (x, y, z). Image arrays are (z, y, x) as in
`scripts/ims_io.py`, always handed around together with `origin` (um position (x, y, z) of the centre of voxel
[0, 0, 0]) and `spacing` (um per voxel (x, y, z)). Errors are `ValueError` with a message a user can act on.

### `volume.py` (writer A)
`project.json` keys: `image` (path), `channels` (list of {"index", "name", "stain"}; names are "sma", "endomucin",
"lyve1" for this data set), `regions` (path or null), `truth_nodes`, `truth_segments` (paths or null), `block_size_um`
(default 500), `block_overlap_um` (default 40).

```python
class Project:
    def __init__(self, folder: Path | str) -> None  # reads project.json; opens the image on first use
    folder: Path; channels: list[dict]; extent: np.ndarray  # (2, 3): low and high corner (x, y, z) in um
    def channel(self, name_or_index: str | int) -> int
    def read(self, channel: int | str, low: Sequence[float], high: Sequence[float],
             spacing: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]
        # box in um, clipped to the extent -> (float32 array (z, y, x), origin, spacing).
        # spacing None: level 0 voxels as stored (anisotropic). spacing s: resampled to ISOTROPIC s um voxels
        # (linear interpolation) from the finest pyramid level whose voxels are all <= s, or level 0.
        # Refuses boxes that would read more than 2 GB (ValueError naming the size).
    def sample(self, channel: int | str, points: np.ndarray) -> np.ndarray  # trilinear, level 0; outside -> nan
    def region(self, points: np.ndarray) -> np.ndarray  # labels 0..3 (0 when no regions file or outside)
    def close(self) -> None
def create_project(folder, image, channels, regions=None, truth_nodes=None, truth_segments=None,
                   block_size_um=500.0, block_overlap_um=40.0) -> Project  # writes project.json; refuses to overwrite
```

### `views.py` (writer A)
```python
def render(project: Project, spec: dict, out: Path, traces: list[dict] | None = None) -> dict
```
writes one PNG to `out` and a sidecar `out.with_suffix(".json")` and returns the sidecar's content. `spec` keys:
- `centre` (x, y, z); `normal`: "x", "y", "z" or a vector (the viewing direction; the image plane is perpendicular to
  it); `up` optional vector; `width_um`, `height_um`; `thickness_um` (slab along the normal, 0 = one interpolated
  plane); `projection`: "max" (default) or "mean".
- `channels`: one name (grey image) or several (composite: sma green, endomucin magenta, lyve1 cyan, added and
  clipped); `window`: "auto" (per channel from the median to the 99.9th percentile of the rendered pixels, default) or per channel
  (low, high) in counts; `gamma` (default 0.6).
- `smooth_um` (default 2.5, 0 = off): Gaussian smoothing of the sampled volume before the projection (a maximum
  projection of unsmoothed data shows mostly noise maxima); `click` and `profile` read unsmoothed data.
- `size_px`: longer side of the image area in pixels (default 768; bicubic resampling).
- `tiles`: optional integer n > 1: a montage of n consecutive slabs of `thickness_um` each along the normal, centred
  on `centre`, each tile labelled with its depth range; all tiles share one window.
- `marks`: list of {"label", "point" (x, y, z), "color" optional}: drawn as a small open circle with the label beside
  it, only where the point lies inside the slab (and inside the image); the sidecar says for every mark whether it was
  drawn and at which pixel.
- `traces`: when true, the segments passed in `traces` (dicts with "id", "points" (n, 3), "status") are drawn where
  they pass through the slab: accepted yellow, proposed orange, others grey, thin lines on a dark rim, id at the midpoint.
- `outline`: when true and the project has regions, the contours between region labels in the image plane.
- `box`: optional (low, high) corners of a box whose edges are drawn where they cut the plane (the block in work).
Always drawn: a frame with tick marks and um coordinate labels of the two in-plane axes when the normal is a
coordinate axis (for an oblique view: a scale bar and the centre coordinates in the caption), a scale bar, and a
one-line caption (centre, normal, thickness, channels, window). Annotations must stay legible on a 768 px image and
must never hide the image centre. The sidecar holds everything needed to map a pixel to um: `origin_um` (um position
of the centre of image pixel (0, 0) on the mid-plane of the slab), `u_um` and `v_um` (um step per pixel to the right
and downwards), `normal`, `thickness_um`, the pixel rectangle of the image area inside the PNG (and of every tile),
the windows used, and the marks.

```python
def click(project: Project, sidecar: dict, pixel: tuple[float, float], channel: str | None = None) -> dict
    # pixel of the PNG -> {"point": (x, y, z), "value": counts}; for a slab the depth is that of the brightest
    # voxel along the ray (channel: the first of the view when None). ValueError outside the image area.
def profile(project: Project, channel: str, a: Sequence[float], b: Sequence[float], samples: int = 64) -> dict
    # counts along the straight line a -> b: {"distance_um": [...], "value": [...], "min", "max", "mean"}
```

### `geometry.py` (writer C): pure functions, no file access
```python
def tubeness(image, spacing, scales_um=(3.0, 5.0, 9.0), z_blur_um=0.0) -> tuple[np.ndarray, np.ndarray]
    # bright-tube filter on an ISOTROPIC array (z, y, x): for every voxel the largest response over the scales and the
    # unit direction (x, y, z) of the tube axis there (eigenvector of the smallest-magnitude Hessian eigenvalue).
def candidates(tube, direction, image, origin, spacing, threshold, min_length_um=40.0, z_cone_deg=25.0) -> list[dict]
    # connected ridges of the thresholded filter, thinned to centre lines; each candidate: {"point" (x, y, z) at the
    # middle of its centre line, "ends" [(x, y, z), (x, y, z)], "length_um", "score" (mean filter response),
    # "contrast" (mean image value on the line over the median of a shell around it), "axis" unit vector,
    # "along_z": True when the centre line is shorter than 2 * min_length_um and within z_cone_deg of the z axis
    # (the blur blobs)}. Ridges shorter than min_length_um are dropped unless along_z is False and score is in the
    # top tenth. Sorted by length, longest first. Deterministic.
def snap(image, tube, direction, origin, spacing, point, radius_um=15.0) -> dict
    # nearest centre-line point: the voxel with the largest filter response within radius_um of the point, refined to
    # sub-voxel by a quadratic fit across the tube: {"point", "axis", "radius_um", "contrast", "moved_um"}.
def radius(image, origin, spacing, point, axis) -> float
    # half width at half maximum of the mean radial profile in the plane perpendicular to the axis (above the local
    # background = median of a ring at 3 to 5 times a first estimate); nan when no maximum at the centre.
def path(image, tube, origin, spacing, waypoints, step_um=8.0) -> dict
    # minimal-cost path through the consecutive waypoints (cost falls with filter response and image value; geodesic
    # in um), resampled every step_um and smoothed: {"points" (n, 3), "radius_um" (n,), "length_um",
    # "contrast" (n,) , "weakest": {"index", "contrast"}, "tortuosity" (length over the summed straight distances)}.
    # ValueError when a waypoint lies outside the array.
def straighten(image, origin, spacing, points, half_width_um=30.0, step_um=1.5) -> tuple[np.ndarray, np.ndarray]
    # the image resampled along the path: two (width, length) arrays, the planes through the path spanned by the path
    # direction and two perpendicular directions that turn as little as possible along the path.
def cross_sections(image, origin, spacing, points, count=8, half_width_um=30.0, step_um=1.5) -> np.ndarray
    # (count, w, w): planes perpendicular to the path at count evenly spaced positions.
```

### `store.py` (writer B)
One class `Store(folder)` on `traces.sqlite` (created with its tables on first use). All methods take `job: str` where
they write, and write one row to `events` (time, job, action, JSON arguments, JSON result summary).
- Blocks: `make_blocks(mask, voxel_size, labels, size_um, overlap_um)` (cubes on a regular lattice that contain at
  least one voxel of the given region labels; id "b{ix}_{iy}_{iz}"), `blocks(status=None)`, `claim_block(job,
  block=None)` (atomic: the next "open" block or the named one becomes "claimed"; None when there is none),
  `finish_block(job, block, note)`, `release_block(job, block)`. Status: open, claimed, traced, reviewed.
- Candidates: `add_candidates(job, block, channel, candidates)` (ids "c1"... unique in the project),
  `candidates(block, disposition=None)`, `dispose_candidate(job, id, disposition, reason="", segment=None)` with
  disposition in pending, accepted, dismissed; dismissing needs a reason; accepting needs a segment.
  Candidates and segments stay in step (enforced on new writes; see also the CLI brief "Candidates and segments: the
  invariant"): a candidate is accepted only onto an accepted segment and not while another accepted segment holds
  it (accepting it again onto its own segment changes nothing); it is not dismissed while a segment holds it (a
  proposed or accepted segment adopted from it, or the accepted segment it is accepted onto); a segment leaving
  accepted returns its candidates to pending; a rejected segment adopted from a candidate is not proposed or
  accepted again once that candidate is dismissed, nor accepted while it is accepted with another segment.
- Segments: `add_segment(job, block, channel, points, radius_um, measures)` -> id "s1"... with status "proposed";
  `set_segment(job, id, status, vessel_class=None, confidence=None, note="", evidence=())` with status in proposed,
  accepted, rejected; class in artery, vein, capillary, lymphatic, unknown; confidence in high, medium, low; accepting
  needs class, confidence and at least one evidence path; `segments(block=None, status=None, box=None)` -> dicts with
  id, points, radius_um, status, class, confidence, note, evidence, channel, block, job, measures.
- Ends: every accepted segment has two ends ("s12:0", "s12:1"). `set_end(job, end, state, reason="", other=None)` with
  state in open, joined (other = segment id; the store records the join point = nearest point of the other segment's
  line and refuses when it is farther than 25 um), leaves_block (the end becomes an open end of the neighbouring
  block that holds the point), closed (reason required: fades, leaves_volume, leaves_nerve, image_edge, too_thin);
  `ends(block=None, state=None)`.
- `summary(block=None)`: counts per status and disposition, accepted length in um per class, pending candidates, open
  ends: what a job must bring to zero before `finish_block` is allowed (finish_block refuses otherwise and lists what
  is left).
- Reviews (see "Roles and verification"): `add_review(job, target, verdict, reason="", evidence=())` with target a
  segment id or a candidate id and verdict in confirmed, rejected, uncertain (rejected and uncertain need a reason;
  refused when `job` is the job that accepted the segment or disposed of the candidate; several reviews per target are
  kept, the latest counts); `reviews(target=None, block=None)`. `segments()` and `candidates()` dicts carry `review`
  (the latest verdict or None) and `review_reason`. `review_block(job, block, note)` sets a "traced" block to
  "reviewed" and refuses while an accepted segment of the block has no review. `summary` also counts accepted
  segments per latest verdict and the unreviewed ones.
- Controls: `add_segment(..., control=None)` with control in None, "true", "false". A control segment is stored
  accepted (class unknown, confidence medium, job = the job given) and looks like any other segment in `segments()`:
  the `control` field is left out unless `segments(..., reveal_controls=True)`. Controls never appear in exports,
  in `summary` lengths or in `score`. `control_report(block=None)` -> per reviewing job: controls seen, true controls
  confirmed, false controls rejected, and the lists of the misses.
- Exports: `export_swc(path, verified_only=True)` and `export_tables(nodes_csv, segments_csv, verified_only=True)`
  (verified = accepted and latest review confirmed; with False all accepted segments) in the column layout of
  `tree.nodes.csv` / `tree.segments.csv` as far as it applies (node_id, x_um, y_um, z_um, radius_um, degree;
  segment_id, start_node, end_node, diameter_um, length_um, plus vessel_class, confidence, channel); joined ends share
  a node.

### `score.py` (writer B)
```python
def score(truth_nodes: Path, truth_segments: Path, segments: list[dict], box, tolerance_um=15.0) -> dict
```
inside the box (low, high): `truth_length_um`, `traced_length_um`, `recall` (share of truth centre-line length within
max(tolerance, truth radius) of an accepted trace), `precision` (share of traced length within max(tolerance, truth
radius) of the truth), `missed` and `extra` (lists of runs longer than 30 um with their end points and lengths, for
the pictures the lead will look at). The truth is incomplete (the hand tracing holds only part of the vessels), so
"extra" is a list to inspect, not an error count.

### Command line (writer D, after A, B and C)
`python -m vessel_trace COMMAND --project DIR [--job ID] ...`; `VT_PROJECT` and `VT_JOB` give the defaults. Every
command prints one JSON object on standard output and nothing else; failures print {"error": "..."} and exit with
code 2. Commands: `init`, `blocks` (make, list, claim, finish, release), `prepare BLOCK` (reads the block with a
margin at 3 um isotropic for each vessel channel, runs the tube filter, stores the candidates, caches the arrays in
`cache/`), `view`, `click`, `profile`, `candidates`, `dismiss`, `snap`, `trace` (waypoints given as marks, candidate
ids, segment ends or points; stores a proposed segment and renders its evidence: an overview with the path, the two
straightened planes and the cross-sections in one PNG), `accept`, `reject`, `end`, `summary`, `export`, `score`.
The exact options are part of writer D's brief.

## Tests
Synthetic volumes with known tubes and blobs: `tests/test_ims_io.py` has `write_ims` for small Imaris files. Tests
must check numbers against known truth (a straight and a curved tube of known centre line and radius, a z-stretched
blob that must come out as `along_z`), not only that functions run. No test may need the real image; a test that uses
it must be marked `slow` and skip when the file is missing.

## Not in this toolkit
The pi worker protocol, the job runner and the orchestrator brief are written by the lead after a vision test of the
model. Automatic tracing without an agent is not a goal; the tools propose and measure, the agent decides.

## Changes after review 1 (2026-11-29, lead's decisions on the two adversarial reviews)
These override the text above where they differ. Findings are numbered as in the reviewers' reports (R1 = store and
score, R2 = geometry, volume, views).

### Store and score (writer B)
1. Jobs and roles. New `register_job(job, role)` with role in worker, verifier, orchestrator; a job id must match
   `^[a-z0-9][a-z0-9_.-]{0,63}$` (anything else is refused, so "w1 " and "W1" cannot pass as other jobs; R1.5); the
   role of a registered job never changes; registering the same pair again is a no-op. Every write refuses an
   unregistered job. Allowed writers: decisions on candidates, segments and ends, claim, finish, release: worker;
   `add_review`, `review_block`: verifier; `make_blocks`, `add_candidates`, control segments, `retire_controls`,
   `void_reviews`, exports, `release_block` of any block: orchestrator. (R1.6, R1.12)
2. Claims. A worker's decisions (`add_segment`, `set_segment`, `dispose_candidate`, `set_end`) need the block that
   owns the record (for an end: its `owner` block) to be claimed by that job; a join may name a host segment in any
   block. `add_candidates` only on a block with status open. (R1.10, R1.11)
3. A segment leaving "accepted" (rejected or back to proposed) reopens its own block; `review_block` refuses while
   `summary(block)["todo"]` is not empty; `release_block` resumes the earlier status only when the block has no todo
   and no accepted segment without a current review that the earlier status would require, otherwise "open". (R1.8,
   R1.9) A candidate that returns to pending loses its reviews (R1.13).
4. Verified means: the latest current review is "confirmed" AND no current review of that decision is "rejected". A
   rejection can therefore only be answered by a worker's new decision (which makes the old reviews stale), never by
   a second opinion alone. New `void_reviews(job, reviewer, block, reason)` (orchestrator): the reviewer's reviews in
   that block stop counting (kept as history, `current` False, `void` True); a block that was "reviewed" goes back to
   "traced". (R1.6, R1.7)
5. Controls must be indistinguishable from real accepted segments in everything a worker or verifier can read
   (R1.1, R1.2): `add_segment(..., control=...)` takes `evidence`, `vessel_class`, `confidence` and `note` (all
   required for a control) and is allowed only on a traced block; controls have ends, created closed with the reason
   given (`end_reason`, default "fades"); `review_block` requires reviews of controls like of any accepted segment
   and its messages do not tell them apart; `summary` counts and lengths include controls unless
   `summary(..., reveal_controls=True)`; the events log does not hold the control value (keep it in its own table).
   New `retire_controls(job, block)` (orchestrator, after the review): the block's controls get the hidden status
   "retired" (never returned by `segments()` unless `reveal_controls=True`, never exported, still counted by
   `control_report`), ends joined to them reopen and candidates accepted onto them return to pending, with the usual
   reopening of the block. Rework starts only after the controls are retired. (R1.4)
6. `score` raises ValueError when a segment dict lacks the key "control" (R1.3). Precision and recall use every truth
   point within reach: a traced sample is on the truth when some truth sample p has distance <= max(tolerance,
   radius_p) (R1.14). New outputs, because the hand-traced vessels are wide (median radius 42 um) and the tolerance
   therefore forgiving: `centre_error_um` {"median", "p90"} of the distance from matched traced samples to the truth
   centre line, and `radius_ratio` {"median", "p10", "p90"} of traced radius over truth radius at matched samples.
   Node numbering in linear time (R1.19).
7. Opening: set WAL only when the database is not already in WAL mode, with a retry on "database is locked" (R1.16).
8. Tests for the surviving mutants of R1 part 4 (the review by the adding job, the 25 um and 5 um limits, the group
   representative, voxel centre against corner in `make_blocks`, empty evidence, a line touching a box face,
   "uncertain" without a reason, y and z swapped in the tables, the SWC radius, the truth margin, runs across a box
   cut, the 30 um run limit, `clip_pieces` on an axis without movement) and one test with separate PROCESSES.

### Geometry (writer C)
1. Remove `z_blur_um` and its test (R2.2: it removed every tube along z).
2. The vessel body. SMA stains the wall, so wide vessels are hollow and the filter response peaks on the walls, not
   on the axis (R2.1: `snap` moved candidate points 8 to 14 um). New
   `body(tube, spacing, threshold, closing_um=9.0) -> np.ndarray`: the thresholded response, closed and with enclosed
   cavities filled (as `candidates` does now), returned as its distance map in um (0 outside): the depth inside the
   vessel body. `candidates` uses it (one implementation). `snap(image, depth, origin, spacing, point, radius_um=10)`
   goes to the NEAREST ridge point of the depth map inside the ball (a local maximum of depth across the body), not
   to the largest response; it returns in addition `depth_um`. `path(image, depth, origin, spacing, waypoints,
   step_um=8.0)` runs through the body along its middle (cost falls with depth; outside the body the cost is high
   but finite, so a path can bridge a gap and shows it) and returns in addition `in_body` (bool per point) and
   `in_body_share`; `radius_um` is the larger of the profile half width and the depth where the point is inside the
   body, and `radius_valid` (bool per point) marks the points with their own measurement (the filled values stay,
   R2.4). `tubeness` keeps its signature. On real data a candidate's own point must snap by less than 3 um, a path
   between two random background points must show an `in_body_share` clearly below that of a path along a real tube
   (report both distributions), and a path in a wide hollow vessel must run along its middle (show a picture).
3. Chains are cut at branch points AFTER spur pruning, and pieces that meet at a point of degree 2 are merged, so a
   blob beside a tube no longer splits the tube; a z-stretched blob that touches a tube must still come out as its
   own `along_z` candidate (R2.3; the reviewer's cases: gaps of 14, 10 and 6 um).
4. A waypoint that is not finite raises a ValueError naming it (R2.8); `_sample` works in float64 (R2.9).
5. Spec text corrected to the code: `along_z` needs length < 4 * min_length_um; pieces under min_length_um / 2 are
   always dropped (R2.6).
6. Tests for the surviving mutants of R2 part 3 that concern kept code: a round blob scores near 0; a brighter tube
   just outside the snap radius; sub-voxel snap on an off-grid tube (0.3 um); a Y-shaped vessel with a short spur; a
   short bright z-blob; the radius rules (hollow tube, a bright neighbour); the 25 degree share; the frame on a
   helix; the positions of the cross-sections.

### Views (writer A)
1. The sidecar lists a trace only where at least one piece of it was drawn inside the image area (R2.7).
2. Tests for the surviving mutants: click and `origin_um` in a montage tile, a negative normal, the no-data colour
   outside the extent, the mark tolerance at thickness 0, the tick sign with `up`, the content of a thick oblique slab.
3. In a montage, every tile of the bottom row carries its own x tick labels and every tile of the left column its y
   tick labels, with the same values on every tile, and the caption says "all tiles show the same x and y range"
   (the vision model lost itself over shared labels).

### Command line (writer D)
Follow the store's roles and claims (orchestrator command `job add JOB --role R`); `trace` snaps every waypoint
first (`--no-snap` to switch it off) and works on the cached depth map (`prepare` stores it); warnings: `in_body_share`
under 0.8, share of `radius_valid` under 0.7 (was 0.5); `control add` passes evidence (a freshly rendered evidence
PNG), class, confidence and note (class and confidence drawn from the block's real accepted segments, note a neutral
sentence), shifts by max(60 um, 3 radii), and `control retire BLOCK` and `review void JOB --block B --reason TEXT`
exist for the orchestrator. True controls exist only where the hand-traced tree has vessels: it has none inside the
gap and the core (671 mm of its length lie in the surroundings, 83 mm in the sheath), so interior blocks get false
controls only, and the verifier's hit rate on real vessels is measured in the pilot on sheath blocks.

## Changes after review 2 and the lead's own runs (2026-11-29)
These override the text above where they differ. Sources: reviewer 3 (command line and pi tool, on the real image),
the lead's end-to-end run (orchestrator, worker and verifier rounds on block b21_7_6) and a live session of the local
model as worker (block b20_7_6).

### Blind review
1. The verifier judges from pictures first, numbers after: `review list` gives per segment only id, channel, block,
   ends, length and point count; `review reveal` (after the verdict) gives the measures, the warnings they trip, the
   radius summary and the worker's class, confidence and note. A second verdict after the reveal is allowed; the
   control report uses the first. Reason: with the measures in the list, the false controls were recognisable from
   numbers alone (in_body_share 0, along_z_share 1), so the controls tested nothing.
2. `review finish` is refused while a dismissed candidate selected for re-examination has no current review by that
   verifier. Selection: score in the top quarter of the block, a hashed fifth of the rest, and every candidate whose
   dismissal reason starts with "uncertain" (the worker's way of asking for a second opinion).
3. Controls are made with the worker's own tools, so that they look like traces: a true control is `geometry.path`
   through snapped waypoints taken every 60 um along an uncovered piece of the hand-traced tree, refused when it
   trips a warning or leaves the hand-traced tube; a blob control is the path between the two ends of an `along_z`
   candidate; a shift control is translated, rotated by 5 to 12 degrees and shortened at both ends, and keeps the
   radius measured on its own line. A control line without any measurable radius is refused (no worker's trace could
   have stored it). No control is planted in a block without a real accepted segment. The evidence picture of a
   control is written under a temporary name and renamed after the segment is stored (a guessed id overwrote a
   worker's picture in a race).
4. Known limit, accepted: roles are declared by the caller. The pi worker cannot change its job or role (the tool
   refuses `--project`, `--job`, `--role` and has no shell), but a Claude agent with a shell could pass another
   registered job id or read the database. Blind review by the Claude verifier therefore rests on its brief
   (`docs/agent_briefs/vessel_trace_verifier.md`), which does not mention controls at all. No per-job secret.

### Worker's tools
1. New warnings on a trace: the path turns back on itself (`self_overlap_share` above 0.1: share of points within
   max(radius, 8 um) of a point more than 40 um earlier along the path); a continuous stretch outside the vessel body
   longer than 15 um (`longest_gap_um`); a waypoint moved more than 15 um by snapping. A NaN in a measure trips its
   warning. The "bright in every channel" warning is dropped for good (a real 45 um vessel trips it); `brightness`
   stays as a measure.
2. Snapping of waypoints tries 10, 25 and 50 um; a pixel reference used as a waypoint takes its depth from the body
   depth map along the ray (largest depth), not from the brightest voxel. Reason: the local model clicks on the band of
   a wide vessel, 10 to 20 um from its middle, and was refused five times in a row.
3. `trace` returns the ends, the point count and the radius as median, minimum and maximum (the full lists only with
   `--dry-run --points`); `candidates` for the worker is a short table (id, channel, length, along_z, point).
4. `view --block B` without thickness and tiles shows the whole block in 6 tiles; a view says how many candidates lie
   outside its slab. Marks at the same spot keep readable labels.
5. `set_end(..., "leaves_block")` for an end inside its block's cell needs a face within overlap + 10 um whose outward
   normal lies within 60 degrees of the direction in which the segment arrives at that end; the end goes to the
   neighbour across that face. Otherwise it is refused with the direction and the distance the block continues.
6. `claim` takes open blocks only; the orchestrator reopens a traced or reviewed block for rework with
   `blocks reopen BLOCK --note TEXT`. Every command refuses an unknown block id, and numeric options are checked.
7. A pi tool call that times out kills the whole process tree and tells the model that the command may have
   completed.
8. `score --verified` scores verified segments only; precision is None where the box holds no hand-traced length.

### Radius (open at the time of writing)
The radius read about 30 % low on a real vessel about 57 um wide (median 19 um against about 28 um) and jumped from
point to point (8 to 29 um along one vessel); writer C is calibrating it against synthetic solid and hollow tubes of
known radius on the real voxel grid. Until that is done and checked on real vessels, exported radii are not reliable.
The endomucin channel gives a thin, fragmented vessel body at the 99.5th percentile threshold: width is taken from
`sma` where the vessel shows there.

### Session runner
`python -m vessel_trace.worker run --project DIR --job ID [--block B] [--minutes 30] [--note TEXT]` starts one headless
pi session of the local model with the tool `vt` only and the instructions `vessel_trace/pi/worker_prompt.md`, logs
pi's JSON events to `logs/` in the project and prints a summary; `... worker digest LOG` lists the tool calls with
their results. All state is in the store, so a session that stops is continued by starting another one for the same
job. Measured on the first live session: about 12 s per tool call.

## Changes after review 3 (2026-11-30)
These override the text above where they differ. Sources: reviewer 3's second round (command line), fresh reviews
of the store (reviewer 4) and of the geometry (reviewer 5), and three more live sessions of the local model.

### Geometry
1. The vessel body: `body(tube, spacing, threshold, closing_um=0.0, image=None)`. No closing by default (a 9 um
   closing merged vessels lying 4 to 8 um apart). With the image, the lumens of hollow vessels are filled from the
   image itself (a dark basin enclosed by wall in a plane across the vessel, up to 9000 um2), because the z blur
   leaves the top and bottom of the wall without filter response and a wide vessel with a dark lumen was two
   crescents: the path ran in one wall and read a radius of 4 um for a 20 um vessel without any warning. `prepare`
   passes the image and gives the same body to `candidates`; caches carry a version and older ones are refused.
2. Radius. `radius_um` is the outer radius by the quarter rule: on each side of the centre line, across the vessel in
   the direction free of z blur, where the image above the local background falls to 25 % of its running maximum,
   minus 0.674 times the blur sigma sqrt(PSF_XY_UM^2 + voxel^2 / 6); `radius_half_um` is the same at 50 % with no
   shift; both are running medians over 40 um of arc of the points' own values (`radius_point_um`, invalid below
   2 um), and `radius_spread_um` is the interquartile range of those own values. `radius_resolved` is False below
   5 um. On synthetic solid and hollow tubes of 2 to 25 um radius the two rules agree within 0.5 um and with the
   truth within max(15 %, 1.5 um); on real vessels, whose edges are 3 to 4 times softer, they differ by 5 to 8 um.
   Which one matches the hand-traced radii is decided in the pilot; on four hand-traced sheath vessels the quarter
   rule read 0.72 to 0.95 of the hand radius and the half-maximum rule 0.54 to 0.64. PSF_XY_UM = 2.0 is an estimate.
3. `measure_line` and `path` sample the body every 2 um and return `longest_gap_um` and `gap_at`; `in_body_share` is
   computed from those samples. Candidates get `beaded` (the image dips below half between two brighter stretches
   along the line), and `along_z` is: z angle within the cone and (length under 4 x the minimum length, or beaded).
   `snap` and the candidate point go to the middle of the body across the axis.
4. Known limits: the body threshold is the block's 99.5th percentile of the filter response, so in a block
   dominated by bright sheath dimmer vessels fall below it; a lumen stained at about 30 % of the wall with blurred
   top and bottom is not filled; the endomucin channel is not calibrated and gives mostly chains of speckle as
   candidates, so `prepare` takes a minimum candidate length per channel (default sma 40 um, endomucin 80 um).

### Store and score
1. A segment's joins are withdrawn only when it leaves "accepted"; accepting an accepted segment again with only a
   new note or new evidence is no new decision (reviews stay current). Rejecting needs a new note.
2. A block with live controls keeps its status when work is handed in from neighbours, and that work does not
   block its review; retiring the controls opens the block when such work is waiting. "reviewed" means every
   accepted segment has a current verdict, which may be a rejection or "uncertain"; rework goes through
   `reopen_block`. `reviews()` hides reviews of controls unless asked. `void_reviews` refuses a job that is not a
   registered verifier.
3. `leaves_block` takes the direction from the first earlier point at least 10 um from the end, and at a corner the
   best qualifying face that has a block behind it.
4. `score` counts a point at exactly the reach, needs a finite positive tolerance, and the command line passes every
   accepted (or verified) segment to it, so that traces just outside the box match truth inside it.

### Command line and pi tool
1. `accept` of a trace whose stored measures trip a warning is refused unless `--confidence low`. New warnings and
   measures: the path lies on another segment (`overlap_share` above 0.5, `overlap_with`), reversed points (a point
   near one at least 16 um earlier with opposed direction; two or more), a width that jumps along the path
   (`radius_spread_median_um` above half the median radius).
2. `look C [C ...]` (at most 4): one picture, per candidate a panel from above and one from the side. `sN` as a point
   is the middle of segment N. A traced path that leaves the block's work box is cut at the face and the answer
   names the end to mark `leaves_block`; under 40 um inside it is refused.
3. A pixel used as a waypoint takes the body point only when it is at least 3 um deep or within 15 um of the
   brightest voxel under the pixel, and a jump in depth of more than 15 um from that brightest voxel is reported.
4. Storing a segment and planting a control happen under an operating-system lock that dies with its holder.
5. The verifier's `candidates` shows neither disposition nor segment, its views mark every candidate alike, its
   `summary` has no review counts; blob controls come only from dismissed `along_z` candidates that are not selected
   for re-examination; at most 6 live controls per block. Remaining, accepted: a verifier that set out to find the
   controls could still use their ids (always the newest of the block).
6. The session runner starts pi through node directly (`node ~/.pi/agent/bin/pi-launcher.js`), never through
   `pi.cmd`: cmd.exe parsed the task text, so a supervisor's note could run a command. pi runs in the project's `pi`
   folder with its own `.pi/settings.json` (trusted with `--approve`), because a global compaction reserve larger
   than the model's context made pi drop the history every few steps. The pi tool kills the whole process tree on a
   timeout and has an automated test (node harness).
7. `prepare BLOCK --min-length sma:40,endomucin:80`: the shortest centre line that becomes a candidate, per channel
   (at least 20 um; channels not named get 40 um). Without the option endomucin gets 80 um where the project has that
   channel, because that stain is mostly speckle, and every other channel 40 um.
8. The session runner writes pi's compaction budget as a per-model override (`compaction.modelOverrides`, reserve
   40,000 and keep 80,000 tokens for `spark/deepseek-v4.1-flash`), which no ordinary setting can displace, and takes
   the thinking level from `VT_PI_THINKING` (default medium, the owner's choice of 2026-11-30). Served shape and its
   headroom: 8 sequences of 262,144 tokens, each held in full, about 200 tokens/s in total over 8 streams; at most 6
   worker sessions at a time.
9. A shifted (false) control must be known to be false: besides a mean filter response under half its source's, the
   copy may have at most 15 % of its points inside a vessel body and at most 10 % on another segment
   (`FALSE_BODY_SHARE`, `FALSE_OVERLAP_SHARE`); otherwise `control add --shift` refuses it. Found in the pilot
   (2026-11-30): the copy of a very bright vessel passed the response test while lying on a fainter real tube.
10. A control's note is its own ("sma band along x at y~3555, z~3045, about 300 um long, followed in the views and
    checked in the evidence"), not one sentence shared by all controls: the verifier reads notes after its verdict
    (`review reveal`) and in the pilot recognised four controls by their identical note. The control report counts
    the FIRST verdict on each control, so that tell did not change a result.

## Changes after the first pilot batch (2026-11-30)

Three blocks were traced, examined blind, reworked once and examined again (project `pilot3`; report page
`.lavish/vessel-trace-pilot.html`). This section overrides earlier text.

1. A candidate belongs to one block: `prepare` stores it only when its point lies in the block's cell, and
   `score --block` scores the cell. Before, 40 % of the candidates lay in the strip shared with neighbours.
2. Faint thin vessels. `geometry.path(..., tube=)` follows a tube below the body threshold: waypoints move to the
   strongest ridge within 20 um (refused when it does not stand out 4.5 times against the 90th percentile of its
   100 um surroundings), the path stays in a 60 um corridor, and in-body share and gaps refer to the faint tube's
   own body (response of at least 35 % of the waypoints'). The worker uses it as `trace --faint`. `candidates(...,
   faint=True)` adds ridges that stand out locally; `prepare` keeps those of 80 um or more (`--faint-min-length`,
   `--no-faint`) and marks them `faint`. The warnings and the rule "a trace with a warning only at low confidence"
   apply to faint traces unchanged: a faint tube that fades for a stretch is a low-confidence trace.
3. `look` panels are 1.4 times the candidate's extent (200 to 500 um). The overlap of a trace is judged again at
   `accept` and stored. A join may be as far as 1.5 times the larger radius at the joint (25 to 80 um), computed by
   the store. A worker never traces a connector between two ends.
4. Rework: `blocks reopen B --note TEXT` makes TEXT the block's task, shown first in `claim` and `summary`;
   segments with a current rejected or uncertain review and dismissals with a current rejected review are listed as
   rework and block `finish` until settled. `summary` and `finish` give the true counts in one line (`in_short`).
5. Controls: shifted copies are mirrored about their own axis (opposite bends), must lie outside every vessel body
   and off every other segment, and each control has its own note. No true control could be planted in the sheath
   blocks (the hand-traced line runs partly beside the vessel body), so a verifier's hit rate is not measured.
6. `score` gives the radius ratio for both rules per segment (`radius_quarter_ratio_by_segment`,
   `radius_half_ratio_by_segment`); the tables export both median radii. Pilot: quarter 0.75 to 0.77, half 0.51 to
   0.54 of the hand radius. The stored radius stays the quarter rule; no correction factor.
7. Procedure: the orchestrator waits with bounded checks, never on notifications; neighbouring blocks are not
   reworked at the same time; rework hints come only from the verifier's notes on real items.
8. Pictures in the model's history. The model server refuses a request with more than 67 pictures, and pi keeps
   every picture of a session; a second-batch session died on its 68th after 31 minutes. The pi tool's `context`
   handler replaces the oldest pictures by a line of text before each model call: nothing below 55 pictures, then
   the oldest in groups of 25 (groups, so that the server's cached prefix changes rarely), never more than 54 left.
   The session runner reports a session whose last model turn failed as `"ended": "model error"`.

## Changes after the second pilot batch and the fourth review (2026-11-30)

From the second batch (five blocks, project `pilot4`) and a fresh adversarial review of the code changed since the
third review. This section overrides earlier text, point 2 of the section above included.

1. Faint waypoints. A point test cannot tell a tube from a blob (measured on the batch: no measure separates refused
   real waypoints from confirmed dismissals and false controls), so the test only catches clicks on nothing: a
   faint waypoint is refused when the smoothed image at its ridge stands less than `RIDGE_FLOOR` = 4 pixel-noise
   standard deviations of the block above the median of a 30 to 60 um shell around it (noise under 1, real
   background median 2, weakest confirmed vessel point 6.5). The judgement of a faint trace rests with its warnings,
   the evidence picture and the verifier. The faint candidate pass keeps its own threshold.
2. Depth of a click. A click on a view takes the middle of the bright run along its ray (run: samples at or above
   median + 0.5 x (max - median) of the smoothed channel; the run with the largest integral wins), not the brightest
   voxel, and the answer says when a second structure lies on the ray. Steps of 35 to 50 um along z in the mesh
   block came from the waypoints; an image term and a z factor in the path cost were tried and not adopted (the
   steep runs did not shrink).
3. Pictures. Evidence cuts are max(4 x median radius, 120 um) across, at most 300; `look` from above uses a slab of
   the candidate's z extent plus 20 um (40 to 150) and one grey window for all rows; trace ids never cover a mark.
4. Repair. `review verdict sN --verdict confirmed --repair TEXT`: the vessel is confirmed and its line has a defect.
   The worker sees it as `rework_repair` and cannot finish the block while it is open. It is settled when the
   segment leaves accepted, gets a new decision, or one of its ends really changes (state, reason or partner); a
   changed end makes the review stale, so the verifier examines the segment again.
5. New decision. An accept after a review counts as a new decision when class, confidence or note differs; an
   identical re-accept answers "nothing changed". A retrace that replaces a segment under rework is told to reject
   that segment first.
6. Blind review. Segment ids are random numbers from 1 to 999,999 and listings for a verifier are ordered by id (in
   both batches the controls carried the highest ids of their block). A verifier cannot filter candidates by the
   worker's decision, sees no candidate whose middle lies within max(15 um, the radius there) of an accepted line
   (worker's or control), can judge and reveal only what `review list` gives it, gets block, counts and length from
   `summary`, sees no open-end marks, and gets pictures without numbers from its own dry runs. Known weak signals
   that remain: a worker's segment can end at the block face while a control ends inside, and a control's tube
   tends to continue as a dismissed candidate. The control results of the first two batches (16 of 18 sound false
   controls rejected, none confirmed) were obtained before these changes and carry that caveat.
7. Smaller: the verifier that reviewed a block may replace its finishing note (`reviewed_by`, filled for older
   stores from their reviews or events); `review finish` counts candidate verdicts; refusals name `--faint` where
   they named `--no-snap`; `in_body_share` is a ratio of lengths, exactly within 0 to 1.

## Owner decisions of 2026-11-30 and the network proposals

The owner answered the report page on 2026-11-30:
- The endomucin mesh of the gap block (thin tubes in a dense network) is taken to be vessels for now.
- The method for it is an automatic skeleton of the network that the agents check and correct.
- Candidates are listed only where the nerve labels are (sheath, gap, core) plus a margin; a trace that leaves the
  nerve ends there with the reason `leaves_nerve`.
- The radius means the outer wall: the outer edge of the clearest stained signal, as the hand tracing has it. The
  simulation uses that radius as the lumen. Lumen and wall are not told apart.
- The wide lobes, diffuse bands and dots of the other interior blocks stay "no vessel" (the agents' judgement).

What follows from them (lead's design; overrides earlier sections where it differs):

1. **Every candidate carries its own centre line.** A candidate dict has two more keys: `"line"` ((n, 3) points in
   um, in order, `"ends"` are its first and last point, step at most 6 um) and `"meets"` (two lists, one per end:
   the indices, in the returned list, of the other candidates that pass through or end at that end's branch point;
   empty at a free end). `geometry.candidates` fills them from the skeleton it already has.
2. **`vessel_trace/network.py` (writer E, new): `network(...)`** is a second generator of candidates with the same
   dict contract plus `"network": True`. It is made for dense networks of thin tubes (6 to 30 um wide) that the
   block threshold of `candidates` does not reach: on the mesh block b23_7_9 of pilot4 the body covers 2.5 % of the
   voxels in fragments and the faint pass finds nothing (the local 90th percentile is high inside a mesh). The
   method is the writer's to find and to measure; what it must deliver is in point 6.
3. **`prepare` picks the generator per channel** from the project's configuration (`network_channels`, default
   `["endomucin"]`); the other channels keep `candidates`. One generator per channel, never both.
4. **`adopt` (worker).** `adopt cN [cM ...]` (up to four) makes one pending segment per candidate from the
   candidate's own line: measured and warned about exactly like a trace, with the same evidence picture (one row
   of evidence per candidate when several are given). The worker then accepts or rejects each as before. `trace`
   stays for vessels without a line and for lines that are wrong. On accept of an adopted segment the candidate is
   done (as with `--candidates`), and each of its ends whose `"meets"` names a candidate that has an accepted
   segment is joined to that segment by the tool (the answer says so; the worker can set the end again). Ends
   without such a partner stay open and are settled by the worker as before.
5. **Nerve filter.** With a regions file, `prepare` keeps a candidate only when its middle point lies within
   `NERVE_MARGIN_UM = 50` of a labelled voxel (label 1, 2 or 3). A trace or an adopted line whose end stretch lies
   farther out than the margin is cut where it crosses the margin, like at a block face, and the answer names the
   end to close with `leaves_nerve`.
6. **What the network generator is measured on** (pilot4 caches; numbers and pictures go to the lead before the
   command line is wired to it):
   - mesh block b23_7_9: share of the length of the 11 accepted (all verifier-confirmed) endomucin segments within
     10 um of a network line, and the three tubes the verifier names as untraced in the block's note; number of
     pieces, total length, median piece length, share of the length in pieces of at least 40 um;
   - z: no step of more than 10 um in z within 10 um of arc (the click traces stepped 35 to 50 um); the line's
     depth is the middle of the tube, not its top or bottom layer;
   - the three blocks without vessels (b26_7_7, b44_11_9, b48_15_11): total proposed length, which must be small
     against the mesh block's (dots, diffuse bands and lobes are not a network);
   - sheath block b14_3_6: share of the confirmed endomucin segments it covers, against what `candidates` covers;
   - the grid artefact (straight faint lines exactly along x or y) and z streaks of blobs: left out or flagged;
   - time and memory per block (a block must stay under about 3 minutes and 8 GB).
7. **Radius (decided 2026-11-30 from writer C's measurements).** The stored radius is the edge where the profile
   falls to 0.25 of its peak, measured from the tube's own centre, on the side that a neighbour does not widen
   ("centred smaller side"): the centre is the middle between the half-level crossings of the two sides, each
   side's 0.25 edge is measured from it, and the smaller of the two is kept (minus the blur shift).
   - The reference is the hand-traced SURFACE, cut at 218 matched points: the rule reads 1.12 [0.93 to 1.40] of
     its half extent in the direction we measure (half maximum 0.90, mean of sides 1.22, plain smaller side 1.03,
     a 0.1 edge 1.63).
   - The radii of `tree.nodes.csv` are NOT the reference: they are skeletor's ray radius with its defaults (mean
     over rays cast on a sphere), which reads about pi/2 times the surface radius (measured 1.57 to 1.60 against
     the surface; 15.25 on a plain cylinder of radius 10). A correct radius reads about 0.65 to 0.8 of the csv
     radius; `score` says so. Reported to the owner, who decides about the existing tree.
   - Why this combination: the mean of the sides takes in a neighbouring tube (+5.4 to +6.5 um on synthetic tubes
     of 3 to 5 um with a neighbour 4 um away; 1.28 to 1.71 times the half radius on the mesh), the plain smaller
     side loses the offset of a point that lies off the axis (-1.8 to -4.6 um at 2 to 4 um off). The centred
     smaller side stays within 1 um off the axis and 1.5 um beside a neighbour, and reads 1.04 to 1.27 times the
     half radius on the 11 mesh segments (medians 6.5 to 15.6 um).
   - Known limit of every edge rule: a tube lying in a broad faint sheet reads far too wide; only the
     half-maximum radius (stored beside it) resists that.
   - Spread along a segment after the 40 um running median: 0.19 on the hand-matched SMA segments, 0.24 on the
     mesh (upper bounds, they include real taper).

### The network generator as built (writer E, 2026-11-30)

`network(image, origin, spacing, min_length_um=40.0, z_cone_deg=25.0)`; no cached filter is reused.
- Method: the tube filter runs on the image shrunk along z by 1.8 (the measured z over xy width of small dots),
  which undoes the z blur for the filter; the response over the local pixel noise is the SNR. Lines come from
  ridge tracking, not from thinning a mask: seeds at across-axis maxima, steps re-centred on the SNR peak across
  the axis (this gives the depth), stops at weak stretches, sharp turns and at 45 degrees from the horizontal,
  joins where a track runs into an earlier one (a branch point). Free ends bridge gaps of up to 25 um. Short steep
  runs (z streaks) are dropped; steep pieces of 160 um or more are kept and always carry `along_z`. Straight
  stretches exactly along x or y (grid) are cut out, faint straight pieces within 10 degrees of x or y (stripes)
  dropped, and pieces whose SNR is weak over more than 0.4 of their points or varies too much (dot chains) dropped.
- Measured on the pilot4 caches at the chosen operating point (lengths of pieces with their middle in the cell):
  mesh block b23_7_9 188 pieces, 13.5 mm, median piece 55 um; the 11 confirmed segments covered 0.94 in x, y
  (0.73 in 3D; the click lines are off in depth), the three untraced tubes of the block note 0.91 to 1.00; no
  level line steps more than 10 um in z within 10 um of arc; line depth within 6 um of the middle of the bright
  run for 96 % of points. Blocks without vessels: b26_7_7 4.1 mm (dot clusters), b44_11_9 0.4 mm, b48_15_11
  0.7 mm. Sheath b14_3_6: 211 level pieces (13.4 mm) plus 81 flagged steep ones; confirmed endomucin segments
  covered 0.97 with the flagged pieces (0.79 without; `candidates` 0.52). 8 to 61 s and about 1.1 GB per block.
- Known limits, by the writer's own look: about two thirds of the proposed length lies on visible tubes; of about
  55 visible tube stretches in six slabs of the mesh about 20 have no line or a short one (faint curved tubes at
  the level of the noise ridges); the dot block keeps 4.1 mm of lines on dot clusters, and no per-piece measure
  tried separates those from dim tubes (connected length, weak share, blob measure, brightness of the side strips,
  wide bright patches); grid lines that wiggle where they cross tubes are not caught; the dot-chain rule rests on
  the one dot block and has no synthetic test. In sheath blocks half of the line length lies inside bright lobes;
  a rule on the brightness of the side strips may cut those and is not built.
- `"prominence"` and `"low_contrast"` (after batch 3, 2026-11-30). Per line point, base = the higher of the two
  minima of the horizontal across-profile within 25 um on each side. Every piece carries "prominence", the median
  along the line of (line - base) in pixel-noise standard deviations, one decimal. A piece is flagged
  `"low_contrast": True` (no band of its own in bright surroundings, as inside a wide bright patch or along its
  edge) when the prominence is below 5 and the base stands more than 2 above the block's 20th percentile (faint
  tubes on dark ground stay unflagged). The flag is a warning for worker and verifier and never drops a piece.
  Width measures (half-maximum width, cross-section diameter, side strips relative to the line) did not separate:
  the confirmed lines of b13_11_8 lie in broad bright surroundings too.
- Both thresholds were fitted on the first-pass verdicts of two blocks of one batch (pilot5, b13_11_8 and b23_7_9:
  31 rejected and 66 confirmed lines) and must be checked on the next batch's dense blocks before anyone relies on
  them. A wrong flag is cheap, which is why 5 and not 4. On those verdicts the flag marks 20 of 31 rejected and 3 of
  34 uncertain lines of b13_11_8, none of its 25 confirmed, 1 of 39 confirmed and none of 12 uncertain in b23_7_9,
  and none of the 7 dismissed candidates the verifiers called real tubes. 11 of the 31 rejected lines of b13_11_8 are
  not caught: they stand 5 or more noise standard deviations above both sides.
- Pieces flagged in the cell: b23_7_9 35 of 191 (1.9 of 14.3 mm), b13_11_8 65 of 199 (4.5 of 13.6 mm), b15_3_6 45
  of 230, b26_7_7 20 of 84 (the dot-cluster lines mostly have a band of their own over dark ground), b36_9_9 6 of
  17. By the writer's own look about half of the mesh's flagged pieces lie on real tubes beside a junction or a
  close neighbour (one side of the profile does not drop within 25 um); the rest lie in faint diffuse areas or a
  bright patch.
- After review R5 (2026-11-30): a track that comes back to its own earlier part stops there, so a closed ring of
  tube (which used to make `prepare` hang) is traced once round and returned as two arcs, cut where its track
  started and half way round, that meet each other at both ends (`meets` [[j], [j]] on each); no piece meets itself,
  and `accept` joins the two arcs with the existing rules. A side branch on a ring ends on one of the arcs. One half
  of a track longer than 20000 steps raises RuntimeError naming the seed. Short pieces are judged by connected
  group: pieces are linked where an end of one meets the other anywhere along it (the `meets` relation read both
  ways); a group shorter than min_length_um in total is dropped as a speck, and every piece of a longer group is
  kept whatever its own length (a T of two 33 um pieces stays whole; `meets` itself stays end-based). Pieces shorter
  than min_length_um / 2 are dropped before, so no returned piece is under 20 um at the default. On the pilot5 caches
  (whole cache boxes) the group rule removes 180 of 704 pieces in b23_7_9, 149 of 662 in b13_11_8 and 331 of 914 in
  b15_3_6, keeping 524, 513 and 583 (before the review 516, 498 and 569); of the kept pieces 99, 120 and 192 are
  shorter than 40 um (8, 15 and 14 of them have no meets of their own and stay because a piece of their group ends on
  them); none is under 15 um. The loop rule changes no piece in these blocks.

## Geometry (writer C), 2026-11-30, late

### Straightened planes at a kink
`straighten` smooths the direction of its rotation-minimising frame along the line, with a Gaussian of
half_width_um / 3 (`_frame(..., turn_um)`; `cross_sections` keeps the line's own direction). Before, at a sharp hook,
the frame turned within one step, so the far rows of neighbouring columns sampled up to 27.5 um apart and the planes
showed vertical streaks (pilot5 s91886, points 1 to 3). Now the largest jump between neighbouring columns is 4.7 um on
a synthetic 90 degree hook, and the streaks are gone on s91886. Test: `test_straightened_planes_turn_smoothly_through_a_kink`.

### Known limit: wide vessels
The vessel body misses wide sma arteries (40 to 70 um across in the blurred image, mottled interior) in the sheath
blocks. Example: the artery of pilot5 b15_3_6 along hand nodes 1759, 1731, 1705. On its own axis (the
brightness-weighted centroid of its cross-section every 10 um, x 7650 to 7760) only 0.33 of the axis lies in the
body, the longest gap is 39 um, and the centre lines near it run on its walls (13 to 25 um off the axis). Writer D met
it as a refused true control, a trace that stops at x 7705 and an in_body share of 0.74.

Cause (measured; scripts hole.py, per_scale.py, real_scales.py):
- Not saturation: the artery reads 750 to 1950 counts, its crop's maximum is 7476; its bright neighbour is the one
  near saturation.
- The tube filter's scales stop at 9 um. A 50 to 70 um vessel with soft edges and a mottled interior is no single
  tube at those scales: its response on the hand line is 0 to 93 (median 1) against a threshold of 136. It reaches
  the threshold only at scales 15 to 20 um (about 1.5 times it).
- The threshold is one percentile (99.5th) of the largest response over the scales in the block. Adding scales does
  not help: with scales 3, 5, 9, 15, 24 the percentile rises from 136 to 371 (the broad bright structures dominate the
  large scales), and the artery's hand line is then 0 % in the body.

What was tried, and how each failed (on a copy of the package, scratch `trace\C\pkg`; nothing went in):
- More scales alone: as above.
- A normalised body: at each scale the response over the structure's height (image smoothed by sigma / 2 minus a
  local 20th-percentile background in 120 um cubes), scales 3 to 24 um, body where the ratio is at least k = 0.12 and
  the height at least m = 10 pixel-noise sigmas (`vessel_score` in the copy). Distributions: a tube at its matched
  scale reads 0.25 to 0.31 whatever its width or brightness; lobes and diffuse masses 0.06 to 0.07 (median of their
  bright voxels); the faint verified sma segments 0.20 and up at 21 sigma and higher. Simple form: the artery's axis
  0.91 in the body, but in synthetic scenes the dark gap between a wall-stained wide vessel and a brighter neighbour
  joins them. With an own-brightness rule (a voxel must reach half the structure's height, except inside an image
  basin) the neighbours stay apart, but the artery's mottled interior breaks up: axis 0.55 in the body, longest gap
  60 um, one line of 57 um at 7.7 um off the axis. A wall-stained vessel 60 um wide with a 3 um wall is not found at
  m = 10 (a thin ring is a plate at small scales, and smoothed at 24 um its centre stands 11 counts above the
  background); m = 5 finds it but triples the sheath volume in the body.
- A region body for wide vessels: the image smoothed by 6 um, height above the local background of at least 20
  noise sigmas, split at saddles by a marker watershed (markers of 5 to 20 sigma dynamic, regions merged again where
  the saddle is at least 0.85 of the lower peak), parts at least 8 um deep, joined with the thin-tube body of today.
  The artery's axis is 0.96 to 0.97 in the body (gap 4 to 6 um) and it stays apart from its neighbour, but the region
  takes in the whole moderately bright tissue band the artery lies in, so the centre lines run 18 to 26 um off the
  axis. At 30 sigmas the region breaks into short pieces, none long on the axis.
- At x 7740 the artery and its saturated neighbour touch in the image: across the gap the smoothed image falls only
  to 807 between 1041 (artery) and 2940 (neighbour), 78 % of the artery's level. Any body by brightness joins them
  there unless it is split at that saddle.

Findings on the side:
- In the interior blocks the sma thresholds of today (6 to 11 counts) lie below the pixel noise (10 to 17 counts):
  the sma body and candidates there are the top half percent of noise and texture. No interior block of pilot4 and
  pilot5 (b13_11_8, b23_7_9, b26_7_7, b36_9_9, b44_11_9, b48_15_11) has an accepted or confirmed sma segment.
- The flat sheets of the basin fill: see the next section.
- Any new body also changes endomucin tracing: its candidates come from `network.network`, but snap, trace, path,
  the measures of adopt and the cut use the channel's cached depth.

Open idea: a region whose extent is relative to its own peak (each watershed region down to a fixed share of its
own robust peak brightness, a half-maximum extent), so that the band of tissue around an artery stays out. Risk: the
mottled interior dips below half of its brightest spots.

### Known limit: flat sheets from the basin fill
`body` fills the lumens of wall-stained vessels from image basins: in the planes normal to x and to y, the dark
pockets a brighter ring encloses (deeper than BASIN_NOISE noise sigmas), grown by LUMEN_GROW voxels and kept where
they touch the body. In texture (the sheath, diffuse tissue) a dark pocket that merely touches a vessel is filled as
well; filled in one or a few planes it is a flat sheet, and its centre line is a straight false vessel lying in one
plane along x, y or z. Counts of such sma candidates (longer than 25 um, under 3 um thick across x or y) in the cells:
b15_3_6 3, b14_3_6 2, b13_11_8 4, b26_7_7 3, b36_9_9 1, b23_7_9 0. The workers dismiss them at the cost of a look.

The fill is left as it is, because much of the body of real vessels depends on it, the endomucin body above all: in
b15_3_6, b14_3_6, b23_7_9 and b13_11_8 its share of the block (0.019 to 0.033) falls to 0.006 to 0.011 under the
first cure below. Two cures were measured against the body of today (scripts cure_table.py and runon_table.py; copy
`trace\C\pkg3`, with a test of a flat gap beside a vessel next to a true lumen):
- the ring of a basin must be touched by the body on opposite sides (decided per 3D part), and in-plane fills over
  100 um2 must run on into the next plane: flat candidates 3 to 1 (b15_3_6), 2 to 1 (b14_3_6), 4 to 0 (b13_11_8), but
  the sma body of the sheath blocks halves, the hand tree in the body of b14_3_6 falls from 1.00 to 0.92, lines inside
  real wide vessels go (cure_gone_b14_3_6.png, cure_gone_b15_3_6.png), and confirmed segments would be wrongly warned:
  s304440 (in_body 0.83 to 0.77), s4 (1.00 to 0.60, gap 175 um), s23 (0.89 to 0.66), s26 (0.98 to 0.40), s39 (0.93 to
  0.80, gap 32 um), s631963 (0.93 to 0.51);
- the run-on condition alone: milder (flat 3 to 2, 2 to 0, 4 to 2), but s26 still falls from 0.98 to 0.49 with both
  warnings, and s52 from 0.46 to 0.39.
A rule on the candidates instead (drop a line lying in one axis plane) was declined by the lead: it sits too close to
real vessels that run level in the slab.

### Where the material is
The scratch folder (`...\scratchpad\trace\C\` of the session of 2026-11-30) is not permanent: a reboot or a cleanup
may clear it. It holds the scripts (hole.py, per_scale.py, real_scales.py, features.py, dist.py, dist2.py, table.py,
region.py, region_try.py, artery.py, cure_table.py, runon_table.py), their outputs (table_out.txt,
cure_table_out.txt, runon_out.txt), the pictures (b15_artery_final.png, region_b15.png, cure_gone_b14_3_6.png,
cure_gone_b15_3_6.png, streaks_today.png, streaks_smooth.png, thick_artery_s91886_smooth.png) and three package
copies: `pkg` (the normalised body, `vessel_score`), `pkg2` (the streak fix, now in the repository) and `pkg3` (the
basin cure). Worth keeping if someone continues: pkg\vessel_trace\geometry.py (the normalised body and the basin
cure), region.py (the region body with the saddle split), features.py and dist.py (the distributions of ratio and
height), table.py and cure_table.py (the before / after tables), and the pictures named above.

## Owner decisions of 2026-12-01

- A fourth pilot batch runs on the tools as they stand after the two code reviews of 2026-11-30 (project
  `pilot6`). It is the first batch in which a planted control cannot be told from a worker's line before the
  verdict, and it tests the `low_contrast` flag on dense blocks it was not fitted on.
- In a large run the verifier examines every accepted segment and a sample of the dismissed candidates, not all of
  them. (In the three pilot batches no real vessel was lost among dismissals that were never looked at: all 614
  dismissals of the third batch were made after a look.)
- The radii of the hand-traced tree are recomputed (the stored ones come from rays cast in all directions and
  averaged, which reads about pi/2 times the radius of a tube). New files go beside the old ones; until the owner
  has seen the comparison, `score` still compares against the old radii and its radius ratio is read with that in
  mind.
- The tracing package is committed on the branch `netflow-oxygen-solvers`.
- The work on wide vessels stays parked ("Known limit: wide vessels" above).

## Owner decisions of 2026-12-02

- The wide bright columns and bands of the endomucin stain inside the nerve (40 um and more across, a lattice about
  100 um apart, seen in the core and gap blocks of the fourth batch) are septa around the nerve fibre bundles, not
  vessels. They are not traced; a vessel inside or along one counts when it shows as a band of its own. The worker
  prompt and the verifier brief say so.
- The owner labels a set of 40 lines of the fourth batch (vessel / vessel but the line is partly off / not a vessel
  / cannot tell). The set mixes lines the agents confirmed, doubted and rejected, four dismissed candidates the
  verifier took for real, two worker lines on the hand tree, one true and one false control; the page shows them
  in random order without the agents' verdicts. The labels are the standard against which the worker's and the
  verifier's errors inside the nerve are counted.
- A fifth pilot batch waits for these labels.
- Tree radii: the recomputed radii are adopted, with the boundary flows recomputed from them. With the final rule
  of `scripts/recompute_tree_radii.py` (2026-12-03: each segment stores the mean radius along it; tips from
  measured nodes) the inflow is 9,806 nl/min in place of 15,704. The mass of nodes above 150 um radius stays in
  the tree and is flagged in the report.

## Owner decisions of 2026-12-03 and the chain rule

- The owner labelled the 40 lines; after a second look the set holds 12 vessels, 24 lines that are no vessel and
  4 that cannot be told from pictures (labels, key and scripts: `E:\LivingEye\vessel_trace_projects\labelset_20261202`,
  file `owner_labels_rev1.json`). Against it the verifier's first "confirmed" is right for 4 of 8 decided lines,
  "uncertain" for 3 of 14, "rejected" for 0 of 7; about 23 % of the 256 judged worker lines inside the nerve are
  vessels. A second reader who saw only the pictures agreed with the owner on 23 of 38 lines, near chance on lines
  shorter than 130 um.
- What length says (fourth batch, 811 worker lines inside the nerve, 776 of them adopted network pieces): the median
  line is 60 um long and 93 % are shorter than 130 um; 425 ends are closed as "fades" and only 39 lines are joined
  to another. Lines of 200 um and more: 9 of 9 judged ones confirmed at the first verdict, 2 of 2 labelled ones
  vessels. Lines shorter than 80 um: 23 of 151 confirmed, 3 of 19 labelled ones vessels. Nobody, agent or person,
  judges a single short piece reliably; everybody judges a long run reliably.
- The owner asked for the chain rule (2026-12-04). It overrides the text above where they differ.

### The chain rule

A **chain** is a set of accepted segments connected through joined ends (`ends.state = "joined"`, the other segment
accepted too). Its length is the sum of its members' centre-line lengths. A chain is **anchored** when one of its
members' ends is closed with the reason `leaves_nerve`, `leaves_volume` or `image_edge`. A chain **counts** when it is
anchored or at least `CHAIN_MIN_UM` = 200 um long; the segments of a chain that does not count are **fragments**.
An end that leaves the block does not anchor a chain: the length of the neighbour block's segments is added once
they are joined.

Only chains that count are vessels of the data set:
- The worker still accepts and adopts single pieces, and every answer that changes a chain says how long the chain is
  and whether it counts. A fragment stays in the store as an accepted segment (the neighbour block or a rework round
  may complete it), but it is not reviewed, not exported and not counted. The worker's task changes from "decide each
  candidate" to "grow each vessel": after accepting a piece it follows the tube from both ends (the next network
  pieces along it, or `trace` onward), joins what continues, and closes an end only when the tube ends there.
- The verifier judges chains. `review list` gives the chains that count, `review evidence --chain` shows a whole
  chain in one picture, and one verdict can cover all members of a chain. Fragments are not shown to the verifier
  and not drawn in its views, so a real tube under a fragment is found by its search for missed vessels and comes
  back to the worker as a place to extend.
- Verified and exported: a segment is exported with `verified_only` when it is verified and the chain it forms with
  the other verified segments counts. A rejected member can split a chain into fragments.
- Controls are chains too: a false control is the shifted copy of a whole counting chain of the block with its joins;
  a true control is a piece of the hand-traced tree of at least `CHAIN_MIN_UM`, cut into joined pieces of 60 to 150
  um. Paths through blobs are no longer planted: a blob cannot reach the minimum length, the rule itself keeps it
  out. Before its verdict the verifier cannot tell a control chain from a worker's chain.

Known costs, to be measured in the fifth batch: a real vessel that shows only over a short stretch is not counted
(the owner's labels hold four such lines, 68 to 89 um); a chain of pieces along a septum can reach 200 um, so the
width rule and the verifier still have to stop it; the worker needs more steps per vessel.

### Store (writer B)

- `CHAIN_MIN_UM = 200.0`, `ANCHOR_REASONS = ("leaves_nerve", "leaves_volume", "image_edge")`.
- `Store.chains(block=None, verified_only=False, reveal_controls=False) -> list[dict]`: the chains among the accepted
  segments (with `verified_only` among the verified ones; a join counts only when both segments are in the set).
  Controls form chains only among themselves; with `reveal_controls` they are left out, else they are listed like
  any chain. `block`: the chains with at least one member in the block. Each chain: `"chain"` (the member id with
  the smallest id number), `"members"` (ids in id-number order), `"blocks"`, `"length_um"`, `"length_by_block"`,
  `"anchored"`, `"counts"`, `"short_by_um"` (0 when it counts), `"open_ends"` (ids of member ends in the state open
  or leaves_block).
- `Store.segments` rows of accepted segments gain `"chain"`, `"chain_length_um"`, `"counts"` (chain among the
  accepted) and `"exported"` (verified and its chain among the verified counts); other statuses carry None / False.
- `Store.summary` gains `"chains": {"counting", "fragments" (chains), "counting_segments", "fragment_segments",
  "counting_length_um", "fragment_length_um"}` and `"reviews"."exported"`; `"unreviewed"` counts only segments of
  chains that count.
- `review_block` asks for a verdict on every accepted segment of a chain that counts, not on fragments. `add_review`
  refuses a verdict on a fragment ("... is a fragment of a chain of N um; only chains of 200 um or anchored ones are
  judged").
- `Store.add_reviews(job, targets, verdict, reason, evidence) -> list[dict]`: the same verdict on several segments
  in one transaction (the chain verdict); all or none.
- `_graph`, `export_tables`, `export_swc`: with `verified_only` the exported segments, else the accepted segments of
  chains that count; fragments never.
- `control_report` adds per control chain the verdicts of its members: a control chain is `confirmed` when every
  member is, `rejected` when at least one member is rejected and none confirmed, else `mixed` or `uncertain`.

### Command line and pi tool (writer D)

- Worker answers of `accept`, `adopt`, `end` and `reject` carry `"chain": {"id", "members", "length_um", "counts",
  "short_by_um"}` for every chain they changed, and for a fragment a `"next"` text that names its open ends and
  their continuations.
- `chains --block B` (worker, orchestrator): the chains with a member in the block; for each that does not count its
  open ends with **continuations**: pending candidates of the same stain with an end within 60 um of the open end
  that lie ahead of it (direction from the end outward, cosine at least 0.5 to the offset when the offset exceeds
  10 um, and to the candidate's own direction away from that end), nearest first, at most three, and accepted
  segments whose line or end lies within the store's join limit.
- `adopt`: two adopted lines, or an adopted line and an accepted segment, whose ends lie within 25 um and continue
  each other (cosine of the two outward directions at most -0.5) are joined by the tool, as joins at branch points
  are. A join between ends farther apart than 25 um is refused unless the stain continues between them (the measure
  of the `fades` check on the straight connection); the refusal says to `trace` between the ends.
- `blocks finish` works with fragments in the block; its answer gives the chain counts.
- Verifier: `review list --block B` gives `"chains"`: per chain that counts and has a member of the block without
  this verifier's current verdict: `"chain"`, `"length_um"`, `"members"` (the block's members, each as a segment was
  listed before) and `"elsewhere_um"` (length in other blocks). `review evidence --chain sN`: the evidence picture
  along the longest path through the chain's members in the block (member polylines put end to end in path order;
  side branches keep their own `review evidence sM`). `review verdict --chain sN --verdict V --reason T --evidence
  ...` records V for every member of the block that has no current verdict of this job (`--repair` only with a single
  segment); the rule that a `confirmed` needs opened views from above and from the side holds for every member.
  Fragments are not drawn in a verifier's views and not listed for it.
- `control add`: a false control copies a whole chain that counts (members and joins) with one shift; a true control
  is cut into joined pieces of 60 to 150 um (lengths drawn with the project's control seed); the blob-path kind is
  refused with the reason above.
- `score` reads the exported tables, so it scores chains that count.

### As built (2026-12-04), where it differs from the text above

- Control chains are planted with one store call, `Store.add_control_chain(job, block, control, members, joins,
  end_reasons)`: every member and join, or nothing. `add_segment(control=...)` runs through the same code.
- A false control is not a member-for-member copy: it is the chain's longest path, with 1 to 3 points trimmed off
  each end, cut into new pieces. A copy with the source's own member lengths and point counts could be matched to
  the worker's chain beside it in the verifier's list. Both control kinds are cut into pieces whose lengths are
  drawn from the member lengths of the block's own counting chains (60 to 150 um when the block has fewer than
  five such members; the answer's `piece_lengths` says `block` or `default`), resampled to 8 um. The draw is seeded
  from the line and the block (there is no project-wide control seed), over the sorted pool of lengths, so the same
  call gives the same pieces.
- `review list` names a chain by its smallest member in the block and gives its length in the block only, without
  `elsewhere_um`: a name or a length from another block would mark the chain as the worker's.
- `review evidence --chain` draws a member only up to the branch point where the path leaves it (`cut_at_branch`).
- The rule that a `confirmed` needs views of the verifier's own (from above and from the side, at most 330 um wide
  and 60 um thick, among them views without traces, together holding 90 % of each member) is enforced by the tool
  for single segments and for chains. That the views were opened stays a rule of the brief.
- The gap check of a join (25 um up to the store's join limit) passes when the tube response on the straight
  connection is at least half of the line's own over its last 20 um, or the vessel body covers at least half of the
  connection.
- Segments store their length (`length_um`); older stores are measured once on opening.
- The older tests of store and command line run with `CHAIN_MIN_UM` lowered by a fixture (their volumes are too
  small for a 200 um chain); the chain rule's own tests use the shipped 200 um.
- Known tells of a worker's chain before the verdict, accepted and counted per batch by the orchestrator: a listed
  chain shorter than 200 um in the block (it counts through another block or an anchor), and a chain that branches
  (control chains never do).
