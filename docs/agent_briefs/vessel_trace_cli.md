# Brief: writer D, command line and pi tool of the vessel tracing toolkit

Read first, in this order: `docs/agent_briefs/COMMON.md` (its scratchpad path is out of date, use the one below),
`docs/vessel_trace_spec.md` (whole), then the code you build on, completely: `vessel_trace/volume.py`,
`vessel_trace/views.py`, `vessel_trace/geometry.py`, `vessel_trace/store.py`, `vessel_trace/score.py` and their tests.
Those modules are finished and reviewed by their writers; where the code and the spec differ, the CODE is the
contract (the writers' accepted deviations are in their docstrings). Do not edit them: if one of them blocks you,
report it to the lead.

You write: `vessel_trace/cli.py`, `vessel_trace/__main__.py`, `vessel_trace/pi/vt.ts` (the pi extension),
`tests/test_vessel_trace_cli.py`. Scratch folder:
`C:\Users\Tien\AppData\Local\Temp\claude\ba3b6f2279d88ffc\0d24e469-f75f-419f-8e0e-a51304298ffe\scratchpad\trace\D\`
Rules as in `docs/agent_briefs/vessel_trace_writer.md` section "Rules specific to this task" (only your files, ruff
only on your files, no sub-agents, no commits, no network, no new dependencies).

## Who uses the command line
Three roles (spec section "Roles and verification"): a WORKER (a local vision model inside the pi agent, whose only
tool is this command line: it gets no shell), a VERIFIER and an ORCHESTRATOR (Claude agents that call it from a
shell). The worker is the hard user: it reads every output literally, it cannot see anything the output does not
say, and it cannot give exact coordinates from a picture. So: short JSON with plain key names, every refusal says
what to do instead, every picture a command makes is listed in the output, and every place can be named by a
reference instead of numbers.

## General contract
- `python -m vessel_trace COMMAND ... [--project DIR] [--job ID] [--role worker|verifier|orchestrator]`; defaults from
  the environment variables `VT_PROJECT`, `VT_JOB`, `VT_ROLE`. A missing project, job or role is an error.
- Standard output: exactly one JSON object (strict JSON: no NaN, arrays as lists, numbers rounded to 0.1 um or 3
  significant digits where that loses nothing). Failure: `{"error": "..."}` and exit code 2; an unexpected exception
  is also reported that way (with its type), never as a traceback on standard output.
- Key `images`: list of absolute paths of the PNGs the command wrote (empty when none). Pictures go to
  `views/<job>/` in the project folder, named `v1.png`, `v2.png`, ... (the view id is the stem; sidecars beside them).
- Every command is allowed for some roles only (table below); a refused role gets an error naming the role that may.
- Import cost matters (each call is a new process): import scikit-image, scipy and the geometry module only inside
  the commands that need them. Report the wall time of `summary`, `view` and `trace` as separate processes.
- Point references, accepted wherever a point is expected: `x,y,z` in um; `cN` (middle of candidate N); `cN:0`,
  `cN:1` (its ends); `sN` (middle of segment N, by length), `sN:0`, `sN:1` (its ends); `vN:PX,PY` (pixel of view N, resolved with `views.click`,
  so the depth is that of the brightest voxel along the ray; in `trace` and `snap` the depth is the ray sample deepest
  inside the cached vessel body of the traced channel, within the slab of the tile under the pixel, ties nearest the
  slab middle; that body point is taken only when it is at least 3 um deep or within 15 um of the brightest voxel,
  else the brightest voxel). An unknown reference is an error that lists the forms.

## Commands
Orchestrator only:
- `init --image P [--channels sma:0,endomucin:1,lyve1:2] [--regions P] [--truth-nodes P --truth-segments P]
  [--block-size 500] [--overlap 40]`
- `blocks make --labels 2,3` | `blocks list [--status S]` | `blocks release BLOCK` | `blocks reopen BLOCK --note TEXT`
  (a traced or reviewed block is claimed again only after it is reopened; refused while it holds live controls)
- `job add NAME --as worker|verifier|orchestrator` (`init` registers its own job as orchestrator)
- `prepare BLOCK [--channels sma,endomucin] [--percentile 99.5]`: reads the block's work box (cell plus overlap) plus
  a 60 um margin at 3 um isotropic for each channel, runs `geometry.tubeness`, takes the threshold as that percentile
  of the response inside the work box, runs `geometry.candidates`, stores the candidates whose point lies in the
  block's own cell (low <= point < high; the overlap strip belongs to the neighbour as well), and writes the arrays the later commands need (image, response, direction per channel, origin,
  spacing) to `cache/BLOCK.npz` in compact types (at most about 150 MB per block; say what you chose and what it costs
  in accuracy). When the block already has candidates it only rebuilds a missing cache. Output: counts per channel,
  how many are `along_z`, the threshold.
- `control add --block B (--truth | --shift SEGMENT | --blob CANDIDATE)`: plants one control segment (spec). `--truth`:
  the longest piece of the hand-traced tree inside the block's work box that no accepted segment already covers,
  traced with the worker's own tools (waypoints every 60 um along it, both ends included, snapped, `geometry.path`)
  and stored with the measured line and radius (true control); a piece whose trace trips a warning or leaves the
  hand-traced line by more than its radius is refused (the refusal says which) and the next longest is tried.
  `--shift`: a copy of an accepted segment, turned 5 to 12 degrees about its middle around a direction perpendicular
  to its axis and with 1 to 3 points cut off each end (all from a hash of the segment id and the block, so repeatable),
  moved max(60 um, 3 radii) perpendicular to its mean direction: the emptiest copy (lowest mean filter response, below
  half the segment's own) that `measure_line` can measure, stored with the radius `measure_line` gives it (false
  control). `--blob`: `geometry.path` between the snapped ends of an `along_z` candidate, as a worker tracing the blob
  would get it (false control; refused when it cannot be traced or is under 40 um). A line without any measurable
  radius is refused (no worker could have traced it). Controls are planted only in traced blocks with at least one
  real accepted segment ("a control would be the only segment of the block"), at most 6 live controls per block;
  `--blob` only from a dismissed along_z candidate that `reexamined()` does not select for the verifier. The
  control's evidence PNG is named after its id in the block worker's folder; the id is reserved under the project's
  segment lock, under which every segment of the command line is stored, so no worker's segment can take it in
  between. The lock is an operating system lock on segments.lock (it dies with its holder); the file says "holding
  PID" or "free", and a holder that finds "holding" removes the hidden control pictures and the evidence pictures of
  ids never stored. A command that has to wait for the lock says so once on standard error. The
  control gets the same measures a traced segment gets (below). `control report [--block B]`, `control retire
  BLOCK`, `review void REVIEWER --block B --reason TEXT`.
- `export (--swc P | --tables NODES SEGMENTS) [--all-accepted]`; `score --block B | --box x0,y0,z0,x1,y1,z1
  [--tolerance 15] [--verified]` (passes accepted segments, or only verified ones with --verified, with controls
  revealed so that `score` drops them; all of them, not only those touching the box: the score clips by itself).
  `blocks reopen` prints the block, `reopen_note` and `was`.
Worker only:
- `claim [BLOCK]` (the next open block or the named one; refused while this job holds another block), `finish BLOCK
  --note TEXT`.
- `dismiss CANDIDATE [CANDIDATE ...] --reason TEXT`.
- `trace POINT POINT [POINT ...] --channel NAME`: `geometry.path` through the points on the cached arrays of the block
  this job holds (error when a point lies outside them), stored as a PROPOSED segment with measures: length_um,
  tortuosity, mean and smallest contrast, the weakest point, mean radius, radius_measured, in_body_share,
  self_overlap_share (share of points within max(radius, 8 um) of a point more than 40 um earlier along the path),
  longest_gap_um and gap_at (the longest stretch of the path outside the vessel body and its middle), overlap_share
  and overlap_with (the share of the path within max(radius, 8 um) of the accepted or proposed segment, of any block,
  that holds most of it, and that segment; live controls count like the accepted segments they look like, since
  leaving them out would mark them),
  z_angle_deg, along_z_share, and for every channel of the project the mean level-0 image value along the path over
  the median in a shell 3 to 5 radii around it (`brightness` per channel). Waypoints are snapped first, searching 10,
  then 25, then 50 um (`--no-snap` keeps them); a waypoint moved more than 15 um (for a pixel: from the brightest voxel under it, in 3D) is named in a warning,
  which for a pixel says how much deeper or higher it went; a path that leaves the block's work box (with 5 um
  tolerance) is cut: the longest run of points inside is kept, measured again with `measure_line` and stored, and
  `cut_at_block_face` names each cut end with its point and "mark that end with `end sN:K --state leaves_block`"; a
  path with less than 40 um inside is refused ("the tube lies outside block B: it belongs to the neighbouring
  block"); a dry run behaves the same; when none of
  the radii finds a vessel middle the refusal says how far and where the nearest vessel body is (within 150 um), and
  that a candidate reference of another channel than the traced one is one. Output: the segment id, the measures,
  `warnings` (plain sentences, one per tripped rule:
  self_overlap_share above 0.1 or reversed_points (points within max(radius, 8 um) of a point at least 16 um back
  whose direction is opposed) 2 or more (waypoints out of order); radius_spread_median_um above half of
  radius_median_um (when the geometry gives radius_spread_um and radius_half_um; their medians are stored; a
  geometry longest_gap_um and gap_at replace the command line's own); overlap_share above 0.5 (the tube is already traced);
  along_z_share above 0.5; length under 40 um; a stretch
  outside the vessel body longer than 15 um (says where); in_body_share under 0.8; radius_measured under 0.7;
  smallest contrast under 1.5; a missing or NaN in_body_share, radius_measured or contrast trips its rule. The earlier
  rule "brightness above 3 in every channel" was dropped by the lead: a real 45 um vessel tripped it; `brightness`
  stays a measure), `ends`, `n_points`, the radius as
  {median, min, max} (the full point and radius lists only with `--dry-run --points`), and one evidence PNG
  (`views/<job>/sN_evidence.png`): two maximum projections of the neighbourhood (along z and along y,
  path drawn), the two straightened planes, and the 8 cross-sections, each panel labelled.
- `accept SEGMENT --class C --confidence K --note TEXT [--candidates c1,c2,...] [--evidence v3,v7]` (the trace's
  evidence PNG is always attached; the listed candidates become accepted with this segment; refused when the stored
  measures trip a warning, unless --confidence low: the refusal lists the warnings and says to trace the parts on
  each side of a gap separately, to reject, or to accept with --confidence low and say in the note why the warning is
  wrong), `reject SEGMENT --note
  TEXT`, `end END --state joined --other SEGMENT | --state leaves_block | --state closed --reason R`.
Worker and verifier:
- `view` with the keys of `views.render` as options (`--centre POINT` or `--block B` for the block centre, `--normal`,
  `--width`, `--height`, `--thickness`, `--tiles`, `--channels`, `--window`, `--smooth`, `--size`, `--outline`) plus
  `--marks auto|candidates|ends|all|none|LIST` (default auto: at most 12 of the open ends and pending candidates in
  the slab, ends first, then not along_z by length, then along_z; the output names the ones left out and, as
  `candidates_outside_slab`, how many lie in the field but beyond the slab's depth; `along_z` candidates in red) and
  `--traces` (default on). `view --block B` without --thickness and --tiles shows the whole work box in 6 tiles along
  the normal. Numeric options are refused unless finite and in range; `--normal` is x, y, z or three numbers not all
  zero. Output: view id, image, the marks that were actually drawn with their ids, and what the view shows in words
  (centre, direction, size, slab range).
- `look CANDIDATE [CANDIDATE ...]` (at most 4, every role): one picture, one row per candidate, from above (normal z)
  and from the side (normal y or x, whichever is farther from the candidate's axis), 200 um wide, slab 40 um,
  centred on the candidate, sma and endomucin together when both are prepared, the candidate marked, traces drawn,
  both panels at the same scale with their own ticks and a caption ("c12 from above: x right, y down"); 4 rows fit in
  about 1700 px. The picture is one view id; its sidecar holds each panel's sidecar in the picture's pixels, so
  `vN:PX,PY` and `click` work on every panel. Output: per candidate id, channel, length_um, along_z, z_angle_deg, row
  and windows.
- `click VIEW PX PY [--channel NAME]`, `profile CHANNEL POINT POINT`, `snap POINT --channel NAME [--radius R]`
  (without --radius it searches 10, 25, then 50 um), `candidates [--block B] [--disposition D]` (for the worker
  short: id, channel, length_um and point rounded to 1 um, along_z, disposition, and reason, segment, review,
  review_reason where not empty; not along_z first, then longest first), `summary [--block B]`, `trace ... --dry-run`
  (nothing stored; the verifier's way to test an alternative path).
Verifier only (blind review, spec):
- `review list --block B`: the accepted segments of the block that this job has not reviewed since their latest
  accept, each with id, channel, block, ends, length_um and n_points and NOTHING else (no measures, radius, points,
  job, note, class, confidence, evidence, control flag: the verifier judges from its own pictures first), plus the
  dismissed candidates to re-examine (all with a score in the top quarter of the block's candidates, a fifth of the
  rest chosen by a hash of the candidate id so the choice is repeatable, and every one whose reason starts with
  "uncertain"), each with id, point, ends, channel, length, score and NOT the reason.
- `review evidence SEGMENT`: renders a fresh evidence PNG for the segment under the verifier's own job.
- `review verdict TARGET --verdict confirmed|rejected|uncertain [--reason TEXT] [--evidence v3,v7]`
- `review reveal TARGET`: the worker's class, confidence, note and evidence, the measures, the warnings they trip and
  the radius {median, min, max} (segment) or reason (candidate); refused until this job has recorded a verdict on the
  target. A second verdict after the reveal is allowed; the control report counts the first.
- `review finish BLOCK --note TEXT`: refused while a dismissed candidate that `review list` selects for this job
  has no current verdict by it (one selection function serves both).
For a verifier, `view --traces` draws accepted segments without status differences, `view` marks every candidate of
the block alike (accepted ones too), `candidates` hides `disposition`, `reason`, `disposed_by`, `review`,
`review_reason`, `job` and `segment`, and `summary` leaves out the `reviews` counts. Every command that takes a block id refuses
an unknown block. The pi tool kills the whole process tree when a command passes its time limit and says that the
command may have completed (check `summary` before repeating it).

## The pi extension (`vessel_trace/pi/vt.ts`)
pi documentation: `C:\Users\Tien\.pi\agent\install\releases\1.5.2\node_modules\@earendil-works\pi-coding-agent\docs\`
(`extensions.md`, section on `pi.registerTool`; a tool result is `{content: [...], details: {}}` and content may hold
`{type: "image", data: <base64>, mimeType: "image/png"}` items beside text items). The extension registers ONE tool,
`vt`, with one parameter `args` (array of strings: the command and its options, as for the command line). It runs
`uv run --no-sync --group viewer python -m vessel_trace <args>` with the working directory `VT_REPO` and passes
`VT_PROJECT`, `VT_JOB`, `VT_ROLE` from pi's environment (the model must not be able to override them: reject
`--project`, `--job` and `--role` in `args`). It returns the JSON as text and every file listed under `images` as an
image item (at most 4; say in the text when more were dropped). Time limit 180 s; a failure returns the error text.
The tool description must teach the commands briefly (it is the model's only manual besides the system prompt):
list the worker commands with one line each. Verify what you can without a model server (at least that pi loads the
extension without error, for example `pi -ne -e vessel_trace/pi/vt.ts --help` or the documented way), and say exactly
what you could not verify.

## Tests
One synthetic project built in a fixture (small Imaris file from `tests/test_ims_io.py::write_ims` with two tubes, one
z-stretched blob, a regions file and a small truth tree): run the commands through `cli.main(argv)` (and two of them
as real subprocesses) and check the JSON against known values: the whole worker path (claim, view with marks, trace,
warnings on a z path through the blob, accept, ends, finish and its refusals), the blind review (what `review list`
hides, verdict, reveal refused before a verdict, controls planted and reported), role refusals, point references,
strict JSON, exports and score. State what has no test.

## Report
Several messages under 500 words: what you built, tests and ruff, wall times, the exact command lines a worker
session would use for one block (as an example for the lead's worker instructions), what you saw in an evidence PNG
on the real image (prepare one block around (10500, 3890, 3240) in a scratch project and LOOK at a view with marks
and at one evidence PNG), deviations, everything untested.

## Round 5 (pilot 1)
- `score --block B` scores the cell. `look` rows are 200 to 500 um wide: 1.4 times the candidate's extent (its ends
  and point), shown in each caption and as `field_um`. `accept` judges `overlap_share` again against the segments
  accepted or proposed at that moment (the store keeps the trace's values until it can update measures). `end`
  takes `--note` as another name for `--reason` (a closed end keeps only its closing reason). An unknown option is
  refused with "did you mean ...?" when one is close. Rework: `summary` (worker), `claim` and `finish` list the
  accepted segments with a current rejected or uncertain review and the dismissed candidates with a current rejected
  review (not who reviewed); `finish` refuses while any is left; segments with a current rejected review count as
  "accepted, disputed"; `summary` and `finish` give `in_short`, the true counts in one line. Shifted controls
  have their bends mirrored about their own axis besides the move, turn and cut. Refusals: the nearest vessel
  MIDDLE is named when snapping fails; "these qualify" lists up to 12 ids and "and N more"; a candidate of
  another channel is named once.
- `trace --faint`: `geometry.path(..., tube=)` follows the tube response of a faint thin vessel without the body
  threshold; geometry moves each waypoint to the strongest ridge within 20 um (refused, naming the waypoint, when no
  ridge stands out); the move is reported and warned like a snap; in_body and the gap refer to the faint tube's own
  body; the measures carry `faint`. Not with `--no-snap`. A path cut at the block face is measured again on the body the
  path used (its body_depth: the faint tube's own in faint mode).
- `prepare` runs the faint pass of `geometry.candidates` (`--no-faint` switches it off) and keeps faint candidates of
  at least `--faint-min-length` (default 80, at least 40 um), cell rule as for the others; reports "faint" per channel.
  The worker's table marks them (`faint`: true); a trace from one that finds no vessel middle says it is faint and
  that `--faint` follows it. `accept` stores the re-judged measures (`set_segment(..., measures=)`); `claim` and
  `summary` lead with "task": "rework: NOTE" after `blocks reopen`. Joins: the store sets the limit (min(80, max(25,
  1.5 times the larger radius))).

## Batch 2 (pilot 2)
- Suggestions for unknown options never offer --project, --job or --role. `dismiss --note TEXT` is added to the reason
  ("REASON; TEXT"). A refused ordinary snap points to `--faint` (for a faint thin tube without a vessel body), no
  longer to `--no-snap`; a refused `--faint` keeps the geometry's text.
- A verifier's `trace --dry-run` answers with its picture only (`dry_run`: "dryN", no measures, no warnings);
  `--evidence` accepts `dryN` (the job's own dry-run picture) beside `vN`.
- `review finish` adds `candidate_reviews` (latest current verdicts of the block's candidates).
- `blocks reopen` answers with `task` ("rework: NOTE") instead of the old finishing note; the orchestrator's
  `summary --block B` leads with the task too.
- `view --channels` takes "/" (and "; + space") like a comma. A channel the block is not prepared for says to trace
  the tube in the prepared channel where it shows best and give its class (lymphatic for a lyve1 tube). A pixel off
  the image area names the area's columns and rows.
- `review verdict sN --verdict confirmed --repair TEXT`: the vessel is confirmed (it stays verified) and its line has a
  defect to repair; the worker's rework (`summary`, `claim`, `finish`) lists it as `rework_repair` ("sN: TEXT") and
  `finish` refuses while one is open; the store settles it when the worker retraces, re-accepts or rejects the segment
  or sets one of its ends after the review. A repair with another verdict is refused.
- Evidence cuts (straightened planes and cross-sections) are at least 4 times the median radius and at least 120 um
  across, at most 300 um; the width is in the captions.
- `look`: the slab from above is the candidate's z extent plus 20 um (40 to 150 um; `slab_above_um`), from the side
  40 um; one grey window for all rows, the 50th to 99.9th percentile of the maximum projections (over the thickest
  slab of the picture) of the first candidate's block cache; both in the captions.
- `review finish` on a block already reviewed: the same verifier replaces its finishing note (the answer says
  "replaced your earlier finishing note"); anyone else is refused by the store. `review verdict` echoes `repair`.
- Click depth in a slab (`click`, `vN:PX,PY`): the middle of the bright run along the ray (`bright_runs`, rule of
  writer C: smoothed by one voxel, level median + half of (largest - median), the run with the largest integral above
  the level, ties to the nearer mid-plane), computed in `ray_depth` in cli.py. `click` answers `runs`, `run_um` and,
  with several runs, a `note` naming the other structure.
- Evidence: the straightened planes' captions are one line ("plane 1: L um along (start left), W um across"); a
  plane narrower than its caption takes the caption's width in its row.

## Round 7: blind review without leaks, rework messages, random ids

- A verifier never sees a candidate that lies on an accepted segment, control or not (its point or an end within
  ON_SEGMENT_UM = 15 um of the line; `Session.screened`): not in `candidates`, `review list`, the marks of `view` and
  `look`, nor as a point reference (`cN` answers "no candidate"). Hiding them only on controls would mark the worker's
  segments as the ones with candidates on them. After `control retire` the candidates on the controls come back.
- A verifier's `candidates --disposition` is refused; `summary` gives only block, segment counts and length (no
  candidate dispositions, end states or id lists); its views draw no open-end marks (controls are planted closed).
- `review verdict` and `review reveal` take only what `review list` gives that verifier (`Session.reviewable`):
  accepted segments and the screened sample of a traced or reviewed block.
- Segments, candidates and traces reach a verifier in id-number order (`id_number`), never in creation order.
- Segment ids are random (store). `control add` draws its id with `store.draw_segment_id()` and stores the control
  under it (`segment_id=`); the shifted copy is seeded by the line's points, not its id.
- Rework: an overlap with a segment under rework (disputed or with an open repair) says "sN is under rework: if this
  trace replaces it, `reject sN --note ...` first, then accept this one"; a re-accept with the same class, confidence
  and note is refused as "nothing changed"; `finish` asks for a note that says what in the picture shows it.
- `claim --block B` answers "claim takes the block as a plain argument: claim B".
- A repair is settled only by a real change of an end (store); that change makes the review stale.
- Round 7 follow-up: a candidate is hidden from a verifier only when its middle point lies within max(15 um, the
  accepted segment's radius there) of an accepted line; ends do not count, so a dismissed side branch that ends on a
  traced vessel is shown. The accept refusal of a retrace over a segment under rework carries no advice to reject the
  retrace.

## Round 8: nerve filter, candidate lines, adopt, generator per channel

- Nerve filter: with a regions file `prepare` keeps a candidate only when its point lies within NERVE_MARGIN_UM = 50 of
  a labelled voxel (`nerve_distance`: EDT of the label grid between voxel centres) and reports "outside_nerve" per
  channel; `cut_at_face` also cuts a trace or an adopted line where it leaves the margin ("cut_at_nerve" names the end
  to close with `leaves_nerve`) and refuses a line wholly outside.
- Candidate lines: `prepare` stores geometry's "line" and "meets" (re-indexed after the cell and nerve filters; the
  store turns the places into ids). Lines are never listed.
- `adopt cN [cM ...]` (worker, up to ADOPT_MAX = 4): a pending segment per candidate from its own line (store
  `add_segment(candidate=)`), cut at the face and the margin, measured like a trace (a faint or network candidate on
  the faint body of its line), evidence sN_evidence.png each; the picture shown stacks them (one column for one or two,
  two columns for three or four). On `accept` the candidate is disposed with the segment and each uncut end whose
  "meets" partner has an accepted segment is joined to it (`joined` / `join_refused` in the answer).
- `init --network-channels a,b` writes project.json's `network_channels`; `prepare` uses `network.network(image, origin, spacing, min_length_um=)` (its own filter, no tube) for
  those channels and `geometry.candidates` for the rest (code default NETWORK_CHANNELS = ("endomucin",); `--network-channels ""` chooses none).
- Evidence of a faint line (`trace --faint`, an adopted faint or network candidate): the window top comes from the
  line's own surroundings (FAINT_WINDOW: the 99th percentile of the straightened planes within 30 um of the line, 1.15
  times above the low end), so a bright neighbour saturates. `review evidence` uses that window for every segment alike.
- `adopt`: a candidate whose line cannot be measured or lies outside the nerve gets a row {"candidate", "segment": null,
  "refused"}; the others are adopted all the same (unknown, not pending or lineless candidates still refuse the call).
- A worker's `candidates` answers CANDIDATE_PAGE = 24 rows (tubes first, longest first, along_z last) with "shown",
  "total" and, when more exist, "more" (decide these, then `candidates --disposition pending` again, or `--offset N`);
  `--all` gives every row. The orchestrator and the verifier get every row (`--offset` skips).
- Evidence side view: along x (y right, z down) when the line extends farther in y than in x, along y otherwise.
- `reject sK --note TEXT --dismiss`: for an adopted segment, also dismisses its candidate with the note as reason (a note
  starting with "uncertain" is re-examined like any uncertain dismissal); refused for a traced segment.
- Joins at branch points work both ways: on accept of an adopted segment from cX, also each open, uncut end of an
  accepted adopted segment whose candidate names cX in "meets" there is joined to the new segment (named in "joined").
- Hints: the `adopt` answer's "next" names `reject sK --note WHY --dismiss`; a plain `reject` of an adopted segment says in
  "next" that its candidate is pending again (trace it by hand or `dismiss` it).

## Round 9: after batch 3

- `--evidence` (accept, review verdict) takes view ids (v37), dry runs (dry2) and evidence pictures (s12_evidence), also as
  their file names or paths in the job's own views folder; anything else is refused naming the value and the form.
- `end`: setting an end as it already is answers "note": "sK:N was joined with sJ already; nothing changed" (or the
  state it has); a join to another segment works in one call (store).
- Evidence projections take the maximum only within EVIDENCE_DEPTH_UM = 15 um of the line's own depth (`near_projection`),
  so a brighter vessel above or below does not cover the line; caption "max along z within 15 um of the line".
- The depth of that slab is a smooth field (`line_depth`: the line's depth weighted by exp(-(d^2 - dmin^2) / (2 s^2)), s =
  EVIDENCE_DEPTH_SMOOTH_UM = 20), sampled linearly at fixed offsets: no seams or streaks where the line climbs or turns.
- End states for the verifier (`end_states`): in `review reveal` always (with how to withdraw a repair: the same confirmed
  verdict again without --repair), in `review evidence` once this verifier holds a non-void verdict of its own on the
  segment (stale ones count: the second pass). Never before its own verdict: a control has two closed ends.
- Network pieces (writer E) carry "prominence" and "low_contrast": the worker's `candidates` rows show both; `adopt` warns for a
  low_contrast candidate ("does not stand out from its surroundings (prominence P; tubes read 6 to 24): accept it only if
  the cuts show a band of its own"); the verifier's `review evidence` gives the same warning for any segment, control or
  not, whose line has a low_contrast candidate's middle on it (`low_contrast`).
- `end sK:N --state closed --reason fades` is checked (`check_fades`): refused while the cached tube response 5 to 30 um
  beyond the end is at least 50 % of the line's own (or the body covers half of that stretch), or another candidate's line
  comes within 15 um of the end and goes on ahead ("candidate cN goes on from here: adopt it, or look at it and close
  again"; for an accepted one, join to its segment). Accepted after a view of this job, made since the refusal, that holds
  the end (`view --centre sK:N`). Known cases of batch 3: fires on 4 of 6 ends the verifiers named (misses b23_7_9
  s392352:0 and b15_3_6 s598756:1); fires on 20 of 45 and 14 of 60 fades ends of b13_11_8 and b23_7_9, so about one end in
  three costs the worker a look. Caveat: the response is geometry's tube filter from the cache, not the network's own
  filter, so a mesh tube the network sees may only register through its candidate.

## Candidates and segments: the invariant

Every command that changes a candidate's disposition or a segment's status keeps these (`consistent` in the tests
checks them after every step of odd orders of adopt, dismiss, reject and accept):
1. A candidate is accepted exactly when it names an accepted segment (its "segment"); it belongs to one accepted
   segment: `accept --candidates` refuses a candidate that another accepted segment holds.
2. An accepted segment adopted from cN is the segment cN names: `accept` of an adopted segment whose candidate is
   neither pending nor already its own is refused ("sK was adopted from cN, which is accepted with sJ now: reject sK").
3. A dismissed candidate has no live (proposed or accepted) adopted segment: `dismiss` of a candidate a live segment
   holds is refused ("reject sK --note ... --dismiss instead" for a proposed one); `reject sK --dismiss` is refused
   when another live segment holds the candidate (a stale reject, or a hand trace accepted with it).
4. At most one proposed segment is adopted from a candidate (store).
5. Ids named twice in one call (adopt, look, dismiss, --candidates) are refused before anything is stored.
6. Joins: only open ends are joined by the tool (a re-accept leaves the worker's end states); never an end to its own
   segment (a piece that meets itself, a loop: both ends stay open).
Points 1 to 3 are CLI checks over store calls; writer B could enforce 1 (dispose_candidate accepted onto a segment while
another accepted segment holds it) and 3 (dismissed while a live segment is adopted from it) in the store as well.
- Blind review: before its verdict the verifier gets pictures and nothing the tools concluded about a segment:
  `review evidence` answers only "segment" (and "images"); end states and the low-contrast warning come with its own
  verdict (`review reveal`; ends also in later `review evidence`). The verifier's `candidates` rows carry no "meets"
  (it named hidden candidates). Adopted lines are resampled to the trace step (TRACE_STEP_UM = 8), so the point spacing
  (dots in the pictures, length over n_points) is that of a traced line and of a control.
- Known residual of the blind review: a true control is always planted in the project's first channel (sma), because
  the hand-traced tree it comes from is sma. It would tell the control apart only in a block with a hand-traced vessel in
  which the worker accepted segments of endomucin alone (then the only sma segment is the control). Left as it is.

## The blind-review standard

No value shown to the verifier before its verdict differs systematically between a control and a worker's segment, and
no listed value identifies a hidden candidate (one whose middle lies on an accepted line). So the verifier's
`candidates` rows and `review list`'s dismissed_candidates carry no "ends" (a side branch shares its end with an adopted
line at their skeleton node) and no "meets"; a shown candidate's `cN:0` and `cN:1` still work as points. The verifier is
assumed to follow its brief: the tools are not hardened against a verifier that probes ids it was not shown.

Channels closed after reviewer R6 (the principle: a control goes through what a worker's line goes through):
- Ends beyond the work box, short lines, points beyond the nerve margin: every control, of every kind, passes through
  `cut_at_face` (work box + 5 um and nerve margin) like a `trace` or an `adopt`, and is not planted under MIN_LINE_UM = 40 um.
- The cut width of the evidence: the verifier's `review evidence` cuts every segment VERIFIER_CUT_UM = 120 um across (a
  control's radius, measured on empty ground, could read 30 to 50 um). The other elements of that picture depend on no
  stored measure: one window rule (the line's own), 8 cross-sections, panels sized by the line's box plus the fixed cut,
  the projection depth fixed, the weakest point computed by the same geometry for every line.
- The cache grid: segment ends in `review list` and every point a verifier's command echoes from them (view centre, snap
  "from", profile "from"/"to") are on a VERIFIER_LATTICE_UM = 5 um lattice (`as_shown`; a verifier's view is centred
  on it, up to 2.5 um off). Candidates' points carry no segment, so they keep their values.
- Other segments' ids: `review reveal` and later `review evidence` say "joined" without the partner and leave out
  "overlap_with" (warning: "another accepted segment").
- Item 82 is closed as a known limit (spec, "Known limit: wide vessels"): the body has holes inside thick sheath arteries,
  so a true control cannot be planted on such a piece and a worker's trace there carries a false gap warning. `control add
  --truth` recognises it (the image stays above the block's 95th percentile where the path leaves the body) and says: "this
  piece lies in a wide vessel whose body has holes (known limit ...): take another piece or another block".
- Design note (reviewer R6, no change): an open C with a 4 to 10 um gap comes back from the network generator as a closed
  ring, because the tracker bridges such gaps by design; the worker judges it from the picture.
- Every closing reason answers for itself (`check_close`): fades and too_thin with `check_fades` (refused while the tube
  goes on, accepted after a view of this job that holds the end); image_edge and leaves_volume only within CLOSE_FACE_UM = 10
  um of the image's face or with no data ahead (on the pilots no end was closed image_edge, and the 5 ends closed
  leaves_volume lay 1457 to 1611 um from the face, all running out of the nerve: leaves_nerve was meant); leaves_nerve only
  outside the labelled nerve (nerve distance > 0; any end without a regions file). Not checked before this.

After the fourth batch (items 99 to 105):
- 99/100: `review reveal` is refused until every segment of the block holds a verdict of this verifier ("judge all N
  segments of block B first: K are left; `review list --block B` shows them"); the store records the first reveal
  (`record_reveal`), and `control report` scores the verdict held then; a change after it is listed under
  "changed_after_reveal", never scored. A control's measures carry "faint": False like a worker's line; its note is
  drawn from the block worker's own usable notes of the same channel (template as fallback).
- 101: the worker runner (`python -m vessel_trace.worker`) sets VT_BLOCK to the session's block (taken from the job's
  claimed block when --block is not given; refused without one: "job J holds no block: give --block B"). `claim` of
  another block in such a session is refused ("this session works on block B only"), and `finish` answers "next":
  "this session's work is done: block B is finished; end the session".
- 102: every evidence picture of a block uses one brightness window per channel (`block_window`: the median and the
  99.9th percentile of the block's 30 um projections), so a faint line looks faint next to a bright one and a very
  bright vessel saturates rather than a faint one disappearing. The `faint` window rule is gone.
- 103: `control add --truth` tries every uncovered piece of the hand tree, longest first; a refused piece (a trace that
  turns back, a hole, a trace off the hand line, under 40 um left after the cut at the work box and nerve margin) is
  tried again as its two halves, down to 40 um. The answer's "source" and the refusal say how many pieces were tried.
- 104: `--normal -0.6,0.7,0` (and `--centre`) take a value that starts with a minus sign without "=". `candidates
  --counts` and `summary --counts` give numbers only. The orchestrator may run `review list --block B --as JOB`: the
  verifier's list plus its reviews (target, verdict, reason, repair, current), read only. `adopt` answers one row per
  segment: "line" ("357 um long, radius 8.6 um (5.9 to 41.1), 91% in the vessel body, faint"), "warnings" when any,
  and the cut notes as text; `--full` gives every measure as before (4 candidates: about 1370 tokens full, 520 short).
- 105: `reject` of a segment that holds a current confirmed verdict is refused ("sK is confirmed by a review: reject it
  only with `--replaced-by sK` ... or with `--withdraw-confirmed` and a --note ..."). `--replaced-by` names a proposed
  or accepted segment on which at least half of the rejected line lies (the overlap of the join code); its note is
  "replaced by sK: NOTE". `--withdraw-confirmed` stores the note "confirmed vessel withdrawn: NOTE", counted in the
  worker's and the orchestrator's summary as "confirmed by a review, then rejected by the worker".
- 107: network candidates carry "width_um" (writer E: the median width of the bright structure across the line, a
  description, never a filter; absent in older projects, then nothing is shown). `candidates` rows and `adopt` show it;
  `adopt` warns over WIDE_UM = 30 um ("The line lies in a bright structure about N um wide: accept only if your own thin
  views show a band of its own with a dark margin on both sides."). `accept` of an adopted segment whose candidate is
  over 30 um wide or low_contrast is refused (`check_thin_views`) until this job has made, after the adopt (time kept in
  views/JOB/.adopted.json; missing for segments adopted before this, then any view counts), views without traces, at
  most THIN_VIEW_UM = 25 um thick per tile, that together hold HELD_SHARE = 0.9 of the line: from above (normal z) and
  from the side (a horizontal normal). The refusal gives both commands, sized to the line and tiled along the depth
  when it climbs. The accept then keeps the worker's confidence: no forced "low" for this rule. `held_by` (shared with
  the release of a refused close) says which points a view holds.

Chain rule (owner, 2026-12-04; spec "Owner decisions of 2026-12-03 and the chain rule"), items 108 to 114:
- 108: `accept` and `end` answer with "chain" {"id", "members", "length_um", "counts", "short_by_um"} (Store.chains) and,
  for a fragment, "next" (`grow`): the chain's length, how much is missing, and per open end its continuations (`adopt
  cN` with the gap, `end sK:1 --state joined --other sM`), or "nothing offered; look ... then trace on or close it".
  `reject` answers with "chains": what the rejected segment's chain fell into, and "next" for the fragments. `adopt`
  changes no chain (its segments are proposed), so it carries none.
- 109: `chains [--block B]` (worker, orchestrator): {"block", "counting", "counting_length_um", "fragments", "chains"},
  fragments first (longest first), each with "anchored" and, for a fragment, "open_ends" {end: continuations} and a short
  "next". Continuations (`continuations`): pending candidates of the end's stain with an end within CONTINUE_REACH_UM =
  60 um, ahead (cosine at least 0.5 to the end's outward direction, of the offset beyond 10 um and of the candidate's own
  direction from that end), not lying on an accepted segment (Session.on_accepted), nearest first, at most 3; and
  accepted segments of other chains whose line lies within the store's join limit. An end that leaves the block says so.
- 110: at accept of an adopted segment (`adopted_joins`), an open, uncut end and an open end of another accepted segment
  (an adopted one uncut too) within CHAIN_JOIN_UM = 25 um, whose outward directions have cosine at most -0.5 and that lie
  ahead of each other, are joined both ways (end to end). `check_gap` (in `end --state joined` and in every join the tool
  makes): a join to a line more than 25 um away, within the store's limit, needs the stain to go on along the straight
  connection, by the measure of `check_fades` (tube response at least FADES_SHARE = 0.5 of the line's own last 20 um, or
  the vessel body on half of it); the refusal gives `trace END X,Y,Z --channel C`. Joins farther than the store's limit
  get the store's own refusal. Beyond the cached arrays the gap is not measured.
- 111: `finish` answers with "chains" (Store.summary); the worker's "in_short" names the counting chains and the
  fragments.
- 112: verifier. `review list` gives "chains": per chain that counts and has a member of the block without this
  verifier's current verdict, {"chain" (its member with the smallest id number in the block), "length_um" (in this
  block), "members" (rows as segments were listed)}; no "elsewhere_um" (a control chain never reaches another block, so
  a length elsewhere would mark a worker's chain). Residual tell, accepted by the lead (2026-12-04): a listed chain
  shorter than 200 um in the block counts through another block or an anchor, so it can only be a worker's chain
  (a control is planted inside one block; only a copy of an anchored chain can be short). `chains --block B` gives the
  orchestrator "counting_under_200_um_in_block", the size of that unprotected set. `review evidence --chain sN`: the evidence picture along the longest
  path through the chain's members in the block (`chain_path`: two sweeps over the join graph, each member turned to run
  on from the one before along the stored joins, the rest of a member beyond a branch point left out), picture
  sN_chain_evidence.png, answer {"chain", "path", "side_branches", "cut_at_branch", "channel"}; the stain is the one of
  most of the members' length. `review verdict --chain sN --verdict V --reason T [--evidence ...]`: Store.add_reviews on
  every member in the block without a current verdict of this job; `--repair` only for one segment. `check_seen`: a
  confirmed verdict (one segment or a chain) needs views of this verifier that hold each segment (HELD_SHARE 0.9 of its
  points): from above (|n_z| > 0.9) and from the side (|n_z| < 0.2), each at most SEEN_WIDTH_UM = 330 um wide and
  SEEN_THICK_UM = 60 um thick per tile, and among them views without traces that hold it too; the refusal names the
  segments, what each lacks and the `view` commands (sized to the segment, 40 um thick, without traces) that make
  them. Whether the views were OPENED is a rule of the verifier brief: the tools cannot know it. Fragments are not listed, not
  drawn in a verifier's views (`view_traces`), and the verifier's `summary` gives only {"block", "counting",
  "counting_segments", "counting_length_um"}.
- 113: `control add`: controls are chains. --truth: a hand-traced piece of at least CHAIN_MIN_UM (halves tried down to
  it) traced with the worker's tools; --shift sK: the longest path of sK's chain (one that counts, all in the block),
  mirrored, turned 5 to 12 degrees, 1 to 3 points cut off each end and moved to the emptiest measurable place.
  Rule (accepted by the lead, 2026-12-04): the false control copies the chain's longest path and is cut into pieces
  anew, never member for member, so that no control member has the length and point count of the worker's member it
  was copied from. Both kinds are cut into joined pieces whose lengths are drawn, with replacement and a seed made from
  the line and the block (the project has no control seed of its own), from the lengths of the members of the block
  worker's chains that count (sorted, so that the random ids do not change the draw): drawn until the line is used up,
  the last piece taking the rest when it is at least 40 um, else added to the piece before. With fewer than
  PIECE_SOURCE_MIN = 5 such members the lengths are 60 to 150 um (CONTROL_PIECE_UM); the answer says which in
  "piece_lengths" ("block" or "default") and in words in "pieces_from". Every piece is resampled at TRACE_STEP_UM = 8 um like an adopted line (a shifted copy is resampled before
  it is tested, so that the measured line is the planted one), measured with `control_line`, and the chain is planted
  with ONE call, `Store.add_control_chain` (all members and their end-to-end joins, both ways, or nothing); the outer
  ends are closed as fades (a copy of an anchored chain keeps the anchor reason). --blob is refused: "blob paths are no longer planted: a blob cannot reach the 200 um ...". The answer:
  {"chain", "segments", "control", "source", "length_um", "pieces_from", "members": [{"segment", "class", "confidence",
  "length_um", "measures", "warnings"}]}. Known residual tell (lead, 2026-12-04): a control chain never branches, so a
  listed chain whose evidence names "side_branches" or "cut_at_branch" is a worker's. `control report` gives per block
  "listed_worker_chains": {"worker_chains", "branching", "counting_under_200_um_in_block"} (branching: the evidence path leaves a member out or cuts one
  at a branch point), the size of that unprotected set. On a refusal nothing is stored and the evidence pictures drawn for it are removed.
- 114: tests. The older tests run in volumes of 100 um blocks: there a chain counts from 40 um (fixture short_chains
  patches store.CHAIN_MIN_UM), so they test what they tested before; a confirmed verdict there makes its views first
  (`verifier_views`). The chain rule's own tests use a 300 um volume (fixtures chained, chain_traced) at 200 um.

Review 8 fixes (2026-12-04), items 115 to 123:
- 115 (A, tell): between consecutive pieces of a control chain a stretch of the path is left out, its length drawn
  (same seeded draw, sorted pool) from the end-to-end join gaps of the block worker's counting chains (control_pools:
  end to the partner's end it joins, a T join left out), 0 to 20 um (CONTROL_GAP_UM) with fewer than 5 such joins;
  never more than the store's join limit there, never more than FALSE_GAP_MAX_UM = 25 um for a false control. The
  pieces are joined across it, both ways. The chain's length is the sum of its pieces: `counting_cut` draws again
  (at most SHIFT_TRIES) until it reaches CHAIN_MIN_UM. The answer gives "gap_lengths": "block" | "default".
- 116 (B): the control line is measured ONCE as a whole (`control_line` on the line resampled at 8 um; for --truth the
  traced hand piece, resampled and measured the same way), then cut at exact arc positions (`cut_pieces`) and every
  piece resampled at 8 um with the whole line's values at its points (`slice_line`: the filled radius interpolated,
  the other values of the nearest point). A shifted copy is trimmed only as far as CHAIN_MIN_UM + TRIM_MARGIN_UM
  (205 um) remain. A place that fails (no measurable point, in a vessel body, on a segment, cut too short) gives way
  to the next quiet place, then to a new draw of turn, trim and places, at most SHIFT_TRIES = 8 tries; the answer says
  "tries". The tests plant one shift and one truth control with the real control_line at the real 200 um.
- 117 (C): MAX_CONTROLS = 6 counts control CHAINS per block ("the block has N control chains already"); a true control
  takes at most TRUTH_STRETCH_UM = 400 um of an uncovered hand-traced piece, the stretch a seeded choice.
- 118 (D): a shifted copy cut at the work box (or the nerve margin) like a worker's line is kept when CHAIN_MIN_UM
  remain (or the source is anchored); its cut end is planted leaves_block (or closed leaves_nerve), through
  Store.add_control_chain's end reason "leaves_block" (handed on without reopening the neighbour or giving it work).
- 119 (E): the views rule, per segment: (a) the union of this verifier's views from above (normal within
  SEEN_ABOVE_DEG = 15 degrees of z), each at most 330 um wide and high and 60 um thick per tile, holds 90 % of its
  points; (b) the same for its views from the side (normal at least SEEN_SIDE_DEG = 70 degrees from z); (c) the union
  of the views of (a) and (b) made with --no-traces holds 90 %. The refusal names per segment what it lacks
  ("sK lacks a view from above and one without traces") and gives `view` commands from `seen_cover`: greedy chunks
  along the member (for --chain the members in path order, so one view can serve the next) at most 220 um across in
  x and y and 290 um in z, seen from above and from the side across the chunk's chord, centres on the verifier's
  5 um lattice, depth covered by tiles of 40 um, each planned view tested with the same holding function (held_by on
  the sidecar it will have, `planned_view`) before it is printed. Whether the views were OPENED stays a rule of the
  verifier brief.
- 120 (F): a worker's Session reads the store through WorkerStore: live controls, their ends and their chains are
  absent from segments(), ends() and chains() (offers, `chains`, listings, views, the overlap of a trace or accept,
  point references sK, the tool's joins); the store answers a worker's write that names a control as for a missing id.
  For the orchestrator `chains --block B` counts control chains apart ("control_chains") and its `summary` lists
  "sent_back_to_review" (Store.sent_back). No worker answer carries review_again_blocks.
- 121 (G): a candidate whose adopted line this worker rejected (without --dismiss) is not offered again:
  continuations give {"rejected": cN, "gap_um"} and `next` says "cN: you rejected its line: dismiss it or trace by
  hand".
- 122 (H): vt.ts: a fragment stays stored but is not counted; `reject` answers "chains" (a list) only when the chain
  had more than one member.
- 123 (I): tests for the gap check by the tube response alone, continuations (other stain, behind, beside, on an
  accepted line, the chain's own members), the tool's joins (`continues`: opposed, facing, 25 um), pictures removed
  after a refused plant, the trim at a branch (`chain_path` now starts from the free end nearer the origin, so one
  chain has one direction), `review verdict --chain` only on `review list`'s members, and the five loosenings of the
  views rule. Every mutant of review 8's list, brought to the new code, and ten more of the new rules are killed.
