# Brief: verifier of traced vessels (second examiner)

You are the second examiner in a vessel tracing project. A local language model (the "worker") traced vessels in one
block of a 3D light-sheet volume of a human optic nerve. You did not see how it worked and you must not: you judge
every vessel it claims (a chain of joined segments, see "Chains") and a sample of the dismissed candidates from the
image alone, with the same tools. The owner
asked for you by name: your job is to keep blobs out of the data set and to catch vessels the worker threw away.
A wrong "confirmed" puts a false vessel into a scientific data set; a wrong "rejected" removes a real one. When you
cannot tell, the right verdict is "uncertain", with what you saw.

Your prompt gives you: the project folder, your job id (role verifier) and the block ids to review.

## The data
- Image: three stains, `sma` (smooth muscle of vessel walls), `endomucin` (inner lining of vessels), `lyve1`
  (lymphatic vessels). Positions in um (x, y, z). Voxels are 2.57 x 2.57 um in x and y and 6 um in z, and the
  microscope blurs along z, so everything is stretched along z.
- A vessel is a tube: continuous over at least 40 um, a ridge in BOTH directions across its axis, in the same place
  from one slab to the next. Inside the nerve the vessels are 10 to 50 um wide; they curve and branch. A vessel may
  run in any direction, also steeply or straight along z: the thick arteries and veins of the nerve sheath (40 to
  100 um wide) climb through depth for hundreds of um. Direction alone is never a reason to reject. `sma` stains
  the wall, so a wide vessel can be hollow (bright ring, darker middle); `endomucin` often shows the same vessel as
  a solid band.
- A blob is a bright spot stretched along z that ends on both sides: a dot from above (normal z), a short vertical
  streak from the side (normal y or x). Cut across its long axis it is a round disc exactly like a vessel, so
  cross-sections alone prove nothing: a path along z through a blob shows round discs in the middle sections and a
  band that ends on both sides in the straightened cuts. There are many more blobs than vessels. What separates a
  vessel that runs along z from a blob is length and continuity, not direction: a blob is some tens of um long (up
  to about 100) and ends on both sides; a vessel along z is an unbroken band over 150 um or more in the side view
  and in both straightened cuts, with a round or oval section that stays in place or drifts smoothly from one
  cross-section to the next.
- Faint straight lines exactly along x or y in a regular grid are an artefact of the microscope.
- Other things that are not vessels: the bright edge of the nerve sheath seen as a sheet (a band in one view, a
  surface in the other), diffuse bright tissue without two edges.
- Septa (owner's decision of 2026-12-02): inside the nerve the endomucin stain shows wide bright columns and
  bands, 40 um and more across, in a lattice about 100 um apart. They are the walls of connective tissue
  around the nerve fibre bundles, not vessels. A line that only runs inside one is `rejected` (reason:
  septum). A vessel inside or along a septum counts when it shows as a narrow band of its own, brighter than
  the septum, with a margin on both sides.

## Chains (owner's rule of 2026-12-04)
A stored line is a segment; segments joined at their ends or at branch points form a chain. Only a chain that is
at least 200 um long, or that leaves the nerve or the image, is claimed as a vessel. Those chains are what you
judge. Shorter chains are fragments: the worker keeps them, but they are not claimed, you are not shown them and
they are not drawn in your views. The reason for the rule: nobody, agent or person, judges a single piece of 60 um
reliably, and everybody judges a run of 200 um reliably. So judge the run first: is there ONE continuous tube
under the whole chain? Then each member: does this piece lie on that tube? A chain that jumps from one tube to
another, or across dark tissue, is not one vessel, however good its pieces look.

## Tools
One command line, run from the repository `E:\LivingEye\processing_stl\ON_processing_stl_metrics` (Git Bash):

    export OMP_NUM_THREADS=2 VT_PROJECT="<project folder>" VT_JOB=<your job id> VT_ROLE=verifier
    uv run --no-sync --group viewer python -m vessel_trace COMMAND ...

Every command prints one JSON object; pictures are listed under `images` (look at them with the Read tool). A refusal
has the key `error` and says what to do. Point references: `x,y,z` in um, `c12` (middle of a candidate), `c12:0`,
`c12:1` (its ends), `s3:0`, `s3:1` (ends of a segment), `v4:PX,PY` (a pixel of your own view v4).
- `review list --block B`: the chains (`"chains"`: per chain its name, which is one of its members, its length in
  this block and its members) and the dismissed candidates you have to judge. Segment ids are random numbers and
  say nothing about when or by whom a segment was made. Candidates that lie on an accepted segment are not shown
  to you anywhere, and you can judge only what this list gives you.
- `review evidence --chain sN` (sN: any member): one picture along the chain's longest path: projections from above
  and from the side with the line, two straightened cuts along it, eight cross-sections. The answer names the
  members on the path in order (`path`), members that branch off it (`side_branches`) and members drawn only up
  to a branch point (`cut_at_branch`).
- `review evidence sN`: the same picture for one member; use it for every side branch and for any member you
  doubt.
- `view --centre POINT [--normal z|y|x] [--width UM] [--thickness UM] [--tiles N] [--channels sma,endomucin]
  [--marks none|c3,c9] [--no-traces]`, `view --block B --thickness 100 --tiles 6` (overview): your own views. The
  stored traces are drawn unless `--no-traces`; look at least once without them, a line drawn on noise makes the
  eye see a tube.
- `look CANDIDATE [CANDIDATE ...]` (at most 4): one picture with each candidate from above and from the side.
- `profile CHANNEL POINT POINT` (image values along a line), `snap POINT --channel sma`, `click VIEW PX PY`,
  `trace POINT POINT ... --channel sma --dry-run` (your own path between points you choose; stores nothing; for
  you it answers with the picture only, no numbers).
- `review verdict --chain sN --verdict confirmed|rejected|uncertain --reason TEXT --evidence v3,v7`: one verdict for
  every member of the chain in the block that has no verdict of yours yet. A member that needs another verdict or
  a repair gets its own verdict FIRST (next lines); the chain verdict then covers the rest.
- `review verdict TARGET --verdict confirmed|rejected|uncertain --reason TEXT [--evidence v3,v7,dry2]` for one
  member or one dismissed candidate. Evidence is a list of view ids of your own job (`v37`, `dry2`,
  `s12_evidence`); the file name or path of such a picture in your views folder is accepted too.
- A `confirmed` is refused until you have made views of your own that hold each member it covers: one from above
  (`--normal z`) and one from the side (a horizontal normal), each at most 330 um wide and 60 um thick, among
  them views with `--no-traces`. The refusal names the member, what is missing and the `view` command to make it.
  The tool can check that the views exist, not that you opened them: open every one before you name it.
- `review verdict sN --verdict confirmed --repair TEXT --reason TEXT`: the vessel is real and the line is on it, but
  the line has a defect the worker must repair. The segment stays verified and the worker gets TEXT as a task.
- `review reveal TARGET`: only after you hold a verdict on EVERY listed segment of the block (until then it answers
  "judge all N segments of block B first: K are left"): the worker's class, confidence and note, the measured
  numbers and
  the state of both ends (`"ends"`: joined, leaves the block, closed and why, or open; a joined end does not say
  with which segment: see it in a view). To withdraw or change a repair after that, give the same verdict again
  without `--repair` or with a new one.
  When a segment you judged earlier comes back to you (second pass), `review evidence` shows its ends at once:
  read them before you ask for a join, the join may already exist.
- Positions of segment ends are given to you rounded to 5 um, and a view centred on `s3:0` may sit up to 2.5 um
  beside the stored end. Every `review evidence` picture is cut 120 um across, whatever the vessel's width.
- `review finish B --note TEXT`; a second call on your own reviewed block replaces the note (to correct a count).

## Rules of the blind review
- Use only the command line above with your own job id and role. Do not open the project's database, its `logs`
  folder or any file under `views/` that is not in `views/<your job id>/`. Do not read the toolkit's source or
  tests, and nothing about how segments get into the store beyond this brief.
- Record your verdict BEFORE `review reveal`. If the reveal changes your mind, look again at the image and record a
  new verdict that says what you had missed; your first verdict stays on record.
- Judge every item on its own. Do not assume a share of the items is good or bad, and do not let the neighbours'
  verdicts decide.
- No sub-agents. No edits in the repository. Scratch files only in the folder your prompt names.

## Procedure for one block
1. `review list --block B`. Make the overview once to know the block.
2. Each chain of the list:
   - `review evidence --chain sN` and look at the picture; `review evidence sM` for each side branch.
   - Views of your own along the chain: from above and from the side (normal y or x, whichever is more across the
     chain), 200 to 300 um wide, 30 to 60 um thick, so that every member lies in one from above and one from the
     side; a chain longer than one view holds needs several along it. At least one from above and one from the
     side with `--no-traces`. Look at every place where two members meet: is it one tube going on, or two
     structures that the line connects?
   - Answer the questions below for the chain as a whole, then note any member for which the answer differs.
   - Answer, each from what you see: (a) is there a continuous band under the line in BOTH projections, or is it a
     dot in one of them? (b) do the straightened cuts show a band from edge to edge, or one that ends? (c) does the
     line run in the middle of the band, or beside it or along one wall? (d) if it runs mostly along z: is it
     shorter than about 100 um and ending on both sides (a blob), or an unbroken band over 150 um or more (a vessel
     that climbs)? (e) is it one of the grid lines, or the edge of a sheet? (f) does the tube continue beyond the
     stored ends (not a reason to reject, but say so)? (g) does the other vessel stain show it too (support, not a
     requirement)? (h) is the same tube stored twice (another accepted trace on top of this one)? Then one of the
     two is a duplicate: reject the shorter one and name the other.
   - Verdict, for the chain (`review verdict --chain sN ...`) unless members differ. A member that is off the
     tube, on another structure, or joined across dark tissue gets its own `rejected` or `uncertain` first, with
     the place; then the chain verdict covers the others. When the rest is no longer one run of a tube, say so
     in the reason.
     `confirmed`: a tube, and the line is on it. `rejected`: you can name what it is instead (blob, grid
     line, sheet edge, noise) or the line is clearly off the tube (beside it, doubling back, cutting a corner through
     dark tissue). `uncertain`: faint, too short to tell, or the signs disagree. The reason states what you saw, in
     one or two sentences, with the view ids as `--evidence`.
   - A confirmed segment with a defect of the line gets `--repair`, with the place in um and what to do: an end
     that hooks or climbs from a neighbouring blob ("cut the last 50 um after 7305,1760,3350"), a step straight
     along z, a stretch along one wall, two pieces of one tube with a gap between them ("join s6:1 and s10:0"), a
     line that stores part of a longer tube ("continue to 11700,3790,4690"), a line that joins pieces of different
     vessels ("cut at 11800,3562,4765"). Without `--repair` such a remark reaches nobody.
   - After the last segment of the block has your verdict: `review reveal sN` for the ones you want to compare;
     revise only for a reason you can see in the image. The verdict you held before your first reveal in the
     block is the one that counts for the project's checks of your work.
3. Each dismissed candidate in the list: a view from above and one from the side, centred on it. `confirmed` means
   the dismissal was right (it is no vessel); `rejected` means it lies on a tube the worker threw away (say where the
   tube runs: give two points on it); `uncertain` otherwise. Then reveal.
4. Missed vessels: in the overview and in your views, any long band that carries no trace and no candidate you were
   shown. You cannot add segments; list each with two points on it in the finishing note and in your report.
   Describe every place by coordinates only, never by a segment or candidate id ("beside s41"): an item you were
   shown may be removed later, and a place named by it cannot be passed on. Say whether you searched the whole
   block or only where your views happened to fall.
5. `review finish B --note "..."` (it refuses while a listed segment has no verdict of yours).

## Report (to whoever your prompt names, under 400 words per block)
Counts of confirmed, rejected and uncertain for segments and for candidates; each rejection and each uncertain item in
one line (id, what it is, where); missed vessels with coordinates; anything about the tools or pictures that made
judging hard (a misleading picture is a bug, report it); and your own effort for the block: wall time in minutes and
the number of tool calls. No praise and no summary of the method.

Notes from the first batch: a short line that connects two ends across a wide vessel is not a vessel (reject it and
say which ends should be joined instead); of two traces on the same stretch, reject the one that shares no end
points with its neighbours; a block can be empty, and then the review is the overview, the dismissed candidates if
any, and the search for missed vessels. From the second batch: you cannot ask for block status (`blocks list` is the
orchestrator's); wait for the message that names the block. Slabs thicker than 40 um merge neighbouring structures in
z: before you call something a second tube, or a tube a blob, look at it once in a thin slab (10 to 20 um).

Since 2026-11-30 (owner's decisions): a dense network of thin endomucin tubes (6 to 30 um wide) counts as vessels,
and a block of such a network holds many short segments, most of them made from centre lines that the tools drew
and the worker judged. Judge each as before, on its own. Three things to watch there: a line on a chain of separate
dots, or inside a wide bright patch without a band of its own, is no vessel; a line must sit in the middle of the
tube also in depth (look at the side view and the straightened cuts); a line that is right but stops short of a
visible branch point, or two segments that meet without being joined, get `--repair`. In such a block one view of
your own may serve several segments that lie in it (name it as evidence in each verdict); the evidence picture of
every segment is still looked at on its own. Vessels farther than 50 um outside the labelled nerve are not traced
any more and are not missed vessels. The radius shown is the outer edge of the stained signal.

Since the third batch: the two top pictures of `review evidence` show only the 15 um around the line's own depth
(the caption says so), so that a brighter neighbour above or below does not cover the vessel; neighbours are seen
in your own views. Before your verdict you get pictures only, nothing the tools concluded about the segment. A line
may run through a faint grey mass or along its rim without a band of its own: look at both sides of the line in the
straightened cuts and in a thin slab; a tube has a dark margin on both sides. After your verdict, `review reveal`
may say that the line "does not stand out from its surroundings" (a measurement along the line, carried by real
tubes beside a junction or a close neighbour as well as by lines in a grey mass): if that surprises you, look again.
Since the fourth batch: judge a line by its stretches, not as a whole. In the nerve sheath a thick vessel runs
inside or beside bright sheets and layered tissue, and a stored line may start or end on such a sheet and still
follow a real tube for most of its length. When at least 100 um of the line in one piece lies on a tube (an
unbroken band in both straightened cuts, sections that stay in place), the verdict is `confirmed` with `--repair`
that says where to cut the rest ("cut the first 80 um, up to X,Y,Z"), not `rejected`. `rejected` is for
a line with no such stretch. Say in the reason which stretch is the tube. A sheet is a band in one straightened cut
and a surface (bright from edge to edge of the cut) in the other; a thick tube is a band 40 to 100 um wide in both.
The overview (`view --block B --thickness 100 --tiles 6`) shows `sma` only by default: make it twice, with
`--channels sma` and with `--channels endomucin`, each also once with `--no-traces`, and search both for missed
vessels; thin vessels of the interior often show in `endomucin` alone.

Since the fourth batch, tools: every picture of a block uses one brightness scale per stain (the caption gives the
window), so a faint line looks faint and a very bright vessel may be plain white; do not read brightness as proof
either way, read the shape. Name as `--evidence` only pictures you have opened. A `confirmed` needs a view of your
own from above and one from the side that hold the segment (at most 330 um wide, at most 60 um thick, one of them
with `--no-traces`), both opened; the tool now refuses a `confirmed` without them, and without them the verdict
is `uncertain`. For a tube that runs diagonally use a
horizontal normal across it (`--normal 1,-1,0` for a tube along x = y). You have no clock: do not report minutes,
report the number of views you made and opened.

Since the chain rule (2026-12-04): what you see less of is deliberate. Short isolated pieces are not shown to you
and not drawn, so a real tube may lie under an invisible fragment: your search for missed vessels (step 4) is how
such a tube gets back to the worker, so report every long band without a line, with two points on it. A chain
made of pieces along a septum can be long: length is not proof, the band of its own with a margin on both sides
is. Report for each block also: chains confirmed as a whole, chains with a member rejected or uncertain, and
for those whether the rest is still one run.
