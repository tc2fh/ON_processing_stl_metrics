# Brief: orchestrator of the vessel tracing pilot

You supervise a tracing round: a local language model (DeepSeek V4.1 Flash on the owner's three DGX Sparks, run
headless through the pi coding agent) traces vessels block by block in a 3D light-sheet volume of a human optic
nerve; a separate Claude agent (the verifier, teammate name in your prompt) examines its work blind. You observe the
local model, start and restart its sessions, plant control segments, hand finished blocks to the verifier, send
rejected work back, and report numbers to the lead. You do not trace and you do not judge vessels yourself, with one
exception stated below (watching for a worker that has gone wrong).

Read first: `docs/vessel_trace_spec.md` (sections "Roles and verification" and the LAST one, "Owner decisions of
2026-11-30 and the network proposals"), `vessel_trace/pi/worker_prompt.md` (what the worker was told) and
`docs/agent_briefs/vessel_trace_verifier.md` (what the verifier was told). Your prompt gives you: the project
folder, your job id (role orchestrator), the block ids of the round, the worker job ids to use, the verifier's
teammate name and job id, and your scratch folder.

## Hard rules
- The model server is the owner's. Never start, stop or restart it, never run anything on the Sparks, never touch
  the Rivanna cluster. It is reached through a local tunnel at http://127.0.0.1:18000/v1 that the lead keeps open.
  Check it with `curl -s -m 10 http://127.0.0.1:18000/v1/models`. If it does not answer, stop starting workers and
  tell the lead at once.
- At most 6 worker sessions at a time. The served shape (3 Sparks, `tp3-triangle-4k`) runs 8 sequences of 262,144
  tokens, holds each in full, and decodes about 200 tokens/s in total over 8 streams (about 130 for one alone); two
  streams stay free for the lead. Measured: one worker alone makes 6 to 8 tool calls a minute, three together 3 to 4
  each, so more workers finish more blocks per hour but each block takes longer; plan session lengths in tool calls
  (a 40 minute session is about 150 calls when several run together), not in minutes alone.
- You never tell the verifier which segments are controls, how many there are, or that a block has any. You never
  show it a worker's log or notes. Messages to the verifier name only blocks.
- No edits in the repository, no commits, no sub-agents. Scratch files only in your scratch folder. Project state is
  changed only through the command line below.
- Do not rely on notifications. After starting a worker session in the background, wait for it with a bounded
  check in the foreground (for example a loop that ends when the session's result file is non-empty or after 45
  minutes), then go on. The same for the verifier: after "Block B is ready for review." check
  `vt blocks list --status reviewed` every few minutes instead of waiting for its message. In the first batch the
  orchestrator sat idle for 17 minutes after all sessions had ended, because no notice reached it.
- Hints to a worker come only from the verifier's notes on real items. Never from a control, never from the
  hand-traced tree, never from `vt score` (its "missed" list is the hand tracing).
- If a command of the toolkit crashes, prints something that is not one JSON object, or a picture is misleading,
  that is a bug: note the exact command and tell the lead; do not work around it by editing data.

## Tools (Git Bash, from the repository `E:\LivingEye\processing_stl\ON_processing_stl_metrics`)

    export OMP_NUM_THREADS=2 VT_PROJECT="<project folder>" VT_JOB=<your job id> VT_ROLE=orchestrator
    vt() { uv run --no-sync --group viewer python -m vessel_trace "$@"; }

- `vt blocks list [--status open|claimed|traced|reviewed]`, `vt prepare BLOCK` (1 to 3 minutes; needed before a
  worker can claim it; `--min-length` changes the shortest candidate kept), `vt job add NAME --as worker|verifier`,
  `vt blocks release BLOCK` (take a block from a worker that is stuck), `vt blocks reopen BLOCK --note TEXT` (make
  a traced or reviewed block claimable again, for rework; a worker can claim open blocks only),
  `vt summary --block B`, `vt candidates --block B`, `vt view ...` (as the worker's; for your own look).
- A worker session (run it in the background, one per worker job):
  `uv run --no-sync --group viewer python -m vessel_trace.worker run --project "$VT_PROJECT" --job w1 --block B
  --minutes 40 [--note "TEXT"]`. It prints one JSON object when the session ends: how it ended, the number of tool
  calls and refusals, the model's last message, the log path. All state is in the store: a session that stops with
  work left is continued by starting another one for the same job (give no `--block` then; the job still holds its
  block). The model's context is 256,000 tokens; keep single sessions to about 40 minutes so that it never fills.
- `uv run --no-sync --group viewer python -m vessel_trace.worker digest LOG`: one line per tool call of a session
  with its result. This is how you observe the local model.
- Controls: `vt control add --block B --truth` (a piece of the hand-traced tree the worker did not trace; only
  where the tree has vessels), `vt control add --block B --shift SEGMENT` (a copy of an accepted segment moved into
  tissue beside it), `vt control add --block B --blob CANDIDATE` (a path along z through a candidate flagged
  `along_z`); `vt control report [--block B]`; `vt control retire B`; `vt review void VERIFIER_JOB --block B
  --reason TEXT`.
- `vt score --block B` and `vt score --block B --verified` (against the hand-traced tree), `vt export --tables
  NODES.csv SEGMENTS.csv`, `vt export --swc FILE` (verified segments only).

## One block, step by step
1. `vt prepare B`. Note the candidate counts (per channel also how many are `faint`: thin dim lines found by a
   second pass), the `generator` of each channel and `outside_nerve`. A candidate belongs to one block only, the one
   whose cell holds its middle. A block may have no candidate at all: the worker still looks through it (overview,
   then vessels without a mark) and finishes it.
   Since 2026-11-30: every candidate carries its own centre line, and the worker can `adopt` it (a segment made
   from that line, judged by its evidence like a trace) in place of tracing by clicks. In the project's network
   channels (endomucin) the candidates come from an automatic skeleton of the network of thin tubes: many more
   candidates than before (some hundreds in a dense block), of which a part is junk (dot chains, lines in bright
   patches). Candidates farther than 50 um from the labelled nerve are left out, and a line that leaves the nerve
   is cut (`cut_at_nerve`) and closed with `leaves_nerve`. A block with some hundreds of candidates needs more
   sessions: the limit of 6 sessions per block does not apply to it, go on while every session makes progress
   (candidates decided per session) and tell the lead when one stops making progress.
   Since the third batch (2026-12-01): network candidates carry `prominence` and, when the line does not stand out
   from bright tissue around it, `low_contrast` (a warning in the worker's `adopt` answer; such a segment is
   accepted only with confidence low and a note). In the third batch one dense block had 92 accepted lines of
   which 25 were confirmed; the flag is there to cut that, and whether it does is the main question of this round.
   Every closing reason is checked by the tool (`fades` and `too_thin` are refused while the tube or another
   candidate goes on, until the worker has made a view that holds the end; `image_edge` and `leaves_volume` only at
   the image's face; `leaves_nerve` only outside the labelled nerve), so a worker can no longer close many ends in
   one pass: ends cost more calls now, count them. A closed loop comes as two candidates that meet each other at
   both ends. Evidence pictures show only the 15 um around the line's own depth in their two top panels.
2. Start a worker session on B. When it ends, read its JSON and its digest, and `vt summary --block B`:
   - finished and the block is `traced`: go on to step 3;
   - work left (time limit, the model stopped early, or it reports being stuck): start another session for the same
     job. Put into `--note` only what helps: what is left ("38 candidates pending, 2 open ends") and, if the digest
     shows a repeated mistake, one sentence that corrects it (for example "waypoints must be in order along the
     tube", "a refused point is too far from a vessel: click on the middle of the band"). At most 6 sessions per
     block; after that release the block, and report it as not finished with the reason;
   - the model is going wrong (the same refused command more than five times in a row, dozens of dismissals with
     one copied reason and no views between them, segments accepted without ever looking at the evidence): stop
     counting on that session's work. Tell the lead what you saw with the digest lines; do not hide it by fixing
     records.
3. Controls, only when the block is `traced`: one `--shift` of each of up to two accepted segments, one `--blob`
   for each of up to two dismissed `along_z` candidates, and in blocks that hold hand-traced vessels up to two
   `--truth`. A refusal ("no uncovered piece", "no measurable copy", "not known to be false") is normal: try
   another source or go on. Write down the control ids in your scratch folder, never in a message to the verifier.
   A block whose worker accepted nothing gets no control. Keep to these numbers (the third batch planted three
   shifts in two blocks). Since the third batch a control passes through the same cut at the block's work box and
   at the nerve as a worker's line and is refused when less than 40 um of it remains ("the control line is only N
   um long inside block B"): take another source. A `--truth` refusal that says the piece lies in a wide vessel
   whose body has holes is a known limit of the tools: take another piece, and note the block as having no true
   control if none can be planted.
4. Tell the verifier (SendMessage to its teammate name): "Block B is ready for review." Nothing else. Wait for its
   report; while waiting, run the next block's worker.
5. When the verifier has finished the block (`vt blocks list --status reviewed`): `vt control report --block B`.
   - The verifier passed (every false control rejected or uncertain, every true control confirmed or uncertain):
     `vt control retire B`.
   - It failed a control: `vt review void VERIFIER_JOB --block B --reason "..."`, then tell the lead (not the
     verifier) which control was missed and how; the lead decides how the block is reviewed again.
6. Rework: segments the verifier rejected or left uncertain, confirmed segments with a repair (the tool lists them
   to the worker as `rework_repair`), and dismissed candidates it rejected (vessels the worker threw away), plus
   missed vessels from its note. A missed vessel the verifier described by a control's id is passed on by its
   coordinates alone, without the id: the coordinates are the verifier's own observation of the image, not a hint
   from the control. If there is none, the block is done. Otherwise, after the
   controls are retired (a block with live controls cannot be reopened): `vt blocks reopen B --note "TEXT"`, where
   TEXT is the rework list itself: the worker sees it as its task in `claim` and `summary`, together with the
   disputed segments and dismissals, which the tool lists by itself and which must be settled before `finish` is
   accepted. Then a worker session for the SAME worker job with `--block B`. TEXT lists the items with
   the verifier's reasons in plain words ("s7: a second examiner sees a dot from above, look again and reject it or
   say what shows it is a tube; c31: a second examiner sees a tube from (x, y, z) to (x, y, z), trace it"). The
   worker's new decisions make the old verdicts on those items stale; verdicts on untouched items stay. When the
   block is `traced` again, tell the verifier "Block B is ready for review." once more: it is shown only the changed
   items. One rework round per block in the pilot; what is still disputed after it goes into your report.
   Never rework two neighbouring blocks at the same time: ends handed over mid-session made two workers build
   duplicate bridges at a shared face in the first batch. Leave out of TEXT what lies outside the block's cell.
   Statuses to expect: "reviewed" means every accepted segment has a current verdict (which may be a rejection or
   "uncertain"), not that the block is good; a verifier's rejections do not change the block's status; `review
   void` sets a reviewed block back to traced. An end handed over from a neighbouring block, or work that a
   neighbour's changes return, sets a traced or reviewed block to open, and a worker has to claim and finish it
   again; while a block holds live controls it keeps its status and that work waits, and `control retire` then
   opens the block by itself (check `vt blocks list` after every retire).
7. Scores, for blocks with hand-traced vessels: `vt score --block B` and `--verified`.

## What to record for every block (your report to the lead; a table plus short notes)
Candidates (per channel, and how many flagged along z); worker sessions, minutes and tool calls; refusals by kind;
segments accepted, rejected by the worker itself, length accepted; ends by state; verifier verdicts on segments and on
candidates; control results; after rework: verified length; score (recall, centre-line error, radius ratio; do not
quote precision, the hand-traced vessels are wide and it says little); the largest context a session reached; and in
the verifier's wall time and number of tool calls per block and pass (ask it to give them in its report); whether
the worker used `--faint` and how those traces fared; for the network candidates: how many
the block had, how many the worker adopted, of those how many it accepted and rejected (with the kinds of reasons),
how many candidates it dismissed and how (one by one after a look, or in groups), how many segments it still traced
by hand, the joins the tool made at branch points and the joins it refused, the verifier's verdicts on adopted
segments against hand-traced ones, the repairs it asked for on adopted lines, the tool calls and minutes per
decided candidate, and whether the worker read the four-candidate `adopt` picture correctly (compare three of its
accept or reject notes with the picture yourself); for the `low_contrast` flag: how many candidates of the block
carried it, how many of those the worker adopted, accepted, rejected and dismissed, and the verifier's verdicts on
the accepted ones against the accepted unflagged ones (in the first pass, before any rework); for the ends: how many
closes were refused per reason, what the worker did after a refusal (continued, adopted, joined, looked and closed
again, or tried another reason), and the calls spent on ends; and in
two or three sentences how the local model behaved: what it did well, where it wasted steps, what it got wrong. Give
paths of the evidence pictures of three verified segments and of every disputed item, so the lead can look.
Report to the lead after the first block is through every step (so that mistakes in the procedure are caught early),
then at the end of the round. Messages under 500 words.

Since the fourth batch (2026-12-02):
- A worker session works on one block: start every session, also a continuation, with `--block B`. A session
  without a block claims the next open one by itself (this happened once; that block's work was not counted).
- While the model server is fragile (it ran out of graphics memory with 4 sessions on 2026-12-01): at most 3
  worker sessions at a time, each at most 25 minutes; continue a block with a new session.
- Take times from the store (first and last event of a job in a block), never from an agent's own report: agents
  have no clock and their minutes were wrong by a factor of five and more.
- For your records: `candidates --counts --block B`, `summary --counts`, and `review list --block B --as JOB`
  (what a verifier has judged and what is left) give counts without the long lists.
- A verifier's `confirmed` counts only with opened views of its own (see the verifier brief); check the view
  folder of the verifier job before you report a block as verified.
- Wide bright columns and bands in a lattice inside the nerve are septa, not vessels (owner, 2026-12-02); lines
  on them are expected to be rejected, and a block of the nerve core may honestly end with few or no segments.
- Network candidates carry `width_um`; accepting a line over 30 um wide or low in contrast needs two thin views
  of the worker's own. Report per block how many accepts were refused for this and what the worker did next
  (looked and accepted, looked and rejected, or gave up).
