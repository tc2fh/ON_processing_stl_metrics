/**
 * pi extension of the vessel tracing toolkit: one tool, `vt`, that runs the toolkit's command line
 * (`uv run --no-sync --group viewer python -m vessel_trace <args>` in the repository VT_REPO) for the worker model.
 *
 * The project, job and role come from pi's environment (VT_PROJECT, VT_JOB, VT_ROLE; for a worker session also its
 * block, VT_BLOCK, which the command line honours in `claim`) and cannot be overridden by
 * the model. The tool returns the command's JSON as text and the PNGs it lists under `images` as image items
 * (at most MAX_IMAGES). Load with `pi -e vessel_trace/pi/vt.ts`.
 *
 * The model server refuses a request with more than 67 pictures, and pi keeps every picture of the session in the
 * history, so before each model call the oldest pictures are replaced by a line of text (`forgetPictures`).
 */

import { execFile } from "node:child_process";
import { readFile } from "node:fs/promises";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

/**
 * The time limit per command: 180 s, or VT_TIMEOUT_S from pi's environment (set by the operator, never by the model)
 * when that is a positive finite number; any other value is ignored with a note on standard error.
 * @returns The limit in milliseconds.
 */
function timeoutMs(): number {
  const given = process.env.VT_TIMEOUT_S;
  const seconds = Number(given);
  if (given === undefined || given === "") return 180_000;
  if (Number.isFinite(seconds) && seconds > 0) return seconds * 1000;
  console.error(`vt: VT_TIMEOUT_S=${JSON.stringify(given)} is not a positive number of seconds; using 180 s`);
  return 180_000;
}

const TIMEOUT_MS = timeoutMs();
const MAX_IMAGES = 4;
const LOCKED = /^--(project|job|role)(=|$)/;
const KEEP_PICTURES = 30; // the newest pictures always stay in the history
const DROP_STEP = 25; // older ones leave in groups of this size, so the server's cached prefix changes rarely
const FORGOTTEN = "[picture no longer in memory: make the view again if you need it]";

type Item = { type: string; text?: string };
type Message = { content?: unknown };

/**
 * The history for the next model call with its oldest pictures replaced by a line of text. At most
 * KEEP_PICTURES + DROP_STEP - 1 pictures stay (54, under the server's limit of 67 with room for the next result).
 * @param messages The conversation as pi holds it (not changed).
 * @returns The same list when nothing has to go, else a copy with the oldest pictures replaced.
 */
export function forgetPictures<M extends Message>(messages: M[]): M[] {
  const pictures = (m: Message) => (Array.isArray(m.content) ? (m.content as Item[]).filter((i) => i?.type === "image").length : 0);
  let drop = Math.floor(Math.max(0, messages.reduce((n, m) => n + pictures(m), 0) - KEEP_PICTURES) / DROP_STEP) * DROP_STEP;
  if (drop === 0) return messages;
  return messages.map((m) => {
    if (drop === 0 || pictures(m) === 0) return m;
    const content = (m.content as Item[]).map((i) => (i?.type === "image" && drop-- > 0 ? { type: "text", text: FORGOTTEN } : i));
    return { ...m, content };
  });
}

const DESCRIPTION = `Vessel tracing tool. Pass the command and its options as a list of strings in "args", for example
["view", "--block", "b21_7_6"]. Every call returns one JSON object; pictures listed under "images" are attached.
On a refusal the JSON holds "error" saying what to do instead.
Points: "x,y,z" in um, "c12" (middle of candidate 12), "c12:0" / "c12:1" (its ends), "s3" (middle of segment 3),
"s3:0" / "s3:1" (its ends), "v4:PX,PY" (pixel PX,PY of your view v4; in trace and snap its depth is the middle of the vessel
under that pixel).
Worker commands:
- claim [BLOCK]: take your block; a session works on one block only and cannot claim another.
- view --block B | --centre POINT [--normal z|y|x|a,b,c] [--width UM] [--height UM] [--thickness UM] [--tiles N]
  [--channels sma,endomucin] [--marks auto|all|none|c3,c9] [--no-traces] [--outline]: render a labelled view
  (at most 12 marks by default: open ends cyan, then candidates, blob-like ones red; traces orange/yellow; block cell
  blue; the output names the candidates left unmarked). view --block B alone shows the whole block in 6 depth tiles.
- candidates [--disposition pending|accepted|dismissed] [--offset N]: the block's candidates (id, channel, length,
  along_z, point; faint ones marked: trace those with --faint; network lines carry "prominence", "low_contrast"
  when the line does not stand out from bright tissue around it, and "width_um", the width of the bright
  structure the line lies in: a tube of its own reads 8 to 27), tubes first, longest first; at
  most 24 per answer ("total" says how many there are: decide the ones shown, then call it again).
- look c12 [c15 c18 c20]: up to 4 candidates in one picture, each from above and from the side (200 to 500 um wide,
  growing with the candidate; the slab from above spans the candidate's depth, 40 to 150 um; one grey window for all
  rows).
- click VIEW PX PY: the point under a pixel of a view.
- snap POINT --channel sma: move a point to the middle of the nearest vessel (searches 10, 25, then 50 um).
- profile CHANNEL POINT POINT: image values along a straight line.
- trace POINT POINT [POINT ...] --channel sma [--dry-run] [--faint | --no-snap]: each point is first moved to the
  middle of the vessel, then the centre line runs through them IN THE ORDER GIVEN (give them in order along the
  tube); stored as a proposed segment. Output: segment id, measures, warnings, ends, n_points, radius
  median/min/max, and an evidence picture (--dry-run stores nothing; --faint follows a faint thin tube that has no
  vessel body: each point moves to the strongest ridge within 20 um; --no-snap keeps your points as given and cannot
  go with --faint). A path leaving your block is cut at its face; cut_at_block_face says which end to mark
  leaves_block. A path leaving the nerve is cut too; cut_at_nerve says which end to close with leaves_nerve.
- adopt c12 [c15 c18 c20]: up to 4 candidates; each candidate's own centre line becomes a proposed segment,
  measured, warned about and cut like a trace. Output: per candidate its segment id, one line of measures,
  warnings if any (--full gives every number), and one picture with the evidence of each. Then accept or reject
  every one of the segments. A segment whose line is low_contrast or lies in a structure over 30 um wide is
  accepted only after two thin views of your own without traces (the refusal gives the commands). When you accept an
  adopted segment its candidate is done, and its ends are joined to the accepted segments it meets at a branch
  point or continues end to end within 25 um ("joined" lists them; "join_refused" says which were not and why).
- accept SEGMENT --class artery|vein|capillary|lymphatic|unknown --confidence high|medium|low --note TEXT
  [--candidates c1,c2] [--evidence v3,v7]: accept a traced segment; the listed candidates become part of it. A trace
  with warnings is accepted only with --confidence low and a note saying why the warning is wrong.
- reject SEGMENT --note TEXT [--dismiss] [--replaced-by SEGMENT | --withdraw-confirmed]: reject a traced or
  adopted segment; --dismiss (adopted segments only) also dismisses its candidate with the note as the reason,
  when there is no tube there at all. A segment a review confirmed is rejected only with --replaced-by (your new
  trace on the same place) or --withdraw-confirmed and a note saying why it is no vessel.
- dismiss CANDIDATE [CANDIDATE ...] --reason TEXT: dismiss candidates that are no vessel (say why).
- end s3:1 --state joined --other SEGMENT | --state leaves_block | --state closed --reason
  fades|leaves_volume|leaves_nerve|image_edge|too_thin [--note TEXT]: settle an end of an accepted segment.
  Every reason is checked. "fades" and "too_thin" are refused when the tools see the tube or another candidate
  going on beyond the end: continue, adopt or join as the answer says, or make a view that holds the end
  (view --centre s3:1) and close it again. "image_edge" and "leaves_volume" need the end within 10 um of the
  image's face. "leaves_nerve" needs the end outside the labelled nerve, or a line cut at the nerve.
  A join to a line more than 25 um away is refused unless the stain goes on between the ends: trace between them.
- Chains: accepted segments joined end to end or at branch points form a chain. Only a chain of 200 um or more, or
  one with an end closed as leaves_nerve, leaves_volume or image_edge, counts as a vessel; a shorter one is a
  fragment: it stays stored but is not counted, reviewed or exported. accept and end answer with "chain" (id,
  members, length_um, counts, short_by_um) and, for a fragment, "next": its open ends and what continues each (a
  candidate to adopt, a segment to join). reject of a segment whose chain had more than one member answers with
  "chains" (a list: what is left of that chain).
  Grow every vessel from both ends until it counts or the tube really ends.
- chains: every chain of your block, fragments first, with "open_ends": per open end the continuations offered.
- summary: what is left in your block (pending candidates, proposed segments, open ends, rework a review asks for)
  and "in_short": the true counts in one line, chains included; quote it instead of counting yourself.
- finish BLOCK --note TEXT: finish the block when nothing is left; it answers with the chain counts and the same
  "in_short" line.`;

/** Result of one command line run. */
interface Run {
  code: number | null;
  stdout: string;
  stderr: string;
  failure: string;
}

/**
 * Run the toolkit's command line and collect its output.
 * @param repo Repository folder (working directory).
 * @param args Command and options.
 * @param signal Abort signal of the tool call.
 * @returns Exit code, standard output and error, and a failure text when the process could not run or timed out.
 */
function runCommand(repo: string, args: string[], signal: AbortSignal | undefined): Promise<Run> {
  return new Promise((resolve) => {
    let stopped = "";
    const child = execFile(
      "uv",
      ["run", "--no-sync", "--group", "viewer", "python", "-m", "vessel_trace", ...args],
      // no shell: every argument reaches python as it is; detached elsewhere than Windows so the group can be killed
      { cwd: repo, env: process.env, maxBuffer: 64 * 2 ** 20, windowsHide: true, detached: process.platform !== "win32" },
      (error, stdout, stderr) => {
        clearTimeout(timer);
        signal?.removeEventListener("abort", onAbort);
        const code = error ? (typeof error.code === "number" ? error.code : null) : 0;
        let failure = "";
        if (stopped) {
          failure = `the command was ${stopped}; it may have completed anyway: check \`summary\` before repeating it`;
        } else if (error && code === null) failure = `the command could not run: ${error.message}`;
        resolve({ code, stdout: String(stdout), stderr: String(stderr), failure });
      },
    );
    /**
     * Kill the command with every process it started (uv and the python under it).
     * @param why What stopped it, for the message.
     */
    const stop = (why: string) => {
      if (stopped || child.pid === undefined) return;
      stopped = why;
      if (process.platform === "win32") execFile("taskkill", ["/T", "/F", "/PID", String(child.pid)], { windowsHide: true });
      else process.kill(-child.pid, "SIGKILL");
    };
    const timer = setTimeout(() => stop(`stopped after ${TIMEOUT_MS / 1000} s`), TIMEOUT_MS);
    /** Stop the command when the tool call is cancelled. */
    const onAbort = () => stop("cancelled");
    if (signal?.aborted) onAbort();
    else signal?.addEventListener("abort", onAbort);
  });
}

/**
 * Register the `vt` tool and the handler that keeps the number of pictures in the history under the server's limit.
 * @param pi The extension API.
 */
export default function (pi: ExtensionAPI) {
  pi.on("context", (event: { messages: Message[] }) => {
    const messages = forgetPictures(event.messages);
    return messages === event.messages ? undefined : { messages };
  });
  pi.registerTool({
    name: "vt",
    label: "Vessel trace",
    description: DESCRIPTION,
    promptSnippet: "Trace vessels with the vessel tracing command line (views, candidates, traces, ends)",
    parameters: {
      type: "object",
      properties: {
        args: {
          type: "array",
          items: { type: "string" },
          description: 'The command and its options, one string each, such as ["trace", "c12:0", "c12:1", "--channel", "sma"]',
        },
      },
      required: ["args"],
      additionalProperties: false,
    } as never,
    executionMode: "sequential",

    async execute(_toolCallId: string, params: { args: string[] }, signal: AbortSignal | undefined) {
      const missing = ["VT_REPO", "VT_PROJECT", "VT_JOB", "VT_ROLE"].filter((name) => !process.env[name]);
      if (missing.length) throw new Error(`pi was started without ${missing.join(", ")}; the tool cannot run`);
      const locked = params.args.filter((arg) => LOCKED.test(arg));
      if (locked.length) {
        throw new Error(`${locked.join(", ")} cannot be given: the project, job and role are fixed for this session`);
      }
      const run = await runCommand(process.env.VT_REPO as string, params.args, signal);
      if (run.failure) throw new Error(`${run.failure}\n${run.stderr.slice(-2000)}`);
      let result: { images?: unknown };
      try {
        result = JSON.parse(run.stdout);
      } catch {
        throw new Error(`the command printed no JSON (exit code ${run.code}):\n${run.stdout.slice(-1000)}\n${run.stderr.slice(-2000)}`);
      }
      const images = Array.isArray(result.images) ? result.images.map(String) : [];
      let text = run.stdout.trim();
      if (images.length > MAX_IMAGES) {
        text += `\n(${images.length - MAX_IMAGES} more pictures were made but not attached: ${images.slice(MAX_IMAGES).join(", ")})`;
      }
      const content: ({ type: "text"; text: string } | { type: "image"; data: string; mimeType: string })[] = [
        { type: "text", text },
      ];
      for (const path of images.slice(0, MAX_IMAGES)) {
        content.push({ type: "image", data: (await readFile(path)).toString("base64"), mimeType: "image/png" });
      }
      return { content, details: { code: run.code, images }, isError: run.code !== 0 };
    },
  });
}
