"""Start one headless session of the local model as a tracing worker, and read back what it did.

`python -m vessel_trace.worker run --project DIR --job ID [--block B] [--minutes 30] [--note TEXT]` starts the pi
coding agent with the single tool `vt` (vessel_trace/pi/vt.ts), the worker instructions
(vessel_trace/pi/worker_prompt.md) and the job's identity in its environment, writes pi's JSON events to
`logs/<job>_<start time>.jsonl` in the project folder, stops the session after the time limit and prints one JSON
object: the log path, how the session ended, the counts of tool calls and refusals, the model's last message and
the largest context it used. All state lives in the project's store, so a session that stops early is continued by
simply starting another one for the same job.

`python -m vessel_trace.worker digest LOG` prints the same summary for a log, followed by one line per tool call
(the command, then "ok" or the refusal), which is what the orchestrator reads to see how a session went.

pi is started without any command shell: on Windows `node ~/.pi/agent/bin/pi-launcher.js`, elsewhere `pi`. VT_PI
names another launcher: a `.js` or `.mjs` file is run with node, a `.py` file with this Python (stand-ins in
tests), anything else is executed as it is; a `.cmd` or `.bat` file is refused, because cmd.exe would parse the task
text, which carries notes written by other agents, as commands. Provider and model come from VT_PI_PROVIDER (spark)
and VT_PI_MODEL (deepseek-v4.1-flash), the thinking level from VT_PI_THINKING (medium: the owner's choice of
2026-11-30).

pi runs in the folder `pi/` of the project, which holds its own `.pi/settings.json` (written on first use, never
overwritten) and is trusted for the run (`--approve`; the folder holds nothing else). It sets pi's compaction for the
worker's model through a per-model override, which takes precedence over every ordinary setting: compaction starts
when fewer than COMPACT_RESERVE tokens of the model's context are free and keeps the last COMPACT_KEEP tokens. A
reserve larger than the model's context (a global setting made for a larger model) makes pi summarise and drop the
history, pictures included, every few steps. The numbers are for the served shape of 2026-11-29 (8 streams of
262,144 tokens, each held in full by the server; one model turn may use up to 32,768 tokens).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
COMPACT_RESERVE, COMPACT_KEEP = 40000, 80000
TASK = (
    "{claim} Then trace every vessel in the block, following your procedure step by step. If you already hold a "
    'block, start with ["summary"] and continue with what is left.{note}'
)


def digest(log: Path) -> dict:
    """Summarise a pi JSON event log.

    Args:
        log: Path of the log written by `run`.

    Returns:
        {"calls": number of tool calls, "refusals": number of calls that returned an error (a call cut off by the
        end of the session has the result "no result" and is not counted), "context_tokens": the
        largest total token count of one model turn, "last_message": the model's last text, "model_errors": error
        texts reported by the model server, "model_failed": True when the model's last turn ended in such an error
        (the session then stopped in the middle of its work), "steps": [[command line, "ok" or the refusal text],
        ...]}.
    """
    steps, last, errors, context, failed = [], "", [], 0, False
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind, message = event.get("type"), event.get("message")
        if kind == "tool_execution_start":
            args = event.get("args")
            args = args.get("args") if isinstance(args, dict) else args
            steps.append([" ".join(map(str, args if isinstance(args, list) else [args or ""])), "no result"])
        elif kind == "tool_execution_end" and steps:
            result = event.get("result")
            content = result.get("content") if isinstance(result, dict) else None
            texts = [str(p.get("text") or "") for p in content or [] if isinstance(p, dict) and p.get("type") == "text"]
            steps[-1][1] = "ok"
            if event.get("isError"):
                try:
                    steps[-1][1] = str(json.loads(texts[0])["error"])
                except (ValueError, KeyError, IndexError, TypeError):
                    steps[-1][1] = " ".join(texts)[:500] or "error"
        elif kind == "message_end" and isinstance(message, dict) and message.get("role") == "assistant":
            parts = message.get("content") if isinstance(message.get("content"), list) else []
            text = " ".join(str(p.get("text") or "") for p in parts if isinstance(p, dict) and p.get("type") == "text")
            last = text.strip() or last
            usage = message.get("usage") if isinstance(message.get("usage"), dict) else {}
            if isinstance(usage.get("totalTokens"), int | float):
                context = max(context, int(usage["totalTokens"]))
            failed = bool(message.get("errorMessage"))
            if failed:
                errors.append(str(message["errorMessage"]))
    return {
        "calls": len(steps),
        "refusals": sum(result not in ("ok", "no result") for _, result in steps),
        "context_tokens": context,
        "last_message": last,
        "model_errors": errors,
        "model_failed": failed,
        "steps": steps,
    }


def run(project: Path, job: str, block: str | None, minutes: float, note: str) -> dict:
    """Run one worker session to its end or to the time limit.

    Args:
        project: Project folder (the job must be registered there as a worker).
        job: Worker job id.
        block: Block to claim, or None for the next open prepared block.
        minutes: Time limit; the session is stopped when it is reached.
        note: Extra instructions from the orchestrator, appended to the task (may be empty).

    Returns:
        {"log", "ended" ("finished", "model error" when pi ended normally after the model's last turn had failed,
        "time limit" or "exit code N"), "seconds"} plus the keys of `digest` without "steps" and "model_failed".

    Raises:
        ValueError: If VT_PI names a batch file or pi cannot be started, or no block is given and the job holds none
            (a session works on one block, fixed here as VT_BLOCK, never chosen by the model).
    """
    if block is None:  # the block the job holds; a session never picks one by itself
        from vessel_trace.store import Store

        store = Store(project)
        try:
            held = [b["id"] for b in store.blocks() if b.get("job") == job and b["status"] == "claimed"]
        finally:
            store.close()
        if not held:
            raise ValueError(f"job {job} holds no block: give --block B")
        block = held[0]
    windows = os.name == "nt"
    pi = Path(os.environ.get("VT_PI") or (Path.home() / ".pi/agent/bin/pi-launcher.js" if windows else "pi"))
    if pi.suffix.lower() in (".cmd", ".bat"):
        raise ValueError(
            f"{pi} is a batch file: cmd.exe would parse the task text as commands; set VT_PI to pi's launcher "
            ".js file or to an executable"
        )
    start = {".js": ["node"], ".mjs": ["node"], ".py": [sys.executable]}.get(pi.suffix.lower(), []) + [str(pi)]
    claim = f'Claim block {block} with ["claim", "{block}"].' if block else 'Claim your block with ["claim"].'
    task = TASK.format(claim=claim, note=f" Note from the supervisor: {note}" if note else "")
    provider, model = os.environ.get("VT_PI_PROVIDER", "spark"), os.environ.get("VT_PI_MODEL", "deepseek-v4.1-flash")
    command = [
        *start, "-p", "--mode", "json", "--provider", provider, "--model", model,
        "--thinking", os.environ.get("VT_PI_THINKING", "medium"), "--no-session", "-ne", "--approve",
        "-e", str(REPO / "vessel_trace/pi/vt.ts"), "--tools", "vt",
        "--system-prompt", str(REPO / "vessel_trace/pi/worker_prompt.md"), task,
    ]  # fmt: skip
    logs, settings = project / "logs", project / "pi" / ".pi" / "settings.json"
    logs.mkdir(parents=True, exist_ok=True)
    if not settings.is_file():
        settings.parent.mkdir(parents=True, exist_ok=True)
        budget = {"reserveTokens": COMPACT_RESERVE, "keepRecentTokens": COMPACT_KEEP}
        chosen = {"compaction": {"enabled": True, "modelOverrides": {f"{provider}/{model}": budget}}}
        settings.write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    log = logs / f"{job}_{time.strftime('%Y%m%dT%H%M%S')}.jsonl"
    env = os.environ | {"VT_REPO": str(REPO), "VT_PROJECT": str(project), "VT_JOB": job, "VT_ROLE": "worker",
                        "VT_BLOCK": block}  # fmt: skip
    started = time.monotonic()
    with open(log, "wb") as out, open(log.with_suffix(".err"), "wb") as err:
        try:
            process = subprocess.Popen(
                command, cwd=project / "pi", env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err
            )
        except OSError as error:
            process, failure = None, f"pi could not be started ({' '.join(start)}): {error}"
        else:
            try:
                code = process.wait(timeout=minutes * 60)
                ended = "finished" if code == 0 else f"exit code {code}"
            except subprocess.TimeoutExpired:
                ended = "time limit"
                if windows:  # node starts the tool's processes below it: stop the whole process tree
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, check=False)
                else:
                    process.kill()
                process.wait()
    if process is None:  # no session ran: leave no empty logs behind
        log.unlink()
        log.with_suffix(".err").unlink()
        raise ValueError(failure)
    summary = digest(log)
    del summary["steps"]
    if summary.pop("model_failed") and ended == "finished":
        ended = "model error"
    return {"log": str(log), "ended": ended, "seconds": round(time.monotonic() - started, 1)} | summary


def main(argv: list[str] | None = None) -> int:
    """Run `run` or `digest` from the command line and print the result.

    Args:
        argv: Arguments without the program name (sys.argv[1:] when None).

    Returns:
        0, or 2 when a run did not start or did not end with "finished".
    """
    parser = argparse.ArgumentParser(prog="python -m vessel_trace.worker", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    p.add_argument("--project", required=True, type=Path)
    p.add_argument("--job", required=True)
    p.add_argument("--block")
    p.add_argument("--minutes", type=float, default=30.0)
    p.add_argument("--note", default="")
    commands.add_parser("digest").add_argument("log", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        try:
            result = run(args.project.resolve(), args.job, args.block, args.minutes, args.note)
        except ValueError as error:
            print(json.dumps({"error": str(error)}))
            return 2
        print(json.dumps(result))
        return 0 if result["ended"] == "finished" else 2
    result = digest(args.log)
    steps = result.pop("steps")
    print(json.dumps(result))
    for command, outcome in steps:
        print(f"{command}\n    {outcome}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
