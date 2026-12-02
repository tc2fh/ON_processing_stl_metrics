"""Tests of vessel_trace.worker: the digest of a pi event log and the session runner, with a stand-in for pi
(a Python script that prints events, or sleeps past the time limit)."""

from __future__ import annotations

import json
import textwrap
import time
from pathlib import Path

import pytest

from vessel_trace import worker

EVENTS = [
    {"type": "tool_execution_start", "toolName": "vt", "args": {"args": ["claim"]}},
    {"type": "tool_execution_end", "isError": False, "result": {"content": [{"type": "text", "text": "{}"}]}},
    {"type": "message_end", "message": {"role": "assistant", "content": [], "usage": {"totalTokens": 900}}},
    {"type": "tool_execution_start", "toolName": "vt", "args": {"args": ["trace", "c1", "c2", "--channel", "sma"]}},
    {
        "type": "tool_execution_end",
        "isError": True,
        "result": {"content": [{"type": "text", "text": json.dumps({"error": "waypoint c1: no ridge", "images": []})}]},
    },
    {
        "type": "message_end",
        "message": {
            "role": "assistant",
            "content": [{"type": "text", "text": "Block done: 1 vessel."}],
            "usage": {"totalTokens": 1500},
        },
    },
    {"type": "message_end", "message": {"role": "user", "content": [{"type": "text", "text": "not the model"}]}},
    {"type": "message_end", "message": {"role": "assistant", "content": [], "usage": {"totalTokens": "many"}}},
    {"type": "tool_execution_start", "args": ["summary"]},
    {"type": "tool_execution_end", "isError": True, "result": "broken"},
    {"type": "tool_execution_start", "args": {"args": "claim"}},
]
ODD_LINES = ["not json", "5", "[1, 2]", '{"type": "message_end", "message": 3}']
ECHO_TASK = """
    import json, sys
    print(json.dumps({"type": "message_end", "message": {"role": "assistant",
          "content": [{"type": "text", "text": sys.argv[-1]}]}}))
"""


def fake_pi(folder: Path, body: str) -> str:
    """Write a stand-in for pi: a Python script, which the runner starts with this Python.

    Args:
        folder: Folder for the file.
        body: Python source of the stand-in.

    Returns:
        Path of the script to put into VT_PI.
    """
    script = folder / "fake_pi.py"
    script.write_text(textwrap.dedent(body), encoding="utf-8")
    return str(script)


def test_digest_counts_calls_refusals_and_keeps_the_last_model_text(tmp_path: Path) -> None:
    """The digest lists every tool call with "ok" or its refusal text, reports the model's own last message, and
    survives lines that are no JSON objects, malformed events and a cut-off last line."""
    log = tmp_path / "w1.jsonl"
    log.write_text("\n".join([*ODD_LINES, *map(json.dumps, EVENTS), '{"type": "message_end", "mess']), encoding="utf-8")
    out = worker.digest(log)
    assert out["steps"] == [
        ["claim", "ok"],
        ["trace c1 c2 --channel sma", "waypoint c1: no ridge"],
        ["summary", "error"],
        ["claim", "no result"],
    ]
    assert (out["calls"], out["refusals"], out["context_tokens"]) == (4, 2, 1500)
    assert out["last_message"] == "Block done: 1 vessel."  # not replaced by the later empty assistant message
    assert out["model_errors"] == [] and out["model_failed"] is False


def test_run_passes_the_identity_and_task_and_logs_the_events(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A session gets the job's identity in its environment, the block and the note in its task, its own trusted
    settings folder as working directory, and its events end up in the project's logs folder."""
    body = """
        import json, os, sys
        told = {k: os.environ[k] for k in ("VT_REPO", "VT_PROJECT", "VT_JOB", "VT_ROLE")} | {"argv": sys.argv[1:]}
        told["cwd"] = os.getcwd()
        print(json.dumps({"type": "message_end", "message": {"role": "assistant",
              "content": [{"type": "text", "text": json.dumps(told)}], "usage": {"totalTokens": 7}}}))
    """
    monkeypatch.setenv("VT_PI", fake_pi(tmp_path, body))
    for name in ("VT_PI_PROVIDER", "VT_PI_MODEL", "VT_PI_THINKING"):
        monkeypatch.delenv(name, raising=False)
    project = tmp_path / "project"
    out = worker.run(project, "w7", "b1_2_3", 1.0, "s4 doubled back")
    assert out["ended"] == "finished" and out["calls"] == 0 and out["context_tokens"] == 7
    assert Path(out["log"]).parent == project / "logs" and Path(out["log"]).name.startswith("w7_")
    told = json.loads(out["last_message"])
    assert (told["VT_JOB"], told["VT_ROLE"], Path(told["VT_PROJECT"])) == ("w7", "worker", project)
    assert (Path(told["VT_REPO"]) / "vessel_trace" / "worker.py").is_file()
    assert Path(told["cwd"]) == project / "pi"  # pi's project settings: compaction that fits this model's context
    settings = json.loads((project / "pi" / ".pi" / "settings.json").read_text(encoding="utf-8"))
    budget = settings["compaction"]["modelOverrides"]["spark/deepseek-v4.1-flash"]  # beats any ordinary setting
    assert 32768 <= budget["reserveTokens"] < 262144 - budget["keepRecentTokens"]
    argv = told["argv"]
    assert argv[argv.index("--tools") + 1] == "vt" and "--no-session" in argv and "--approve" in argv
    assert argv[argv.index("--thinking") + 1] == "medium" and argv[argv.index("--model") + 1] == "deepseek-v4.1-flash"
    assert Path(argv[argv.index("--system-prompt") + 1]).is_file() and Path(argv[argv.index("-e") + 1]).is_file()
    assert 'Claim block b1_2_3 with ["claim", "b1_2_3"]' in argv[-1] and "s4 doubled back" in argv[-1]


def test_run_gives_the_note_to_the_model_verbatim_and_runs_none_of_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A note with quotes, an ampersand, a redirection and a variable reaches the model unchanged and nothing in it
    is executed (the task used to go through pi.cmd, where cmd.exe cut it at the quote and ran the rest)."""
    monkeypatch.setenv("VT_PI", fake_pi(tmp_path, ECHO_TASK))
    marker = tmp_path / "HACKED.txt"
    note = f'the 3" vessel & echo HACKED> {marker} | %USERNAME% ^ $(whoami) `id`'
    out = worker.run(tmp_path / "project", "w1", "b1_2_3", 1.0, note)
    assert out["ended"] == "finished" and out["last_message"].endswith(note)
    assert not marker.exists()


def test_run_refuses_a_batch_file_and_reports_a_missing_pi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A .cmd launcher is refused before anything runs; a launcher that does not exist gives a clear error and leaves
    no empty logs; the command line reports the failure with exit code 2."""
    project = tmp_path / "project"
    monkeypatch.setenv("VT_PI", str(tmp_path / "pi.cmd"))
    with pytest.raises(ValueError, match="batch file"):
        worker.run(project, "w1", "b1_2_3", 1.0, "")
    monkeypatch.setenv("VT_PI", str(tmp_path / "no_such_pi_program"))
    with pytest.raises(ValueError, match="could not be started"):
        worker.run(project, "w1", "b1_2_3", 1.0, "")
    assert list((project / "logs").iterdir()) == []
    assert worker.main(["run", "--project", str(project), "--job", "w1"]) == 2


def test_run_keeps_an_existing_pi_settings_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The project's pi settings are written once and never overwritten (the owner may have tuned them)."""
    monkeypatch.setenv("VT_PI", fake_pi(tmp_path, ECHO_TASK))
    settings = tmp_path / "project" / "pi" / ".pi" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text('{"compaction": {"enabled": false}}', encoding="utf-8")
    worker.run(tmp_path / "project", "w1", "b1_2_3", 1.0, "")
    assert json.loads(settings.read_text(encoding="utf-8")) == {"compaction": {"enabled": False}}


def test_run_takes_model_and_thinking_level_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another provider, model and thinking level reach pi, and the compaction budget is written for that model."""
    body = """
        import json, sys
        print(json.dumps({"type": "message_end", "message": {"role": "assistant",
              "content": [{"type": "text", "text": json.dumps(sys.argv[1:])}]}}))
    """
    monkeypatch.setenv("VT_PI", fake_pi(tmp_path, body))
    for name, value in (("VT_PI_PROVIDER", "lab"), ("VT_PI_MODEL", "big/model"), ("VT_PI_THINKING", "high")):
        monkeypatch.setenv(name, value)
    argv = json.loads(worker.run(tmp_path / "project", "w1", "b1_2_3", 1.0, "")["last_message"])
    assert [argv[argv.index(k) + 1] for k in ("--provider", "--model", "--thinking")] == ["lab", "big/model", "high"]
    settings = json.loads((tmp_path / "project" / "pi" / ".pi" / "settings.json").read_text(encoding="utf-8"))
    assert list(settings["compaction"]["modelOverrides"]) == ["lab/big/model"]


def test_run_reports_a_session_that_the_model_server_ended(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A session whose last model turn failed (the server refused the request) is reported as "model error", not
    as finished, although pi itself ends normally; an error the model recovered from does not count."""
    refused = "400: At most 67 image(s) may be provided in one prompt."
    for last_failed, expected in ((False, "finished"), (True, "model error")):
        turns = [{"errorMessage": refused, "content": []}, {"content": [{"type": "text", "text": "done"}]}]
        events = [
            {"type": "message_end", "message": {"role": "assistant"} | turn}
            for turn in turns[:: -1 if last_failed else 1]
        ]
        body = f"print({chr(10).join(map(json.dumps, events))!r})"
        monkeypatch.setenv("VT_PI", fake_pi(tmp_path, body))
        out = worker.run(tmp_path / f"project{last_failed}", "w1", "b1_2_3", 1.0, "")
        assert out["ended"] == expected and out["model_errors"] == [refused] and "model_failed" not in out
    assert worker.main(["run", "--project", str(tmp_path / "projectTrue"), "--job", "w1"]) == 2  # still the failing pi


def test_run_stops_a_session_at_the_time_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A session that outlives its limit is stopped with its whole process tree and reported as "time limit"."""
    alive = tmp_path / "alive.txt"
    body = f"""
        import pathlib, time
        for k in range(600):
            pathlib.Path(r"{alive}").write_text(str(k))
            time.sleep(0.1)
    """
    monkeypatch.setenv("VT_PI", fake_pi(tmp_path, body))
    out = worker.run(tmp_path / "project", "w1", "b1_2_3", 0.05, "")
    assert out["ended"] == "time limit" and out["seconds"] < 30
    seen = alive.read_text()
    time.sleep(0.5)
    assert alive.read_text() == seen  # the stand-in no longer runs
