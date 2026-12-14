# Common rules for every agent on this project

Repo: `D:\LivingEye\processing_stl\ON_processing_stl_metrics` (moved from `E:` in December 2026) (Windows 11, PowerShell and Git Bash, RTX 5090 32 GB,
32 cores, 135 GB RAM, CUDA Toolkit 13.5 at `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5`,
Visual Studio 2022, MinGW g++).
Scratchpad root (the only place for temporary files; make your own subfolder): the folder named in your own
brief. It changes with every session of the lead, so it is not written here.

## Environment
- Python only as `uv run --no-sync --group viewer python ...` and
  `uv run --no-sync --group viewer pytest -q -p no:cacheprovider ...`, from the repo root (start commands with an
  absolute `cd` to the repo root). There is no system `python`.
- Never a plain `uv sync` (it removes napari). Only the agent whose brief says so may run
  `uv sync --group viewer ...`.
- Set `OMP_NUM_THREADS=2` (PowerShell: `$env:OMP_NUM_THREADS=2`; Git Bash: `export OMP_NUM_THREADS=2`) before running
  tests or NumPy/SciPy work: several agents share this 32-core machine, and without it BLAS thread oversubscription
  makes everything crawl (measured: the fast oxygen_field tests take 25 s with it and 7.5 minutes without).
- If your shell lacks it: `$env:CUDA_PATH="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"`.
- Never use `/tmp` or the system temp folder for your own files (in Git Bash `/tmp` is the shared Windows Temp and
  another agent's files there can overwrite yours): use only your scratch subfolder.
- Scripts that may spawn processes need an `if __name__ == "__main__":` guard.
- Never open a visible GUI window and never move the mouse (napari only with `show=False`).
- Do not commit, do not change git config. Never edit `GreensV4_GPU/` or `NetFlowV2/` (upstream submodules).
- If an import fails with "Access is denied" or a DLL error, another agent is reinstalling a package: wait a few
  minutes and retry.

## Code style (strict; the project owner checks)
- Never use the em dash character anywhere; use a plain hyphen.
- As few functions as possible. Every function has a brief docstring stating its purpose, typed args and outputs.
  Every file starts with a brief overview comment or docstring.
- Quality, simplicity and robustness over development cost. No dead code, no speculative features.
- `uvx ruff check` clean on files you write or touch; do not restyle code you did not otherwise change.

## Reporting
- You cannot write report files outside code and tests, and messages over about 600 words are truncated on the way
  to the lead. Send long reports as several messages (part 1/N ...), each under 500 words, plain lists rather than
  wide tables.
- Be factual: say plainly what failed, what was skipped and what you could not verify. Never invent numbers,
  references or library features.

## Project documents worth reading when relevant
- `docs/oxygen_modeling_notes.md` (findings, owner decisions, roadmap)
- `docs/whole_field_oxygen_spec.md` (grid solver spec)
- `docs/netflow_modeling_rules.md` (flow model assumptions)
