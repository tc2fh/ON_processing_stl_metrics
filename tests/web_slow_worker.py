"""Stand-in for scripts.solver_worker in the web viewer's tests: it starts a child process, writes both process ids
next to the job file and waits, so that a test can cancel a run that is certainly still running and check that the
worker and its child are gone.

Usage: python -m tests.web_slow_worker JOB RESULT
"""

import os
import subprocess
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    job = Path(sys.argv[1])
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    (job.parent / "pids.txt").write_text(f"{os.getpid()} {child.pid}", encoding="utf-8")
    time.sleep(600)
