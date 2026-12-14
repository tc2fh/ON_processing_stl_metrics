"""Entry point of `python -m vessel_trace`: runs vessel_trace.cli.main and exits with its code."""

import sys

from vessel_trace.cli import main

if __name__ == "__main__":
    sys.exit(main())
