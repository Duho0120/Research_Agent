"""Load the shared EFS credentials before starting a web or worker process."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# The entrypoint invokes this file by absolute path, so include the app root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from research_agent.local_credentials import apply_credentials_to_environ


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("A command is required")
    apply_credentials_to_environ()
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
