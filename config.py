"""Local settings, loaded from a .env file next to this one.

.env holds things that belong to YOUR machine (network addresses, keys) and is listed in
.gitignore, so it never goes to GitHub. Copy .env.example to .env and fill it in.
"""

import os
from pathlib import Path

ENV_FILE = Path(__file__).parent / ".env"

if ENV_FILE.exists():
    for line in ENV_FILE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())  # a real environment variable wins
