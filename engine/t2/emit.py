"""JSON-lines protocol shared with the Electron app.

Why: StemKit's python/separate.py talks to the app by printing one JSON object
per line; keeping the same shape lets the app's existing parser be reused.
Message types: progress, done, error, info.
"""

import json
from typing import Any


def emit(**kwargs: Any) -> None:
    """Print one JSON object on its own line and flush so the app sees it live."""
    print(json.dumps(kwargs), flush=True)
