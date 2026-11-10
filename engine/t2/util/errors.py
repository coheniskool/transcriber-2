# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ bc9f954, src/piano_transcriber/util/errors.py).
# Changes: none
"""Shared error type for pipeline stages."""


class StageError(Exception):
    """A pipeline stage failed in a way the caller should handle, not crash on.

    Carries a human-readable remedy so `pipeline.py` can record it in
    `REPORT.md` and continue with the remaining stages.
    """

    def __init__(self, stage: str, message: str, *, remedy: str = ""):
        self.stage = stage
        self.message = message
        self.remedy = remedy
        full = f"[{stage}] {message}"
        if remedy:
            full += f" — {remedy}"
        super().__init__(full)
