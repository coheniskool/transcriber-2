"""Chart-quality gate (SPEC-chart-gate.md, `gate-v1` per tasks/findings/R10.md).

Independence rule (spec section 2.1): nothing in this package imports STRUM, a detector under test, the
transcribers or separation code. `tests/unit/test_gate_independence.py` enforces it.
"""

from t2.gate.config import GATE_VERSION

__all__ = ["GATE_VERSION"]
