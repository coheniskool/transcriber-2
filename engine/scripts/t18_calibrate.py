"""T18b calibration job (CPU): labels in their own process and hashed first, then features, LOSO, the
model and tasks/findings/T18b.md. Usage (cwd = engine/): python scripts/t18_calibrate.py"""

import subprocess
import sys

for step in ("labels", "calibrate"):
    rc = subprocess.run([sys.executable, "-m", "t2.cli", "review", step], check=False).returncode
    if rc:
        sys.exit(rc)
