"""Imported first by every script: run from the repository root and make ``src`` importable.

This way relative paths such as ``outputs/`` mean the same thing wherever a script is started from.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
for stream in (sys.stdout, sys.stderr):  # never crash on a console that cannot print "°" or "±"
    stream.reconfigure(errors="replace")
