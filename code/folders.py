"""Lets every script import the shared scripts, whichever folder of code/ they are in.  Each script imports this file first."""
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
FOLDERS = [d for d in sorted(CODE.rglob("*")) if d.is_dir() and any(d.glob("*.py")) and d.name not in ("__pycache__", "later_checks")]
for d in FOLDERS:
    if str(d) not in sys.path:
        sys.path.append(str(d))


def find(name):
    """Full path of a script, given its file name."""
    return str(next(d / name for d in FOLDERS if (d / name).exists()))
