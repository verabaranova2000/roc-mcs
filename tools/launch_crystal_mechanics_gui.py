from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("QT_API", "pyqt6")
os.environ.setdefault("PYTHONUTF8", "1")

from roc_mcs.gui.crystal_mechanics.window import run_window  # noqa: E402


def main() -> int:
    return run_window(ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
