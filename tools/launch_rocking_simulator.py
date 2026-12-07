from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
os.environ.setdefault("QT_API", "pyqt6")
os.environ.setdefault("PYTHONUTF8", "1")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ROC-MCS ideal-crystal rocking-curve imaging simulator"
    )
    parser.add_argument("--theme", choices=("light", "dark"), default=None)
    args = parser.parse_args(argv)
    try:
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QApplication, QMessageBox
        from roc_mcs.gui.rocking_simulator.window import RockingSimulatorWindow
    except ImportError as exc:
        print(
            "Не найдены зависимости приложения. Для запуска нужны PyQt6, "
            "Matplotlib и зависимости ROI Explorer; для 3D-окна также VTK.",
            file=sys.stderr,
        )
        print(f"Подробности: {exc}", file=sys.stderr)
        return 2

    app = None
    try:
        # Must be set before QApplication is created when multiple VTK/QVTK
        # windows are opened in the same process.
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
        app = QApplication.instance() or QApplication(sys.argv[:1])
        if args.theme:
            app.setProperty("rocMcsTheme", args.theme)
        window = RockingSimulatorWindow()
        window.show()
        return app.exec()
    except Exception as exc:
        if app is None:
            try:
                app = QApplication.instance() or QApplication(sys.argv[:1])
            except Exception:
                print(f"Не удалось запустить симулятор: {exc}", file=sys.stderr)
                return 2
        QMessageBox.critical(None, "Не удалось запустить симулятор", str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
