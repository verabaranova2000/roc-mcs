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
    parser = argparse.ArgumentParser(description="ROC-MCS Crystal Geometry Planner")
    parser.add_argument("--model", default="caf2_fluorite", help="ID модели из theory.crystals")
    parser.add_argument("--a", type=float, default=5.4635, help="Параметр a CaF2, Å")
    parser.add_argument("--wavelength", type=float, default=0.7093, help="Длина волны, Å")
    args = parser.parse_args(argv)
    try:
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QApplication, QMessageBox
        from roc_mcs.gui.crystal_geometry.window import CrystalGeometryPlannerWindow
    except ImportError as exc:
        print(f"Не найдены зависимости GUI (нужны PyQt6 и VTK с Qt-интеграцией): {exc}", file=sys.stderr)
        return 2
    app = None
    try:
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
        app = QApplication.instance() or QApplication(sys.argv[:1])
        window = CrystalGeometryPlannerWindow(model_id=args.model, lattice_a_A=args.a, wavelength_A=args.wavelength)
        window.show()
        return app.exec()
    except Exception as exc:
        if app is None:
            try:
                app = QApplication.instance() or QApplication(sys.argv[:1])
            except Exception:
                print(f"Не удалось запустить планировщик геометрии: {exc}", file=sys.stderr)
                return 2
        QMessageBox.critical(None, "Не удалось запустить планировщик геометрии", str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
