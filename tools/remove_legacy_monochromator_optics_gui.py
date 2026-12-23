from __future__ import annotations

"""Remove the superseded nested monochromator GUI package safely.

The supported desktop package lives at:
    src/roc_mcs/gui/monochromator_optics/
The former duplicate location was:
    src/roc_mcs/monochromator_optics/gui/
Only the latter directory is removed, and only after the supported package is
verified to contain its window entry point.
"""

from pathlib import Path
import shutil


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    supported = project_root / "src" / "roc_mcs" / "gui" / "monochromator_optics" / "window.py"
    legacy = project_root / "src" / "roc_mcs" / "monochromator_optics" / "gui"

    if not supported.is_file():
        print("ERROR: новая GUI-точка не найдена; ничего не удалено:", supported)
        return 2

    if not legacy.exists():
        print("OK: старый вложенный GUI-пакет уже отсутствует.")
        return 0

    if not legacy.is_dir() or legacy.is_symlink():
        print("ERROR: старый путь существует, но не является обычным каталогом; ничего не удалено:", legacy)
        return 3

    shutil.rmtree(legacy)
    print("OK: удалён только устаревший каталог:", legacy.relative_to(project_root))
    print("OK: активный GUI остаётся в src/roc_mcs/gui/monochromator_optics/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
