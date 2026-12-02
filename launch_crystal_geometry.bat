@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set QT_API=pyqt6
if exist ".venv314\Scripts\python.exe" (
    ".venv314\Scripts\python.exe" "tools\launch_crystal_geometry.py" %*
) else if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "tools\launch_crystal_geometry.py" %*
) else if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" "tools\launch_crystal_geometry.py" %*
) else (
    python "tools\launch_crystal_geometry.py" %*
)
if errorlevel 1 (
    echo.
    echo Crystal Geometry Planner завершился с ошибкой. Проверьте Python, PyQt6, VTK и зависимости проекта.
    pause
)
endlocal
