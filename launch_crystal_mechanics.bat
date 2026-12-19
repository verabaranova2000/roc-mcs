@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if exist ".venv314\Scripts\python.exe" (
    ".venv314\Scripts\python.exe" "tools\run_crystal_fem.py" %*
) else if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "tools\run_crystal_fem.py" %*
) else if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" "tools\run_crystal_fem.py" %*
) else (
    python "tools\run_crystal_fem.py" %*
)
if errorlevel 1 (
    echo.
    echo Crystal mechanics FEM failed. See the full Python traceback above.
    pause
)
endlocal
