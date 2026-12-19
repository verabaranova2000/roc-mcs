@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="" (
    python "tools\launch_fem_viewer.py" --latest "results\crystal_mechanics"
) else (
    python "tools\launch_fem_viewer.py" "%~1"
)
if errorlevel 1 (
    echo.
    echo Could not open FEM result. Check ParaView installation and VTK path.
    pause
)
endlocal
