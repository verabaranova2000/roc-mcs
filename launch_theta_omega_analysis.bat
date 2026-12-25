@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
pushd "%ROOT%" >nul 2>nul
if errorlevel 1 goto ROOT_ERROR

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "QT_API=pyqt6"
set "SCRIPT=%ROOT%tools\launch_theta_omega_analysis.py"

if not exist "%SCRIPT%" goto SCRIPT_ERROR

set "PYEXE="
set "PYARGS="
if exist "%ROOT%.venv314\Scripts\python.exe" set "PYEXE=%ROOT%.venv314\Scripts\python.exe"
if not defined PYEXE if exist "%ROOT%.venv\Scripts\python.exe" set "PYEXE=%ROOT%.venv\Scripts\python.exe"
if not defined PYEXE if exist "%ROOT%venv\Scripts\python.exe" set "PYEXE=%ROOT%venv\Scripts\python.exe"

if not defined PYEXE (
    where py >nul 2>nul
    if not errorlevel 1 (
        set "PYEXE=py"
        set "PYARGS=-3"
    )
)
if not defined PYEXE (
    where python >nul 2>nul
    if not errorlevel 1 set "PYEXE=python"
)
if not defined PYEXE goto PYTHON_ERROR

"%PYEXE%" %PYARGS% "%SCRIPT%" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo ERROR: The theta-omega analysis application exited with code %RC%.
    echo Check PyQt6, Matplotlib, xraylib, and the selected Python environment.
    pause
)
popd
exit /b %RC%

:ROOT_ERROR
echo ERROR: Cannot access the folder containing this launcher.
pause
exit /b 2

:SCRIPT_ERROR
echo ERROR: tools\launch_theta_omega_analysis.py was not found.
echo Extract the complete theta-omega analysis update into the ROC-MCS project root.
goto FAIL

:PYTHON_ERROR
echo ERROR: Python 3 was not found.
echo Install Python 3 or create .venv314, .venv, or venv in the project root.
:FAIL
pause
popd
exit /b 3
