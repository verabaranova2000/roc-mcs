@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
pushd "%ROOT%" >nul 2>nul
if errorlevel 1 goto ROOT_ERROR

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "QT_API=pyqt6"
set "SCRIPT=%ROOT%tools\launch_instrument_kinematics.py"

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
    echo The instrument geometry application returned error code %RC%.
    echo Required packages: numpy, matplotlib, PyQt6.
    echo Diagnostic command: launch_instrument_kinematics_4view.bat --self-test
    pause
)
popd
exit /b %RC%

:ROOT_ERROR
echo ERROR: Cannot access the folder containing this launcher.
pause
exit /b 2

:SCRIPT_ERROR
echo ERROR: tools\launch_instrument_kinematics.py was not found.
echo Extract the complete patch into the ROC-MCS project root.
set "RC=2"
goto FAIL

:PYTHON_ERROR
echo ERROR: Python 3 was not found.
echo Install Python 3 or create .venv314, .venv, or venv in the project root.
set "RC=3"

:FAIL
pause
popd
exit /b %RC%
