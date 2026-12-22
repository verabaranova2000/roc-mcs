@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
pushd "%ROOT%" >nul 2>nul
if errorlevel 1 goto ROOT_ERROR

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "QT_API=pyqt6"
set "SCRIPT=%ROOT%tools\launch_self_aligning_platen_gui.py"
if not exist "%SCRIPT%" goto SCRIPT_ERROR

set "PYEXE="
set "PYARGS="
rem Optional explicit interpreter override, e.g. set ROCMCS_PYTHON=C:\Python314\python.exe
if defined ROCMCS_PYTHON if exist "%ROCMCS_PYTHON%" set "PYEXE=%ROCMCS_PYTHON%"
if not defined PYEXE if exist "%ROOT%.venv314\Scripts\python.exe" set "PYEXE=%ROOT%.venv314\Scripts\python.exe"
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
    echo ERROR: Self-aligning platen GUI exited with code %RC%.
    echo Check PyQt6, VTK and NumPy in the selected Python environment.
    pause
)
popd
exit /b %RC%

:ROOT_ERROR
echo ERROR: Cannot access the folder containing this launcher.
pause
exit /b 2

:SCRIPT_ERROR
echo ERROR: tools\launch_self_aligning_platen_gui.py was not found.
set "RC=2"
goto FAIL

:PYTHON_ERROR
echo ERROR: Python 3 was not found.
set "RC=3"
:FAIL
pause
popd
exit /b %RC%
