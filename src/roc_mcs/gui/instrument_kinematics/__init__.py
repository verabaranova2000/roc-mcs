"""Instrument-kinematics GUI package.

Imports are intentionally lazy: headless geometry checks and PNG exports must
not require PyQt6 merely because this package is present.
"""

__all__ = ["InstrumentKinematicsWindow", "InstrumentMdiArea", "InstrumentWorkspaceWidget", "run_window"]

def __getattr__(name):
    if name in {"InstrumentKinematicsWindow", "run_window"}:
        from .window import InstrumentKinematicsWindow, run_window
        return {"InstrumentKinematicsWindow": InstrumentKinematicsWindow, "run_window": run_window}[name]
    if name in {"InstrumentMdiArea", "InstrumentWorkspaceWidget"}:
        from .workspace import InstrumentMdiArea, InstrumentWorkspaceWidget
        return {"InstrumentMdiArea": InstrumentMdiArea, "InstrumentWorkspaceWidget": InstrumentWorkspaceWidget}[name]
    raise AttributeError(name)
