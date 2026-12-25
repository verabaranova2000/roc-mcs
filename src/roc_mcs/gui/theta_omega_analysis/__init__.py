"""Standalone θ(ω) analysis workbench; importing the package is GUI-safe."""

__all__ = ["ThetaOmegaAnalysisWindow", "run_window"]


def __getattr__(name):
    if name in __all__:
        from .window import ThetaOmegaAnalysisWindow, run_window
        return {"ThetaOmegaAnalysisWindow": ThetaOmegaAnalysisWindow, "run_window": run_window}[name]
    raise AttributeError(name)
