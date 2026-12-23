"""Standalone monochromator GUI, nested under its independent model package."""

__all__ = ["MonochromatorOpticsWindow", "run_window"]


def __getattr__(name):
    if name in __all__:
        from .window import MonochromatorOpticsWindow, run_window
        return {"MonochromatorOpticsWindow": MonochromatorOpticsWindow,
                "run_window": run_window}[name]
    raise AttributeError(name)
