"""GUI-пакет планировщика; Qt-окно загружается лениво."""

__all__ = ["CrystalGeometryPlannerWindow"]


def __getattr__(name):
    if name == "CrystalGeometryPlannerWindow":
        from .window import CrystalGeometryPlannerWindow
        return CrystalGeometryPlannerWindow
    raise AttributeError(name)
