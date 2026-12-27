"""Single-window native-pixel variable projection. Inputs are only numeric arrays."""
from .geometry import make_geometry, seal_frames
from .projection import Problem
from .search import search

__all__ = ["predict", "make_geometry", "seal_frames"]


def predict(images, sun, view, width_m, center_m, geometry):
    """Unknown response exponent and gain. See API.md. No camera or label enters."""
    return search(Problem(images, sun, view, width_m, center_m, geometry))
