"""Public primary-A CDR decoding API. Importing this package performs no I/O."""
from .geometry import Sample, check_camera, interpolate, project_if
from .reader import Block, Request, Window, plan, read_local, read_ranges
from .spec import CAMERA, IMAGING, INTERIOR, PIDS, SCENES, SPECIAL, VALID_MIN

__all__ = [
    "Block", "Request", "Sample", "Window", "check_camera", "interpolate", "plan",
    "project_if", "read_local", "read_ranges", "CAMERA", "IMAGING", "INTERIOR",
    "PIDS", "SCENES", "SPECIAL", "VALID_MIN",
]
