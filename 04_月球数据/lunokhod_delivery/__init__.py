"""E008. Import with 04_月球数据 on sys.path. Startup opens pinned public text only."""
from .delivery import Eligibility, Reader, Result, Seal
from .registry import load_plan


def prepare() -> Reader:
    return Reader(load_plan())


__all__ = ["prepare", "Eligibility", "Seal", "Result"]
