"""E025. Importing factor never loads the private terrain and random streams."""
from .public import factor

__all__ = ["factor", "generate"]


def generate(master: bytes, group: int) -> list[dict]:
    """Custody only. Consumers of factor need no generation module."""
    from .private import generate as build
    return build(master, group)
