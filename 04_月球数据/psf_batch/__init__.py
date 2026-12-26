"""E018 batch interface. The dispatcher needs only this file and public.py."""
from pathlib import Path

from .public import open_inputs, verify_inputs


__all__ = ["generate_batch", "verify_batch", "reveal", "open_inputs", "verify_inputs"]


def generate_batch(master: bytes, private: Path, images: Path, *, dev: bool,
                   group_count: int, approved: bool = False) -> tuple[str, str]:
    """Create new directories once. Return private and public pins in that order."""
    from .custody import create
    return create(master, private, images, dev=dev, group_count=group_count, approved=approved)


def verify_batch(private: Path, images: Path, private_pin: str, image_pin: str,
                 *, dev: bool, group_count: int) -> None:
    """Compare both pinned trees to a fresh reconstruction from the retained master."""
    from .custody import verify
    verify(private, images, private_pin, image_pin, dev=dev, group_count=group_count)


def reveal(private: Path, private_pin: str, *, dev: bool, group_count: int) -> dict[str, dict]:
    """After prediction seal, recover full 17-point records with group, case and m."""
    from .custody import replay
    _, records = replay(private, private_pin, dev=dev, group_count=group_count, expose=True)
    return records
