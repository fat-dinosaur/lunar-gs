"""E021. Dispatchers need only this module, public.py and the psf_batch public helpers."""
from pathlib import Path

from .public import open_inputs, verify_inputs

__all__ = ["generate_batch", "verify_batch", "reveal", "open_inputs", "verify_inputs"]


def generate_batch(master: bytes, private: Path, images: Path, *, dev: bool,
                   group_count: int, approved: bool = False) -> tuple[str, str]:
    """Create a new batch once. Return (private_pin, image_pin). Never draw a seed."""
    from .custody import create
    return create(master, private, images, dev=dev, group_count=group_count, approved=approved)


def verify_batch(private: Path, images: Path, private_pin: str, image_pin: str,
                 *, dev: bool, group_count: int) -> None:
    """Regenerate both trees and compare every byte to both pins."""
    from .custody import verify
    verify(private, images, private_pin, image_pin, dev=dev, group_count=group_count)


def reveal(private: Path, private_pin: str, *, dev: bool, group_count: int) -> dict[str, dict]:
    """For the custodian after seal. Full 17-point records keyed by anonymous ID."""
    from .custody import replay
    _, records = replay(private, private_pin, dev=dev, group_count=group_count, expose=True)
    return records
