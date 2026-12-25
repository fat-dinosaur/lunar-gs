"""E016. Public verification can run without any private modules or files."""
from pathlib import Path

from .public import verify_inputs


__all__ = ["generate_batch", "verify_batch", "reveal", "verify_inputs"]


def generate_batch(master: bytes, private: Path, images: Path, *, dev: bool,
                   approved: bool = False) -> tuple[str, str]:
    """Create fresh directories and return the private pin followed by the image pin."""
    from .custody import create
    return create(master, private, images, dev=dev, approved=approved)


def verify_batch(private: Path, images: Path, private_pin: str, image_pin: str,
                 *, dev: bool) -> None:
    """Check both pinned trees and replay from the retained master."""
    from .custody import verify
    verify(private, images, private_pin, image_pin, dev=dev)


def reveal(private: Path, private_pin: str, *, dev: bool) -> dict[str, dict]:
    """Replay the pinned private tree and return scoring records after predictions seal."""
    from .custody import replay
    _, records = replay(private, private_pin, dev=dev)
    return records
