"""E020 memory-only interface. No implicit authorization, reads or real pins discovery."""
from .registry import expected_prereg,prereg
from .delivery import extract

__all__=("expected_prereg","prereg","extract")
