"""E020 memory-only interface. No implicit authorization, reads or real pins discovery."""
from .registry import prereg
from .delivery import extract

__all__=("prereg","extract")
