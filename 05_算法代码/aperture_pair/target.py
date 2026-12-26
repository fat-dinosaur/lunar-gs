"""The production loader, runtime and camera identity are exactly E020's."""
from .bindings import verify
from eimmart_pair.target import load as _load, MAIN, DEFAULTS, check_api


def load():
    verify()
    return _load()
