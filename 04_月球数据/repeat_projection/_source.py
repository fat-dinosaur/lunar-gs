"""Use only this tree's pinned repeat_geometry runtime. No legacy scene imports."""
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import sys

_PARENT = Path(__file__).resolve().parents[1]
_BASE = _PARENT / "repeat_geometry"


def _check(name, path, expected=None):
    if name in sys.modules:
        f = getattr(sys.modules[name], "__file__", None)
        if not f or Path(f).resolve() != path:
            raise ImportError("conflicting geometry module "+name)
    if expected and sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
        raise ImportError("unreviewed source "+name)


def _load():
    # The frozen runtime uses a script-level 'from pinned import ...'.
    _check("repeat_geometry.runtime", _BASE/"runtime.py",
           "7d6e7f0d2f949eaedb97788111a0ec7ff294a9a93179ccc3ddcad7092835fb0d")
    _check("repeat_geometry.pinned", _BASE/"pinned.py",
           "09832e15f3778f8441cac41cd87a8b6eee61125269e7156f727f882ac27f69c9")
    _check("pinned", _BASE/"pinned.py")
    _check("reiner_orbit.runtime", _PARENT/"reiner_orbit/runtime.py")
    old = "pinned" in sys.modules
    sys.path.insert(0, str(_PARENT))
    try:
        sys.modules.setdefault("pinned", import_module("repeat_geometry.pinned"))
        _check("pinned", _BASE/"pinned.py")
        runtime = import_module("repeat_geometry.runtime")
        _check("repeat_geometry.runtime", _BASE/"runtime.py")
        _check("reiner_orbit.runtime", _PARENT/"reiner_orbit/runtime.py")
        return runtime
    finally:
        if not old:
            sys.modules.pop("pinned", None)
        sys.path.pop(0)


geometry = _load()
