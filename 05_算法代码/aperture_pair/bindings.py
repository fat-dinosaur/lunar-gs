"""Private E022 volume binding over pinned E020 source. No module mutation."""
from dis import get_instructions
from hashlib import sha256
import json
from pathlib import Path
from types import FunctionType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_SOURCE = "c2ac3601301a0a209f4bbd182034391fc11743517d5cfbe917ea599d2c291c6b"
_CAMERA = "5f06f30cf15c960654f9b99f3cba66ebee4a9c43550451a16a7010d2090ae837"


def _read(path, digest):
    if not path.is_file() or path.resolve() != path:
        raise ImportError("missing or indirect E022 source "+str(path))
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != digest:
        raise ImportError("changed E022 source "+str(path))
    return raw


def verify():
    """Re-read the two local manifests, both E020 manifests and all 40 pinned sources."""
    source = json.loads(_read(HERE/"sources.json", _SOURCE))
    cameras = json.loads(_read(HERE/"camera_sources.json", _CAMERA))
    for group in (source["upstream_sha256_lf"], source["sha256_lf"], cameras["sha256_lf"]):
        for name, expected in group.items():
            _read(ROOT/name, expected)
    return source


LOCK = verify()
from eimmart_pair import bindings as _base
from eimmart_pair.bindings import (METHODS, N, PIDS, SIX, SPACING, UPDATES, Strip,
                                   orientation, diagnostic_functions)

if Path(_base.__file__).resolve() != HERE.parent/"eimmart_pair/bindings.py":
    raise ImportError("wrong E020 source tree")


def _copy(fn, **changed):
    """One function, same code/defaults/closure, private globals with checked substitutions."""
    if not changed.keys() <= fn.__globals__.keys():
        raise ImportError("unrecognized E020 global name")
    ns = dict(fn.__globals__, **changed)
    new = FunctionType(fn.__code__, ns, fn.__name__, fn.__defaults__, fn.__closure__)
    new.__kwdefaults__ = fn.__kwdefaults__
    new.__qualname__ = fn.__qualname__
    return new


def _full_rows(crop):
    def cropped(views, strips, h, bias):
        # Retain the exact old projection, line bias, rounding, bounds and failure checks.
        # Both inputs have already passed native_strips at the solver entrance.
        original = crop(views, strips, h, bias)
        result = []
        for layer, cut in zip(strips, original, strict=True):
            x = cut.left-layer.left
            result.append(Strip(layer.data[:, x:x+cut.data.shape[1]], layer.top, cut.left))
        return tuple(result)
    return cropped


def bind_dense(rt):
    """Create a fresh solver core. No rebinding of the refinement or sweep crop."""
    verify()
    hits = []

    def kernel(relative, names, env, constants=()):
        result = _base._kernel(relative, names, env, constants)
        if relative != "wide_stereo/dense.py":
            return result
        volume = result["volume"]
        calls = [i for i in get_instructions(volume)
                 if i.opname == "LOAD_GLOBAL" and i.argval == "cropped"]
        if len(calls) != 1 or volume.__globals__["cropped"] is not env["cropped"]:
            raise ImportError("ambiguous volume crop")
        full = _full_rows(env["cropped"])
        private = _copy(volume, cropped=full)
        hits.append((private, full, env["cropped"]))
        return dict(result, volume=private)

    core = _copy(_base.bind_dense, _kernel=kernel)(rt)
    if len(hits) != 1:
        raise ImportError("expected one dense source")
    volume, full, prior = hits[0]
    if (core.volume is not volume or core.initial.__globals__["volume"] is not volume
            or core.volume.__globals__["cropped"] is not full
            or core.cropped is not prior or core.refine.__globals__["cropped"] is not prior
            or core.search.__globals__["refine"] is not core.refine
            or core.ranking.__globals__["refine"] is not core.refine
            or core.initial.__globals__["plane_images"] is not core.plane_images):
        raise ImportError("unexpected E022 calculation path")
    return core
