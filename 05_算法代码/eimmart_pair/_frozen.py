"""Instantiate four content-locked E014 modules in the E020 package only."""
from hashlib import sha256
import json
from pathlib import Path


_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
_PINS = json.loads((_HERE/"sources.json").read_bytes())["sha256_lf"]

# Every change must hit the expected number of source literals. Detector and
# algorithm code remain frozen. The wrapper also defers estimator imports so
# that a separate sparse-only run does not need to load PyTorch.
_EDITS = {
    "bindings": (('PIDS = ("M1112885551RC", "M1112899753RC")',
                  '# PIDS already defined in eimmart_pair.bindings', 1),),
    "solver": (("Jackson-only", "Eimmart-only", 1),
               ("JACKSONPK01", "EIMMARTA", 3),
               ("forward, inverse, self.extra = estimators()",
                "forward, inverse, self.extra = _deferred(estimators)", 1),
               ('item["file"] != expected', 'item["file"] != _filename(expected, pid)', 1)),
    "sparse": (('"jackson_cpu"', '"eimmart_cpu"', 1),),
    "diagnostics": (),
}


def bind(ns):
    name = ns["__name__"].split(".")[-1]
    if name not in _EDITS or ns["__name__"] != __package__+"."+name:
        raise ImportError("unrecognized module")
    rel = "05_算法代码/jackson_pair/"+name+".py"
    path = _ROOT/rel
    if not path.is_file() or path.resolve() != path:
        raise ImportError("missing or indirect source "+rel)
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != _PINS[rel]:
        raise ImportError("changed E014 source "+rel)
    code = raw.decode("utf-8")
    for before, after, count in _EDITS[name]:
        if code.count(before) != count:
            raise ImportError("ambiguous E014 binding "+rel)
        code = code.replace(before, after)
    # Keep the module's own __file__, __package__ and __name__. Relative
    # imports and the source lock thus resolve inside E020, even alongside E014.
    exec(compile(code, str(path), "exec", dont_inherit=True), ns)
