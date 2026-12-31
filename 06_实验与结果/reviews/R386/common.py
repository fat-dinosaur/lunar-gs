"""Shared deterministic file conventions. Only for the R386 artificial suite."""
import os
import sys
import json
import hashlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]/'05_算法代码'/'ellipsoid_gs'
sys.path.insert(0, str(CODE))
import field
import insert78 as alg
from insert78 import cache, one

CAM = field.Rig(160, 64, 180., 175., 79.5, 31.5, .36)
BOUNDS = (48., 88.)
SCENES = [f'{j:02d}' for j in range(12)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    with path.open('x', encoding='utf8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False)
        f.write('\n')


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def frames(path):
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != {'images', *field.KEYS}:
            raise ValueError("unexpected fields")
        return f['images'], {k: f[k] for k in field.KEYS}


def export(path, x):
    with path.open('xb') as f:
        np.savez(f, **x)
    y = field.read(path)
    for k in field.KEYS:
        if x[k].dtype != y[k].dtype or x[k].tobytes() != y[k].tobytes():
            raise ArithmeticError('field reload')
    return y


def source():
    return {p.name: sha(p) for p in (
        HERE/'common.py', HERE/'predict.py', HERE/'blind/make.py', CODE/'insert78.py',
        CODE/'insert78_cache.py', CODE/'propose78.py', CODE/'field.py')}


def peak():
    if os.name == 'nt':
        import ctypes as ct
        class Counters(ct.Structure):
            _fields_ = [('cb', ct.c_uint32), ('faults', ct.c_uint32),
                        ('peak', ct.c_size_t), ('rest', ct.c_size_t*7)]
        counters = Counters()
        counters.cb = ct.sizeof(counters)
        handle = ct.windll.kernel32.GetCurrentProcess
        handle.restype = ct.c_void_p
        if not ct.windll.psapi.GetProcessMemoryInfo(
                ct.c_void_p(handle()), ct.byref(counters), counters.cb):
            raise OSError("process memory counters")
        return counters.peak
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
