"""CPU-only orchestration shared by manufactured and sealed data. No solver runs on import."""
import os
import sys
import hashlib
import json
from pathlib import Path
from time import perf_counter
from io import BytesIO

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"
sys.dont_write_bytecode = True
import psutil
PROC = psutil.Process()
PROC.cpu_affinity([PROC.cpu_affinity()[-1]])
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CODE = ROOT/"05_算法代码/ellipsoid_gs"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE.parent/"R387"))

import numpy as np
from scipy.ndimage import distance_transform_edt
import evidence
import field
import stereo78 as api
import native82_field as make
import native82_group as groups
import native82_dense as dense
import native82_read as read
sys.path.insert(0, str(HERE))
import audit82

for module, pinned in ((evidence, HERE.parent/"R387"), (audit82, HERE), (field, CODE),
                       (api, CODE), (make, CODE), (read, CODE), (groups, CODE), (dense, CODE)):
    if Path(module.__file__).resolve().parent != pinned:
        raise ImportError("unpinned module "+module.__name__)

need = make.need
ROLES = ("old", "row", "classic", "free", "photo", "open", "plane", "group", "pin", "no_anchor", "strict")
FULL = tuple(a for a in ROLES if a not in ("old", "strict"))
SIDE = ("left", "right")
CORE = (1184, 34, 1696, 418)


def peak():
    need(len(PROC.cpu_affinity()) == 1, "one CPU only")
    info = PROC.memory_info()
    return int(getattr(info, "peak_wset", info.rss))


def save_json(path, obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, ensure_ascii=False, indent=1)
    with path.open("x", encoding="utf8", newline="\n") as f:
        f.write(raw+"\n")


def solve(data):
    data.check()
    start = perf_counter()
    row, rs = make.row_linear(data.old)
    rs["seconds"] = perf_counter()-start
    left, right = data.gray.astype(np.float32)/255.
    bank = dense.estimate(left, right, data.old, *data.core[:2], data.camera.offset, data.lo, data.hi)
    now = perf_counter()
    selected, gs = groups.select(data, bank, row)
    gs["seconds"] = perf_counter()-now
    return (row, bank, selected), dict(row=rs, dense=bank["stats"], group=gs, peak_bytes=peak())


def direct(data, arms, role):
    row, bank, selected = arms
    if role in ("old", "row"):
        return make.pack(data, data.old if role == "old" else row)
    if role in ("classic", "free"):
        return make.pack(data, bank[role],
                         slope=make.gradient(bank["free"]) if role == "free" else None)
    if role in groups.MODES:
        return make.pack(data, **selected[role])
    if role == "pin":
        return make.pack(data, **selected["group"], pin=True)
    need(role == "strict", "unknown role")
    kw = selected["group"].copy()
    kw["values"] = np.where(kw["source"] < 8, kw["values"], np.nan)
    return make.pack(data, **kw)


def verify_seed(path, data, params):
    if hasattr(path, "seek"):
        path.seek(0)
    state = field.read(path)
    k = data.camera
    k.inspect(state)
    check = audit82.audit(path, vars(k), data.core, params["D"], data.old, data.gray[0],
                          params["sx"], params["sy"], params["tau"], params["slope"])
    old = state["born"] == 0
    h = hashlib.sha256()
    for key in field.KEYS:
        a = state[key][old]
        h.update(memoryview(a).cast("B"))
    check["O_array_sha256"] = h.hexdigest()
    return state, check


def build(data, params, folder=None):
    state = make.lift(data, params)
    if folder is None:
        path = BytesIO()
        np.savez(path, **state)
    else:
        path = folder/"seed.npz"
        evidence.pack(path, **state)
    del state
    return verify_seed(path, data, params)


def count(mask):
    return int(np.count_nonzero(mask))


def domains(data):
    o = np.isfinite(data.old)
    h = ~o
    near = distance_transform_edt(h) <= 4.
    return dict(O=o, H=h, near=h & near, far=h & ~near)


def origins(src, mask):
    values, counts = np.unique(src[mask], return_counts=True)
    return {str(key): int(n) for key, n in zip(values, counts, strict=True)}


def direct_counts(params, cells):
    d, src = params["D"], params["source"]
    ans = np.isfinite(d)
    return {k: dict(n=count(m), answered=count(m & ans), missing=count(m & ~ans),
                    selected=count(m & (src >= 0) & (src < 8)), fallback=count(m & (src == 8)),
                    source=origins(src, m)) for k, m in cells.items()}


def mean_or_none(x):
    return float(np.mean(x, dtype=np.float64)) if x.size else None


def abs_error(e):
    return dict(n=int(e.size), mae=mean_or_none(np.abs(e)), mse=mean_or_none(e**2))


def light(target, view, use, prior, common=None):
    r = view["image"]-target.astype(float)/255.
    out = {}
    for name, mask in (("fixed", use), ("old", prior), ("rest", use & ~prior)):
        if common is None:
            alpha = view["alpha"]
            out[name] = dict(**abs_error(r[mask]), any=count(mask & (alpha > 1e-6)),
                             half=count(mask & (alpha >= .5)), mean_alpha=mean_or_none(alpha[mask]))
        else:
            out[name] = abs_error(r[mask & common])
    return out


def displacement(data, cells, params, rendered):
    """Not a truth comparison. Direct center versus blended physical Z at the LEFT integer."""
    z, t = params["z"], rendered["z"][data.cut]
    ok = np.isfinite(z) & (t > 0)
    out = {}
    for name, m in cells.items():
        both = m & ok
        mm = np.abs(z[both]-t[both])*1000.
        out[name] = dict(paired=count(both), avg_abs_mm=mean_or_none(mm), gt_1mm=count(mm > 1.),
                         gt_10mm=count(mm > 10.), gt_1um=count(mm > 1e-3))
    for key in ("O", "H"):
        for v, u in ((0, 4), (1, 0)):
            m = cells[key]
            a, b = np.s_[:len(z)-v, :z.shape[1]-u], np.s_[v:, u:]
            link = m[a] & m[b]
            take = link & ok[a] & ok[b]
            dz = (z[b][take]-z[a][take])*1000.
            dt = (t[b][take]-t[a][take])*1000.
            out[key+key+("_dy1" if v else "_dx4")] = dict(
                n=count(link), paired=count(take), direct_abs_mm=mean_or_none(abs(dz)),
                render_abs_mm=mean_or_none(abs(dt)), change_abs_mm=mean_or_none(abs(dt-dz)))
    return out


def deltas(arms, cells):
    row, bank, selected = arms
    base = selected["group"]
    branches = dict(row=row, classic=bank["classic"], free=bank["free"],
                    **{k: a["values"] for k, a in selected.items() if k != "group"})
    out = {}
    for name, d in branches.items():
        out[name] = {}
        different = base["source"] != selected[name]["source"] if name in selected else None
        g = base["values"]
        for key in ("H", "near", "far"):
            m = cells[key]
            valid = m & np.isfinite(g) & np.isfinite(d)
            change = np.abs(g[valid]-d[valid])
            out[name][key] = dict(paired=count(valid), gt_half=count(change > .5),
                                  gt_micro=count(change > 1e-6), avg_abs_px=mean_or_none(change),
                                  changed_source=count(m & different) if different is not None else None)
    return out
