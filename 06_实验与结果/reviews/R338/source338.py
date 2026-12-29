"""E062 frozen T11 A_30 inputs and independent R333-domain mirror, CPU only."""
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as Bag

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
LOCK = HERE.parents[1]/"records/E062/predictions.json"
ARMS = ("fixed", "photo", "axis", "adaptive")
SHAPE = (385, 1281)
X0, Y0 = 326, 408
F, B = 2073.606492738691, 0.30156027102057065
CX, CY = 640.2096481323242, 192.08238983154297
FB = F*B
START = "6cbf15cf850f94c0dd8b312e923432a24bc25e60e5e42fdde1756a1c308f1bd4"
REF = "eb8ebcfa3c08da04a98b17029c35c4296840921068ca8d5674a2c63021cd8861"
LABELS = {"reader1.json":"03fba7d2d838d6875d1c2bc374da8f566bfc86e54928a30e25c2560e440c6977",
          "reader2.json":"7984850f4b1775dffaf58c885d572ffd6777a3add49ff8d399352d8afbee463c",
          "terrain278.py":"69e7851c74cf8bb3a27d2290c60c75bd5f2123921f7573a2263479953601307f"}
GEOM333 = "447a95eb8c968db341c9a61250534de32b35359a0b6b331e1e3cbe7f2061265c"


def require(x, label):
    if not x:
        raise ValueError(label)


def read(path, digest):
    b = path.read_bytes()
    require(hashlib.sha256(b).hexdigest() == digest, path.name)
    return b


def load(path, digest, fields):
    with np.load(io.BytesIO(read(path, digest)), allow_pickle=False) as f:
        require(all(f.files.count(k) == 1 for k in fields.split()), path.name)
        return [f[k] for k in fields.split()]


def module(path, digest):
    read(path, digest)
    spec = importlib.util.spec_from_file_location("r338_"+path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def labels():
    parent = HERE.parent/"R278"
    for p, h in LABELS.items():
        read(parent/p, h)
    return module(parent/"terrain278.py", LABELS["terrain278.py"]).masks("A")["lower"]


def lock(run):
    read(HERE/"PLAN.md", "09e47294a8313c2d64c957c34184d4cd607fd31bc399d22f3b5b85df2518df4c")
    pin = json.loads(read(LOCK, "4f6e3f68e89a042b814905e0b8abb7e2e82e590f409ff316545496d4ff1ab791"))
    cfg, files = pin["config"], pin["files"]
    require(tuple(cfg["method"]) == ARMS and cfg["camera"] ==
            dict(fx=F, fy=F, height=385, width=1281, cx=CX, cy=CY, base=B), "config")
    for name in ("init", "init_view"):
        require(len({files[f"{arm}/{name}.npz"] for arm in ARMS}) == 1, "shared init")
    for arm in ARMS:
        for field in ("init", "final", "init_view", "final_view", "change40", "change80"):
            key = f"{arm}/{field}.npz"
            read(run/key, files[key])
    return Bag(run=run, files=files, pair=cfg["inputs"])


def sealed(seal, arm, field, names):
    require(arm in ARMS and field in ("init", "final", "init_view", "final_view",
                                      "change40", "change80"), "scope")
    key = f"{arm}/{field}.npz"
    return load(seal.run/key, seal.files[key], names)


def cut(a):
    require(a.shape == (1216, 1936), "full frame")
    return a[408:793, 326:1607].copy()


def reciprocal(z):
    ok = np.isfinite(z) & (z > 0)
    return np.divide(FB, z, out=np.full(z.shape, np.nan), where=ok)


def view(seal, arm, stage):
    z, a = sealed(seal, arm, stage+"_view", "z alpha")
    require(z.shape == a.shape == SHAPE, "view")
    z, a = z.astype(float), a.astype(float)
    d = reciprocal(z)
    valid = np.isfinite(d) & (d > 0) & np.isfinite(a) & (a > 0) & (a <= 1)
    return Bag(z=z, d=d, ok=valid, alpha=a)


def inputs(seal, polar):
    raw, = load(polar/"run/predictions/A_30.npz", START, "disparity_px")
    d = cut(raw).astype(float)
    del raw
    q, z, dq = map(cut, load(polar/"eval/A.npz", REF, "q depth_m disparity_px"))
    z, dq = z.astype(float), dq.astype(float)
    require(q.dtype == bool and np.all(np.isfinite(z[q]) & (z[q] > 0)) and
            np.allclose(FB/z[q], dq[q], atol=1e-9, rtol=0), "Q closure")
    a, b, vl, vr, k, base = load(polar/"run/inputs/A_30.npz", seal.pair,
                                 "left right valid_left valid_right K baseline_m")
    require(float(base) == B and np.array_equal(k, [[F, 0, CX+X0], [0, F, CY+Y0], [0, 0, 1]]), "K")
    l, r = cut(a).astype(float), cut(b).astype(float)
    vl, vr = cut(vl), cut(vr)
    del a, b
    require(vl.dtype == vr.dtype == bool and min(l.min(), r.min()) >= 0 and
            max(l.max(), r.max()) <= 4095, "DN or masks")
    tt = cut(labels())
    yy, xx = np.ogrid[408:793, 326:1607]
    strips = [(yy >= start) & (yy < start+64) & (xx >= 800) & (xx < 1575) for start in (480, 672)]
    raw = Bag(z=reciprocal(d), d=d, ok=np.isfinite(d) & (d > 0), alpha=None)
    main = (strips[0] | strips[1]) & tt & q & raw.ok
    coarse = main & (abs(raw.z-z) > 1.)
    fine = main & (abs(raw.z-z) <= 1.) & (abs(raw.d-dq) <= 1.)
    require(int(fine.sum()) == 50703 and not (fine & coarse).any(), "original fine")
    scene = Bag(q=q, z=z, dq=dq, tt=tt, raw=raw, main=main, fine=fine, coarse=coarse,
                left=l, right=r, vl=vl, vr=vr, strips=strips)
    views = {"sgbm":raw, "init":view(seal, "fixed", "init")}
    views.update({a:view(seal, a, "final") for a in ARMS})
    return scene, views


def visibility(v):
    """Per-centre competition on both positive taps. All crop predictions enter."""
    h, w = v.z.shape
    col = np.arange(w)[None, :]-v.d
    inside = v.ok & (col >= 0) & (col <= w-1)
    y, x = np.nonzero(inside)
    u = col[y, x]
    i = np.floor(u).astype(int)
    j = np.ceil(u).astype(int)
    near = np.full(v.z.shape, np.inf)
    val = v.z[y, x]
    np.minimum.at(near, (y, i), val)
    np.minimum.at(near, (y, j), val)
    wins = (val == near[y, i]).astype(int)+(val == near[y, j])
    result = v.ok.astype(np.int8)
    result[y, x] = 2+wins
    return result


def verify333(path, s, views):
    """Optional byte-pinned independent evaluator at b6797186. Read geometry only."""
    g = module(path, GEOM333)
    scene = g.Scene(np.sqrt(s.left/4095.), np.sqrt(s.right/4095.), s.vl, s.vr,
                    s.q, s.tt, s.z, s.dq, s.raw.d, g.bands())
    window = scene.windows["pooled"]
    require(np.array_equal(s.main, scene.domains(window)["main"]) and
            np.array_equal(s.fine, s.main & scene.fine) and
            np.array_equal(s.coarse, s.main & scene.coarse), "R333 domain")
    for method, v in views.items():
        good = scene.s if method == "sgbm" else g.validity(v.z, v.alpha)[1]["positive"]
        require(np.array_equal(good, v.ok), method+" support")
        old = g.geometry(scene, v.z, v.d, v.ok, window)
        ref = old["by_start"]["coarse"]
        require(ref["fail"] == int((s.coarse & (~v.ok | (abs(v.z-s.z) > 1))).sum()), method+" coarse")
        require(np.array_equal(g.project_support(v.z, v.d, v.ok)[0], visibility(v)), method+" visible")
    print("R333 domains, failures, visibility checked")
