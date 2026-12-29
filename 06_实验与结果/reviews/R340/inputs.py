"""R340 只读入口。先锁四路和初场，后开既有的 A 站评价层。"""
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LABEL = HERE.parent / "R278"
ARMS = ("solid", "sheet", "both_solid", "both_sheet")
ROOTLOCK = "7922c7cc6042ca5a08662e88233d272a6303c59b39188e026afb221831ea6e21"
OLD = "6cbf15cf850f94c0dd8b312e923432a24bc25e60e5e42fdde1756a1c308f1bd4"
REF = "eb8ebcfa3c08da04a98b17029c35c4296840921068ca8d5674a2c63021cd8861"
MASK = {
    "terrain278.py": "69e7851c74cf8bb3a27d2290c60c75bd5f2123921f7573a2263479953601307f",
    "reader1.json": "03fba7d2d838d6875d1c2bc374da8f566bfc86e54928a30e25c2560e440c6977",
    "reader2.json": "7984850f4b1775dffaf58c885d572ffd6777a3add49ff8d399352d8afbee463c",
}
F, BASE = 2073.606492738691, 0.30156027102057065
CX, CY = 640.2096481323242, 192.08238983154297
FB = F * BASE
H, W = 385, 1281


def need(test, msg):
    if not test:
        raise ValueError(msg)


def checked(path, digest):
    b = path.read_bytes()
    need(hashlib.sha256(b).hexdigest() == digest, "SHA-256 " + path.name)
    return b


def unpack(path, digest, keys):
    raw = checked(path, digest)
    with np.load(io.BytesIO(raw), allow_pickle=False) as src:
        need(all(src.files.count(k) == 1 for k in keys), "NPZ keys")
        return {k: src[k] for k in keys}


def seal(folder):
    pub = HERE.parents[1] / "records/E063"
    run, starts = folder / "run", folder / "starts"
    lock = json.loads(checked(pub / "predictions.json", ROOTLOCK))
    checked(run / "predictions.json", ROOTLOCK)
    birth = json.loads(checked(pub / "starts.json", lock["starts"]))
    checked(starts / "starts.json", lock["starts"])
    need(set(lock["cases"]) == set(birth["files"]) == set(ARMS), "arms")
    for name, digest in birth["code"].items():
        checked(REPO / name, digest)
    for name, digest in lock["files"].items():
        checked(run / name, digest)
    for arm in ARMS:
        checked(starts / (arm+".npz"), birth["files"][arm])
        case = json.loads(checked(run / arm / "predictions.json", lock["cases"][arm]))
        cfg = case["config"]
        need(cfg["initial"] == birth["files"][arm] and cfg["inputs"] == birth["source"]
             and cfg["method"] == ["adaptive"], "initial/config")
        need(cfg["camera"] == dict(height=H, width=W, fx=F, fy=F,
                                   base=BASE, cx=CX, cy=CY), "rig")
        for name, digest in case["files"].items():
            need(lock["files"][arm + "/" + name] == digest, "case")
    return birth, lock


def count(mask):
    return int(np.count_nonzero(mask))


def peak(a):
    return float(np.max(np.abs(a)))


def locate(xyz):
    """左图整根、右图重投影及视差格检查。"""
    x, y, z = xyz.astype(float).T
    need(np.isfinite(xyz).all() and (z > 0).all(), "xyz")
    p, q = CX + F*x/z, CY + F*y/z
    d, r = FB/z, CX + F*(x-BASE)/z
    u, v, k = np.rint([p, q, d]).astype(int)
    err = peak(np.stack((p-u, q-v, d-k, r-(u-k))))
    need(err < .001 and peak(p-r-d) < 1e-9, "off lattice or sign")
    need(np.all((5 <= u) & (u < W-5) & ((u-5) % 3 == 0) &
                (4 <= v) & (v < H-4) & ((v-4) % 3 == 0) &
                (64 <= k) & (k <= 367) & (u >= k)), "invalid root")
    key = v*W + u
    need(len(key) == len(np.unique(key)), "duplicate")
    return key, k, err


def slope(a):
    """把三维协方差送回 (u,v,d)，检查形状字典。"""
    x, y, z = a["xyz"].astype(float).T
    quat = a["quat"].astype(float)
    w, i, j, k = (quat / np.linalg.norm(quat, axis=1)[:, None]).T
    r = np.array([[1-2*(j*j+k*k), 2*(i*j-w*k), 2*(i*k+w*j)],
                  [2*(i*j+w*k), 1-2*(i*i+k*k), 2*(j*k-w*i)],
                  [2*(i*k-w*j), 2*(j*k+w*i), 1-2*(i*i+j*j)]]).transpose(2, 0, 1)
    jac = np.zeros_like(r)
    jac[:, 0, 0] = jac[:, 1, 1] = F/z
    jac[:, :, 2] = (-F/z**2)[:, None] * np.column_stack([x, y, z*0+BASE])
    b = (jac @ r) * a["scale"][:, None, :]
    cov = b @ b.transpose(0, 2, 1)
    g2 = np.rint(cov[:, 1, 2]/2).astype(int)
    theory = np.zeros_like(cov)
    theory[:, 0, 0] = theory[:, 1, 1] = 4
    theory[:, 1, 2] = theory[:, 2, 1] = 2*g2
    theory[:, 2, 2] = g2*g2 + 1/3
    resid = peak(cov-theory)
    need(peak(g2) <= 2 and resid < .001, "shape")
    return g2, resid


def roots(folder, birth, lock):
    out, checks = {}, {}
    for arm in ARMS:
        a = unpack(folder/"starts"/(arm+".npz"), birth["files"][arm],
                   ("xyz", "alpha", "scale", "quat", "gray"))
        p = arm+"/adaptive/init.npz"
        disk = unpack(folder/"run"/p, lock["files"][p], ("xyz", "id"))
        key, k, err = locate(a["xyz"])
        key2, k2, err2 = locate(disk["xyz"])
        need(np.array_equal(key, key2) and np.array_equal(k, k2) and
             np.array_equal(disk["id"], np.arange(len(key))), "init != roots")
        g2, resid = slope(a)
        checks[arm] = dict(n=len(k), projection_max_px=err, init_max_px=err2,
                           init_z_max_m=peak(a["xyz"][:, 2]-disk["xyz"][:, 2]),
                           covariance_max_px2=resid, alpha_max=float(a["alpha"].max()))
        ids = np.full(H*W, -1)
        ids[key] = np.arange(len(key))
        out[arm] = dict(key=key, ids=ids, k=k, g2=g2, a=a)
    common = np.intersect1d(out["solid"]["key"], out["sheet"]["key"])
    need(len(common) == birth["paired"], "intersection")
    for arm in ARMS[:2]:
        native, both = out[arm], out["both_"+arm]
        need(len(native["key"]) == birth["arms"][arm]["accepted"]
             and np.array_equal(common, both["key"]), "common keys")
        for name, val in native["a"].items():
            need(np.array_equal(val[native["ids"][common]], both["a"][name]), name)
    a, b = out["both_solid"], out["both_sheet"]
    same = a["k"] == b["k"]
    need(count(~same) == birth["changed_z"] and
         np.array_equal(same, (a["a"]["xyz"] == b["a"]["xyz"]).all(1)), "centres")
    shape = a["g2"] == b["g2"]
    equal_params = ((a["a"]["scale"] == b["a"]["scale"]).all(1)
                    & (a["a"]["quat"] == b["a"]["quat"]).all(1))
    need(np.array_equal(shape[same], equal_params[same]), "shape encoding")
    checks["whole_common"] = dict(n=len(common), changed_z=count(~same),
                                  fixed_z_changed_shape=count(same & ~shape),
                                  fixed_z_and_shape=count(same & shape))
    return out, checks


def addresses(polar):
    for name, digest in MASK.items():
        checked(LABEL/name, digest)
    sys.path.insert(0, str(LABEL))
    from terrain278 import masks
    lower = masks("A")["lower"]
    old = unpack(polar/"run/predictions/A_30.npz", OLD, ("disparity_px",))["disparity_px"]
    ref = unpack(polar/"eval/A.npz", REF, ("q", "depth_m", "disparity_px"))
    q, z, d = ref["q"], ref["depth_m"], ref["disparity_px"]
    need(q.dtype == lower.dtype == bool and
         all(x.shape == (1216, 1936) for x in (q, z, d, old, lower)), "full")
    closure = peak(FB/z[q].astype(float) - d[q])
    need(closure < 1e-9 and np.all(z[q] > 0), "reference")
    old_ok = np.isfinite(old) & (old > 0)
    domains, rows, cols = {}, [], []
    for top in (480, 672):
        sl = np.s_[top:top+64, 800:1575]
        tt = q[sl] & lower[sl]
        main = tt & old_ok[sl]
        y, x = np.nonzero(main)
        domains[str(top)] = dict(frame=main.size, q=count(q[sl]), tt=count(tt), main=len(y))
        rows.append(y + top)
        cols.append(x + 800)
    domains["all"] = {k: sum(v[k] for v in domains.values()) for k in domains["480"]}
    row, col = np.concatenate(rows), np.concatenate(cols)
    u, v = col-326, row-408
    prior = old[row, col].astype(float)
    domains["closure_px"] = closure
    domains["sgbm_right_out"] = count(prior > u)
    return dict(u=u, v=v, key=v*W+u, old=prior, ref=z[row, col].astype(float),
                d=d[row, col].astype(float)), domains


def views(folder, lock, arm, addr):
    for t in ("init", "mid", "final"):
        p = arm+"/adaptive/"+t+"_view.npz"
        a = unpack(folder/"run"/p, lock["files"][p], ("z", "alpha"))
        need(all(val.shape == (H, W) for val in a.values()), "view shape")
        ix = addr["v"], addr["u"]
        yield t, a["z"][ix].astype(float), a["alpha"][ix].astype(float)
