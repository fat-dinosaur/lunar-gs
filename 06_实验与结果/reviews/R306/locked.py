"""R306 source checks. No re-estimation or image loading."""
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REC = ROOT/"06_实验与结果/records"
OLD = REC/"E059"
TOPS = (80, 272, 464, 656, 848, 1040)
ARMS = ("raw", "pc", "M", "H", "F")
LAMPS = ("30", "270")
SHAPE = (6, 64, 1504)
AXES = {"x4": (2, 4), "y4": (1, 4), "x16": (2, 16), "y16": (1, 16)}
PINS = {OLD/"manifest.json": "5858adfaad36539fe9e6506efc304e5fbb70f39cd66cb5dc701092431822f0dd",
        OLD/"trials.csv": "c744b71c6f608c04d1d82b9b5d47963081a3fcf14140903df6e47300e33ee5f3",
        OLD/"summary.json": "4c979002ef94ded1d53c4759d77e0df7d7bb697c399054a71d79cfdd76dde6cf",
        HERE/"PLAN.md": "1e8f0bf464e3b648c145de802c1fa81b8f678b76b91e8cff76157b47534327e2"}


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def rows(file):
    with file.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_bytes())


def checked(path, expected):
    need(path.resolve() == path, path.name)
    with path.open("rb") as f:
        need(file_digest(f, "sha256").hexdigest() == expected, path.name)
    return np.load(path, allow_pickle=False)


def setup(run):
    for p, h in PINS.items():
        need(sha256(p.read_bytes()).hexdigest() == h, p.name)
    for name, h in read(OLD/"manifest.json")["inputs"].items():
        need(sha256((ROOT/name).read_bytes()).hexdigest() == h, name)
    sys.path.insert(0, str(HERE.parent/"R278"))
    import terrain278
    need(Path(terrain278.__file__).resolve() == HERE.parent/"R278/terrain278.py", "labels")
    cfg = read(OLD/"predictions.json")
    need(read(run/"settings.json") == cfg["settings"] and tuple(cfg["settings"]["tops"]) == TOPS,
         "settings")
    for k, digest in cfg["settings"]["code"].items():
        need(sha256((ROOT/k).read_bytes()).hexdigest() == digest, k)
    return SimpleNamespace(cfg=cfg, ref=read(REC/"E042/scores.json"),
                           inputs=read(REC/"E044/predictions.json")["views"], labels=terrain278.masks)


def cut(v):
    need(v.shape == (1216, 1936), "frame size")
    return np.stack([v[t+16:t+80, 400:1904] for t in TOPS])


def read_station(run, base, lock, site):
    need(site in ("A", "B", "C"), "site")
    meta = lock.cfg["stations"][site]
    fb = meta["fb"]
    need(meta == read(run/(site+".json")) and fb > 0, "station")
    fields = {k:np.empty(SHAPE, float) for k in ("d0", "d1", "p0", "p1", "M", "H", "F")}
    for j, top in enumerate(TOPS):
        name = f"{site}_{top}.npz"
        with checked(run/name, meta["files"][name]) as f:
            for k in fields:
                a = f[k]
                need(a.shape == (64, 1936) and a.dtype == np.float64, "frozen double "+k)
                fields[k][j] = a[:, 400:1904]
    disp = [fields["d0"], fields["d1"]]
    pc = [fields["p0"], fields["p1"]]
    raw, ok = [], []
    for i, label in enumerate(LAMPS):
        key = site+"_"+label
        p = base/"run/predictions"/(key+".npz")
        with checked(p, lock.inputs[key]["sgbm_sha256"]) as f:
            need(np.array_equal(cut(f["disparity_px"]), disp[i], equal_nan=True), key+" S")
            z = cut(f["depth_m"]).astype(float)
        valid = np.isfinite(disp[i])
        need(np.array_equal(valid, np.isfinite(z)) and np.array_equal(valid, np.isfinite(pc[i]))
             and np.all(abs(pc[i][valid]-disp[i][valid]) < .8000001), key+" PC7")
        ok.append(valid)
        raw.append(z)
    with checked(base/"eval"/(site+".npz"), lock.ref[site]["reference_sha256"]) as f:
        q, truth, dt = (cut(f[k]) for k in ("q", "depth_m", "disparity_px"))
    need(q.dtype == bool and truth.dtype == dt.dtype == np.float64 and
         np.allclose(truth[q]*dt[q], fb, rtol=1.e-12, atol=0), "Q fB")
    labels = lock.labels(site)
    regions = {"full":q, "lower":q & cut(labels["lower"]), "upper":q & cut(labels["upper"])}
    del labels
    union = ok[0] | ok[1]

    def depth(d):
        # Reverse priority of the two assignments in score59: matching d1 wins.
        z = np.where(d == disp[1], raw[1], np.where(d == disp[0], raw[0], fb/d))
        return z-truth

    def result(d):
        need((np.isfinite(d[union]) & (d[union] > 0)).all(), "incomplete output")
        return depth(d)

    pooled = {name:result(fields[name]) for name in ("M", "H", "F")}
    errors = [dict(raw=depth(disp[i]), pc=depth(pc[i]), **pooled) for i in range(2)]
    gross, fine, correction = [], [], []
    for i in range(2):
        k = ok[i] & q
        need(np.array_equal(errors[i]["raw"][k], (raw[i]-truth)[k]), "depth tie")
        gross.append(k & (abs(errors[i]["raw"]) > 1.))
        fine.append(k & ~gross[i] & (abs(disp[i]-dt) <= 1.))
        correction.append(pc[i]-disp[i])
    errors.append({k:np.where(ok[0], errors[0][k], errors[1][k]) if k in ("pc", "raw")
                   else pooled[k] for k in ARMS})
    return SimpleNamespace(site=site, regions=regions, errors=errors, correction=correction,
                           fine=fine+[np.where(ok[0], fine[0], fine[1])],
                           gross=gross+[np.where(ok[0], gross[0], gross[1])],
                           ok=ok+[union])


def addresses(shape):
    index = np.arange(np.prod(shape)).reshape(shape)
    ends = {}
    for name, (axis, lag) in AXES.items():
        a, b = [slice(None)]*3, [slice(None)]*3
        a[axis] = slice(None, -lag)
        b[axis] = slice(lag, None)
        ends[name] = (index[tuple(a)].ravel(), index[tuple(b)].ravel())
    return ends


def edges(endpoints, region):
    """Each start/end remains inside one 64-row strip."""
    live = region.ravel()
    joint = live.copy()
    out = {}
    for name, (a, b) in endpoints.items():
        v = live[a] & live[b]
        out[name] = a[v], b[v]
        flag = np.zeros_like(joint)
        flag[a[v]] = True
        joint &= flag
    same = {name:(a[joint[a]], b[joint[a]]) for name, (a, b) in out.items()}
    need(all(np.array_equal(a, np.flatnonzero(joint)) for a, _ in same.values()), "scale anchor")
    return out, same
