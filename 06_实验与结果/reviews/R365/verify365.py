"""E074 评价前复验。只依赖照片、锁定预测和公开源，不读取参考。"""
import argparse
from hashlib import sha256, file_digest
import io
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REV = HERE.parent
REC = REV.parent/"records"
PRED = "b9a72e24b5470eb25fd1887d249c0c79840b820ec3c4e06c09c6801a16dd056c"
FIRST = "383f33ac4b9b7b645b4d36d37f75ecbd374bebaed97db7bb1f73694ccef8199e"
PHOTO = "c2457096984f81411180c4e038fc9f151e56e14432efdf6e0f7bae68d23e2d55"
R359 = "236abf994585d4ea9b2932447f00616cde66bea07733736011ef6f4fa3d4ec44"
PURE = ("photo_zero", "photo_simple")
COMMON = ("zero", "photo", "depth", "field", "ablation")
ALL = ("original", "zer", *PURE, *COMMON)


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    with p.open("rb") as fp:
        return file_digest(fp, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def package(run, lock, tag, fields):
    name = tag+".npz"
    raw = (run/name).read_bytes()
    need(sha256(raw).hexdigest() == lock["files"][name], name)
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        need(all(z.files.count(k) == 1 for k in fields.split()), "keys")
        return tuple(z[k] for k in fields.split())


def seals(photo, run):
    for name, path, code in (("photo.json", REV/"R364", FIRST),
                             ("predictions.json", REC/"E074", PRED)):
        need(sha(path/name) == sha(run/name) == code, "public lock "+name)
    need(sha(photo) == PHOTO and sha(REV/"R359/score359.py") == R359, "input/scorer")
    early, lock = load(run/"photo.json"), load(run/"predictions.json")
    cfg = lock["config"]
    need(tuple(cfg["common_arms"]) == COMMON and tuple(cfg["photo_arms"]) == PURE, "arms")
    need(set(lock["files"]) == {p.relative_to(run).as_posix()
         for p in run.rglob("*") if p.is_file() and p != run/"predictions.json"}, "inventory")
    for meta in (early, lock):
        need(meta["config"]["photo"] == PHOTO, "photo")
        for key, path, sub in (("files", run, meta["files"]), ("code", ROOT, meta["config"]["code"])):
            full = lock["files"] if key == "files" else cfg["code"]
            for k, h in sub.items():
                need(full[k] == h == sha(path/k), "drift "+k)
    need(lock["files"]["photo.json"] == FIRST and
         all(lock["counts"][k] == v for k, v in early["counts"].items()), "photo subset")
    frozen = load(REC/"E073/predictions.json")["files"]
    for name in ("settings.json", "adaptive/final.npz", "adaptive/final_view.npz"):
        need(frozen["zer/"+name] == lock["files"]["field_input/"+Path(name).name], "zer")
    return lock


def eq(x, y, msg):
    need(np.array_equal(x, y, equal_nan=True), msg)


def sampling(run, lock, tag, bank, mask, anchor, photo):
    """按保存的斜率与独立算式复建每个留存窗。返回四次取样相对零斜率的变化。"""
    read = lambda name, keys: package(run, lock, name, keys)
    d, g, reset, w, code, fallback = read(tag, "d slopes zeroed winner reason fallback")
    bad = ~np.isfinite(g).all(axis=2)
    eq(bad | (np.abs(g).sum(2) > .75), reset, "zeroing")
    g[reset] = 0.
    n = lock["counts"][tag]
    tries = mask.sum((0, 1)).tolist()
    need(tries == n["slots"] and n["samples"] == sum(tries)*196, "budget")
    need(np.isfinite(d[np.isfinite(anchor)]).all(), "lost original")
    need(int(bad.sum()) == n["bad_slopes"] and int(reset.sum()) == n["zeroed"], "reset count")
    yes = w >= 0
    eq(yes, code == 0, "winner")
    nwin = np.bincount(w[yes], minlength=bank.shape[2]).tolist()
    need(nwin == n["winners"] and int(np.isfinite(d).sum()) == n["answered"], "winners")
    y, x, k, xr, light = read(tag+"_samples", "y x slot xr right")
    need(mask[y, x, k].all(), "unusable slot")
    a, b = g[y, x].T
    yy, xx = np.indices((7, 7)).reshape(2, 49)-3
    col = x[:, None]+xx
    row = y[:, None]+yy
    target = col-bank[y, x, k, None]-a[:, None]*xx-b[:, None]*yy
    need(np.max(np.abs(xr[:, 0]-target)) <= 1e-9, "slope")
    eq(xr[:, 1], xr[:, 0]+1, "minus")
    eq(xr[:, 2], xr[:, 0]-1, "plus")
    # 四次横坐标都回到同一左眼偏移。用原图验实际亮度与零均值。
    left, right = photo
    lo = np.floor(xr).astype(int)
    hi = np.ceil(xr).astype(int)
    t = xr-lo
    patch = right[row[:, None], lo]*(1-t)+right[row[:, None], hi]*t
    patch -= patch.mean(2, keepdims=True)
    need(np.max(np.abs(patch-light)) <= 2e-9, "sample grey")
    ll = left[row, col]
    ll -= ll.mean(axis=1, keepdims=True)
    e1, e2 = (ll**2).sum(1)[:, None], (patch**2).sum(2)
    corr = np.where((e1 > 49e-8) & (e2 > 49e-8),
                    ((ll[:, None]*patch).sum(2)/np.sqrt(np.maximum(e1*e2, 1e-30))).clip(-1, 1), -2.)
    c, u, v, trial = corr.T
    bend = 2*c-u-v
    peak = (c > 0) & (u >= -1) & (v >= -1) & (c > u) & (c > v) & (bend > 1e-6)
    delta = np.divide((v-u)/2, bend, out=np.zeros_like(c), where=peak).clip(-.5, .5)
    need(np.max(np.abs(xr[:, 3]-target+delta[:, None])) < 1e-9, "parabolic sample")
    eq(read(tag+"_trace", "peak")[0][y, x, k], peak, "eligibility")
    if tag in ("photo_zero", "zero"):
        base = xr
    else:
        key = ("photo_zero" if tag in PURE else "zero")+"_samples"
        by, bx, bk, base = read(key, "y x slot xr")
        for j, ref in zip((y, x, k), (by, bx, bk)):
            eq(j, ref, "sample ids")
    return dict(checked_slots=len(y), slots_by_center=tries, samples=n["samples"],
                slots_reset=int(reset[y, x].sum()), accepted=nwin, strict_peak=int(peak.sum()),
                changed_xr_by_trial=np.count_nonzero(xr != base, axis=(0, 2)).tolist(),
                max_shift_px_by_trial=np.abs(xr-base).max(axis=(0, 2)).tolist(),
                resets=int(reset.sum()), missing=int(np.isnan(d).sum()),
                fallback=[int((fallback == i).sum()) for i in (0, 1, 4)])


def verify(photo, run):
    seal = seals(photo, run)
    sys.path.insert(0, str(REV/"R364"))
    import audit74
    audited = audit74.audit(photo, run)
    need(audited == load(REV/"R364/audit.json"), "independent trace audit")
    need(sha(photo) == PHOTO, "photo changed")
    left, right = audit74.images(photo)[:2]
    anchor, = package(run, seal, "original", "d")
    result = {}
    for name in ("photo", "common"):
        bank, mask = package(run, seal, name+"_bank", "bank usable")
        for tag in PURE if name == "photo" else COMMON:
            result[tag] = sampling(run, seal, tag, bank, mask, anchor, (left, right))
    samples = [package(run, seal, tag+"_samples", "y x slot xr right")
               for tag in ("field", "ablation")]
    for a, b in zip(samples[0][:3], samples[1][:3]):
        eq(a, b, "slope comparison")
    coords, values = (np.abs(a-b) for a, b in zip(samples[0][3:], samples[1][3:]))
    paired = dict(checked_per_trial=int(coords.shape[0]*coords.shape[2]),
                  changed_xr_by_trial=np.count_nonzero(coords, axis=(0, 2)).tolist(),
                  max_shift_px_by_trial=coords.max(axis=(0, 2)).tolist(),
                  changed_gray_by_trial=np.count_nonzero(values, axis=(0, 2)).tolist())
    return dict(paired=paired, prediction=PRED, photo_lock=FIRST, files=len(seal["files"]),
                sources=len(seal["config"]["code"]), audit=sha(REV/"R364/audit.json"),
                scorer=R359, sampling=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("photo", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    out = verify(args.photo, args.run)
    dest = HERE/"preflight.json"
    if args.save:
        with dest.open("x", encoding="utf8", newline="\n") as f:
            json.dump(out, f, sort_keys=True, indent=1, allow_nan=False)
            f.write("\n")
    else:
        need(out == load(dest), "preflight")
    print("R365 sealed", out["files"], "files", len(out["sampling"]), "arms")
