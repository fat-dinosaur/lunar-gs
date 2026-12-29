"""R262. Reconstruct E054 circular readouts without importing author code or scans."""
import os
for name in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS"):
    os.environ[name + "_NUM_THREADS"] = "1"

from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REC = HERE.parents[1] / "records"
VIEWS = "A_30 A_270 B_30 B_270 C_30 C_270".split()
TOPS = range(80, 1041, 192)
ANCHORS = {
    "E054/predictions.json": "ed166dfcd0afc2ffd7acf48f95e6b58c5f773402db0643a0cc85c35cdad9d37c",
    "E044/predictions.json": "61550e23fc28d2f041b25bf163895507079fd8f7cd8c93af5b8bbdce973e7350",
}
# Center first, then image neighbors in row-major order.
DY, DX = np.array([(0, 0)] + [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]).T


def check(value, msg):
    if not np.all(value):
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def verify(path, expected):
    check(digest(path) == expected, path.name)
    return path


def read(path, expected):
    return json.loads(verify(path, expected).read_text(encoding="utf8"))


def write(path, data):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")


def signature():
    return sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def normalize(w):
    denom = w.sum(1, keepdims=True)
    return w / np.where(denom > 0, denom, 1.)


def dot(w, p):
    check(abs(w.sum(1) - 1) <= 1e-12, "weights")
    check((w >= 0) & np.isfinite(w), "weights finite")
    return np.einsum("ij,ij->i", w, p)


def intervention(p, k, h, far):
    live = k > 0
    check(live[:, 0] & ~far[:, 0], "self")
    check(~far | live, "valid far")
    check((h > 0) == live, "support")
    count = live.sum(1) - 1
    w = normalize(k)
    s = normalize(k * h)
    pred = dict(IQ=p[:, 0], IW=dot(w, p), IS=dot(s, p))
    center = s[:, :1]
    outer = k[:, 1:]

    def fixed(weights):
        return dot(np.hstack([center, (1. - center) * normalize(weights)]), p)

    pred["H"] = fixed(outer)
    med = np.nanmedian(np.where(live & ~far, h, np.nan), axis=1)
    swapped = np.where(far, med[:, None], h)
    jumping = far.any(1)
    pred["M"] = np.where(jumping, fixed(outer * swapped[:, 1:]), pred["IS"])
    pred["U"] = np.where(jumping, dot(normalize(k * swapped), p), pred["IS"])

    # Rotate the available h values only. Rows with no nonzero shift use IS.
    rank = np.cumsum(live[:, 1:], axis=1) - 1
    packed = np.zeros_like(outer)
    row, col = np.nonzero(outer)
    packed[row, rank[row, col]] = h[row, col + 1]
    shifts = np.maximum(count - 1, 1)
    turns = np.broadcast_to(pred["IS"][:, None], (len(p), 7)).copy()
    for step in range(1, 8):
        index = (rank + step) % np.maximum(1, count[:, None])
        rotated = np.take_along_axis(packed, index, axis=1)
        valid = count > step
        turns[valid, step - 1] = fixed(outer * rotated)[valid]
    pred.update(P=turns, shifts=shifts.astype(np.uint8))
    for key, value in pred.items():
        check((value > 0) & np.isfinite(value), key)
    return pred


def board(active):
    a = active.copy()
    a[:16] = a[80:] = False
    return a


def chart(active, raw, f):
    v, u = np.nonzero(board(active))
    idx = np.full(active.shape, -1, int)
    idx[active] = np.arange(len(f))
    # Constant padding prevents wrap at image boundaries.
    i = np.pad(idx, 1, constant_values=-1)[v[:, None]+1+DY, u[:, None]+1+DX]
    ok = i >= 0
    orig = raw[active][i]
    far = ok & (abs(orig - orig[:, :1]) > 5)
    d = orig + f[:, 7][i]
    x, y = -DX / 3., -DY / 3.
    p = d + (x * f[:, 1][i] + y * f[:, 2][i]) * f[:, 6][i]
    check(np.isfinite(p[ok]) & (p[ok] > 0), "hit")
    p[~ok] = 1.
    k = np.exp(-.5 * (DX**2 + DY**2) / 1.8**2 * (d / p)**2)
    var = (f[:, 8][i] + 2*x*f[:, 9][i] + 2*y*f[:, 10][i] +
           x*x*f[:, 11][i] + 2*x*y*f[:, 12][i] + y*y*f[:, 13][i])
    check(np.isfinite(var[ok]) & (var[ok] >= -1e-5), "directional variance")
    h = 1. / (.01 + np.maximum(var, 0.))
    check(k[ok] > 0, "kernel")
    return p, np.where(ok, k, 0.), np.where(ok, h, 0.), far


def block(run, tag, b, active, raw, dest):
    query = board(active)
    check(active.sum() == b["n"] and query.sum() == b["queries"], "counts")
    with np.load(verify(run / (tag+".npz"), b["fields"])) as a:
        check(np.array_equal(a["active"], active), "active")
        f = a["fit"][:, 0, :].copy()
    p, k, h, far = chart(active, raw, f)
    pred = intervention(p, k, h, far)
    errors = {}
    with np.load(verify(run / (tag+"_out.npz"), b["output"])) as a:
        check(np.array_equal(a["raw"], raw[query]), "raw")
        for key in ("IQ", "IW", "IS"):
            original = a[key]
            errors[key] = float(np.max(abs(pred[key] - original)))
            check(errors[key] <= 1e-7, key)
            pred[key] = original
    # Enforce the specified identity cases even at the last bit.
    for key in ("M", "U"):
        pred[key][~far.any(1)] = pred["IS"][~far.any(1)]
    pred["P"][(k > 0).sum(1) < 3, 0] = pred["IS"][(k > 0).sum(1) < 3]
    path = dest / (tag+".npz")
    with path.open("xb") as f:
        np.savez(f, p=p, k=k, h=h, far=far, active=active, **pred)
    return dict(sha256=digest(path), count=int(query.sum()), err_px=errors,
                shifts=int(pred["shifts"].sum()))


def main(run, inputs, dest):
    dest.mkdir(parents=True)
    spec, views = [read(REC / k, v) for k, v in ANCHORS.items()]
    verify(run / "predictions.json", ANCHORS["E054/predictions.json"])
    check(spec["settings"]["arms"] == ["I", "A", "B"], "fit order")
    check(spec["settings"]["fields"][:14] ==
          "t s h loss neff shape shrink t_shrunk v00 v01 v02 v11 v12 v22".split(), "fields")
    result = {}
    for key in VIEWS:
        refs = views["views"][key]
        with np.load(verify(inputs / "inputs" / (key+".npz"), refs["input_sha256"])) as a:
            v = a["valid_left"].astype(bool)
            fb = float(a["K"][0, 0]) * float(a["baseline_m"])
        with np.load(verify(inputs / "predictions" / (key+".npz"), refs["sgbm_sha256"])) as a:
            raw = a["disparity_px"].astype(float)
        for top in TOPS:
            tag = f"{key}_{top}"
            b = spec["blocks"][tag]
            check((b["key"], b["y"]) == (key, top), "tag")
            check(fb == b["cam"]["fx"] * b["cam"]["baseline"], "calibration")
            s = slice(top, top + 96)
            result[tag] = block(run, tag, b, v[s] & np.isfinite(raw[s]), raw[s], dest)
        print(key, flush=True)
    check(set(result) == set(spec["blocks"]), "blocks")
    write(dest / "lock.json", dict(anchors=ANCHORS, program=signature(), blocks=result,
                                    numpy=np.__version__, python=sys.version.split()[0]))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
