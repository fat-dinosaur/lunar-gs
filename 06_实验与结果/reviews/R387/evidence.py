"""R387 只按已公布指纹读取 R384 的两包六项。"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]/"05_算法代码/ellipsoid_gs"
sys.path.insert(0, str(CODE))
from stereo78 import Stereo, need

INDEX = "a351d823c9a7b41afc9c851ff902ff1d26b5c2487e1062411c83468f958578b0"
CORE = (1184, 34, 1696, 418)
CROP = np.s_[34:418, 1184:1696]
COUNT = 50836


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, value):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def pack(path, **data):
    with path.open("xb") as f:
        np.savez(f, **data)


def unpack(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f.items())


def selected(path, record, keys):
    data = {}
    with np.load(path, allow_pickle=False) as f:
        for name in keys:
            a = np.ascontiguousarray(f[name])
            head = dict(shape=list(a.shape), dtype=a.dtype.str)
            h = hashlib.sha256(json.dumps(head, sort_keys=True, separators=(",", ":")).encode()+b"\n")
            h.update(memoryview(a).cast("B"))
            need(dict(**head, sha256=h.hexdigest()) == record["arrays"][name], "array hash")
            data[name] = a
    return data


def decode(code):
    need(code.dtype == np.int16 and code.shape == (384, 512), "raw code")
    d = code.astype(float)/16.
    ok = code != -210*16
    need(((d[ok] >= -209.) & (d[ok] <= 1166.)).all(), "search")
    D = np.where(ok, d+209.059, np.nan)
    need((D[ok] > 0).all(), "D")
    return D


def masks(k, D):
    y, x = np.nonzero(np.isfinite(D))
    r = np.floor(x+CORE[0]+k.offset-D[y, x]+.5).astype(int)
    loss = np.zeros((2, k.height, k.width), bool)
    loss[0][CROP] = True
    loss[1, 34:418, 18:1905] = True
    old = np.zeros_like(loss)
    old[0][CROP] = np.isfinite(D)
    need(((r >= 18) & (r < 1905)).all(), "right")
    old[1, y+34, r] = True
    return loss, old


def source(folder, dest):
    path = HERE.parent/"R384/support.json"
    need(sha(path) == INDEX, "public index")
    doc = load(path)
    pins = {name: doc[name]["sha256"] for name in ("inputs", "proposals")}
    for name, digest in pins.items():
        path = folder/(name+".npz")
        need(not path.is_symlink() and sha(path) == digest, "sealed "+name)
    a = selected(folder/"inputs.npz", doc["inputs"], ("gray8", "rig", "core", "origins"))
    b = selected(folder/"proposals.npz", doc["proposals"], ("code16", "D"))
    gray, r, origin = a["gray8"], a["rig"], a["origins"]
    np.testing.assert_allclose(origin, [[-210, 768], [-.941, 768]], atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(r, [3312, 432, 4161.221, 4161.221, 1655.077, 216.186, .176252],
                               atol=1.e-10, rtol=0.)
    need(tuple(a["core"]) == (1394, 34, 1906, 418) and gray.shape == (2, 432, 2880), "canvas")
    k = Stereo(2880, 432, r[2], r[3], r[4]+origin[0, 0], r[5], r[6], r[4]+origin[1, 0])
    D = decode(b["code16"])
    ok = np.isfinite(D)
    need(np.array_equal(D, b["D"], equal_nan=True) and ok.sum() == COUNT and
         int((D <= 209.059).sum()) == 529, "initial coverage")
    loss, old = masks(k, D)
    pack(dest/"native.npz", code16=b["code16"], d=np.where(ok, b["code16"]/16., np.nan),
         D=D, z=k.fx*k.base/D, loss=loss, old=old)
    info = dict(camera=vars(k), core=CORE, offset_px=k.offset, band_y=768, input_hashes=pins,
                loss_pixels=loss.sum((1, 2)).tolist(), old_pixels=old.sum((1, 2)).tolist(),
                d_nonpositive=int((D <= 209.059).sum()), outside_legacy=int((ok & ((D < 48) | (D > 396))).sum()))
    save(dest/"camera.json", info)
    return k, gray, D, loss, old, info
