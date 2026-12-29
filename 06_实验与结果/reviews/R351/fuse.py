"""R351. Reproduce E069 readouts and cheap counterfactuals, no reference input."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parents[2]
R333 = HERE.parent/"R333"
SHA = "d427fa5c467cb1b612a0c5eb65695b75172c5695f8c238ef78286ee66574263b"
START = "6cbf15cf850f94c0dd8b312e923432a24bc25e60e5e42fdde1756a1c308f1bd4"
PAIR = "c2457096984f81411180c4e038fc9f151e56e14432efdf6e0f7bae68d23e2d55"
FB = 2073.606492738691*.30156027102057065
CROP = np.s_[408:793, 326:1607]
SHAPE = (385, 1281)
POST = ("Z", "P", "A", "K", "L", "U", "S", "J", "R")
SCORER = {
    "geometry333.py": "447a95eb8c968db341c9a61250534de32b35359a0b6b331e1e3cbe7f2061265c",
    "score333.py": "6c8f97a6f2ee46c488d9a63aca072428966e45ae3d9134df8aa4ac08d38d414e",
}


def check(ok, what):
    if not ok:
        raise ValueError(what)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(path, signature):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == signature, path.name)
    return raw


def arrays(path, signature, keys, shape=SHAPE):
    raw = source(path, signature)
    with np.load(io.BytesIO(raw), allow_pickle=False) as a:
        check(all(a.files.count(k) == 1 for k in keys), "fields")
        values = {k: a[k] for k in keys}
    check(all(t.shape == shape for t in values.values()), "shape")
    return values


def view(path, signature):
    a = arrays(path, signature, ("z", "alpha", "image"))
    check(all(np.isfinite(x).all() for x in a.values()), "numeric")
    check(((a["alpha"] >= 0) & (a["alpha"] <= 1)).all(), "alpha")
    return a


def valid(a, half=False):
    z, alpha = a["z"], a["alpha"]
    return (np.isfinite(z) & (z > 0) & (alpha <= 1)
            & ((alpha >= .5) if half else (alpha > 0)))


def load(run, polar):
    meta = json.loads(source(PUBLIC/"06_实验与结果/records/E069/predictions.json", SHA))
    source(run/"predictions.json", SHA)
    cfg, h = meta["config"], meta["files"]
    check(cfg["inputs"] == PAIR and cfg["camera"]["fx"]*cfg["camera"]["base"] == FB,
          "camera and images")
    for k, v in SCORER.items():
        check(sha(R333/k) == v, k)
    for name in ("anchor69.py", "train69.py", "patch65.py", "train.py"):
        k = "05_算法代码/ellipsoid_gs/"+name
        check(sha(PUBLIC/k) == cfg["code"][k], name)
    inputs = {key: h[key] for key in ("weight.npz", "D/final_view.npz", "G/final_view.npz")}
    d, g = (view(run/k, h[k]) for k in ("D/final_view.npz", "G/final_view.npz"))
    w = arrays(run/"weight.npz", h["weight.npz"], ("good", "prior", "gate", "uniform", "permuted"))
    good, gate = w["good"], w["gate"]
    check(good.dtype == bool, "prior mask")
    for k in ("gate", "uniform", "permuted"):
        a = w[k]
        check(np.all((a >= 0) & (a <= 1)) and not a[~good].any(), k)
    check(np.array_equal(np.sort(gate[good]), np.sort(w["permuted"][good])), "permutation")
    check(np.all(abs(w["uniform"][good].astype(float)-gate[good].mean(dtype=float)) < 1e-6),
          "constant")
    check(good.sum() == cfg["n_prior"] and (gate > 0).sum() == cfg["n_gate"], "counts")
    frame = (1216, 1936)
    pair = arrays(polar/"run/inputs/A_30.npz", PAIR, ["valid_left"], frame)
    prior = arrays(polar/"run/predictions/A_30.npz", START, ["disparity_px"], frame)
    disp = prior["disparity_px"][CROP]
    eligible = np.isfinite(disp) & (disp > 0) & pair["valid_left"][CROP]
    eligible[:, :368] = False
    check(np.array_equal(eligible, good) and
          np.array_equal(np.where(good, disp, 0), w["prior"]), "prior differs from E042")
    return d, g, w, dict(manifest=SHA, original=START, pair=PAIR, sources=inputs,
                         scorer=SCORER, plan=sha(HERE/"PLAN.md"), numpy=np.__version__,
                         good=int(good.sum()), gate_positive=int((gate > 0).sum()),
                         good_and_valid_D=int((good & valid(d)).sum()))


def fuse(name, d, w):
    """Explicit support inheritance. The original D image is an interface placeholder."""
    z = d["z"].astype(float)
    take = w["good"] & valid(d)
    if name == "A":
        take &= (d["alpha"] >= .5) & (d["alpha"].astype(float)*z > 1e-6)
    base = z[take]
    stereo = FB/w["prior"][take].astype(float)
    coeff = w[{"U": "uniform", "S": "permuted"}.get(name, "gate")][take].astype(float)
    if name in ("K", "L", "J", "R"):
        switch = {"K": coeff >= .5, "L": coeff > 0, "J": abs(base-stereo) <= .5,
                  "R": np.ones_like(base, bool)}[name]
        z[take] = np.where(switch, stereo, base)
    else:
        check(name in ("Z", "P", "A", "U", "S"), "method")
        if name == "P":
            mix = 1/((1-coeff)/base+coeff/stereo)
        else:
            mix = (1-coeff)*base+coeff*stereo
        z[take] = np.where(coeff == 0, base, np.where(coeff == 1, stereo, mix))
    check(np.all(z[take] >= np.minimum(base, stereo)-1e-12) and
          np.all(z[take] <= np.maximum(base, stereo)+1e-12), "hull")
    out = dict(z=z, alpha=d["alpha"], image=d["image"])
    check(all(np.array_equal(valid(out, t), valid(d, t)) for t in (False, True)), "support")
    return out


def main():
    ap = argparse.ArgumentParser()
    for name in ("run", "polar", "out"):
        ap.add_argument("--"+name, type=Path, required=True)
    args = ap.parse_args()
    d, g, w, info = load(args.run, args.polar)
    args.out.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name in ("D", "G", *POST):
        a = d if name == "D" else g if name == "G" else fuse(name, d, w)
        path = args.out/(name+".npz")
        with path.open("xb") as f:
            np.savez(f, z=a["z"], alpha=a["alpha"], image=a["image"])
        hashes[name] = sha(path)
    info.update(outputs=hashes, builder=sha(HERE/"fuse.py"))
    with (args.out/"seal.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(info, f, indent=1, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(len(hashes), "sealed", sha(args.out/"seal.json"))


if __name__ == "__main__":
    main()
