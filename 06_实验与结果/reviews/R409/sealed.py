"""Read-only R409 audit. Only aggregate counts are printed. No training or reference."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CODE = REPO/"05_算法代码"/"ellipsoid_gs"
sys.path.insert(0, str(CODE))
from floor89 import bound


def need(test, label):
    if not test:
        raise ValueError(label)


def load_json(file):
    return json.loads(file.read_text(encoding="utf8"))


def digest(file, lf=False):
    need(file.is_file() and not file.is_symlink() and not file.parent.is_symlink(), "file")
    if lf:
        return sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    h = sha256()
    with file.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def checked(root, role):
    need(role in ("free", "no_anchor") and root.name == "R401" and not root.is_symlink(), "scope")
    public = HERE.parent/"R401"
    manifest = public/"manifest.json"
    need(digest(manifest, True) == "6263a3d56b4f9e42a585bdf4f83dc3b8f30f000ba7da32e9bf2b0bd747f7f51d",
         "public manifest")
    receipt = load_json(manifest)
    need(receipt["study"] == "R401" and receipt["freeze_sha256"] == digest(public/"lock.json", True),
         "freeze")
    pins = load_json(public/"lock.json")["lf_sha256"]
    for name in ("field.py", "native82_read.py", "native82_field.py", "stereo78.py"):
        f = CODE/name
        need(pins[f.relative_to(REPO).as_posix()] == digest(f, True), name)
    need(not (root/"manifest.json").is_symlink() and receipt == load_json(root/"manifest.json"),
         "receipt")
    for name in ["camera.json"]+[role+"/"+x+".npz" for x in ("direct", "seed", "main_left")]:
        need(digest(root/name) == receipt["files"][name], "digest "+name)
    import field
    need(Path(field.__file__).resolve() == CODE/"field.py", "field module")
    cam = load_json(root/"camera.json")
    k = cam["camera"]
    need(tuple(cam["core"]) == (1184, 34, 1696, 418), "crop")
    state = field.read(root/role/"seed.npz")
    with np.load(root/role/"seed.npz", allow_pickle=False) as f:
        need(set(f.files) == set(field.KEYS) and len(f.files) == 8, "fields")
    with np.load(root/role/"direct.npz", allow_pickle=False) as f:
        target, src = f["z"], f["source"]
    with np.load(root/role/"main_left.npz", allow_pickle=False) as f:
        read, mass = f["z"], f["alpha"]
    need(read.shape == mass.shape == (k["height"], k["width"]), "read shape")
    read, mass = (a[34:418, 1184:1696] for a in (read, mass))
    shape = (384, 512)
    need(read.shape == mass.shape == target.shape == src.shape == shape, "size")
    need(np.isfinite(read).all() and (read > 0).all() and (mass > .95).all() and
         (mass <= 1).all(), "read support")
    need(np.array_equal(state["id"], np.arange(target.size)) and (state["parent"] == -1).all(),
         "IDs")
    old = (state["born"] == 0).reshape(shape)
    need(np.array_equal(old, src == -2) and (state["born"] <= 1).all() and (src[~old] >= 0).all()
         and old.sum() == 50836, "origins")
    need(np.all(state["alpha"] == .96) and state["alpha"].dtype == np.float64, "alpha")
    x, y, z = state["xyz"].T
    focal = np.array([k["fx"], k["fy"]])
    pp = np.array([k["cx"], k["cy"]])
    chart = state["xyz"][:, :2]/z[:, None]*focal+pp
    row, col = np.divmod(state["id"], 512)
    error = float(abs(chart-np.stack((col+1184, row+34), axis=1)).max())
    need(error <= 9.e-8 and np.all(np.abs(chart-pp) < 1.e4) and np.abs(pp).max() < 1.e4,
         "projection")
    need(np.max(abs(z-target.ravel())) <= 1e-12 and z.min() > .21 and z.max() < 120, "depth")
    axes = field.matrices(state["quat"])*state["scale"][:, None, :]
    uv = (axes[:, :2]-(np.stack((x, y), axis=1)/z[:, None])[:, :, None]*axes[:, 2:3])
    uv *= (focal/z[:, None])[:, :, None]
    C = uv @ uv.transpose(0, 2, 1)
    eig = np.linalg.eigvalsh(C)
    size = float(np.sqrt(eig[:, 1].max()))
    marginal = float(np.sqrt(np.diagonal(C, axis1=1, axis2=2).max()+.30))
    need(eig.min() > 0 and np.isfinite(eig).all(), "SPD")
    info = dict(role=role, reprojection_max_px=error, max_sd_before_px=size,
                max_axis_after_px=marginal, max_z_difference_m=float(abs(z-target.ravel()).max()),
                z_span_m=float(np.ptp(z)))
    return z.reshape(shape), target, read, old, info


def domains(target, old):
    count = np.zeros_like(old)
    near = count.copy()
    for dy, dx in np.ndindex(3, 3):
        dy, dx = dy-1, dx-1
        p = np.s_[max(0, -dy):len(old)-max(0, dy), max(0, -dx):old.shape[1]-max(0, dx)]
        q = np.s_[max(0, dy):len(old)-max(0, -dy), max(0, dx):old.shape[1]-max(0, -dx)]
        difference = target[p]-target[q]
        count[p] |= abs(difference) >= .1
        near[p] |= difference >= .1
    return {a+b: m & n for a, m in (("all", np.ones_like(old)), ("H", ~old), ("O", old))
            for b, n in (("", True), ("_edge", count), ("_near", near))}


def audit(root, role, models):
    depth, target, read, old, info = checked(root, role)
    print(json.dumps(info, allow_nan=False), flush=True)
    masks = domains(target, old)
    current = abs(target-read) > .010
    previous = None
    for model in models:
        if model == "unit" and info["max_sd_before_px"] > 1.-1e-6:
            print("not applicable", model)
            continue
        if model == "registered" and info["max_axis_after_px"] > 8/3-1e-6:
            print("not applicable", model)
            continue
        lo, hi, cheap = bound(depth, model)
        impossible = (hi < target-.0100000001) | (lo > target+.0100000001)
        out = (read < lo) | (read > hi)
        need((lo <= hi).all(), "interval order")
        if previous is not None:
            need(not (previous & ~impossible).any(), "non-nested sets")
        previous = impossible
        print(model, "out", int(out.sum()), "contradictions", int((impossible & ~current).sum()),
              flush=True)
        need(not out.any() and not (impossible & ~current).any(), "failed guard")
        print("domain n current cheap forced_near forced_far forced_total")
        for name, m in masks.items():
            tests = (current, cheap < target-.0100000001, hi < target-.0100000001,
                     lo > target+.0100000001, impossible)
            print(name, int(m.sum()), *(int((m & x).sum()) for x in tests))
        sys.stdout.flush()


if __name__ == "__main__":
    arg = ArgumentParser()
    arg.add_argument("root", type=Path)
    arg.add_argument("role", choices=("free", "no_anchor"))
    arg.add_argument("--early", action="store_true")
    opt = arg.parse_args()
    audit(opt.root, opt.role, ("global", "unit") if opt.early else ("global", "registered", "unit"))
