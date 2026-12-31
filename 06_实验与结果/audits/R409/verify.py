"""Read only the R406 release and public files. No photos or reference access."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "05_算法代码/ellipsoid_gs"))
from floor89 import bound


def require(test, reason):
    if not test:
        raise ValueError(reason)


def inspect(root):
    doc = ROOT / "06_实验与结果/reviews/R406/manifest.json"
    meta = json.loads(doc.read_text(encoding="utf-8"))
    require(root.name == "R406" and root.is_dir() and not root.is_symlink(), "R406 directory")
    require(json.loads((root / "manifest.json").read_text(encoding="utf-8")) == meta, "manifest")

    def path(name):
        p = root / name
        require(not p.is_symlink() and not p.parent.is_symlink(), "unexpected link")
        with p.open("rb") as fp:
            require(hashlib.file_digest(fp, "sha256").hexdigest() == meta["files"][name], name)
        return p

    camera = json.loads(path("camera.json").read_text(encoding="utf-8"))
    require(camera["core"] == [1184, 34, 1696, 418], "crop")
    k = camera["camera"]
    focal = np.array([k["fx"], k["fy"]])
    pp = np.array([k["cx"], k["cy"]])
    grid = np.indices((384, 512))[::-1].reshape(2, -1).T + [1184, 34]
    families = (("free", "pin", "edge", "narrow", "left", "bridge", "tied", "dual"),
                ("no_anchor", "no_anchor_narrow"))
    print("arm,max_sd_px,changed_H,changed_O,forced_H,forced_O,remaining_H,remaining_O")
    for roles in families:
        for role in roles:
            with np.load(path(role + "/seed.npz"), allow_pickle=False) as f:
                xyz, q, s = f["xyz"], f["quat"], f["scale"]
                old = f["born"] == 0
                require(np.array_equal(f["id"], np.arange(len(grid))) and old.sum() == 50836
                        and np.all(f["alpha"] == .96), "slots or peak")
            with np.load(path(role + "/direct.npz"), allow_pickle=False) as d:
                target = d["z"].ravel()
            z = xyz[:, 2]
            xy = xyz[:, :2] / z[:, None]
            require(np.max(abs(xy * focal + pp - grid)) <= 9e-8 and z.min() > .21
                    and z.max() < 120 and np.max(abs(z-target)) <= 1e-12, "center")
            require(np.max(abs(np.linalg.norm(q, axis=1)-1)) < 1e-9 and np.all(s > 0), "axes")
            # SciPy uses xyzw. Largest singular value of J R diag(s), before low-pass.
            rot = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
            jac = np.broadcast_to(np.eye(2, 3), (len(z), 2, 3)).copy()
            jac[:, :, 2] = -xy
            jac *= (focal / z[:, None])[:, :, None]
            footprint = jac @ rot * s[:, None, :]
            width = float(np.linalg.svd(footprint, compute_uv=False)[:, 0].max())
            require(width < 1, "unit spectral restriction")
            if role == roles[0]:
                anchor = (xyz.copy(), old.copy(), target.copy())
                lower, upper, _ = bound(z.reshape(384, 512), "unit")
                lo, hi = lower.ravel(), upper.ravel()
                forced = (hi < target-.0100000001) | (lo > target+.0100000001)
            require(all(np.array_equal(a, b) for a, b in zip(anchor, (xyz, old, target))), "family")
            with np.load(path(role + "/main_left.npz"), allow_pickle=False) as f:
                tile = np.s_[34:418, 1184:1696]
                actual = f["z"][tile].ravel()
                require(np.all(f["alpha"][tile] > .95), "coverage")
            changed = abs(actual-target) > .010
            require(np.all((actual >= lo) & (actual <= hi)), "envelope")
            require(not np.any(forced & ~changed), "failed witness")
            counts = [int((m & r).sum()) for m in (changed, forced, changed & ~forced)
                      for r in (~old, old)]
            print(role, format(width, ".9f"), *counts, sep=",")


if __name__ == "__main__":
    inspect(Path(sys.argv[1]))
