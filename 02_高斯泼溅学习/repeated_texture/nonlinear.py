"""Exploratory. Change the height/row offset of a synthetic plane, keeping the
reference-view texture exactly fixed. Use the public camera without an affine warp."""

import json, sys
from camera import HERE, cameras, np, dump
from phase import Q, motion
from trial import TRUE, PHI, THETA
from itertools import product
from scipy.special import ndtr, ndtri


def sample(window, q):
    return 0.5 + np.cos(2 * np.pi * (window @ q.T - PHI[: len(q)])) @ TRUE[: len(q)]


def run():
    meta = json.loads((HERE / "camera.json").read_text(encoding="utf8"))
    A = np.array(meta["A"])
    g = np.array(meta["g"])
    delta = 8 / g[0]
    poses = np.array([THETA, THETA + [delta, -g[1] * delta]])
    assert np.all(np.abs(poses) < [80, 2])
    rt = cameras()
    centre = rt.world(*rt.PROBE)
    up = rt.esu(centre)[:, 2]
    out = dict(poses=poses)
    with rt.pair() as cams:
        a, b = [cams[k] for k in rt.PIDS]
        r = np.array(a.project(centre))
        s = np.array(b.project(centre))
        uv = np.array(list(product(range(-16, 17), repeat=2)))
        pixels = np.rint(s) + uv
        mapped = []
        for h, offset in poses:
            p = []
            for u, v in pixels:
                ray = b.ray(u, v - offset)
                t = ((centre - ray.center) @ up + h) / (ray.direction @ up)
                point = ray.center + t * ray.direction
                assert t > 0 and abs((point - centre) @ up - h) < 1.0e-6
                ref = a.project(point)
                assert a.inside(*ref)
                p.append(ref)
            mapped.append((np.asarray(p) - r) @ A.T)
        approx = [pixels - s - motion(g) @ theta for theta in poses]
        residual = np.linalg.norm(np.asarray(mapped) - np.asarray(approx), axis=2)
        out["max_alignment_px"] = residual.max(axis=1)
        out["outside_reference_33"] = [
            int(np.count_nonzero((abs(z @ np.linalg.inv(A).T + r - np.rint(r)) > 16).any(axis=1)))
            for z in mapped
        ]
        for name, q in (("two", Q[:2]), ("three", Q)):
            exact = sample(mapped[0], q) - sample(mapped[1], q)
            affine = sample(approx[0], q) - sample(approx[1], q)
            if name == "two":
                assert np.linalg.norm(affine) < 1e-12
            metrics = []
            for half in (4, 16):
                sub = (abs(uv) <= half).all(axis=1)
                diff = np.linalg.norm(exact[sub])
                metrics.append(
                    dict(
                        width=2 * half + 1,
                        affine_l2=np.linalg.norm(affine[sub]),
                        nonlinear_l2=diff,
                        peak_abs=abs(exact[sub]).max(),
                        optimal_power_at_sigma01=ndtr(diff / 0.01 - ndtri(0.95)),
                        optimal_power_at_sigma03=ndtr(diff / 0.03 - ndtri(0.95)),
                    )
                )
            out[name] = metrics
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    text = dump(run())
    file = HERE / "nonlinear.json"
    if sys.argv[1:] == ["--save"]:
        file.write_text(text, encoding="utf8", newline="\n")
    else:
        assert sys.argv[1:] == [] and text == file.read_text(encoding="utf8")
    print(text)
