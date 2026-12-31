"""Sealed synthetic comparison. All outputs are made before truth scoring."""
import csv
from pathlib import Path
import runpy
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
lab = runpy.run_path(str(HERE/"inputs.py"))
ray = lab["ray"]
ARMS = ("ray", "point", "screen", "ewa", "thin", "odd", "sr")
HIDDEN = ("A", "B", "C", "D")


def held_scene(name):
    if name == "A":
        xyz = [.5, 0., 8.]
        axes = [.05, .075, .15]
        mat = [[.8, 0., .6], [0., 1., 0.], [-.6, 0., .8]]
    elif name == "B":
        xyz = [1.327, .481, 12.2]
        axes = [.15, .051, .208]
        mat = Rotation.from_euler("ZYX", [-37., 28., -16.], degrees=True).as_matrix()
    elif name in ("C", "D"):
        xyz = [.5, 0., 40.]
        axes = [.24, .18, .06 if name == "C" else .30]
        mat = np.eye(3)
    else:
        raise KeyError(name)
    return ray.Camera(), np.array(xyz), np.array(mat) @ np.diag(np.square(axes)) @ np.transpose(mat)


def held_images():
    generated = {}
    for name in HIDDEN:
        cam, xyz, cov = held_scene(name)
        middle = {"A": [[50, 0], [-50, 0]], "B": [[87, 32], [21, 32]],
                  "C": [[10, 0], [-10, 0]], "D": [[10, 0], [-10, 0]]}[name]
        n = 48 if name in ("A", "B") else 20
        j, i = (np.indices((2*n+1, 2*n+1))-n).reshape(2, -1)
        pixels = np.vstack([np.c_[i, j]+xy for xy in middle]).astype(float)
        eye = np.repeat([0., 1.], len(i))
        val = ray.ray_value(cam, xyz, cov, pixels, eye)
        noise = 1e-8
        if name == "B":
            noise = .0005
            val += noise*np.sin(np.tile(1.73*i+2.41*j+.37*i*j+.53, 2)+1.19*eye)
        if name == "A":
            left = val[eye == 0].reshape((97, 97))
            print("A symmetric difference", left[48, 38]-left[48, 58])
        generated[name] = ray.Observations(pixels, eye, np.clip(val, 0., 1.), noise)
    common = generated["C"]
    other = generated["D"]
    assert np.array_equal(common.pixel, other.pixel)
    common.y = (common.y+other.y)/2
    common.noise = .0007
    print("C/D half difference", np.max(abs(common.y-other.y)))
    generated["D"] = common
    return generated


def predict(cam, obs, arm):
    start = time.perf_counter()
    try:
        if arm == "sr":
            result = ray.separate(cam, obs)
        else:
            result = ray.estimate(cam, obs, "ray" if arm == "point" else arm,
                                  1 if arm == "point" else 2)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return {"failed": type(exc).__name__}, time.perf_counter()-start
    elapsed = time.perf_counter()-start
    read_xyz, read_cov = lab["first"]["reload"](result["xyz"], result["cov"])
    result.update(read_xyz=read_xyz, read_cov=read_cov)
    # Always render the actual exported physical ellipsoid, also for cheap proposals.
    img = np.zeros_like(obs.y)
    offsets, w = ray.quadrature(1 if arm == "point" else 2)
    for delta, weight in zip(offsets, w):
        img += weight*ray.ray_value(cam, read_xyz, read_cov, obs.pixel+delta, obs.eye)
    light = result["light"][obs.eye.astype(int)]
    restored = light[:, 0]+light[:, 1]*img
    result["restored"] = np.sqrt(np.mean((restored-obs.y)**2))
    result["roundtrip"] = max(abs(read_xyz-result["xyz"]).max(),
                               abs(read_cov-result["cov"]).max())
    if arm in ("ray", "point", "thin", "screen"):
        # For identical forward operators compare pixel by pixel.
        result["roundtrip"] = max(result["roundtrip"], np.max(abs(restored-result["pred"])))
    assert result["roundtrip"] < 1e-7
    result.pop("pred", None)
    return result, elapsed


def score(key, result):
    name, seed, arm = key
    row = dict(case=name, seed=seed, arm=arm, failed=result.get("failed", ""))
    if "failed" in result:
        return row
    cam, center, cov = held_scene(name) if name in HIDDEN else lab["fixture"](name)
    xyz, actual = result["read_xyz"], result["read_cov"]
    j0, j1 = cam.matrix(center), cam.matrix(xyz)
    target = ray.project(j0 @ cov @ j0.T)
    pred = ray.project(j1 @ actual @ j1.T)
    # Score directly in world space, without estimator readouts.
    def moments(mat):
        grad = np.linalg.solve(mat[:2, :2], mat[:2, 2])
        return grad, mat[2, 2]-grad @ mat[:2, 2]
    slope, variance = moments(cov)
    g, var = moments(actual)
    axes, rotation = ray.axes(cov)
    found, orient = ray.axes(actual)
    angle = np.degrees(np.arccos(np.clip(abs(orient[:, 2] @ rotation[:, 2]), 0, 1)))
    if abs(axes[-1]-axes[-2]) < 1e-8*axes[0]:
        angle = ""
    se = result.get("se")
    row.update(ok=int(result["converged"]), inside=int(result["interior"]),
               steps=result["steps"], calls=result["calls"], chi=result["chi"],
               reload=result["roundtrip"], photo=result["restored"],
               rho0=target[-1], rho=pred[-1], drho=abs(pred[-1]-target[-1]),
               center_mm=1000*np.linalg.norm(xyz-center), relz=abs(xyz[2]/center[2]-1),
               relcov=np.linalg.norm(actual-cov)/np.linalg.norm(cov),
               axes_rel=max(abs(found/axes-1)), short_deg=angle,
               sigma_z=abs(np.sqrt(actual[2, 2]/cov[2, 2])-1),
               dg=np.linalg.norm(g-slope), relv=abs(var/variance-1),
               bias_v=var/variance-1, relstd=abs(np.sqrt(var/variance)-1),
               match_px=abs(target[-1]*target[1]/target[0]-pred[-1]*pred[1]/pred[0]))
    if arm in ("point", "ray"):
        row.update(se_z=se[0]/xyz[2], se_g=np.linalg.norm(se[1:3]),
                   se_v=se[3]/var, se_match=se[4],
                   take_z=int(result["center"]), take_g=int(result["slope"]),
                   take_v=int(result["depth"]), take_match=int(result["match"]))
    if arm == "sr":
        row.update(raw=result["raw"], se_rho=result["sd"], cross=result["z"],
                   corrected=result["zcorr"], worst_chi=result["chi_max"], back=result["back"],
                   pooled3=int(result["clipped"]), gate1=int(result["gate1"]),
                   gate2=int(result["gate2"]), gate3=int(result["gate3"]),
                   take_z=int(result["center"]), take_v=int(result["depth"]))
    return {k: format(v, ".10g") if isinstance(v, (float, np.floating)) else v
            for k, v in row.items()}


def check(path, rows, freeze):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    if freeze:
        with path.open("x", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=keys, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == keys
        for a, row in zip(reader, rows, strict=True):
            for k in keys:
                v = str(row.get(k, ""))
                if a[k] == v:
                    continue
                if k in ("case", "seed", "arm", "failed", "ok", "inside", "calls", "steps"):
                    raise AssertionError((k, a[k], v))
                assert np.isclose(float(a[k]), float(v), rtol=1e-6, atol=1e-8), (k, a[k], v)


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--freeze"]):
        raise SystemExit("enable assertions, optional --freeze")
    sealed, times = {}, {arm: 0. for arm in ARMS}
    held = held_images()
    for name in lab["NAMES"]+HIDDEN:
        if name in HIDDEN:
            batch = [(-1, ray.Camera(), held[name])]
        else:
            cam, image = lab["images"](name)
            batch = [(i, cam, lab["noisy"](image, i)) for i in range(3880, 3890)]
        for seed, cam, obs in batch:
            for method in ARMS:
                result, cost = predict(cam, obs, method)
                sealed[name, seed, method] = result
                times[method] += cost
        print("done", name, flush=True)
    for method in ARMS:
        a, b = [sealed[k, -1, method] for k in ("C", "D")]
        assert a.get("failed") == b.get("failed")
        if "failed" not in a:
            assert np.array_equal(a["par"], b["par"])
    rows = [score(k, v) for k, v in sealed.items()]
    check(HERE/"grid.csv", rows, bool(sys.argv[1:]))
    print("rows", len(rows), "failures", sum(bool(k["failed"]) for k in rows))
    print("compute seconds excluding reload", {k: round(v, 3) for k, v in times.items()})


if __name__ == "__main__":
    main()
