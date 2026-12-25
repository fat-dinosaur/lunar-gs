"""由外部 pushbroom.py 和本地 GRAIL 内核导出四景局部相机。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import camera, diagnostics
else:
    import camera
    import diagnostics

HERE = Path(__file__).resolve().parent
PAIRS = {"2011": ["M150361817RC", "M150368601RC"],
         "2013": ["M1129340193RC", "M1129347305RC"]}
PIDS = sum(PAIRS.values(), [])


def get_orbit(path):
    source = path / "pushbroom.py" if path.is_dir() else path
    spec = importlib.util.spec_from_file_location("_a11_orbit", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def basis(origin):
    up = origin / np.linalg.norm(origin)
    east = np.cross([0., 0., 1.], up)
    east /= np.linalg.norm(east)
    return np.column_stack((east, np.cross(east, up), up))


def jacobian(c, origin, axes, b, step=1.0):
    """对线阵成像条件隐式求导。仅对时间项做差分，分母使用实际 ET 差。"""
    sample, line = b
    center, rot = c.pose(line)
    _, y, z = rot.T @ (origin - center)

    def focal(v):
        pos, rotation = c.pose(v)
        return rotation.T @ (origin - pos)

    start, stop = line - step, line + step
    velocity = (focal(stop) - focal(start)) * c.period / (c.et(stop) - c.et(start))
    fixed = rot.T @ axes
    dline = -fixed[0] / velocity[0]
    _, dy, dz = fixed + np.outer(velocity, dline)
    yd = c.pitch * (sample + 1 - c.bore)
    factor = c.k * yd**2
    dsample = c.f / z * (dy - y / z * dz) * (1 + factor)**2 / ((1 - factor) * c.pitch)
    return np.vstack([dsample, dline])


def coefficients(pb, cams):
    origin = pb.LRRR
    axes = basis(origin)
    models = {}
    for pid in PIDS:
        c = cams[pid]
        b = c.project(origin)
        if not c.inside(*b):
            raise ValueError(pid + " anchor outside science frame")
        a = jacobian(c, origin, axes, b)
        models[pid] = dict(b=list(b), A=a.tolist(), ns=c.ns, nl=c.nl,
                           bounds_px=[[c.span[0] - 0.5, -0.5], [c.span[1] - 0.5, c.nl - 0.5]],
                           period_s=c.period, product_version=pb.SCENES[pid]["PRODUCT_VERSION_ID"])
    return dict(schema="a11-affine-1", solution="grail", frame=pb.FRAME,
                anchor="LRRR", origin_m=origin.tolist(), axes=axes.tolist(),
                xyz="east,south,radial_up (m); moon_xyz_m = origin_m + axes @ xyz",
                uv="sample,line (px); 0-based CDR pixel centers; bounds_px=[lo,hi) per axis",
                projection="b + A @ xyz", pairs=PAIRS, cameras=models)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(pb, cache):
    """只读校验 GRAIL 路径实际加载的内核，以清单顺序记录。"""
    root = Path(pb.__file__).parent
    sources = {name: digest(root/name) for name in ("pushbroom.py", "scenes.csv", "kernels.csv")}
    kernels = {}
    with (root/"kernels.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["solution"] not in ("both", "grail"):
                continue
            path = cache/row["filename"]
            if path.stat().st_size != int(row["bytes"]) or digest(path) != row["sha256"]:
                raise ValueError("SPICE kernel mismatch: " + path.name)
            kernels[path.name] = row["sha256"]
    if len(kernels) != 16 or not {"lro_sm_05_grgm900c_l600.bsp", "lro_es_10_grgm900c_l600.bsp"} <= kernels.keys():
        raise ValueError("expected the two GRAIL SPKs and the shared kernel set")
    return dict(source_sha256=sources, kernel_sha256=kernels)


def verify_jacobian(c, model):
    b, a = camera.params(c.pid, model)
    origin, axes = np.array(model["origin_m"]), np.array(model["axes"])
    np.testing.assert_array_equal(c.project(origin), b)
    np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-14, rtol=0)
    np.testing.assert_allclose(np.linalg.det(axes), -1, atol=1e-14, rtol=0)
    # 跨 16 m 的独立中心差分，同时覆盖行时和镜头畸变。
    uv = diagnostics.reference(c, np.vstack((8*np.eye(3), -8*np.eye(3))), model)
    diff = np.abs((uv[:3]-uv[3:]).T/16 - a)
    if diff.max() > 3e-5:
        raise ValueError("local Jacobian check failed: " + c.pid)
    return dict(project_fd8_max_px_m=diff.max(),
                half_step_max_px_m=np.max(np.abs(jacobian(c, origin, axes, b, 0.5)-a)))


def compact(values):
    if isinstance(values, dict):
        return {k: compact(v) for k, v in values.items()}
    if isinstance(values, list):
        return [compact(v) for v in values]
    if isinstance(values, float):
        return float(f"{values:.10g}")
    return values


def save(path, data):
    # 每行一组短数组，兼顾差异检查和文件体积。
    text = json.dumps(data, indent=2, allow_nan=False)
    text = re.sub(r"\[\s+([^\[\]{}]+?)\s+\]", lambda m: "["+" ".join(m[1].split())+"]", text)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def compare(a, b, path=""):
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("different keys at " + path)
        for key in a:
            compare(a[key], b[key], path + "/" + key)
    elif isinstance(a, (float, list)):
        if isinstance(a, list) and a and isinstance(a[0], str):
            if a != b:
                raise ValueError(path)
        else:
            np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-9, equal_nan=False, err_msg=path)
    elif a != b:
        raise ValueError("mismatch " + path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orbit", type=Path, required=True, help="pushbroom.py or its folder")
    parser.add_argument("--cache", type=Path, required=True, help="SPICE kernel root")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="rebuild in memory and compare")
    mode.add_argument("--write", action="store_true", help="replace both JSON files here")
    args = parser.parse_args()
    pb = get_orbit(args.orbit.resolve())
    cache = args.cache.resolve()
    provenance = inventory(pb, cache)
    with pb.camera_set(cache=cache, solution="grail") as cams:
        model = coefficients(pb, cams)
        model["Q_terms"] = ["xx", "xy", "yy", "xz", "yz", "zz"]
        errors = {}
        for pid in PIDS:
            errors[pid] = verify_jacobian(cams[pid], model)
            model["cameras"][pid]["Q"] = {
                str(r): diagnostics.fit_quadratic(cams[pid], model, r) for r in diagnostics.RADII}
        report = diagnostics.run(cams, model)
        report.update(provenance=provenance, jacobian_checks=errors)
        report = compact(report)
    path = HERE/"validation.json"
    if args.write:
        save(camera.DEFAULT, model)
        save(path, report)
    compare(model, camera.load())
    compare(report, json.loads(path.read_text(encoding="utf-8")))
    print("PASS: coefficients and validation")


if __name__ == "__main__":
    main()
