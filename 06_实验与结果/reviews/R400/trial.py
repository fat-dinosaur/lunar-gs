"""Synthetic blind prediction. This entry point has no label-reading mode."""
from io import BytesIO
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
GS = HERE.parents[2]/"05_算法代码"/"ellipsoid_gs"
sys.path.insert(0, str(GS))
from explain83 import Scene, classify, field, statuses, validate_report, MODES
from explain83_bounds import Problem
from field import read
from recheck import verify

GENERATOR = "11b8fdc66c7d22a14a47d90802f55bd692f5bedb5469bf746b8ef49906873091"


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(data):
    return hashlib.sha256(canonical(data)).hexdigest()


def blind():
    src = HERE/"panel.py"
    if hashlib.sha256(src.read_text(encoding="utf-8").encode("utf-8")).hexdigest() != GENERATOR:
        raise ValueError("generator changed")
    result = json.loads(subprocess.check_output(
        [sys.executable, "-B", str(src), "--blind"], env=dict(os.environ, PYTHONIOENCODING="utf-8")))
    if len({x["id"] for x in result}) != len(result):
        raise ValueError("duplicate id")
    return result


def render(case, d):
    # Independent world-to-camera matrix calculation. All layers, all supplied samples.
    f, b, blur = case["cam"]
    eye, u, v = np.asarray(case["pixels"], float).T
    out = np.full_like(u, case["bg"])
    for j in np.argsort(d["xyz"][:, 2], kind="stable")[::-1]:
        w, x, y, z = d["quat"][j]/np.linalg.norm(d["quat"][j])
        skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        R = np.eye(3)+2*(w*skew+skew@skew)
        A = R*d["scale"][j]
        X, Y, Z = d["xyz"][j]
        uv = np.column_stack((X-b*eye, np.full_like(eye, Y)))*f/Z
        J = np.zeros((len(u), 2, 3))
        J[:, :2, :2] = f/Z*np.eye(2)
        J[:, :, 2] = -uv/Z
        H = J@A
        cov = H@H.transpose(0, 2, 1)+blur*np.eye(2)
        t = np.column_stack((u, v))-uv
        power = np.einsum("ij,ijk,ik->i", t, np.linalg.inv(cov), t)
        alpha = d["alpha"][j]*np.exp(-power/2)
        out += alpha*(d["gray"][j]-out)
    return out


def train_probe(case, data):
    # One CPU finite-difference update on a copy. Never use it to alter the verdict.
    keys = ["xyz", "scale", "quat", "alpha", "gray"]
    old = np.concatenate([data[k].ravel() for k in keys])
    def unpack(x):
        d, pos = {}, 0
        for name in keys:
            n = data[name].size
            d[name] = x[pos:pos+n].reshape(data[name].shape)
            pos += n
        d["scale"] = np.maximum(d["scale"], 1e-10)
        d["quat"] = d["quat"]/np.linalg.norm(d["quat"], axis=1)[:, None]
        for k in ("alpha", "gray"):
            d[k] = np.clip(d[k], 0., 1.)
        return d
    def energy(x):
        return float(np.mean((render(case, unpack(x))-case["image"])**2))
    h = np.maximum(abs(old), .01)*1e-6
    step = np.diag(h)
    g = np.array([(energy(old+s)-energy(old-s))/2 for s in step])
    if not np.isfinite(g).all():
        raise ArithmeticError("nonfinite derivative")
    before = after = energy(old)
    if np.linalg.norm(g):
        direct = h*g/np.linalg.norm(g)
        for j in range(24):
            test = energy(old-direct*2.**(8-j))
            if test < before:
                after = test
                break
    return dict(params=len(g), before=before, after=after, improved=after < before)


def reload_field(scene, report):
    data = field(scene, report)
    buf = BytesIO()
    np.savez(buf, **data)
    buf.seek(0)
    d = read(buf)
    for name in data:
        if not np.array_equal(data[name], d[name]):
            raise ArithmeticError("reload mismatch")
    # Verify the actual reloaded values, not just the proposed witness.
    c = scene.case
    i = report["index"]
    old = list(c["old"])+([] if i < 0 else [c["options"][i]])
    for j, row in enumerate(old):
        for key in ("xyz", "quat", "scale"):
            if not np.array_equal(row[key], d[key][j]):
                raise ArithmeticError("geometry mismatch")
        if j < len(c["old"]) and d["alpha"][j] != row["alpha"]:
            raise ArithmeticError("opacity mismatch")
    test = dict(status="feasible", x=d["gray"].tolist(), a=0. if i == -1 else float(d["alpha"][-1]))
    verify(c, i, [[0., 1.]]*len(old), False, test)
    diff = np.abs(render(c, d)-c["image"])
    if not np.isfinite(diff).all():
        raise ArithmeticError("nonfinite reconstruction")
    return d, dict(count=len(old), max_error=float(diff.max()), rms=float(np.mean(diff**2)**.5),
                   precision_flag=bool(diff.max() > c["eps"]), train=train_probe(c, d))


def nearest(scene):
    # Fixed-old two-parameter least squares over alpha and premultiplied gray.
    c = scene.case
    x = np.array([r["gray"] for r in c["old"]])
    y = np.array(c["image"])
    a, b = scene.interval
    results = []
    for i in range(-1, len(c["options"])):
        box = [[0., 1.]]*(len(x)+(i >= 0))
        p = Problem(scene, i, box)
        m, h = p.floats(0.)
        start = m[:, :len(x)]@x+h
        if i == -1:
            results.append(float(np.mean((start-y)**2)))
            continue
        m, h = p.floats(1.)
        delta = np.column_stack((m[:, :-1]@x+h-start, m[:, -1]))
        goal = y-start
        v = np.array([[a, 0.], [b, 0.], [b, b], [a, a]])
        points = list(v)
        for q, r in zip(v, np.roll(v, 1, axis=0)):
            t = delta@(r-q)
            if t@t > 0:
                points.append(q+(r-q)*np.clip(t@(goal-delta@q)/(t@t), 0., 1.))
        u, w = np.linalg.lstsq(delta, goal, rcond=None)[0]
        if a <= u <= b and 0 <= w <= u:
            points.append(np.array([u, w]))
        results.append(float(min(np.mean((goal-delta@q)**2) for q in points)))
    best = min(results)
    ties = [i-1 for i, value in enumerate(results) if value <= best+1e-14]
    return dict(loss=results, index=ties[0] if len(ties) == 1 else None)


def run():
    out, archive, fields = [], [], {}
    cases = blind()
    for case in cases:
        scene = Scene(case)
        item = dict(id=case["id"], case=digest(case), arms={}, least=nearest(scene))
        all_reports = {}
        for mode in (*MODES, "one_hull"):
            report = classify(scene, "joint", max_nodes=1) if mode == "one_hull" else classify(scene, mode)
            report = json.loads(canonical(report))
            validate_report(scene, report, verify)
            raw = [p for group in report["members"] for p in group]
            item["arms"][mode] = dict(label=report["label"], index=report["index"],
                                      states=[statuses(g) for g in report["members"]],
                                      solves=len(raw), nodes=sum(p["nodes"] for p in raw),
                                      pieces=sum(len(p.get("cover", [])) for p in raw))
            all_reports[mode] = report
        if all_reports["joint"]["index"] is not None:
            fields[item["id"]], item["reload"] = reload_field(scene, all_reports["joint"])
        item["evidence"] = digest(all_reports)
        out.append(item)
        archive.append(all_reports)
    return dict(input=digest(cases), evidence=digest(archive), rows=out), archive, fields


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seal", action="store_true")
    parser.add_argument("--export", help="one anonymous id, create new seed.npz in this review directory")
    args = parser.parse_args()
    result, archive, fields = run()
    path = HERE/"sealed.json"
    if args.seal:
        with path.open("xb") as f:
            f.write(canonical(result)+b"\n")
    if json.loads(path.read_bytes()) != result:
        raise ArithmeticError("prediction changed")
    if args.export is not None:
        d = fields[args.export]
        with (HERE/"seed.npz").open("xb") as buf:
            np.savez(buf, **d)
    print("verified cases", len(result["rows"]), "fields", len(fields),
          "evidence bytes", len(canonical(archive)), "SHA256", result["evidence"])


if __name__ == "__main__":
    main()
