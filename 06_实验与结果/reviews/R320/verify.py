"""R320 揭示后只读核验。依赖已封存数据和指定 Git 对象，不调用生成器或估计器。"""
import ast
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
from scipy.ndimage import maximum_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import HERE, READ, ROOT, CROP, committed, opened, read, recount
from predict import OLD

# 同名模块隔开。旧程序只调用无生成、无估计的汇总函数。
sys.modules.pop("predict")
sys.path[:0] = [str(HERE.parent/"R286"), str(HERE.parent/"R309")]
import bench
import pipeline


def constants():
    record = json.loads((HERE/"intake.json").read_text(encoding="utf8"))
    source = subprocess.check_output(["git", "show", record["source"]+":"+record["source_path"]], cwd=HERE)
    assert hashlib.sha256(source).hexdigest() == record["source_sha256"]
    names = {"_RIGS", "_GROUND", "_ROCKS"}
    values = {s.targets[0].id: ast.literal_eval(s.value) for s in ast.parse(source).body
              if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name)
              and s.targets[0].id in names}
    return tuple(values[k] for k in ("_RIGS", "_GROUND", "_ROCKS"))


def roots(fun):
    # 在 1 m 两侧取三点拟合每片的射线二次多项式，稳定式取两根。
    m, n, p = fun(0.), fun(1.), fun(2.)
    a, b = ((p-n)+(m-n))*.5, (p-m)*.5
    disc = b*b-4*a*n
    t = -.5*(b+np.copysign(np.sqrt(np.maximum(0., disc)), b))
    with np.errstate(divide="ignore", invalid="ignore"):
        for r in (t/a, n/t):
            z = r + 1.
            yield np.where((disc >= 0.) & np.isfinite(z) & (z > 0.), z, np.inf)


def nearest(ground, rocks, offset, dx, dy):
    z0, gx, gy, kx, ky, x0, y0, ax, ay, pit, rim = ground

    def base(x, y):
        return z0 + gx*x + gy*y + kx*x*x + ky*y*y

    def q(x, y):
        return ((x-x0)/ax)**2 + ((y-y0)/ay)**2

    def xy(z):
        return offset + dx*z, dy*z

    out = np.full(dx.shape, np.inf)
    for lo, hi, intercept, slope in ((0., 1., pit, rim-pit), (1., 25/16, rim, -rim*16/9),
                                     (25/16, np.inf, 0., 0.)):
        def surface(z):
            x, y = xy(z)
            return base(x, y) - z + intercept + slope*(q(x, y)-lo)
        for z in roots(surface):
            radius = q(*xy(np.where(np.isfinite(z), z, 0.)))
            out = np.where((lo <= radius) & (radius <= hi) & (z < out), z, out)
    assert np.isfinite(out).all()
    for x, y, rx, ry, rz, degrees, h in rocks:
        t = q(x, y)
        zc = base(x, y) + pit*max(0., 1.-t) + rim*max(0., min(t, (25-16*t)/9)) + h*rz
        theta = np.pi*degrees/180
        c, s = np.cos(theta), np.sin(theta)
        u, v = c*c/rx**2+s*s/ry**2, c*c/ry**2+s*s/rx**2
        uv = 2*c*s*(1/rx**2-1/ry**2)

        def ellipsoid(z):
            i, j = xy(z)
            return (u*(i-x)**2+uv*(i-x)*(j-y)+v*(j-y)**2+((z-zc)/rz)**2-1.)
        for z in roots(ellipsoid):
            out = np.minimum(out, z)
    return out


def geometry(k, params, camera, ref):
    rigs, ground, rocks = (v[k] for v in params)
    f, b = rigs
    assert camera == dict(f=f, b=b, cx=51.5, cy=27.5)
    v, u = np.indices((56, 104))
    dy = (v-27.5)/f
    z = nearest(ground, rocks, 0., (u-51.5)/f, dy)
    d = f*b/z
    err = np.max(abs(d-ref["disparity"]))
    assert err < 1.e-9
    jump = np.zeros_like(d, bool)
    for axis in (0, 1):
        y, x = np.nonzero(abs(np.diff(d, axis=axis)) >= 1.)
        jump[y, x] = jump[y+(axis == 0), x+(axis == 1)] = True
    assert np.array_equal(maximum_filter(jump, size=3), ref["edge"])
    visible = []
    for j, offset in enumerate((-b, b)):
        side = u-offset*f/z
        inside = (side >= 0.) & (side <= 103.)
        assert inside[CROP].all()
        depth = nearest(ground, rocks, offset, (side[inside]-51.5)/f, dy[inside])
        ok = inside.copy()
        ok[inside] = abs(depth-z[inside]) <= 1.e-8
        assert np.array_equal(ok, ref["visible"][j])
        visible.append(ok)
    return (float(err), float(d[CROP].min()), float(d[CROP].max()),
            int(((visible[0] ^ visible[1]) & ref["edge"])[CROP].sum()))


def load(name):
    with (HERE/name).open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def match(row, key, value):
    s = row[key]
    if value is None:
        assert s == "", (row, key)
    elif isinstance(value, (float, np.floating)):
        assert np.isfinite(value) and abs(float(s)-value) <= 5.01e-13, (s, value)
    else:
        assert s == str(value), (s, value)


def compare309(items, scene, index):
    all_rows = {}
    with warnings.catch_warnings():
        # 旧函数对正确集为空的景返回 NaN，归档统一用空值。
        if scene == "0001":
            warnings.simplefilter("ignore", RuntimeWarning)
        rows = list(pipeline.summarize("R320", scene, items))
    for r in rows:
        k = r["arm"]
        all_rows[k] = r
        a, o = (index[scene, zone, k] for zone in ("all", "one"))
        for field in ("n", "bad", "fixed", "lost", "mae_px", "mae_m", "fine_n", "fine_bad",
                      "fine_lost", "w_fixed", "w_lost", "source", "available_bad", "missed"):
            match(a, field, r[field])
        if r["fine_n"]:
            match(a, "fine_px", r["fine_px"])
        else:
            assert np.isnan(r["fine_px"])
            match(a, "fine_px", None)
        for field, legacy in (("donor_change", "changed"), ("donor_near", "near"),
                              ("unavailable", "unavoidable")):
            match(a, field, r[legacy])
        for field, legacy in (("n", "one_n"), ("bad", "one_bad"), ("mae_px", "one_px"),
                              ("donor_fixed", "one_fixed"), ("broken", "one_lost"), ("missed", "one_missed")):
            match(o, field, r[legacy])
    assert len(all_rows) == len(rows) == 15
    return all_rows


def gates309(tab):
    def vector(r):
        return np.array([r["bad"], r["one_bad"], r["one_px"]])

    s, w, v, p = (tab[k] for k in ("seed", "witness", "reverse", "point"))
    rows = load("gates.csv")
    assert tuple(r["arm"] for r in rows) == READ
    for g in rows:
        name = g["arm"]
        a = tab[name]
        loss = a["fine_px"]-s["fine_px"]
        safe = loss <= .02
        corr = (vector(a) <= vector(v)).all()
        move = safe and (vector(a) < vector(w)).all()
        gain = (a["one_px"]/p["one_px"] <= .95 and a["bad"] <= p["bad"]
                and a["fine_px"] <= p["fine_px"])
        rival = a["one_bad"] < w["one_bad"] and a["fine_bad"] <= w["fine_bad"]
        for field, value in dict(delta_fine=loss, protect=safe, stricter=a["fine_px"] <= w["fine_px"],
                                 correction=corr, joint=corr and safe, transfer=move,
                                 integration=gain if name == "main" else None,
                                 rival_goal=rival if name == "rival" else None).items():
            match(g, field, value)


def main():
    assert __debug__ and tuple(bench.ARMS) == OLD
    for name in ("scores.csv", "audit.json", "gates.csv", "kernel.csv"):
        committed(name, "9f35d2852f3a5110b59915e194f588e80b14916b")
    committed("predictions.json", "f741690eeb698d7abd2520e773848740434b6ab7")
    committed("check/recount.py", "2ab8c3fd")
    params = constants()
    scores = load("scores.csv")
    index = {(r["scene"], r["area"], r["arm"]): r for r in scores}
    assert len(index) == len(scores) == 900
    geo, cases, old, group = [], [], [], []
    refs, inputs = [], []
    total = 0
    for i, pred, cam, ref in opened():
        assert int(i) == len(cases)
        refs.append(hashlib.sha256((ROOT/"ref"/(i+".npz")).read_bytes()).hexdigest())
        imgs = read(ROOT/"input"/(i+".npz"))["images"]
        inputs.append([hashlib.sha256(x.tobytes()).hexdigest() for x in imgs])
        geo.append(geometry(int(i)//2, params, cam, ref))
        for row in recount(pred, cam, ref):
            total += 1
            for key, value in row.items():
                match(index[i, row["area"], row["arm"]], key, value)
        if i == "0001":
            for name in ("gauss2", "seed", "main"):
                print("0001", name, np.unique(pred[name][CROP], return_counts=True))
        true = ref["disparity"][CROP]
        fb = np.full(true.shape, cam["f"]*cam["b"])
        n = ref["visible"].sum(0)[CROP]
        item = {k: pred[k][CROP] for k in ("seed", "reverse", "witness", "panel", "pure", *READ)}
        item.update(truth=true, one=n == 1, fb=fb)
        for k in ("seed", "panel", "witness"):
            item["oracle_"+k] = pipeline.oracle(item[k], true)
        compare309([item], i, index)
        cases.append(item)
        data = {k: pred[k][CROP] for k in OLD}
        data.update(truth=true, views=n, edge=ref["edge"][CROP], fb=fb)
        group.append(data)
        old.extend(bench.generate_rows(int(i), data))
    assert total == 680 and len(cases) == 8 and len(set(refs)) == 4 and refs[::2] == refs[1::2]
    assert len(set(map(tuple, inputs))) == len(cases)
    gates309(compare309(cases, "pool", index))
    old.extend(bench.generate_rows("pool", {k: np.stack([d[k] for d in group]) for k in group[0]}))
    assert len(old) == 315
    for row in old:
        i = row["scene"]
        scene = i if i == "pool" else f"{i:04d}"
        for k, v in row.items():
            if k != "scene":
                match(index[scene, row["area"], row["arm"]], k, v)
    for check, record in zip(bench.gates(old, 8), load("kernel.csv"), strict=True):
        match(record, "passed", bool(check.pop("passed_this_comparison")))
        for key, value in check.items():
            match(record, key, value)
    assert not any(name.split(".")[-1] == "generator" for name in sys.modules)
    same = [[int(x == y) for x, y in zip(a, b)] for a, b in zip(inputs[::2], inputs[1::2])]
    print("Recount rows", total, "R309 rows 135, gates 7. R286 rows 315, kernel comparisons 4. OK")
    print("Same center/left/right in pairs", same)
    print("Reference max diff px, min/max cropped d, n(one & edge)", np.array(geo)[::2])


if __name__ == "__main__":
    main()
