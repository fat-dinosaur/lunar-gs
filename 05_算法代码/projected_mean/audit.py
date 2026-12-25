"""PT05 登记项目。默认复算并比对，不覆盖已提交的记录。"""

import argparse
import csv
from io import StringIO
from itertools import product
from pathlib import Path
import platform
import sys

import numpy as np

from projected import predict
from scene import Scene, material


EPS = 1e-20
SCALES = (.24, .12, .06, .03, .015)
POINTS = {"center": (0., 0.), "off": (.63, -.37)}
BASE = Path(__file__).resolve().parent


def mesh(x, sigma, ratio, phase=(.5, .5), edge=False):
    """在基准交点附近按指定间距与相位取点。左边缘用截短单元的中点和宽度。"""
    n = int(np.ceil(12 / ratio))
    u = (np.arange(-n, n) + phase[0]) * ratio
    v = (np.arange(-n, n) + phase[1]) * ratio
    width = np.ones_like(u)
    if edge:
        left = np.maximum(-.7, u - .5 * ratio)
        right = u + .5 * ratio
        ok = left < right
        u = .5 * (right[ok] + left[ok])
        width = (right[ok] - left[ok]) / ratio
    xx, yy = np.meshgrid(u, v)
    xy = x + sigma * np.column_stack((xx.ravel(), yy.ravel()))
    inside = (np.abs(xy) <= 4.).all(axis=1)
    return xy[inside], np.tile(width, len(v))[inside]


def kernel(scene, q, sigma, ratio=1/6, phase=(.5, .5), edge=False, cutoff=np.inf,
           blur=0., difference=False):
    x = scene.hit(q)
    xy, area = mesh(x, sigma, ratio, phase, edge)
    c = material(xy)

    def evaluate(t):
        return predict(xy, c, q, sigma, lambda xy, jets: scene.project(xy, t, jets),
                       area=area, ray=scene.hit(q, t), blur=blur, cutoff=cutoff,
                       return_mask=True)

    values, masks = evaluate(EPS * 1j)
    extra = {name: {} for name in values}
    if difference:
        for tag, step in (("1", 1.e-4), ("2", 5.e-5)):
            plus, mp = evaluate(step)
            minus, mm = evaluate(-step)
            for name, a in values.items():
                fd = (plus[name] - minus[name]) / (2. * step)
                changed = (mp[name] ^ masks[name]) | (mm[name] ^ masks[name])
                extra[name]["fd" + tag + "_minus_D"] = fd - a.imag / EPS
                extra[name]["switch" + tag] = int(changed.sum())
    return values, extra


def tensor(nodes, weights):
    return ((np.array([u, v]), a * b)
            for u, a in zip(nodes, weights) for v, b in zip(nodes, weights))


def aperture(scene, q, sigma, n):
    """先逐射线分别归一，再在像面矩形平均。"""
    nodes, weights = np.polynomial.legendre.leggauss(n)
    result = {}
    for shift, weight in tensor(nodes, weights / 2.):
        p = q + shift * [.4, .25]
        values, _ = kernel(scene, p, sigma, ratio=.25)
        values["Cs"], values["C0"] = scene.truth(p, sigma, EPS * 1j)
        for name, value in values.items():
            result[name] = result.get(name, 0.) + weight * value
    return result


def optical(scene, q, sigma, n):
    nodes, weights = np.polynomial.hermite.hermgauss(n)
    return sum(w * scene.truth(q + .65 * sigma * np.sqrt(2.) * z, sigma, EPS * 1j)[0]
               for z, w in tensor(nodes, weights / np.sqrt(np.pi)))


def both(row, key, value):
    row[key] = value.real
    row["D_" + key] = value.imag / EPS


def record(scene, point, sigma, case, values, extra, cs, c0, repeat=None,
           coef=None, optical_pair=None, detector_delta=None):
    for name, value in values.items():
        row = dict(scene=scene.camera + "_" + scene.terrain, point=point,
                   mode=scene.mode, case=case, sigma=sigma, method=name)
        both(row, "I", value)
        both(row, "Cs", cs)
        both(row, "C0", c0)
        both(row, "es", value - cs)
        both(row, "e0", value - c0)
        both(row, "e_ray", value - values["ray"])
        for key, part in (("", np.real), ("D_", np.imag)):
            row[key + "worse"] = int(abs(part(value - cs)) > abs(part(values["peak"] - cs)))
        if coef is not None:
            drift, smooth = coef
            both(row, "Bs", drift[name])
            both(row, "B0", drift[name] + smooth)
        if repeat is not None:
            both(row, "quad_delta", value - repeat[name])
        if detector_delta is not None:
            both(row, "Cs_delta", detector_delta[0])
            both(row, "C0_delta", detector_delta[1])
        if optical_pair is not None:
            ref, low = optical_pair
            both(row, "opt", ref)
            both(row, "eopt", value - ref)
            both(row, "opt_delta", ref - low)
        row.update(extra.get(name, {}))
        yield row


def main_cases():
    for camera, terrain, mode, point in product(("persp", "affine"), ("plane", "curve"),
                                                 ("lift", "slope", "mixed"), POINTS):
        scene, q = Scene(camera, terrain, mode), np.array(POINTS[point])
        print(camera, terrain, mode, point, flush=True)
        coef = scene.coefficient(q, EPS * 1j)
        res = max(np.max(np.abs(scene.project(scene.hit(q, t)[None], t, False)[0] - q))
                  for t in (0., 1.e-4, -1.e-4, 5.e-5, -5.e-5))
        for sigma in SCALES:
            values, extra = kernel(scene, q, sigma, difference=True)
            low, _ = kernel(scene, q, sigma, ratio=.25)
            for item in extra.values():
                item["hit_px"] = res
            yield from record(scene, point, sigma, "main", values, extra,
                              *scene.truth(q, sigma, EPS * 1j), repeat=low, coef=coef)


def pressures():
    scene, point = Scene("persp", "curve", "mixed"), "off"
    q = np.array(POINTS[point])
    for sigma in SCALES:
        print("pressure", sigma, flush=True)
        cs, c0 = scene.truth(q, sigma, EPS * 1j)
        args = scene, point, sigma
        a10, a6 = (aperture(scene, q, sigma, n) for n in (10, 6))
        s, z = a10.pop("Cs"), a10.pop("C0")
        yield from record(*args, "box", a10, {}, s, z, repeat=a6,
                          detector_delta=(s - a6["Cs"], z - a6["C0"]))
        for case, kwargs in (("edge", {"edge": True}), ("hard2.5", {"cutoff": 2.5}),
                             ("hard3.5", {"cutoff": 3.5}), ("blur", {"blur": .65 * sigma})):
            vals, extra = kernel(scene, q, sigma, difference=True, **kwargs)
            low, _ = kernel(scene, q, sigma, ratio=.25, **kwargs)
            pair = tuple(optical(scene, q, sigma, n) for n in (11, 7)) if case == "blur" else None
            yield from record(*args, case, vals, extra, cs, c0, repeat=low,
                              optical_pair=pair)
        for r, phase in product((1., 1.5, 2.), ((0., 0.), (.23, .37), (.48, .11))):
            case = f"grid_{r}_{phase[0]}_{phase[1]}"
            vals, extra = kernel(scene, q, sigma, ratio=r, phase=phase, difference=True)
            yield from record(*args, case, vals, extra, cs, c0)


def table(rows):
    out = StringIO(newline="")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        if not all(isinstance(v, str) or np.isfinite(v) for v in row.values()):
            raise ValueError(row)
        writer.writerow(row)
    return out.getvalue()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="写出本地新记录")
    options = parser.parse_args()
    print(platform.system(), platform.machine(), sys.version.split()[0], np.__version__)
    groups = {"main": list(main_cases()), "stress": list(pressures())}
    assert (len(groups["main"]), len(groups["stress"])) == (720, 420)
    for name, rows in groups.items():
        path = BASE / (name + ".csv")
        result = table(rows)
        if options.save:
            with path.open("x", newline="", encoding="utf-8") as out:
                out.write(result)
        elif path.read_text(encoding="utf-8") != result:
            raise ValueError(f"{path.name} differs, check floating-point environment")
        print(path.name, len(rows), "saved" if options.save else "identical")


if __name__ == "__main__":
    run()
