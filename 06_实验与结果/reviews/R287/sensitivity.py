"""R287. Response to additional image translations, not motion labels."""
import argparse
import csv
import hashlib
import json
import runpy
from secondary import (np, cv, HERE, Path, EYES, load, evaluate, length, distribution,
                       compare_bar, mode, measure_phase, save)

INJECT = ((.375, -.625), (-.375, .625), (2., -1.))
SMALL = (27, 27, 1, 1)
YY, XX = np.mgrid[4:122, 4:122].astype(np.float32)


def highlight():
    # Fixed support [-10,10], inner brightness varies with illumination.
    x = np.arange(-32, 33)
    def exposed(pos):
        val = 120.+10.*(np.abs(x) <= 10)+200.*(np.abs(x-pos) <= 2)
        return cv.GaussianBlur(np.tile(val, (32, 1)), (7, 1), 1.)
    return compare_bar(exposed(3), exposed(-3), 32, 0, 32)


def translate(z, dx, dy):
    if z.shape != (126, 126):
        raise ValueError("incomplete support")
    if dx.is_integer() and dy.is_integer():
        u, v = int(4-dx), int(4-dy)
        return z[v:v+118, u:u+118].copy()
    u, v = XX-dx, YY-dy
    if min(u.min(), v.min()) < 3 or max(u.max(), v.max()) >= 122:
        raise ValueError("interpolation halo")
    moved = cv.remap(z.astype(np.float32), u, v, cv.INTER_LANCZOS4)
    return np.clip(np.rint(moved), 0, 4095).astype(np.uint16)


def one(a, b):
    _, rows = evaluate(a, b, SMALL)
    t, = rows
    if not t["ok"]:
        return None, False
    c = np.s_[27:91, 27:91]
    f = measure_phase(a[c], b[c])
    p = mode(f*f)
    return np.asarray(t["d"]), bool(p["ok"] and length(np.subtract(t["d"], p["d"])) <= .5)


def probe(a, b, baseline):
    fixed = a[4:122, 4:122].copy()
    start, ok = one(fixed, translate(b, 0., 0.))
    if not ok or length(start-baseline) > .001:
        raise ArithmeticError("local crop diverges from primary")
    errors, keep = [], []
    for dx, dy in INJECT:
        d, good = one(fixed, translate(b, dx, dy))
        errors.append(None if d is None else length(d-start-(dx, dy)))
        keep.append(good)
    return dict(retain=keep, error=errors, passed=all(keep) and max(errors) <= .25)


def summarize(rows):
    tests = []
    for i in range(len(INJECT)):
        errs = [r["error"][i] for r in rows if r["error"][i] is not None]
        tests.append(dict(orientation=len(errs), retained=sum(r["retain"][i] for r in rows),
                          errors_px=distribution(errs), max_error=max(errs, default=None)))
    return dict(candidates=len(rows), passed=sum(r["passed"] for r in rows), by_shift=tests)


def observe(root):
    rules = runpy.run_path(str(HERE.parent/"R278"/"terrain278.py"))
    groups = json.loads((HERE/"secondary.json").read_text(encoding="utf-8"))
    hashes = json.loads((HERE/"images.json").read_text(encoding="utf-8"))["hashes"]
    for name in [f"{pose}_{lamp}.npz" for pose in "ABC" for lamp in (30, 270)]:
        with (root/name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != hashes[name]:
                raise ValueError("input hash")
    with (HERE/"cells.csv").open(encoding="utf-8") as f:
        by_key = {(r["pair"]+"_"+r["eye"], int(r["x"]), int(r["y"])): (float(r["dx"]), float(r["dy"]))
                  for r in csv.DictReader(f) if int(r["accepted"])}
    out = {}
    all_rows = []
    for pose in "ABC":
        for eye in EYES:
            key = pose*2+"_"+eye
            a, v, _ = load(root, pose, 30, eye)
            b, w, _ = load(root, pose, 270, eye)
            left = eye == "left"
            mask = rules["masks"](pose, v & w)["lower"] if left else None
            rows = []
            for x, y in groups[key]["joint_xy"]:
                window = np.s_[y-31:y+95, x-31:x+95]
                if not (v[window].all() and w[window].all()):
                    raise ValueError("invalid input")
                baseline = by_key[key, x, y]
                r = probe(a[window], b[window], baseline)
                r.update(x=x, y=y, d=baseline)
                if left:
                    r["terrain27"] = bool(mask[y-27:y+91, x-27:x+91].all())
                    r["terrain31"] = bool(mask[window].all())
                rows.append(r)
            summary = dict(full=summarize(rows))
            if left:
                for name in ("terrain27", "terrain31"):
                    summary[name] = summarize([r for r in rows if r[name]])
            out[key] = dict(summary=summary, trials=rows)
            all_rows.extend(rows)
    return dict(deltas=INJECT, pooled=summarize(all_rows), results=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    profile = highlight()
    if not profile["accepted"] or abs(profile["linear"]["dx"]+6) > .05:
        raise ArithmeticError("moving light control")
    result = observe(args.inputs)
    result["synthetic_fixed_bar"] = profile
    save("sensitivity.json", result, args.save)
    print(result["pooled"])
    for k, v in result["results"].items():
        for label, group in v["summary"].items():
            print(k, label, group["candidates"], group["passed"],
                  [s["retained"] for s in group["by_shift"]])
