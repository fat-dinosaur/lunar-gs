"""R287. Post-hoc, frozen terrain grouping, phase-only and edge probes."""
import argparse
import csv
import json
import math
import runpy
from direction import cv, np, GRID, positions, summary, evaluate, length, distribution
from images import HERE, Path, EYES, load
from synthetic import render, SEEDS, TILES

WX = np.hanning(64)
WIN = WX[:, None]*WX[None, :]
FREQ = np.fft.fftfreq(64)*64
RAD = np.hypot(FREQ[None, :], FREQ[:, None])
BANDS = {(l, h): (RAD >= l) & (RAD < h) for l, h in [(2, 8), (8, 16), (16, 26)]}
SHIFTS = np.arange(-32, 33)*.25
PHASE = {k: np.exp((k*2j*np.pi/64)*np.outer(SHIFTS, FREQ)) for k in (1, 2)}
BARS = {"A": (928, 830, 10, 126), "B": (972, 900, 6, 48), "C": (1300, 1200, 8, 72)}


def save(name, value, create):
    path = HERE/name
    text = json.dumps(value, indent=2, allow_nan=False)+"\n"
    if create:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(text)
    elif text != path.read_text(encoding="utf-8"):
        raise ArithmeticError(name)


def measure_phase(a, b):
    def transform(z):
        f = np.sqrt(z.astype(np.float64))
        return np.fft.fft2(WIN*(f-(f*WIN).sum()/WIN.sum()))
    c = transform(b)*np.conj(transform(a))
    return c/np.maximum(np.abs(c), 1.e-12)


def mode(c, band=(8, 16), k=2):
    mask = BANDS[band]
    w = PHASE[k]
    # c is already the mean of the kth powers of per-cell phasors.
    score = (w @ (c*mask) @ w.T).real/mask.sum()
    row, col = np.unravel_index(score.argmax(), score.shape)
    x, y = SHIFTS[col], SHIFTS[row]
    runner = (SHIFTS[None, :]-x)**2+(SHIFTS[:, None]-y)**2 > 4
    high = float(score[row, col])
    margin = high-float(score[runner].max())
    return dict(d=[float(x), float(y)], peak=round(high, 7), margin=round(margin, 7),
                ok=bool(max(abs(x), abs(y)) < 8 and high >= .10 and margin >= .02))


def aggregate(c):
    return {f"k{k}_{l}_{h}": mode(c[k-1], (l, h), k) for k in PHASE for l, h in BANDS}


def phase_checks(a, b, rows, labels):
    sums, stats = {}, {}
    for r, tags in zip(rows, labels, strict=True):
        x, y = r["x"], r["y"]
        if not r["valid"]:
            raise ValueError("precondition: full grid")
        win = np.s_[y:y+64, x:x+64]
        phasor = measure_phase(a[win], b[win])
        c = np.stack([phasor, phasor*phasor])
        p = mode(c[1])
        r["phase"] = p
        r["both"] = bool(r["ok"] and p["ok"] and length(np.subtract(p["d"], r["d"])) <= .50)
        for key in tags:
            if key not in sums:
                sums[key] = np.zeros_like(c)
                stats[key] = []
            sums[key] += c
            stats[key].append(r)
    out = {}
    for key, part in stats.items():
        oc = [r for r in part if r["ok"]]
        both = [r for r in part if r["both"]]
        def describe(points):
            if not points:
                return None
            dv = np.array([r["d"] for r in points])
            return dict(median=np.median(dv, axis=0).tolist(),
                        displacement=distribution(np.linalg.norm(dv, axis=1)),
                        beyond_one=int((np.linalg.norm(dv, axis=1) > 1).sum()))
        out[key] = dict(total=len(part), repeatable=len(oc), phase_ok=sum(r["phase"]["ok"] for r in part),
                        joint=len(both), directions=describe(oc), joint_directions=describe(both),
                        phase_means=aggregate(sums[key]/len(part)))
    return out


def edge(gray, x, y0, y1):
    a = gray[y0:y1, x-22:x+23].astype(np.float64)
    if a.shape != (y1-y0, 45):
        raise ValueError("bar bounds")
    result = []
    for image in (a, np.sqrt(a)):
        profile = np.median(image, axis=0)
        p = cv.GaussianBlur(profile[None, :], (7, 1), 1.)[0]
        grad = (p[2:]-p[:-2])/2
        spread = max(1.e-8, 1.4826*np.median(np.abs(grad-np.median(grad))))
        ends = []
        for sign in (-1., 1.):
            z = grad*sign
            k = int(np.argmax(z))
            if k == 0 or k == len(z)-1 or z[k] <= 0:
                break
            second = z[k+1]+z[k-1]-2*z[k]
            if second >= 0:
                break
            peak = k+(z[k-1]-z[k+1])/(2*second)+x-21
            ends.append((float(peak), float(z[k]/spread)))
        if len(ends) != 2:
            result.append(None)
            continue
        lo, hi = sorted(ends)
        result.append(dict(centre=(lo[0]+hi[0])*.5, width=hi[0]-lo[0],
                           weakest_snr=min(lo[1], hi[1]), dark=bool(lo == ends[0])))
    return result


def compare_bar(a, b, x, y0, y1):
    first, second = edge(a, x, y0, y1), edge(b, x, y0, y1)
    results = {}
    for name, p, q in zip(("linear", "root"), first, second, strict=True):
        r = dict(t30=p, t270=q, ok=False)
        if p is not None and q is not None:
            dc, dw = q["centre"]-p["centre"], q["width"]-p["width"]
            r.update(dx=dc, width_change=dw, left=dc-.5*dw, right=dc+.5*dw,
                     ok=bool(abs(dw) <= .5 and all(3 <= d["width"] <= 25 and d["weakest_snr"] >= 3
                                                    for d in (p, q))))
        results[name] = r
    a1, a2 = results.values()
    results["accepted"] = bool(a1["ok"] and a2["ok"] and abs(a1["dx"]-a2["dx"]) <= .25)
    return results


def synthetic_bars():
    x = np.arange(65*32)/32-32.-.484375
    def bar(dx, side=0, flip=False):
        # Two lobes of a partially illuminated cylinder in front of a smooth wall.
        q = x-dx
        c = np.where(np.abs(q)<6, 240+side*(q+6)/12, 1750.)
        if flip:
            c = 2300-c
        c = c.reshape(-1, 32).mean(axis=1)
        return cv.GaussianBlur(np.tile(c, (32, 1)), (7, 1), .85)
    return {name: compare_bar(bar(0), bar(dx, side, flip), 32, 0, 32)
            for name, dx, side, flip in (("zero", 0, 0, False), ("flip", .4, 0, True),
                                          ("large", 2, 0, False), ("lit", 0, 1450, False))}


def synthesize():
    vals = []
    for kind, dx, dy, a, b in render(SEEDS[0]):
        pair, rows = evaluate(a, b, TILES)
        del pair
        out = phase_checks(a, b, rows, [["grid"]]*len(rows))["grid"]
        err = []
        for r in rows:
            if r["both"]:
                ref = (0, 0) if kind == "local" and r["x"] < 224 else (dx, dy)
                err.append(length(np.subtract(r["d"], ref)))
        vals.append(dict(kind=kind, shift=[dx, dy], joint=len(err), error=distribution(err),
                         pooled=out["phase_means"]["k2_8_16"]))
    for item in vals:
        if item["kind"] == "same":
            phase = item["pooled"]
            if not phase["ok"] or length(np.subtract(phase["d"], item["shift"])) > .25:
                raise ArithmeticError("doubled phase scale or sign")
    return dict(profile=synthetic_bars(), subset=vals)


def labels_for(masks, rows):
    def tags(x, y):
        def inside(key, m=0):
            return masks[key][y-m:y+64+m, x-m:x+64+m].all()
        if inside("lower"):
            main = "terrain"
        elif inside("other"):
            main = "background"
        else:
            main = "remainder"
        return ["grid", main]+(["inner"] if inside("lower", 27) else [])
    return [tags(r["x"], r["y"]) for r in rows]


def observations(root):
    rules = runpy.run_path(str(HERE.parent/"R278"/"terrain278.py"))
    with (HERE/"cells.csv").open(encoding="utf-8") as f:
        ledger = list(csv.DictReader(f))
    out = {}
    for s, t in ("AA", "BB", "CC", "AB", "BC", "CA"):
        for side, eye in enumerate(EYES):
            a, v, _ = load(root, s, 30, eye)
            b, w, _ = load(root, t, 270, eye)
            rows = []
            for r in ledger:
                if r["pair"] == s+t and r["eye"] == eye:
                    rows.append(dict(x=int(r["x"]), y=int(r["y"]), valid=bool(int(r["complete"])),
                                     ok=bool(int(r["accepted"])), d=[float(r["dx"]), float(r["dy"])]
                                     if r["dx"] else None))
            if [(u, v0) for u, v0, _ in positions(GRID)] != [(r["x"], r["y"]) for r in rows]:
                raise ValueError("mismatched grid")
            loc = {}
            labels = [["grid"]]*len(rows)
            if s == t:
                xl, xr, y0, y1 = BARS[s]
                x = (xl, xr)[side]
                if not (v & w)[y0:y1, x-22:x+23].all():
                    raise ValueError("invalid profile")
                loc["profile"] = compare_bar(a, b, x, y0, y1)
                if side == 0:
                    masks = rules["masks"](s, v & w)
                    labels = labels_for(masks, rows)
                    lo, hi = [np.array([masks[tag][r["y"]+32, r["x"]+32] for r in rows])
                              for tag in ("lower", "upper")]
                    loc["centre"] = rules["bounds"](lo, hi, np.ones_like(lo), np.array([r["ok"] for r in rows]))
            loc["groups"] = phase_checks(a, b, rows, labels)
            loc["joint_xy"] = [[r["x"], r["y"]] for r in rows if r["both"]]
            out[s+t+"_"+eye] = loc
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    if args.inputs:
        save("secondary.json", observations(args.inputs), args.save)
    else:
        save("secondary_synth.json", synthesize(), args.save)
