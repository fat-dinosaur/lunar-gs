"""Stage two only. Replay R177 integer boxes against the frozen R184 enclosures."""
import csv
from contextlib import redirect_stdout
from fractions import Fraction as F
from io import StringIO
from itertools import product
import json
from math import isqrt
import sys

import rank
from optics import HERE, PIXEL, S, need, pixel
from rank import AB, AXES, OUT, profile, shapes

AUTHOR = HERE.parents[2] / "02_高斯泼溅学习" / "shape_confound"
sys.dont_write_bytecode = True
sys.path.insert(0, str(AUTHOR))
import certify as c177
import winner as w177
sys.path.pop(0)

D = c177.D
CHECK = HERE / "comparison.json"


def rows(name):
    with (AUTHOR / (name+".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def exact_witness(phase, record):
    # Recreate the independent pixel table and score intervals before comparison.
    pixels = {}
    def tap(cam, x, y, g, *args, **kwargs):
        v = pixel(cam, x, y, g, *args, **kwargs)
        if not (g*8 % S):
            pixels[rank.CAM.index(cam), x, y, g*8//S] = v
        return v
    output = StringIO()
    rank.pixel = tap
    try:
        with redirect_stdout(output):
            result = rank.certify(phase, True)
    finally:
        rank.pixel = pixel
    need(json.loads(json.dumps(result)) == record, "frozen result")
    board = {}
    for line in output.getvalue().splitlines():
        i, r, a, b, d, h, lo, hi, x, y = map(int, line.split(","))
        need(i == phase and r == len(board)+1, "list")
        board[a, b, d, h] = (lo, hi, min(x, y))
    return pixels, board


def review(phase, record):
    pixels, board = exact_witness(phase, record)
    axis = AXES[phase]
    need(w177.AXES[phase] == axis and w177.LEVELS == AB, "axes")
    points = list(w177.offsets(axis))
    anchor = [(x, y, profile(x, y)) for x, y in product(axis, repeat=2)]
    expected = dict(shapes(anchor, AB))
    need([(x, y) for x, y, _ in points] == [(x, y) for x, y, _ in anchor], "points")
    cameras = [w177.box(*p, 2) for p in w177.parameters()]
    cache = {}
    samples = {}
    eps = F(2, 1000*24*4)+F(1, 10**10)
    change = 0
    for a, b, d in product(AB, repeat=3):
        base = [w177.rounded(x, y, z, a, b, d) for x, y, z in points]
        for h in range(-16, 17):
            key = a, b, d, h
            levels = tuple(off+4*h for off in base)
            need(levels == expected[key], ("height", key))
            images = [[], []]
            for j, cam in enumerate(cameras):
                for (x, y, _), level in zip(points, levels):
                    k = j, x, y, level
                    if k not in cache:
                        cache[k] = w177.sample(cam, x, y, w177.lit(F(level, 8)))
                        diff = abs(cache[k]*(S//D)-pixels[k])
                        change = max(change, diff)
                        need(F(diff+PIXEL, S) <= eps, ("pixel", k))
                    images[j].append(cache[k])
            l, u, rms = samples[key] = w177.bounds(images, 2)
            lo, hi, rms0 = board[key]
            need(0 <= l <= u and l*l*OUT <= 2*(OUT-hi)*D*D
                 and 2*(OUT-lo)*D*D <= u*u*OUT, ("chord", key))
            need(3*D//1000 < rms and rms*OUT <= rms0*D, ("rms", key))
    need(len(samples) == 4125 and len(cache) == record["per_view"]*2, "coverage")
    best = (0, 0, -2, 0)
    lower = min(v[0] for k, v in samples.items() if k != best)
    upper = samples[best][1]
    floor = min(x[2] for x in samples.values())
    need(lower > upper, "R177 margin")
    old = rows("winner")[phase]
    margin = F(lower**2-upper**2, 2*D**2)
    need((int(old["axis"]), int(old["subdivisions"]), int(old["tested"]))
         == (len(axis), 2, 4125), "winner metadata")
    for field, value in (("winner_upper", F(upper, D)), ("others_lower", F(lower, D)),
                         ("rms_floor", F(floor, D)), ("margin_floor", margin)):
        need(float(old[field]) == float(value), field)
    ordered = list(board)
    unresolved = sum(samples[x][1] >= samples[y][0] for x, y in zip(ordered, ordered[1:]))
    # Diagnostics only. No float value enters either certificate.
    def gap(s, lo, hi, scale=OUT):
        y = F(s)*scale
        return max(lo-y, y-hi, 0)/scale

    delta = []
    for fixed in rows("fixed"):
        if fixed["mode"] != "LS":
            continue
        q = fixed["query"]
        d = -2 if q.startswith("false") else 2 if q.startswith("true") else 0
        if q in ("true", "false"):
            box = record["continuous"][str(d)]
        else:
            box = board[0, 0, d, 0]
        delta.append(gap(fixed["r"+str(len(axis))], *box[:2]))
    scan, = [r for r in rows("scan") if r["mode"] == "LS" and r["family"] == "G"
             and int(r["train_axis"]) == len(axis)]
    need(tuple(int(scan[k]) for k in ("a", "b", "d", "h")) == best and
         int(scan["valid"]) == 4125 and int(scan["ties"]) == 1, "scan")
    delta.append(gap(scan["fit"], *board[best][:2]))
    second = board[ordered[1]]
    delta.append(gap(scan["margin"], board[best][0]-second[1], board[best][1]-second[0]))
    need(max(delta) < 1e-14, "numeric scores")
    return dict(phase=phase, pixels=len(cache), candidates=len(samples),
                height_checks=len(samples)*len(points), max_abs_midpoint_change_S=change,
                original_unseparated_adjacent=unresolved, upper_chord_D=upper,
                lower_other_chord_D=lower, rms_D=floor,
                margin_numerator=lower**2-upper**2, margin_denominator=2*D*D,
                fixed_scan_max_outside_1e20_ceil=rank.ceil(F(max(delta)).numerator*10**20,
                                                           F(max(delta)).denominator))


def main():
    need(__debug__, "R177 requires asserts")
    record = json.loads(rank.CERT.read_text(encoding="ascii"))
    result = {"S": S, "D": D, "phases": [review(i, entry)
                                        for i, entry in enumerate(record["phases"])]}
    result["light_outside_1e20_ceil"] = {}
    for row in rows("lighting"):
        k = row["mode"]+str(int(row["amplitude_m"])//2)
        lo, hi = record["light"].get(k, (0, 0))
        y = F(row["log_contrast"])*S
        err = F(max(lo-y, y-hi, 0))/S
        need(err < F(1, 10**14), "lighting")
        result["light_outside_1e20_ceil"][k] = rank.ceil(err.numerator*10**20, err.denominator)
    body = json.dumps(result, sort_keys=True, indent=2)+"\n"
    if sys.argv[1:] == ["--save"]:
        with CHECK.open("x", encoding="ascii", newline="\n") as f:
            f.write(body)
    else:
        need(not sys.argv[1:] and CHECK.read_text(encoding="ascii") == body, "check")
    print(body)


if __name__ == "__main__":
    main()
