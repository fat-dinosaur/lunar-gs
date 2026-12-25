"""Artificial rational examples. Default mode replays certificates without a solver."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path

from strip import Model, Pixel, Scene, point_bound, solve, verify, unpack, outer_cell
from vertical import envelope, moments

HERE = Path(__file__).resolve().parent
PLAN = "7232231ca7fff3f42f8ef584232343272da59b9f53a58fac78793bb3cd063300"


def pixel(view, x, value, y=0, w=1):
    lo, hi = value if isinstance(value, tuple) else (value, value)
    return Pixel(view, x, x+w, y, y+1, lo, hi)


def step(right, left=None, *, dy=0, dx=0, rows=1, merged=False):
    # The saturated support can be collapsed exactly into two rectangles.
    # Use four unit pixels for the main, one-sided example.
    data = []
    for k in range(rows):
        if merged:
            data.extend([pixel(0, -4, 0, k, 4), pixel(0, 0, 1, k, 4)])
        else:
            data.extend(pixel(0, j, int(j >= 0), k) for j in range(-1, 3))
        data.append(pixel(1, 0, right, k))
        if left is not None:
            data.append(pixel(1, -1, left, k))
    return Scene((0, "1/2"), 1, 0, (-1, 1), (0, rows), data, dx=(0, dx), dy=(0, dy))


def displaced(dy):
    # First view black over [-3,3], y in [0,1]. The second needs half white.
    return Scene((0, "1/2"), 1, 0, (-1, 1), (0, 1),
                 [pixel(0, -3, 0, w=6), pixel(1, 0, "1/2")], dy=(0, dy))


def cases():
    yield "single", step("3/4"), (F(-1, 2), F(0))
    yield "noisy", step(("7/10", "4/5")), (F(-3, 5), F(1, 5))
    yield "forced_jump", step("3/4", "1/4", merged=True), (F(0), F(0))
    yield "aligned_impossible", displaced(0), None
    yield "half_row", displaced("-1/2"), (F(-1), F(1))
    yield "mixed_offset_false", step("5/8", "3/8", merged=True), None
    yield "left_calibration", step(1, "3/4", merged=True, dx="-1/4"), (F(1), F(1))
    yield "right_calibration", step("1/4", 0, merged=True, dx="1/4"), (F(-1), F(-1))

    # A single shared horizontal offset on [-1/4,1/4]. Cover by four
    # closed cells, with the same center and radius for every pixel of view 1.
    for j in range(4):
        center = F(-3+2*j, 16)
        scene = step("5/8", "3/8", merged=True, dx=center)
        yield f"offset_cell_{j}", outer_cell(scene, (0, F(1, 16)), (0, 0)), None


def run(save=False):
    if sha256((HERE/"PLAN.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest() != PLAN:
        raise ValueError("plan changed")
    path = HERE/"proofs.json"
    records = {} if save else json.loads(path.read_text(encoding="utf-8"))
    names = []
    for name, scene, expected in cases():
        names.append(name)
        model = Model(scene)
        if save:
            _, records[name] = solve(scene)
        result = verify(model, records[name])
        if result != expected:
            raise ValueError(f"failed exact example {name}")
        print(name, "blocks", len(model.blocks), "shape", (len(model.b), len(model.c)),
              "empty" if result is None else "bounds "+" ".join(map(str, result)))
        if name == "single":
            print("center point outer K=1", *point_bound(result, scene.target, "1/2", 1, scene.cap))
            for p in records[name]:
                strips = model.strips(unpack(p["primal"], len(model.c)))
                print(p["side"], "realized y intervals", [(str(x), str(y)) for x, y, *_ in strips])
    for K in (0, 1, 2, 3, 4, 16):
        interval, profile = envelope(K)
        neg, pos, lip = moments(profile)
        if neg != F(1, 2) or pos-neg != interval[1] or lip > K:
            raise ValueError("vertical extremizer failed")
        print("vertical", K, *interval)
    if set(names) != set(records):
        raise ValueError("certificate index")
    if save:
        path.write_text(json.dumps(records, indent=2)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true", help="solve and replace the synthetic witnesses")
    run(parser.parse_args().save)
