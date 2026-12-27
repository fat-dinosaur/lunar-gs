"""R184. Independently enumerate the quantized dictionaries and certify adjacent gaps."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from itertools import product
from math import isqrt
import sys

from optics import HERE, CAM, S, PIXEL, ex, pixel, need, light

AXES = ((-64, -44, -20, 0, 20, 44, 64), (-54, -32, -10, 10, 32, 54))
AB = (0, -2, 2, -4, 4)
OUT = 10**24
DEC = S//OUT
CERT = HERE / "independent.json"


def ceil(n, d):
    return -(-n//d)


def profile(x, y):
    return ex(-(x*x+y*y)*S//2048)


def quantize(x, y, phi, a, b, d):
    # 8*(a*x/64 + b*y/64 + d*phi), times S.
    v = (a*x+b*y)*(S//8) + 8*d*phi
    if d == 0 or (x == 0 and y == 0):
        return round(F(v, S))
    rounded = (v+S//2)//S
    need(abs(v-rounded*S)+8*abs(d)*10**8 < S//2, "unresolved nearest height")
    return rounded


def shapes(anchor, params):
    for a, b, d in product(AB, AB, params):
        z = [quantize(x, y, p, a, b, d) for x, y, p in anchor]
        for twice_h in range(-16, 17):
            yield (a, b, d, twice_h), tuple(k+4*twice_h for k in z)


def moments(x, y):
    n = len(x)
    need(n == len(y), "paired")
    sx, sy = sum(x), sum(y)
    u = n*sum(i*i for i in x)-sx*sx
    v = n*sum(i*i for i in y)-sy*sy
    cov = n*sum(i*j for i, j in zip(x, y))-sx*sy
    need(u*v > 0 and cov*cov <= u*v, "Cauchy")
    return u, v, cov


def score(pair):
    x, y = pair
    u, v, cov = moments(x, y)
    rx, ry = (isqrt(t)//len(x) for t in (u, v))
    rms_lo = min(rx, ry)-PIXEL
    need(rms_lo >= 3*S//1000, "ineligible score")
    mag = isqrt((OUT*cov)**2//(u*v))
    c = mag if cov >= 0 else -mag-1
    rad = ceil(2*PIXEL*OUT*(rx+ry), rx*ry)
    return (max(-OUT, c-rad), min(OUT, c+1+rad),
            (rx-PIXEL)//DEC, (ry-PIXEL)//DEC)


def cubic(anchor):
    w = [sum(b*b for b in cam.B[0])/12 for cam in CAM]
    slope = [cam.a[0] for cam in CAM]
    x, y = [(1-u/16)**2 for u in slope]
    q = 3*(x*w[1]-y*w[0])/(y-x)
    need(w[0] != w[1] and -1 < q < 0, "cubic variance")
    factors = [q+3*b for b in w]
    matches = []
    min_texture = S
    for key, h in shapes(anchor, (0,)):
        rows = []
        for j in range(2):
            den = 8*slope[j].denominator
            num = slope[j].numerator
            t, b = factors[j].as_integer_ratio()
            values = [den*e-num*k for (e, _, _), k in zip(anchor, h)]
            rows.append([z**3*b+z*den**2*t for z in values])
            # Bound every cubic texture from below with s_u > .55.
            scale = F(12*55, 10000*64**3*b*den**3)
            rms = isqrt(moments(rows[-1], rows[-1])[0])*scale/len(h)
            min_texture = min(min_texture, down_out(rms))
        u, v, c = moments(*rows)
        if c > 0 and c*c == u*v:
            matches.append(key)
        if key == (0, 0, 0, 0):
            need(c > 0, "true T sign")
            gap = OUT-isqrt(c*c*OUT**2//(u*v))
    need(matches == [(4, 0, 0, 0)] and min_texture >= 3*OUT//1000, "T")
    return {"q_floor": down_out(q), "matches": matches,
            "texture_lower": min_texture, "true_gap": [gap-1, gap]}


def down_out(r):
    return r.numerator*OUT//r.denominator


def certify(phase, stream=False):
    anchor = [(x, y, profile(x, y)) for x, y in product(AXES[phase], repeat=2)]
    queries = list(shapes(anchor, AB))
    need(len({h for _, h in queries}) == len(queries) == 4125, "duplicate shape")
    tables = []
    for j, cam in enumerate(CAM):
        cache = {}
        for ix, (x, y, _) in enumerate(anchor):
            for k in sorted({h[ix] for _, h in queries}):
                cache[ix, k] = pixel(cam, x, y, k*(S//8))
        tables.append(cache)
        print("phase", phase, "camera", j, "pixels", len(cache), file=sys.stderr, flush=True)
    boxes = {}
    for key, heights in queries:
        pair = [[cache[i, h] for i, h in enumerate(heights)] for cache in tables]
        boxes[key] = score(pair)
    ranking = sorted(boxes, key=lambda k: boxes[k][0], reverse=True)
    gaps = [(boxes[first][0]-boxes[second][1], r, first, second)
            for r, (first, second) in enumerate(zip(ranking, ranking[1:]), 1)]
    digest = hashlib.sha256()
    for index, key in enumerate(ranking, 1):
        line = ",".join(map(str, (phase, index, *key, *boxes[key])))+"\n"
        digest.update(line.encode("ascii"))
        if stream:
            sys.stdout.write(line)
    continuous = {}
    for d in (-2, 2):
        pair = [[pixel(cam, x, y, d*p) for x, y, p in anchor] for cam in CAM]
        continuous[str(d)] = score(pair)
    positive = (0, 0, 2, 0)
    return {"phase": phase, "anchors": len(anchor), "per_view": len(tables[0]),
            "count": len(ranking), "uncertain_adjacent": sum(g[0] <= 0 for g in gaps),
            "min_adjacent": min(gaps), "top_gap": gaps[0], "sha256_lf": digest.hexdigest(),
            "selected": [(r+1, k, boxes[k]) for r, k in enumerate(ranking)
                         if r < 3 or k in (positive, (0, 0, -2, 0), (0, 0, 0, 0))],
            "min_rms": min(min(v[2:]) for v in boxes.values()),
            "continuous": continuous, "cubic": cubic(anchor)}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", action="store_true")
    mode.add_argument("--rows", action="store_true")
    args = parser.parse_args()
    if args.rows:
        print("phase,rank,a,b,d,twice_h,lo,hi,rms1_lo,rms2_lo")
    result = {"score_scale": OUT, "light_scale": S, "light": light(),
              "phases": [certify(i, args.rows) for i in range(2)]}
    body = json.dumps(result, sort_keys=True, indent=2)+"\n"
    if args.save:
        with CERT.open("x", encoding="ascii", newline="\n") as f:
            f.write(body)
    else:
        need(CERT.read_text(encoding="ascii") == body, "certificate mismatch")
    if not args.rows:
        print(body)


if __name__ == "__main__":
    main()
