"""Same 442 points, paired post-hoc controls. Read only the sibling source probe.py."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe as p  # noqa: E402


def cubic(strip, u):
    i = np.floor(u).astype(int)
    assert (i >= 1).all() and (i+2 < strip.shape[1]).all()
    t = u-i
    a, b, c, d = [strip[p.ROW, i+k] for k in (-1, 0, 1, 2)]
    return b + 0.5*t*((c-a)+t*((2*a-5*b+4*c-d)+t*(3*(b-c)+d-a)))


def moving(left, right):
    v = p.center(left)
    sq = np.sum(v*v, axis=1, keepdims=True)
    assert np.min(sq) > p.VN * v.shape[1]
    return paired(v/np.sqrt(sq), right)


def paired(unit, right):
    z = p.center(right)
    norm = np.linalg.norm(z, axis=-1)
    assert np.min(norm)**2 > p.VN * z.shape[1]
    return np.sum(unit*z, axis=1)/norm


def solve(x, y, lstrip, rstrip):
    left = p.center(lstrip[p.ROW, x+p.U])
    left /= np.linalg.norm(left)
    slots = p.candidates(x, left, rstrip)
    all_slots = []
    a = 1-p.DU
    idx = p.GRID[:, None]
    ql = x+p.U+idx/(2*a)
    moving_left = p.sample(lstrip, ql)
    raw_left = p.wave(ql-p.HALF, y+p.V)
    for d in slots:
        r = x-d+a*p.U-p.DV*p.V
        coarse = p.score(left, p.sample(rstrip, r-np.arange(-1, 2)[:, None]))
        i = int(np.argmax(coarse))
        first = (coarse[i], d+i-1)
        refined = p.four(left, rstrip, r, False)
        fourth = p.four(left, rstrip, r, True)
        optimum = p.exact(left, rstrip, r, p.knots(True))

        def best(scores):
            j = int(np.argmax(scores))
            return scores[j], d+p.GRID[j]

        def absolute(v):
            return v[0], v[1]+d

        all_slots.append({
            "three": first, "endpoint": max(first, absolute(refined), key=lambda z:z[0]),
            "four": absolute(fourth), "all_exact": absolute(optimum),
            "one_linear": best(p.score(left, p.sample(rstrip, r-idx))),
            "one_cubic": best(p.score(left, cubic(rstrip, r-idx))),
            "two_linear": best(moving(moving_left, p.sample(rstrip, r-idx/2))),
            "two_cont": best(moving(raw_left, p.right(r-idx/2, y+p.V))),
            "one_cont": best(p.score(left, p.right(r-idx, y+p.V))),
        })
    assert all_slots
    coarse_winner = max(all_slots, key=lambda v:v["three"][0])
    result = {key:[s[key] for s in all_slots] for key in all_slots[0]}
    result["winner_exact"] = [coarse_winner["all_exact"]]
    return result


def run():
    errors = {}
    offsets = {}
    qualified = {}
    for yy in range(10, 86, 6):
        y = yy - 47.5
        lstrip = p.wave(np.arange(512)-p.HALF, y+p.OFF[:, None])
        rstrip = p.right(np.arange(512), y+p.OFF[:, None])
        for x in range(160, 359, 6):
            truth = p.D0+p.DU*(x-p.HALF)+p.DV*y
            for k, estimates in solve(x, y, lstrip, rstrip).items():
                votes = [(s, t) for s, t in estimates if s > 0]
                best = max(votes, key=lambda v:v[0])[1] if votes else np.nan
                qualified[k] = qualified.get(k, 0)+int(any(abs(t-truth) <= 1 for _, t in votes))
                errors.setdefault(k, []).append(abs(best-truth))
                offsets.setdefault(k, []).append(abs(best-np.rint(best))-abs(truth-round(truth)))
    print("arm n eligible missing bad mae p95 delta_integer")
    for k, err in errors.items():
        assert len(err) == 442
        print(k, len(err), qualified[k], np.isnan(err).sum(), (np.array(err)>1).sum(),
              f"{np.nanmean(err):.8f}", f"{np.nanpercentile(err,95):.8f}",
              f"{np.nanmean(offsets[k]):.8f}")


if __name__ == "__main__":
    run()
