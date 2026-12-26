"""Optional discovery only. Forward verification in contact.py never requires the optimizer."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/"R068")]
from contact import case, C, _components, DISK, np, ticks, observe, must, check
from inverse68 import attempt, floor_shape, delta


def search():
    seed, w, run = case()
    plane, relief, mats, shifts, eps, metadata = src = _components(seed, 28)
    center = tuple(metadata["center_xy"])
    k = C.index(center)
    disk = DISK[k]
    base = ticks(w["truth_m"])-ticks(w["initial_m"])
    b = run[0]["shift"]
    cap = b.c[b.index(1, k)]
    cache = {}

    def test(g):
        if np.all(g <= cap):
            return attempt(w, src, 1, base, g, center, cache)

    def climb(order):
        f = base.copy()
        for step in (24, 16, 10, 6, 4, 3, 2, 1):
            while True:
                mass = f[disk].sum()
                for j in order:
                    if f[j]+step*4 > cap[j]:
                        continue
                    alt = floor_shape(f, center, [j], f[j]//4+step)
                    if test(alt) is not None:
                        f = alt
                if f[disk].sum() == mass:
                    break
        return f

    pool = [climb(seq) for seq in (disk, disk[::-1], np.roll(disk, -6))]
    best = max(pool, key=lambda r: int(r[disk].sum()))
    h, m, e = test(best)
    old = plane+relief
    e = np.where(observe(h, m, shifts, eps)[0] == w["codes"], eps, e)
    must(observe(h, m, shifts, e)[0] == w["codes"], "integer forward")
    print("tried distinct row geometries", len(cache), "disk masses", [int(v[disk].sum()) for v in pool])
    return dict(h64=delta(old[:, 8:41], h[:, 8:41]), light=delta(mats[1], m), noise=delta(eps, e))


if __name__ == "__main__":
    check("edits.json", json.dumps(search(), separators=(",", ":"), sort_keys=True)+"\n")
