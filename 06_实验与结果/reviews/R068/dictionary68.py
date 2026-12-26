"""Post hoc counterfactual. Keep the old soft action and restrict only the truth family."""
from argparse import ArgumentParser
from itertools import product
from functools import lru_cache
from fractions import Fraction as F
from math import isqrt
import numpy as np
from audit68 import data, check, read_csv, HERE, ticks, infer, movement, dump, sha


@lru_cache(None)
def library():
    y, x = np.indices((25, 25))-12
    norm = [lambda x, y: np.array([isqrt(int(v)) for v in (x*x+y*y).ravel()]).reshape(x.shape),
            lambda x, y: np.maximum(abs(x), abs(y))]
    bank = []
    for style in (0, 1):
        radius = norm[style](x, y)
        minor = np.array([np.maximum(k-norm[1-style](x-i, y-j), 0)
                          for i, j, k in product(range(-3, 4), range(-3, 4), range(4, 7))])
        for a, b, weight in product((11, 12, 13), (2, 3), (10, 11, 12)):
            main = np.clip(a-radius, 0, a-b)*weight
            bank.append((main+minor*(14-weight))*4)
    all_fields = np.concatenate(bank).reshape(-1, 625).astype(np.int16)
    check(len(all_fields) == 5292, "template count")
    return all_fields


def restrict(v, live, details):
    candidates = []
    for b in live:
        pos = np.arange(1089).reshape(33, 33)[b.y-12:b.y+13, b.x-12:b.x+13].ravel()
        fields = library()
        match = np.all((fields >= b.a[pos]) & (fields <= b.c[pos]), axis=1)
        if not np.any(match):
            continue
        inner = b.inner
        mass = fields[match][:, np.isin(pos, inner)].sum(axis=1)
        residual = np.zeros((int(match.sum()), 1089), dtype=np.int32)
        residual[:, pos] = b.s*fields[match]
        lower = np.maximum(-32, np.max(details["low"]-residual, axis=1))
        upper = np.minimum(32, np.min(details["high"]-residual, axis=1))
        ok = lower <= upper
        if ok.any():
            n = b.s*int(v[inner].sum())
            candidates.append((F(n, int(mass[ok].max())), b.key, int(ok.sum()), residual[ok]))
    check(len(candidates), "empty template family")
    return candidates


def main():
    parser = ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    scenes, _ = data()
    result = []
    for r in read_csv(HERE/"scenes.csv"):
        if F(r["box"]) >= F(1, 4):
            continue  # all subsets inherit the bound
        g = int(r["group"])
        scene = scenes[g, r["level"]]
        z = ticks(scene["initial_m"])
        info = {}
        worlds = infer(scene["codes"], z, details=info)[0]
        v = movement(z, worlds["box"])
        kept = restrict(v, worlds["shift"], info)
        bound = min(x[0] for x in kept)
        truth = ticks(scene["truth_m"])-z
        check(any(np.any(np.all(states == truth, axis=1)) for _, _, _, states in kept),
              "lost the generated surface")
        check(F(r["shift_fixed"]) <= bound <= F(r["recovery"]), "not between bounds")
        result.append(dict(case=r["case"], group=g, level=r["level"], actual=r["actual"],
                           templates=sum(item[2] for item in kept), centers=len(kept),
                           old_fixed=F(r["box"]), template_fixed=bound, recovery=F(r["recovery"])))
    need = {r["group"] for r in result if r["template_fixed"] < F(1,4)}
    print(len(result), "failed groups", sorted(need))
    check(len(result) == 38, "failure subset")
    raw = dump(result)
    path = HERE/"templates.csv"
    if args.save and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes() == raw, "template audit mismatch")
    print(path.name, sha(raw))


if __name__ == "__main__":
    main()
