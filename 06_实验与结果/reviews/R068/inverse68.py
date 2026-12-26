"""After scoring: seek explicit equal-code examples in the soft, integer-sensor class."""
import warnings
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csr_matrix
from audit68 import (np, T, P, Y, X, F, REP, HERE, json, sha, check, read_csv, data,
                     infer, movement, ticks, disc, member, measures, worst)
from paired_relief.sensor import observe, X as AXIS
from paired_relief import _components
from geometry68 import graph, support


def matrix(row, shifts):
    """Exact numerator operator from material codes to both blurred detector rows."""
    mats = []
    for side, offset in zip((-1, 1), shifts):
        knots = AXIS*2048 + 16*(side*row+offset)
        step = np.diff(knots)
        check((step % 16 == 0) & (step > 0), "invalid row")
        right = knots[0]+np.repeat(step//16, 16).cumsum()
        left = np.r_[knots[0], right[:-1]]
        a = 2048*np.arange(-1, 34)[:, None]-1024
        widths = np.maximum(0, np.minimum(a+2048, right)-np.maximum(a, left))
        check(widths.sum(axis=1) == 2048, "radiance weights")
        mats.append(widths[:-2]+6*widths[1:-1]+widths[2:])
    return np.vstack(mats)


def fit(row, shifts, codes, old):
    mat = matrix(row, shifts)
    unit = 8*2048
    target = codes.ravel().astype(np.int64)*unit

    def exact(v):
        raw = mat@v
        noise = np.clip((target-raw+1024)//2048, -4, 4)
        readout = (raw+2048*noise+unit//2)//unit
        if np.array_equal(readout, codes.ravel()):
            return v, noise.reshape(2, 33)

    keep = exact(old)
    if keep is not None:
        return keep
    both = np.vstack((mat, -mat))/unit
    limits = np.r_[target, -target]/unit
    constraints = csr_matrix(np.column_stack((both, -np.ones(len(limits)))))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*")
        r = linprog(np.r_[np.zeros(len(old)), 1], A_ub=constraints, b_ub=limits,
                    bounds=(0, 4096), method="highs", options=dict(threads=1))
    if r.success:
        return exact(np.rint(r.x[:-1]).astype(np.int64))


def floor_shape(f, center, nodes, targets):
    # Smallest soft field above the old terrain and the requested inner floors.
    d = graph()[0]
    local = support(*center)[1]
    pos = np.full(P, -1)
    pos[local] = np.arange(len(local))
    out = f.copy()
    out[local] = np.maximum(f[local], (np.atleast_1d(targets)*4-d[:, pos[nodes]]).max(axis=1))
    return out


def attempt(scene, source, sign, f, other, center, cache):
    if not member(other, *center, f, np.full(P, 1024)) or np.any(other % 4):
        return
    plane, _, mats, shifts, noise, _ = source
    ground = plane.copy()
    ground[:, 8:41] += sign*(other.reshape(33, 33)//4)
    radiance, errors = mats[1].copy(), noise.copy()
    changed = np.flatnonzero(np.any(f.reshape(33, 33) != other.reshape(33, 33), axis=1))
    for y in changed:
        key = y, ground[y].tobytes()
        if key not in cache:
            cache[key] = fit(ground[y], shifts, scene["codes"][:, y], radiance[y])
        witness = cache[key]
        if witness is None:
            return
        radiance[y], errors[:, y] = witness
    calc, _ = observe(ground, radiance, shifts, errors)
    check(np.array_equal(calc, scene["codes"]), "unequal image codes")
    return ground, radiance, errors


def climb(scene, source, deep):
    center = tuple(scene["metadata"]["center_xy"])
    sign = -1 if scene["level"].endswith("pit") else 1
    z = ticks(scene["initial_m"])
    v = movement(z, infer(scene["codes"], z)[0]["box"])
    base = sign*(ticks(scene["truth_m"])-z)
    inside = disc(*center)
    target = int(v[inside].sum())*sign
    f = base.copy()
    cache = {}
    if not deep:
        for k in inside:
            alt = floor_shape(base, center, [k], base[k]//4+1)
            result = attempt(scene, source, sign, base, alt, center, cache)
            if result is not None:
                return result
        return None
    for step in (8, 4, 2, 1):
        while int(f[inside].sum()) <= 4*target:
            any_move = False
            for k in inside:
                alt = floor_shape(f, center, [k], f[k]//4+step)
                result = attempt(scene, source, sign, base, alt, center, cache)
                if result is not None:
                    f, any_move = alt, True
                if int(f[inside].sum()) > 4*target:
                    break
            if not any_move:
                break
    check(np.any(f > base), "no successful step")
    return attempt(scene, source, sign, base, f, center, cache)



def delta(before, after):
    """Only replaced runs, in flattened C order. All values are exact integers."""
    p, q = before.ravel(), after.ravel()
    out = []
    for j in np.flatnonzero(p != q).tolist():
        if out and out[-1][0]+out[-1][1] == j and out[-1][2] == q[j]:
            out[-1][1] += 1
        else:
            out.append([j, 1, int(q[j])])
    return out


def synthesize():
    scenes, _ = data()
    seed = bytes.fromhex(json.loads((REP/"reveal.json").read_bytes())["seed_hex"])
    groups = [int(g["group"]) for g in read_csv(HERE/"groups.csv") if g["box"] < g["actual"]]
    products = {}
    for row in read_csv(HERE/"scenes.csv"):
        g, level, case = int(row["group"]), row["level"], row["case"]
        if g not in groups or F(row["box"]) >= F(1, 4):
            continue
        check(level.startswith("b_"), "unexpected material")
        scene = scenes[g, level]
        src = _components(seed, g)
        _, _, mats, shifts, noise, _ = src
        deep = F(row["known_center"]) < F(1, 4)
        h, mat, eps = climb(scene, src, deep)
        code, _ = observe(h, mat, shifts, noise)
        eps = np.where(code == scene["codes"], noise, eps)
        check(observe(h, mat, shifts, eps)[0] == scene["codes"], "noise replacement")
        products[case] = dict(light=delta(mats[1], mat), noise=delta(noise, eps),
                              search="steps" if deep else "unit")
        original = ticks(scene["truth_m"]).reshape(33, 33)//4
        products[case]["h64"] = delta(original, h[:, 8:41])
        print(case, len(products[case]["light"]), len(products[case]["noise"]), flush=True)
    return products


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    cases = synthesize()
    raw = ("{\n"+",\n".join(json.dumps(k)+":"+json.dumps(v, sort_keys=True, separators=(",", ":"))
                            for k, v in sorted(cases.items()))+"\n}\n").encode("ascii")
    path = HERE/"alternatives.json"
    if args.save and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    check(path.read_bytes() == raw, "LP replay changed; verify archived integer witnesses separately")
    print(len(cases), len(raw), sha(raw))
