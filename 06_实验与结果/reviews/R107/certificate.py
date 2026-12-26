"""Nonnegative linear objectives from images, unary caps and optional directed slopes.

Uses exact integer arithmetic for the certificate. HiGHS is needed only for
the optional search for sparse multipliers, never in the proof checker.
"""
import os
import sys
from pathlib import Path
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fractions import Fraction as F
import csv
import json
from samples import HERE, E, disclosed
from transfer import N, W, STEP, DELTA, ceildiv, np, need, assemble, transfer, scan_caps, bounds

UNIT = 2*W
DEN = 1 << 20


def chords(cuts, signed_plane):
    """All PL guard cuts. Entries act on signed residuals in 1/256 m units."""
    rows, left, right = cuts.pl
    for y, p, q in zip(rows.tolist(), left.tolist(), right.tolist(), strict=True):
        k, a = divmod(p+q, UNIT)
        if 0 <= k < N-1:
            i = y*N+k
            cap = 512*(q-p+DELTA)-(UNIT-a)*int(signed_plane[i])-a*int(signed_plane[i+1])
            yield ("chord", y, p, q), (i, UNIT-a, i+1, a, cap)


def soft_edges(x, y):
    """All signed outward/inward edges. Supplied only for the E024 diagnostic."""
    for i in range(N*N):
        r, c = divmod(i, N)
        for off, value, axis in ((1, c, x), (N, r, y)):
            if value < N-1:
                for j, k, weight in ((i, i+off, 16 if value >= axis else 56),
                                     (i+off, i, 56 if value >= axis else 16)):
                    yield ("edge", j, k), (j, -UNIT, k, UNIT, UNIT*weight)


def propose(goal, cap, pool):
    import warnings
    from scipy.optimize import linprog, OptimizeWarning
    from scipy.sparse import csr_matrix

    table = np.asarray(list(pool.values()), dtype=np.int64)
    ij = table[:, [0, 2]].ravel()
    mat = csr_matrix((table[:, [1, 3]].ravel()/UNIT, ij, 2*np.arange(len(pool)+1)),
                     shape=(len(pool), len(goal)))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*")
        sol = linprog(-goal, A_ub=mat, b_ub=table[:, 4]/UNIT, bounds=np.column_stack((cap*0, cap)),
                      method="highs", options={"threads": 1})
    need(sol.success, "optional multiplier search failed")
    return [[*key, round(-w*DEN)] for key, w in zip(pool, sol.ineqlin.marginals, strict=True)
            if round(-w*DEN) > 0]


def upper(goal, cap, pool, proof):
    """Any nonnegative weights are safe. Charge all uncovered coefficients at unary caps."""
    need(len(goal) == len(cap) and min(cap) >= 0, "unary domain")
    need(goal.dtype.kind in "iu" and cap.dtype.kind in "iu", "integer ticks")
    due = [int(c)*UNIT*DEN for c in goal]
    cost = 0
    for *tag, n in proof:
        need(type(n) is int and n > 0 and tuple(tag) in pool, "invalid multiplier")
        i, a, j, b, d = pool[tuple(tag)]
        cost += n*int(d)
        due[i] -= n*int(a)
        due[j] -= n*int(b)
    cost += sum(max(0, v)*int(c) for v, c in zip(due, cap, strict=True))
    return F(cost, UNIT*DEN)


def diagnostic(search=False):
    # All correspondence cuts are frozen before touching the downstream S model.
    name, _, codes, _, _, _ = next(w for w in disclosed() if w[0] == "0341")
    lo, hi = bounds(codes)
    seed = scan_caps(lo, hi, effective=True, full=False)
    other = scan_caps(lo, hi, effective=False, full=False)
    pair = [transfer(lo[::s], hi[::s], seed[i]) for i, s in enumerate((1, -1))]
    physical = assemble(seed, other, pair, piecewise=True).height
    sys.path.insert(0, str(HERE.parent/"R074"))
    from model import infer, C, DISK, close
    from witness import shape

    # Reconstruct the public input plane. No true residual or shift is used to select a bound.
    from paired_relief import generate
    master = bytes.fromhex(json.loads((E/"reveal.json").read_bytes())["seed_hex"])
    scene = generate(master, 28)[3]
    need(scene["codes"] == codes, name)
    z, domains, actions, rho, (_, left, right, _) = infer(codes, scene["initial_m"])
    b = domains[-1]
    need(b.sign == 1, "0341 signs")
    with (HERE.parent/"R090"/"branches.csv").open(encoding="utf8", newline="") as stream:
        old = {(int(r["x"]), int(r["y"])): r for r in csv.DictReader(stream)}
    need(set(old) == {C[k] for k in b.k} and len(b.k) == len(old), "S centers")
    point = np.minimum(b.c, ceildiv(physical[0].ravel(), STEP)-z)
    filled = close(point, b.k, False)
    need((b.a <= filled) & (filled <= b.c), "node tightening")
    # Exact maximum if only the new node bounds are retained on the original height lattice.
    # The maximizing vector itself must satisfy S (which convexifies the earlier holes).
    integer = close(np.minimum(b.c//4*4, physical[0].ravel()//(4*STEP)*4-z), b.k, False)
    records = {} if search else json.loads((HERE/"multipliers.json").read_bytes())
    out = []
    for j, k in enumerate(b.k):
        x, y = C[k]
        key = f"{x},{y}"
        target = np.zeros(N*N, np.int64)
        target[DISK[k]] = 1
        n, cap, reduced = [int(target@v) for v in (actions[-1], b.c[j], filled[j])]
        need(n == int(old[x, y]["action_256"]) and cap == int(old[x, y]["cap_S"]), "prior ratios")
        for f in (filled[j], integer[j]):
            shape(f, k)
            i = domains[2].index(1, k)
            need((domains[2].a[i] <= f) & (f <= domains[2].c[i]), "hole hull")
            need(physical[1].ravel()+(z+f)*STEP >= 0, "lower physical bound")
            ds = [d for d in range(-32, 33, 2) if np.all((left <= f-d) & (f-d <= right))]
            need(bool(ds), "common S offset")
        need((integer[j] % 4 == 0) & ((integer[j]+z)*STEP <= physical[0].ravel()), "height lattice")
        forms = dict(soft_edges(x, y))
        forms.update(chords(pair[0], z))
        if search:
            records[key] = propose(target, filled[j], forms)
        weights = records[key]
        limit = min(F(reduced), upper(target, filled[j], forms, weights))
        need(n <= limit <= cap, "invalid certified sum")
        out.append(dict(x=x, y=y, fixed_action=n, S_upper=cap, point_upper=reduced,
                        grid_point_exact=int(target@integer[j]), grid_d_256=ds[-1],
                        joint_upper=str(limit), joint_ratio=str(n/limit),
                        chords=sum(w[0] == "chord" for w in weights), terms=len(weights)))
    need(min(F(r["fixed_action"], r["S_upper"]) for r in out) == rho[-1], "old certificate")
    need(min(F(r["fixed_action"], r["grid_point_exact"]) for r in out) < F(1, 4) <=
         min(F(r["joint_ratio"]) for r in out), "ablation")
    return records, out


if __name__ == "__main__":
    need(sys.argv[1:] in ([], ["--search"]), "arguments")
    search = bool(sys.argv[1:])
    records, summary = diagnostic(search)
    for key, data in (("multipliers", records), ("disk", summary)):
        path = HERE/(key+".json")
        raw = (json.dumps(data, sort_keys=True, separators=(",", ":"))+"\n").encode()
        if search:
            if not path.exists():
                with path.open("xb") as f:
                    f.write(raw)
            elif path.read_bytes() != raw:
                print("Alternative search result. Archived proof unchanged.")
        else:
            need(path.read_bytes() == raw, key+" changed")
    for r in summary:
        print(r)
