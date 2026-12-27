"""Search for an ambiguity witness and require a separate integer proof on every row."""
from hashlib import sha256
import json
import sys
import warnings

import numpy as np
import scipy
from scipy.sparse import csr_matrix, vstack
from scipy.optimize import OptimizeWarning, linprog
from field import G, H, R, N, S, U, MASS, HERE, digest_atoms, verify_row, need


def sample(row):
    """Search only: partition the world line between all projected cell edges."""
    step = H/U
    y = row*step
    b = np.array([a.a/S for a in G.b])
    edges = step*(np.arange(-R-6, R+8)-.5)
    x = np.tile(edges, (3, 1))
    for _ in range(12):
        x = edges+2*b[:, None]*np.exp(-(x*x+y*y)/2048)
    x = np.sort(x.ravel())
    points = np.rint(U*(x[:-1]+x[1:])[np.diff(x) > .006]/2).astype(np.int64)
    x = points/U
    z = 2*np.exp(-(x*x+y*y)/2048)
    col = np.floor((x-b[:, None]*z)/step+.5).astype(int)
    p = np.stack([-x*z/1024, -y*z/1024])
    def factor(field):
        return 1-np.array([[u.a/S, v.a/S] for u, v in field]) @ p
    response = factor(G.projectors)*factor(G.incidence)/factor(G.scattering)
    mats = []
    for j in range(3):
        keep = np.flatnonzero(np.abs(col[j]) <= R)
        mats.append(csr_matrix((response[j, keep], (col[j, keep]+R, keep)), shape=(N, len(x))))
    return points, mats


def propose(row):
    points, mats = sample(row)
    C = vstack([a-1.0404*b for j, a in enumerate(mats) for k, b in enumerate(mats) if j != k]
               + [-mats[2]])
    rhs = np.r_[np.zeros(6*N), -np.ones(N)]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected", category=OptimizeWarning)
        res = linprog(np.ones(len(points)), A_ub=C, b_ub=rhs, method="highs",
                      options={"threads": 1})
    need(res.success, ("solver returned no candidate", row))
    weights = np.rint(res.x*MASS).astype(np.int64)
    return [[int(x), int(w)] for x, w in zip(points, weights) if w > 0]


def run():
    stats = []
    stream = sha256()
    for row in range(-R, R+1):
        atoms = propose(row)
        item = verify_row(row, atoms)
        stats.append(item)
        stream.update((str(row)+" "+digest_atoms(atoms)+"\n").encode("ascii"))
        if row == 0:
            central = atoms
        if row % 50 == 0:
            print(item, flush=True)
    result = dict(views=3, step_m=".30", start=-R, end=R, central=stats[R],
                  numpy=np.__version__, scipy=scipy.__version__, packets=sum(s["atoms"] for s in stats),
                  center_sha=digest_atoms(central), stream_sha=stream.hexdigest(),
                  worst=max(stats, key=lambda a:a["spread_ppb"]),
                  dimmest=min(stats, key=lambda a:a["floor_ppm"]),
                  closest=min(stats, key=lambda a:a["min_edge_um"]))
    return result, central


if __name__ == "__main__":
    result, central = run()
    print(json.dumps(result, indent=2))
    if sys.argv[1:] == ["--create"]:
        for file, obj, indent in [("row0.json", central, None), ("field.json", result, 2)]:
            with (HERE/file).open("x", encoding="ascii", newline="\n") as f:
                json.dump(obj, f, indent=indent, sort_keys=True, allow_nan=False)
                f.write("\n")
    elif sys.argv[1:] in ([], ["--alternative"]):
        saved = json.loads((HERE/"field.json").read_bytes())
        same = {k:v for k,v in saved.items() if k not in ("numpy", "scipy")} == {
                k:v for k,v in result.items() if k not in ("numpy", "scipy")}
        print("All rows certified. Same witness and bounds:", same)
        if sys.argv[1:] != ["--alternative"]:
            need(same, "different candidate; use --alternative for a new proof only")
    else:
        raise SystemExit("use --create once, --alternative, or no arguments for exact replay")
