"""R130: exact certificate audit (Python standard library only)."""
import csv
from fractions import Fraction as F
from hashlib import sha256
import io
import json
from math import isqrt
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEN = 1 << 30
UNIT = 10**15
LOCK = {"witness.json": "ee31529936373b65a0496529dacbdd54084dfbd9b89bee60560fb2d676ec050a",
        "constraints.json": "79b299a3dc4fe68ac605d58ae26de50aff86a94b590e283772b5110f8e323048"}


def need(cond, desc):
    if not cond:
        raise ValueError(desc)


def source_hash(p):
    raw = p.read_bytes()
    # This one archived text file was checked out as CRLF when locked.
    if p == HERE.parent/"R125"/"geometry.jsonl":
        lf = raw.replace(b"\r\n", b"\n")
        crlf = lf.replace(b"\n", b"\r\n")
        need(raw in (lf, crlf) and b"\r" not in lf, "geometry line endings")
        raw = crlf
    return sha256(raw).hexdigest()


def load(name):
    raw = (HERE/name).read_bytes().replace(b"\r\n", b"\n")
    need(sha256(raw).hexdigest() == LOCK[name], ("locked geometry/witness", name))
    return json.loads(raw)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def unpack(item, n):
    den, nums = item["den"], item["lower"]
    need(type(den) is int and den > 0 and len(nums) == n*(n+1)//2 and
         all(type(y) is int for y in nums), "triangle")
    rows = []
    for i in range(n):
        j = i*(i+1)//2
        rows.append([F(x, den) for x in nums[j:j+i+1]])
    return [[rows[max(i, j)][min(i, j)] for j in range(n)] for i in range(n)]


def positive_pivots(H):
    """An exact Schur complement chain. Reject singular pivots for these data."""
    pivots = []
    while H:
        a = H[0][0]
        need(a > 0, "not positive definite on supplied columns")
        pivots.append(a)
        H = [[v-x*y/a for v, y in zip(row[1:], H[0][1:], strict=True)]
             for row, x in zip(H[1:], H[0][1:], strict=True)]
    return pivots


def coefficients(witness):
    v = witness["nums"]
    need(all(type(t) is int for t in v), "noninteger witness")
    if witness["basis"] == "six":
        need(len(v) == 6 and witness["dual6"] is None, "six")
        return [F(t, DEN) for t in v]
    need(witness["basis"] == "pixels" and len(v) == 4225 and
         all(abs(t) < 2**53 for t in v), "pixels")
    # Pixel column bound to these exact numbers by LOCK and exact.py replay.
    return [F(0)]*6+[F(1)]


def inequalities(matrices, a):
    A, h = [], []
    need(len(a) == 3 and all(len(row) == 5 for row in a), "slopes")
    for m, g in enumerate(matrices):
        for j in range(5):
            A.append(g[j+1])
            h.append(a[m][j]+(g[j+1][0] if m < 2 else 0))
    return A, h


def check_point(matrices, a, L, U, x):
    A, h = inequalities(matrices, a)
    G = matrices[2]
    slack = [dot(row, x)-v for row, v in zip(A, h, strict=True)]
    C = dot(G[0], x)
    R = dot([dot(row, x) for row in G], x)
    need(R >= 0 and C*C <= R*G[0][0] and U > 0 and L >= 0, "Gram identity")
    return dict(slack=slack, C=C, R=R, L=L, B=G[0][0],
                blocked=min(slack) >= 0 and C >= max(R, L),
                strong=min(slack) > 0 and C > R > L,
                upper=R <= U**2, valid_energy=L <= U**2, base_upper=G[0][0] <= U**2)


def six_exclusion(matrices, a, nums):
    # For any six-column feasible y, R-C is at least the last Schur pivot.
    need(len(nums) == 15 and all(type(v) is int and v >= 0 for v in nums), "multiplier")
    lam = [F(v, DEN) for v in nums]
    A, h = inequalities(matrices, a)
    G = [row[:6] for row in matrices[2][:6]]
    v = [-(G[0][i]+dot(lam, [r[i] for r in A]))/2 for i in range(6)]
    H = [row+[vi] for row, vi in zip(G, v, strict=True)]+[v+[dot(h, lam)]]
    return positive_pivots(H)[-1]


def floor(x):
    return (x*UNIT)//1


def ceil_norm(x):
    v = x*UNIT**2
    return isqrt((v.numerator-1)//v.denominator)+1 if v else 0


def old(matrices, a, L, U, v):
    y = [*v]+[F(0)]*(len(matrices[2])-6)
    item = check_point(matrices, a, L, U, y)
    need(min(item["slack"][10:]) > 0 and item["C"] > item["R"] > L, "R125")
    return item


def audit(w, geom, saved, guard, short):
    key = saved["case"]
    need(w["case"] == geom["case"] == key and
         all(geom[v] == saved[v] for v in ("input_sha", "grids_sha")), "case binding")
    x = coefficients(w)
    mats = [unpack(obj, len(x)) for obj in geom["matrices"]]
    need(len(mats) == 3, "three forms")
    ref = saved["gram"]
    need(all(mats[-1][i][j] == F(ref["entries"][i][j], ref["denominator"])
             for i in range(6) for j in range(6)), "published W")
    positive_pivots(mats[-1])
    U = F(geom["A_upper_m"])
    a = json.loads(guard["slopes"], parse_float=lambda t: F(float(t)))
    ad = json.loads(guard["slopes"], parse_float=F)
    L = max(F(0), F(float(guard["energy"])))
    Ld = max(F(0), F(guard["energy"]))
    item = check_point(mats, a, L, U, x)
    decimal = check_point(mats, ad, Ld, F(str(geom["A_upper_m"])), x)
    need(item["strong"] and decimal["strong"], ("strong inequality", key))
    for v in (item, decimal):
        need(v["upper"] and v["valid_energy"] and v["base_upper"], ("upper", key))
    legacy = saved["legacy"]
    old1 = old(mats, a, L, U, [F(v) for v in [legacy[0], *legacy[1]]])
    old2 = None
    if short["numerators"]:
        old2 = old(mats, a, L, U, [F(v, int(short["den"]))
                                   for v in json.loads(short["numerators"])])
    C, R, B = (item[k] for k in ("C", "R", "B"))
    out = dict(case=key, group=saved["group"], family=saved["family"], regime=saved["regime"],
               waves=len(saved["waves"]), basis=w["basis"], blocked=int(item["blocked"]),
               strong=int(item["strong"]), legacy=int(old1["blocked"]),
               short="NA" if old2 is None else int(old2["blocked"]),
               legacy_q0_min=floor(min(old1["slack"][:5])),
               legacy_q1_min=floor(min(old1["slack"][5:10])),
               short_q_min="NA" if old2 is None else floor(min(old2["slack"][:10])),
               R=floor(R), C=floor(C), L=floor(L), B=floor(B), R_L=floor(R-L),
               C_R=floor(C-R), C_L=floor(C-L), delta=floor(C-max(R, L)),
               A_upper_m=geom["A_upper_m"], norm_r_ceil=ceil_norm(R), norm_b_ceil=ceil_norm(B),
               R_le_U2=int(item["upper"]), L_le_U2=int(item["valid_energy"]),
               B_le_U2=int(item["base_upper"]), U2_R=floor(U*U-R), U2_L=floor(U*U-L),
               U2_B=floor(U*U-B), min15=floor(min(item["slack"])),
               decimal_min17=floor(min(*decimal["slack"], C-R, R-Ld)),
               six_gap="NA")
    if w["dual6"] is not None:
        out["six_gap"] = floor(min(six_exclusion(mats, a, w["dual6"]),
                                   six_exclusion(mats, ad, w["dual6"])))
    for i, v in enumerate(item["slack"]):
        out[("q0", "q1", "w")[i//5]+"_"+str(i%5)] = floor(v)
    return out


def keyed(rows):
    vals = list(rows)
    result = {r["case"]: r for r in vals}
    need(len(result) == len(vals) == 26, "26 unique keys")
    return result


def tables():
    wit, geometry = load("witness.json"), load("constraints.json")
    need(wit["den"] == DEN, "coefficient scale")
    for name, sha in geometry["sources"]["sha256"].items():
        p = (ROOT/name).resolve()
        need(p.is_relative_to(ROOT) and "local" not in p.relative_to(ROOT).parts, name)
        need(source_hash(p) == sha, name)
    G = keyed(json.loads(s) for s in
              (HERE.parent/"R125"/"geometry.jsonl").read_text("ascii").splitlines())
    with (HERE.parent/"R124"/"guard.csv").open(encoding="ascii", newline="") as f:
        A = keyed(r for r in csv.DictReader(f) if r["why"] == "gap")
    with (HERE.parent/"R125"/"witness.csv").open(encoding="ascii", newline="") as f:
        S = keyed(csv.DictReader(f))
    W, P = keyed(wit["rows"]), keyed(geometry["rows"])
    need(G.keys() == A.keys() == S.keys() == W.keys() == P.keys(), "case mismatch")
    return [audit(W[k], P[k], G[k], A[k], S[k]) for k in sorted(G)]


def main():
    rows = tables()
    file = io.StringIO()
    out = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    p = HERE/"results.csv"
    if sys.argv[1:] == ["--create"]:
        with p.open("x", encoding="ascii", newline="") as f:
            f.write(file.getvalue())
    else:
        need(not sys.argv[1:] and p.read_text("ascii") == file.getvalue(), "results mismatch")
    for k in ("legacy", "short", "strong", "R_le_U2", "L_le_U2", "B_le_U2"):
        col = [r[k] for r in rows if r[k] != "NA"]
        print(k, sum(col), "/", len(col))
    for k in ("min15", "R_L", "C_R", "U2_R", "U2_L", "U2_B", "decimal_min17"):
        print("min", k, min((r[k], r["case"]) for r in rows), "/1e15")
    print("six-column exclusions", [(r["case"], r["six_gap"]) for r in rows
                                     if r["six_gap"] != "NA"])


if __name__ == "__main__":
    main()
