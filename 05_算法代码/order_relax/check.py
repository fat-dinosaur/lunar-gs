"""Replay exact linear certificates with the Python standard library alone."""
from fractions import Fraction as F
from pathlib import Path
import base64
import json
import zlib

from model import Model, dot, physical_check, require, total
from scenes import suite

HERE = Path(__file__).resolve().parent


def dual(rows, box, objective, pairs):
    # For Ax<=b and y<=0, y*b + inf_box (c-A^T*y)*x <= c*x.
    residual = list(objective)
    value = F()
    for idx, text in pairs:
        y = F(text)
        require(0 <= idx < len(rows) and y <= 0, "dual index or sign")
        coeff, b = rows[idx]
        value += y*b
        for i, v in coeff.items():
            residual[i] -= y*v
    return value+total(r*(a if r >= 0 else b) for r, (a, b) in zip(residual, box, strict=True))


def leaf(m, obj, node, splits=(), order=None):
    rows = m.rows(splits, node.get("cuts", ()), order)
    if node.get("empty"):
        require(dual(rows, m.bounds, [F()]*len(obj), node["dual"]) > 0, "empty without contradiction")
        return None
    return dual(rows, m.bounds, obj, node["dual"])


def union(bounds):
    return min((v for v in bounds if v is not None), default=None)


def tree(m, obj, node, splits=()):
    parent = leaf(m, obj, node, splits)
    if "fork" not in node:
        return parent
    i, j = node["fork"]
    require(parent is not None and 0 <= i < j < m.n, "bad split")
    sub = union([tree(m, obj, node["plus"], splits+((i, j),)),
                 tree(m, obj, node["minus"], splits+((j, i),))])
    return max(parent, sub) if sub is not None else None


def replay(m, obj, proof):
    if "orders" in proof:
        return union([leaf(m, obj, p, order=order)
                      for order, p in zip(m.orders(), proof["orders"], strict=True)])
    return tree(m, obj, proof)


def verify(m, cert):
    obj = m.objective()
    bounds = {}
    for kind, pair in cert["proof"].items():
        lo, hi = (replay(m, tuple(sign*x for x in obj), p) for sign, p in zip((1, -1), pair, strict=True))
        bounds[kind] = (lo, None if hi is None else -hi)
    lower = max((v[0] for v in bounds.values() if v[0] is not None), default=None)
    upper = min((v[1] for v in bounds.values() if v[1] is not None), default=None)
    empty = any(None in x or x[0] > x[1] for x in bounds.values())
    empty |= lower is not None and upper is not None and lower > upper
    attained = []
    sizes = []
    for raw in cert["witnesses"]:
        point = tuple(map(F, raw))
        sizes.append(physical_check(m, point))
        h = dot(obj, point)
        require(not empty and lower <= h <= upper, "witness excluded")
        attained.append(h)
    status = "empty" if empty else ("nonempty" if attained else "unresolved")
    inner = (min(attained), max(attained)) if attained else (None, None)
    return dict(status=status, bounds=bounds, inner=inner, segments=sizes)


def interval(pair):
    return [None if v is None else str(v) for v in pair]


def summary(v):
    return dict(status=v["status"], outer={k: interval(p) for k, p in v["bounds"].items()},
                attained=interval(v["inner"]), segments=v["segments"])


def classify(v, a, b, method="branch"):
    if v["status"] != "nonempty":
        return v["status"]
    def risk(h):
        return (b-a)*(2*h-a-b)
    low, high = sorted(map(risk, v["bounds"][method]))
    left, right = sorted(map(risk, v["inner"]))
    if low > 0:
        return "strict"
    if low >= 0:
        return "tie_possible" if left == 0 else "nonworse"
    if high < 0:
        return "worse"
    if left < 0 < right:
        return "reversible"
    return "undecided"


def pack(cert):
    raw = json.dumps(cert, separators=(",", ":"), sort_keys=True).encode()
    return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")


def unpack(blob):
    return json.loads(zlib.decompress(base64.b64decode(blob)))


def main():
    data = json.loads((HERE/"proofs.json").read_bytes())
    reference = json.loads((HERE/"bounds.json").read_bytes())
    names = []
    for case, _ in suite():
        v = verify(Model(case), unpack(data[case.name]))
        require(summary(v) == reference[case.name], "changed result "+case.name)
        names.append(case.name)
        print(case.name, v["status"], interval(v["bounds"]["branch"]), interval(v["inner"]))
    require(set(names) == set(data) == set(reference), "missing case")


if __name__ == "__main__":
    main()
