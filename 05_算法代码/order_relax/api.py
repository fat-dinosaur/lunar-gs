"""Query a frozen candidate pair. Integer and Fraction input only, no file or truth dependency."""
from fractions import Fraction as F
from model import dot, require, physical_check, total, View, Instance
from check import verify
from capacity import strengthened


def pixel_view(s, shift, edges, means):
    def exact(x):
        require(type(x) in (int, F), "pass a rational number")
        return F(x)
    y = tuple(map(exact, edges))
    require(len(y) == len(means)+1 and len(y) >= 2, "check edge sequence")
    return View(exact(s), tuple(map(exact, shift)), y, tuple(
        (exact(a)*(y[j+1]-y[j]), exact(b)*(y[j+1]-y[j])) for j, (a, b) in enumerate(means)))


def problem(views, slope_limit, anchor_bound, queries):
    """queries is a list of tuples (x, nonnegative weight, initial, replacement)."""
    require(bool(queries) and bool(views), "empty problem")
    require(all(type(x) in (int, F) for q in queries for x in q)
            and type(slope_limit) in (int, F) and type(anchor_bound) in (int, F), "rational inputs")
    require(all(w >= 0 for _, w, _, _ in queries), "negative weight")
    for v in views:
        require(len(v.shift) == 2 and all(type(x) in (int, F) for x in
                (v.slope, *v.shift, *v.edges, *(val for p in v.mass for val in p))), "use exact views")
    inst = Instance("custom", tuple(views), F(slope_limit), F(anchor_bound),
                    tuple(F(q[0]) for q in queries))
    return inst


class Functional:
    """Delegates only geometry to Model. Candidates enter the objective and constant."""
    def __init__(self, m, queries):
        self.m = m
        self.linear = m.objective([(F(x), 2*F(w)*(F(b)-a)) for x, w, a, b in queries])
        self.offset = total(F(w)*(F(a)**2-F(b)**2) for x, w, a, b in queries)

    def __getattr__(self, name):
        return getattr(self.m, name)

    def objective(self):
        return self.linear


def conclusion(func, checked):
    if checked["status"] == "empty":
        return {"feasibility": "empty", "action": "check_model"}
    lo, hi = (v+func.offset for v in checked["bounds"]["risk"])
    ans = {"risk_outer": (lo, hi), "feasibility": checked["status"], "action": "unresolved"}
    if checked["status"] == "nonempty":
        a, b = (v+func.offset for v in checked["inner"])
        ans["attained"] = (a, b)
        if lo > 0:
            ans["action"] = "strict"
        elif lo >= 0:
            ans["action"] = "nonworse"
        elif hi < 0:
            ans["action"] = "worse"
        elif a < 0 < b:
            ans["action"] = "reversible"
        else:
            ans["action"] = "undecided"
    return ans


def replay(inst, queries, certificate):
    """Check without numpy, scipy or the solver. The caller supplies the same inputs."""
    first = strengthened(inst)
    v = verify(first, certificate["anchor"])
    if v["status"] == "empty":
        return {"feasibility": "empty", "action": "check_model"}
    m = Functional(strengthened(inst, v["bounds"]["anchor"]), queries)
    return conclusion(m, verify(m, certificate["objective"]))


def certify(inst, queries, nodes=15, known=()):
    """nodes is per objective direction. Set 0 for roots alone. No inferred truth required."""
    from solver import Search
    require(type(nodes) is int and 0 <= nodes < 500, "budget")
    anchor = strengthened(inst)
    initial = Search(anchor)
    cert = dict(anchor=dict(proof={"anchor": [initial.root(s, False)[0] for s in (1, -1)]}, witnesses=[]))
    checked = verify(anchor, cert["anchor"])
    if checked["status"] != "empty":
        m = Functional(strengthened(inst, checked["bounds"]["anchor"]), queries)
        search = Search(m)
        for p in known:
            physical_check(m, p)
            search.points[dot(m.objective(), p)] = p
        pair = []
        for sign in (1, -1):
            if nodes:
                pair.append(search.branch(sign, nodes))
            else:
                proof, x, _, _ = search.root(sign, False)
                pair.append(proof)
                search.improve_witness(tuple(sign*v for v in m.objective()), x)
        keys = sorted(search.points)
        if len(keys) > 2:
            keys = [keys[0], keys[-1]]
        cert["objective"] = dict(proof={"risk": pair},
                                 witnesses=[list(map(str, search.points[k])) for k in keys])
    return replay(inst, queries, cert), cert
