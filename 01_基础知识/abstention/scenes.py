"""AB01 predeclared synthetic sensor arrangements. Every scalar is exact."""
from fractions import Fraction as Q


def step(b="1/2", third=False):
    views = []
    for s in ([0, 1, Q(3, 2)] if third else [0, 1]):
        u = -Q(s, 2)
        v = dict(s=str(s), edges=[str(u-2), str(u), str(u+2)],
                 mean=[[0, "1/100"], ["99/100", 1]])
        if s:
            v["shift"] = ["-1/20", "1/20"]
        views.append(v)
    return dict(L="1/2", H=1, queries=[dict(x=0, a=0, b=b, w=1)], views=views)


def flat():
    spec = step()
    for v in spec["views"]:
        v["mean"] = [["1/2", "1/2"], ["1/2", "1/2"]]
    return spec


def conflict():
    spec = step()
    spec["views"].append(dict(s=1, edges=["-3/2", "1/2", "5/2"],
                              mean=[[0, 0], [1, 1]]))
    return spec
