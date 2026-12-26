"""Rational proof check on published decimal coefficients, not an interval bound on the generator."""
from fractions import Fraction as F
from pathlib import Path
import csv
import json
from collections import Counter
HERE=Path(__file__).resolve().parent


def parse(s):
    return json.loads(s,parse_float=F,parse_int=F)


def dot(x,y):
    return sum(i*j for i,j in zip(x,y,strict=True))


def mul(g,x):
    return [dot(row,x) for row in g]


def psd(g):
    assert g==[list(v) for v in zip(*g)]
    while g:
        a=g[0][0]
        assert a>=0
        v=g[0][1:]
        if not a:
            assert not any(v)
        g=[[g[i+1][j+1]-(x*y/a if a else 0) for j,y in enumerate(v)] for i,x in enumerate(v)]


def bounds(m,row):
    t=row["target"]
    rho=F(1,100) if t in ("pct","joint") else 0
    mm=F(1,1000) if t in ("mm","joint") else 0
    w=parse(row["primal"])
    lam=parse(row["dual"])
    assert len(w)==5 and min(w)>=0 and sum(w)<=1 and len(lam)==4 and min(lam)>=0 and sum(lam)>0
    A=m["A"]
    v=m["C"][2]
    y=dot(v,w)
    f=[y-A*mm,2*m["h"]-y-A*mm]
    grad=[v,[-x for x in v]]
    for c,g,b in zip(m["C"][:2],m["G"],m["loss"],strict=True):
        z=mul(g,w)
        f.append(2*dot(c,w)-dot(w,z)-rho*b)
        grad.append([2*(p-q) for p,q in zip(c,z)])
    if row["status"]=="yes":
        assert min(f)>0
    elif row["status"]=="no":
        vals=lam[2:]+lam[:2]
        den=[A*A,A*A,*m["loss"]]
        v=[a/b for a,b in zip(vals,den)]
        g=[dot(v,col) for col in zip(*grad)]
        u=(dot(v,f)-dot(g,w)+max(0,max(g)))/sum(lam)
        assert u<0 and abs(float(u)-float(row["upper"]))<1.e-12
    else:
        raise AssertionError("unresolved")


def main():
    data={x["case"]:x for x in map(parse,(HERE/"moments.jsonl").read_text("ascii").splitlines())}
    stopped={k:x for k,x in data.items() if not x["action"]}
    assert len(data)==384 and len(stopped)==342
    columns=Counter()
    for m in stopped.values():
        assert min(m["A"],m["h"],*m["loss"])>0
        good=[i for i,col in enumerate(zip(*m["C"])) if min(col)>0]
        assert good
        columns.update(good)
        for matrix in m["G"]:
            psd(matrix)
    print("exact Gram PSD checks",2*len(stopped),"positive single columns",columns)
    left={(key,t) for key in stopped for t in ("pct","mm","joint")}
    count=Counter()
    with (HERE/"finite.csv").open(encoding="ascii",newline="") as f:
        for row in csv.DictReader(f):
            k,t=row["case"],row["target"]
            left.remove((k,t))
            bounds(stopped[k],row)
            count[t,row["status"]]+=1
    assert not left
    print("rational check of all finite-target witnesses",count)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("checks disabled")
    main()
