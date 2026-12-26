"""An additional exact 2x3 toy. No floating point or simulation."""
from fractions import Fraction as F
from itertools import permutations
from math import factorial
from pathlib import Path
import json
import sys


def trans(m):
    return list(map(list,zip(*m,strict=True)))


def dot(u,v):
    return sum((a*b for a,b in zip(u,v,strict=True)),F(0))


def mv(m,x):
    return [dot(r,x) for r in m]


def mul(m,n):
    return trans([mv(m,col) for col in trans(n)])


def scale(s,m):
    return [[s*x for x in row] for row in m]


def add(m,n):
    return [[x+y for x,y in zip(a,b,strict=True)] for a,b in zip(m,n,strict=True)]


def det(m):
    result=F(0)
    for p in permutations(range(len(m))):
        sign=(-1)**sum(v>u for i,v in enumerate(p) for u in p[i+1:])
        term=F(sign)
        for i,j in enumerate(p):
            term*=m[i][j]
        result+=term
    return result


def verify():
    # Before data: fixed rate 1, L=I/2, H=P,-P,SP, both signs, 2 metrics, delta=.05.
    points=[(x,y) for y in (-1,1) for x in (-1,0,1)]
    columns=[[1]*6,*trans(points)]
    I=[[int(i==j) for j in range(6)] for i in range(6)]
    P=I
    for col in columns:
        P=add(P,scale(-1/dot(col,col),[[x*y for y in col] for x in col]))
    assert mul(P,P)==P and all(not any(mv(P,col)) for col in columns)
    W=[[int(abs(x-a)*2+abs(y-b)==2) for x,y in points] for a,b in points]
    lap=[[int(i==j)*sum(r)-r[j] for j in range(6)] for i,r in enumerate(W)]
    Q=[scale(F(1,6),P),scale(F(1,28),mul(P,mul(lap,P)))]
    H=[P,scale(-1,P),P[1:]+P[:1]]
    taylor=sum(F(6**n,factorial(n)) for n in range(9))
    determinants=[]
    for q in Q:
        for h in H:
            K=scale(F(1,4),mul(q,h))
            for sign in (+1,-1):
                v=abs(det(add(I,scale(-sign,K))))
                assert v*taylor>240
                determinants.append(v)
    # At U+ = U- = 6 + ||g||^2/2 the likelihood ratio exceeds 240.
    # Thus every data vector has a rational, outward certificate.
    sample=[12,-24,12,-8,16,-8]
    y=[z+4+2*a-b for z,(a,b) in zip(sample,points,strict=True)]
    d=mv(P,y)
    assert d==sample
    result=[]
    for q in Q:
        qd=mv(q,d)
        r2=dot(qd,qd)/4
        U=6+r2/2
        cert=2*(dot(d,qd)-U)-dot(d,qd)   # b=(I-P)y, step=1
        assert cert>0 and U**2<20*r2
        result.append(dict(squared_norm=str(r2),radius=str(U),lower_gain=str(cert)))
    return dict(det_min=str(min(determinants)),e6_lower=str(taylor),
                minimum_test_value_lower=str(min(determinants)*taylor),
                comparisons=len(determinants),metrics=result)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    raw=(json.dumps(verify(),indent=2)+"\n").encode("ascii")
    path=Path(__file__).resolve().with_name("exact.json")
    if sys.argv[1:]==["--check"]:
        assert path.read_bytes()==raw
    elif len(sys.argv)==1:
        with path.open("xb") as file:
            file.write(raw)
    else:
        raise ValueError("unexpected option")
    print(raw.decode(),end="")
