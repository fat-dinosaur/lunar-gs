"""Enclose pre-box radiance differences on the whole strip with directed binary64 arithmetic."""
import os
from pathlib import Path
import sys
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fractions import Fraction
from time import perf_counter
import csv
import numpy as np
import psutil
from forward import SUN, VIEW, THETA
from study import csv_text, need


def down(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


class Box:
    def __init__(self, left, right=None):
        self.l = left
        self.h = left if right is None else right

    def __add__(self, y):
        b = y if isinstance(y, Box) else Box(y)
        return Box(down(self.l+b.l), up(self.h+b.h))

    __radd__ = __add__

    def __neg__(self):
        return Box(-self.h, -self.l)

    def __sub__(self, y):
        return self + (-y)

    def __mul__(self, y):
        if not isinstance(y, Box):
            if y >= 0:
                return Box(down(self.l*y), up(self.h*y))
            return -self*(-y)
        a, b, c, d = self.l*y.l, self.l*y.h, self.h*y.l, self.h*y.h
        return Box(down(np.minimum(np.minimum(a,b), np.minimum(c,d))),
                   up(np.maximum(np.maximum(a,b), np.maximum(c,d))))

    __rmul__ = __mul__

    def div(self, y):
        b = y if isinstance(y, Box) else Box(y)
        need(np.all(b.l > 0), "denominator")
        return self*Box(down(1./b.h), up(1./b.l))

    def absolute(self):
        return np.maximum(abs(self.l), abs(self.h))


def dec(x):
    return Box(down(x), up(x))


PI = dec(np.pi)


def sine(turns, offset=0):
    # sin(pi*turns + offset), with exact parity reduction and an explicit remainder.
    a = np.rint(turns.l+offset/np.pi)
    sign = Box(np.where(a % 2 == 0, 1., -1.))
    u = (turns-Box(a))*PI + dec(offset)
    need(np.max(u.absolute()) < 1.6, "sine domain")
    sq = u*u
    v = Box(1.)
    for j in range(11, 0, -1):
        v = Box(1.) - (sq*v).div(2*j*(2*j+1))
    return u*v*sign + Box(-1.e-18, 1.e-18)


def log1(x):
    need(np.max(x.absolute()) < .05, "log domain")
    v = Box(0.)
    for j in range(12, 0, -1):
        v = x*(Box(1.).div(j)-v)
    return v + Box(-1.e-15, 1.e-15)


def at_ray(q, wave, angle, j):
    t = VIEW[j,0]/VIEW[j,2]
    x = q.copy()
    for _ in range(5):
        u = np.pi*(x*(2/wave)+angle/180)
        x -= (x-q-t*.0075*wave*np.cos(u))/(1+t*.015*np.pi*np.sin(u))
    turns = Box(x)*(2./wave) + dec(angle/180)
    z = sine(turns+.5)*dec(.0075)*wave
    g = sine(turns)*PI*dec(-.015)
    se, su = dec(SUN[j,0]), dec(SUN[j,2])
    ve, vu = dec(VIEW[j,0]), dec(VIEW[j,2])
    residual = Box(x)-Box(q)-z*ve.div(vu)
    need(np.max(residual.absolute()) < 1e-10, "untrusted inversion")
    a = log1(-g*se.div(su))
    return x, (a-log1(g*g)*.5, a-log1(-g*(se+ve).div(su+vu)))


def logarithm(x, theta):
    if theta is None:
        return Box(0.)
    u = Box(x)*.25 + dec(theta/180)
    return sine(u)*dec(.1) + sine(u*2, -.6)*dec(.035)


def enclose():
    q = np.arange(-9024, 9025)/1024
    values = []
    for wave in (16,32):
        for phi in (0,45,90,180,225,270):
            x1, r1 = at_ray(q, wave, phi, 0)
            x2, r2 = at_ray(q, wave, phi, 1)
            mats = {theta:logarithm(x1, theta)-logarithm(x2, theta) for theta in (None, *THETA)}
            for law, name in enumerate(("Lambert","LS")):
                for theta, term in mats.items():
                    group = "uniform" if theta is None else "texture"
                    f = term + (r1[law]-r2[law]) + Box(-1.e-9, 1.e-9)
                    trial = .25*(min(f.l+f.h)+max(f.l+f.h))
                    # Only the candidate is rounded. Re-evaluate with an enclosing decimal.
                    trial = float(format(trial, ".10g"))
                    row = dict(key=f"{group}_{wave}_{phi}_{name}_{theta}", constant=trial)
                    for field, b in (("raw", 0.), ("centered", trial)):
                        z = f-dec(b)
                        low = max(float(max(z.l)), -float(min(z.h)))
                        high = float(up(max(z.absolute())+up(.32/2048)))
                        row[field+"_lower"] = float(np.floor(down(low*1e8))/1e8)
                        row[field+"_upper"] = float(np.ceil(up(high*1e8))/1e8)
                        row[field+"_inside"] = high < down(.03)
                        row[field+"_outside"] = low > up(.03)
                    values.append(row)
    return values


if __name__ == "__main__":
    need(sys.argv[1:] in ([], ["--record"]), "bound.py [--record]")
    def atan(n):
        a = [Fraction((-1)**j,(2*j+1)*n**(2*j+1)) for j in range(18)]
        return sum(a), sum(a[:-1])
    l, h = atan(5)
    m, n = atan(239)
    need(Fraction(float(PI.l)) < 16*l-4*n < 16*h-4*m < Fraction(float(PI.h)), "Machin")
    t = perf_counter()
    rows = enclose()
    with (HERE/"surrogate.csv").open(encoding="ascii", newline="") as fp:
        for r, s in zip(rows, csv.DictReader(fp), strict=True):
            need(r["key"] == s["key"] and str(r["raw_inside"]) == s["within"] and
                 str(r["raw_outside"]) == s["exceeds"], "independent raw cross-check")
    for f in ("raw","centered"):
        print(f, sum(r[f+"_inside"] for r in rows), sum(r[f+"_outside"] for r in rows),
              "max upper", max(r[f+"_upper"] for r in rows))
    print("s", perf_counter()-t, "MiB", psutil.Process().memory_info().peak_wset/2**20)
    path = HERE/"bounds.csv"
    if sys.argv[1:]:
        with path.open("x",encoding="ascii",newline="\n") as op:
            op.write(csv_text(rows))
    else:
        need(csv_text(rows) == path.read_text("ascii"), "enclosures")
