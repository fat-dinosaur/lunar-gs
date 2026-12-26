"""Numerical diagnostics, logically separate from the rational separators."""
import numpy as np

from spectrum import fit, reserve5, Rejected
from decimal_check import Camera, lattice


def score(p, dp, q, h, **kw):
    for name, solver in (("entropy5", fit), ("reserve5", reserve5)):
        print(name, end=" ")
        try:
            with np.errstate(**kw):
                out = solver(p, dp, q, h)
        except Rejected as e:
            print("rejected", str(e))
            continue
        d = out.diagnostics
        print("ok", d["active"], d.get("rounded_v", 0), *[f"{a:.9g}" for a in
              (min(out.w), d["residual"], d["tangent"], d["condition"], d["sensitivity"])])


def main():
    print("active rounded_v w_min residual tangent condition sensitivity")
    for n in (1, 2, 4, 8, 16, 24, 28, 32, 40, 64):
        h = .5
        g = h * np.stack(np.meshgrid(np.arange(-6*n-3,6*n+4), np.arange(-10,11)),axis=-1)
        p = g * [1./n, 1.]
        dp = np.broadcast_to([-.8, 0.], p.shape)
        print("N", n)
        score(p, dp, np.zeros(2), h)
    h = .5
    g = lattice(h)
    mat = np.array([[509/256, 0.],[1/8, 3/2]])
    p = g @ mat.T
    q = h*np.array([(509/256)*2.**-120,3/8])
    print("shear")
    score(p, np.broadcast_to([-.8, 0.], p.shape), q, h)
    p, dp = Camera(1,2,0).project(g)[:2]
    for under in ("ignore", "raise"):
        print("curved np under", under)
        score(p, dp, np.zeros(2), h, under=under)


if __name__ == "__main__":
    main()
