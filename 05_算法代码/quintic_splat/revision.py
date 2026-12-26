"""Separate post hoc development check. Does not modify the original results."""
from inputs import np, qs, cam, HERE, ERRORS
import itertools
import time

import reserved
import certify
import study

NAME = "reserve5"


def trial(m, P, dP, q, h, c):
    if m != NAME:
        raise KeyError(m)
    k = reserved.fit(P, dP, q, h)
    return k.apply(c), k.diagnostics, k


def fd():
    rows = []
    for v, h in itertools.product(range(3), cam.STEPS):
        model = cam.Camera(1, 2, v)
        x = cam.lattice(h)
        c = cam.material(x)[0]
        q = model.project(h*np.array(cam.PHASE[2]))[0]
        dt = 1.e-5*h
        row = dict(v=v, h=h)
        try:
            y, a, b = [trial(NAME, *model.project(x, t)[:2], q, h, c)[0] for t in (0., -dt, dt)]
            row.update(analytic=y[1], fd=(b[0]-a[0])/(2*dt),
                       absolute=abs(y[1]-(b[0]-a[0])/(2*dt)))
        except ERRORS as exc:
            row.update(failure=str(exc))
        rows.append(row)
    return rows


def run():
    start = time.monotonic()
    checks = fd()
    proof = certify.run()
    ledger = study.Ledger()
    grid = study.sweep((NAME,), range(1, 6), ledger, solver=trial)
    grid["rates"] = study.rates(grid["table"], (NAME,))
    sha = {n: study.digest(HERE/n) for n in
           ("quintic.py", "inputs.py", "study.py", "grid.json", "reserved.py", "certify.py", "revision.py")}
    print(grid["rates"], "elapsed", time.monotonic()-start)
    return dict(scope="QS01b exploratory only", fraction=reserved.EPS,
                tests=checks, evidence=proof, grid=grid, sha256_lf=sha,
                failures=ledger.records, node_rejections=ledger.summary())


if __name__ == "__main__":
    study.write("revision.json", run())
