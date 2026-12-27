"""Small deterministic local information examples, no imagery or ground truth."""
import argparse
import csv
from math import isclose
import os
from pathlib import Path
import sys
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from model import (geometry, describe, vectors, basis, material, reaction, LAWS,
                   tangent, covariance, project, complement, HERE, XY, R, SIGMA)


def context():
    for site in ("primary", "reserve"):
        a, sun = geometry(site)
        same = np.repeat(sun[[0]], 2, axis=0)
        pairs = {"AA_same": (a[:2], same), "A": (a[:2], sun[:2]),
                 "B": (a[2:], sun[2:]), "AB": (a, sun)}
        for name, (v, lights) in pairs.items():
            for law in LAWS:
                for texture in ("flat", "weak", "strong"):
                    for poses in (False, True):
                        for corr in (0., .8):
                            yield dict(site=site, views=name, law=law, material=texture,
                                       offsets=int(poses), corr=corr,
                                       **describe(v, lights, law, material(texture), poses, corr))


def special():
    a = np.array([[.4, 0.], [-.4, 0.]])
    phi, grad = basis()
    for law in LAWS:
        for lighting in ("same", "opposed"):
            lights = vectors(np.zeros_like(a) if lighting == "same" else 2.*a)
            _, c = reaction(a, lights, law)
            beta = c[0, 0]/a[0, 0]
            np.testing.assert_allclose(c, beta*a, atol=1.e-15)
            for direction in (-1., 1.):
                power = direction*beta
                # Positive smooth material with values strictly below 1 on the grid.
                contrast = (-phi[:, 0])**power
                rho = .4*contrast/max(contrast)
                jet = power*grad[:, 0]/phi[:, :1]
                for poses in (False, True):
                    yield dict(law=law, lighting=lighting, power=power,
                               case="cancel" if direction < 0 else "add", offsets=int(poses),
                               **describe(a, lights, law, (rho, jet), poses, 0.))


def worst():
    """Worst scalar tangent over unconstrained spatial jets at identical observed mean."""
    phi, grad = basis()
    for site in ("primary", "reserve"):
        a, sun = geometry(site)
        for name, v in (("A", 2), ("AB", 4)):
            for law in LAWS:
                zero = np.zeros_like(XY)
                rho = .24*np.ones(len(XY))
                (g, s, b), mean = tangent(a[:v], sun[:v], law, rho, zero, False)
                design = np.column_stack([b, a[:v, 0].repeat(len(XY))[:, None]*b,
                                          a[:v, 1].repeat(len(XY))[:, None]*b])
                y, _ = complement(design, s[:, :1])
                # All phi values are nonzero. At each point, the two gradient components
                # may take any values. The direct least-squares fit verifies attainability.
                p = np.linalg.lstsq(design, -s[:, 0], rcond=1.e-11)[0]
                jet = p[len(XY):].reshape(2, -1).T/phi[:, :1]
                blocks, same = tangent(a[:v], sun[:v], law, rho, jet, False)
                geo, shade, _ = project(blocks, covariance(v, 0.))
                np.testing.assert_allclose(mean, same, atol=0., rtol=0.)
                known_min = np.sum((y/SIGMA)**2)
                np.testing.assert_allclose(np.sum((geo[:, 0]+shade[:, 0])**2), known_min,
                                           atol=1.e-18, rtol=1.e-9)
                for gamma in (0., .1, .001, .00001):
                    # A smooth perturbation with these prescribed gradients and unchanged
                    # values exists. Pose derivatives are unconstrained in the tangent.
                    m = (rho, gamma*grad[:, 0])
                    info = describe(a[:v], sun[:v], law, m, True, 0.)
                    yield dict(site=site, views=name, law=law, known_min=known_min,
                               gamma=gamma, free_I00=info["I00"], free_eff=info["pit_eff"])


def table(file, items, record):
    rows = list(items)
    if record:
        with (HERE/file).open("x", encoding="ascii", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    else:
        with (HERE/file).open(encoding="ascii", newline="") as f:
            for i, (a, b) in enumerate(zip(csv.DictReader(f), rows, strict=True)):
                assert list(a) == list(b)
                for k, val in b.items():
                    if isinstance(val, (float, np.floating)):
                        assert isclose(float(a[k]), val, abs_tol=1.e-11, rel_tol=1.e-8), (i, k)
                    else:
                        assert a[k] == str(val), (i, k)
    print(file, len(rows), "recorded" if record else "matched")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = cli.parse_args()
    table("context.csv", context(), args.record)
    table("counter.csv", special(), args.record)
    table("jets.csv", worst(), args.record)
