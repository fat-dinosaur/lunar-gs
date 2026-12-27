"""Produce or check all R177 tables, from the direction metadata and analytic functions."""
import argparse
import csv
from io import StringIO
from math import isclose

import model as m
import numpy as np

import certify
from winner import winner


def lighting(n):
    a, B, sun, view = m.cameras()[0]
    assert .43 < sun[0] < .44 and .55 < sun[2] < .56
    changed = sun.copy()
    changed[0] *= -1
    xi, wt = np.polynomial.legendre.leggauss(n)
    offsets = np.stack(np.meshgrid(xi, xi), axis=-1).reshape(-1, 2)@B.T/2
    rows = []
    for sign in (1, -1, 0):
        y = []
        for e in (-20, 20):
            q = np.array([e, 0.])+offsets
            z = np.zeros(len(q))
            for _ in range(12):
                x = q+z[:, None]*a
                z = sign*m.height(*x.T)
            assert np.max(abs(z-sign*m.height(*(q+z[:, None]*a).T))) < 1.e-14
            p = -x*z[:, None]/1024
            y.append([[np.dot(signal, np.outer(wt, wt).ravel())/4
                       for signal in m.radiance(*x.T, *p.T, s, view)[:2]]
                      for s in (sun, changed)])
        logs = np.log(np.asarray(y))
        diff = logs[:, 1]-logs[:, 0]
        for mode, val in zip(m.MODES[:2], diff[1]-diff[0]):
            if sign:
                assert sign*val < -.04
            else:
                assert abs(val) < 1.e-13
            rows.append(dict(mode=mode, amplitude_m=sign*2, log_contrast=val))
    return rows


def scans():
    first, panel, n = m.run(6)
    check, check_panel, n2 = m.run(10)
    assert n == n2 and len(first) == 32 and len(panel) == 20
    for key, row in first.items():
        other = check[key]
        for field in ("a", "b", "d", "h", "ties", "valid", "witness"):
            assert row[field] == other[field]
        row["max_diff10"] = max(abs(row[k]-other[k]) for k in ("fit", "transfer", "fit_rms", "test_rms"))
        assert row["max_diff10"] < 1e-11
    for key, row in panel.items():
        row["max_diff10"] = max(abs(row[k]-check_panel[key][k]) for k in ("r7", "r6", "rms7", "rms6"))
        assert row["max_diff10"] < 1e-11
    print("Shared (anchor, height) addresses:", n)
    return list(first.values()), list(panel.values())


def crosscheck(proof, fixed, scan, leaders):
    for row in proof:
        suffix = "_Q" if row["quantized"] else ""
        field = f"r{row['axis']}"
        for which in ("true", "false"):
            sample, = [r for r in fixed if r["mode"] == "LS" and r["query"] == which+suffix]
            assert row[which+"_lo"] <= np.sqrt(2*(1-sample[field])) <= row[which+"_hi"]
    for r in scan:
        if r["mode"] == "LS" and r["family"] == "G":
            assert (r["a"], r["b"], r["d"], r["h"]) == (0, 0, -2, 0)
            assert r["witness"] and r["phase_max"] == 0 and r["truth_max"] == 4
            if leaders:
                leader, = [s for s in leaders if s["axis"] == r["train_axis"]]
                assert r["margin"] > leader["margin_floor"] > 0


def table(name, rows, write):
    path = m.HERE/(name+".csv")
    buf = StringIO()
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: format(x, ".17g") if isinstance(x, float) else x for k, x in r.items()})
    if write:
        path.write_text(buf.getvalue(), encoding="utf-8", newline="")
    else:
        with path.open(encoding="utf-8", newline="") as f:
            old = list(csv.DictReader(f))
        new = list(csv.DictReader(StringIO(buf.getvalue())))
        assert len(old) == len(new)
        for a, b in zip(old, new):
            assert a.keys() == b.keys()
            for field in a:
                if a[field] != b[field]:
                    assert name in ("scan", "fixed", "lighting")
                    assert isclose(float(a[field]), float(b[field]), abs_tol=1e-12, rel_tol=1e-12)
    print(name, len(rows), "written" if write else "checked")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--short", action="store_true", help="omit full G grid proof")
    args = parser.parse_args()
    if args.write and args.short:
        parser.error("--write requires a complete verification")
    if not __debug__:
        raise RuntimeError("Assertions required")
    scan, fixed = scans()
    proof = certify.certify()
    leaders = [] if args.short else winner()
    crosscheck(proof, fixed, scan, leaders)
    for name, rows in (("cubic", certify.cubic()), ("bounds", proof), ("winner", leaders),
                       ("lighting", lighting(10)), ("fixed", fixed), ("scan", scan)):
        if rows:
            table(name, rows, args.write)


if __name__ == "__main__":
    main()
