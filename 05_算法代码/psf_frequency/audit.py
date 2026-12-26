"""Independent real-basis recount and post-sweep paired-sign diagnosis."""
from physical import (np, GRID, PIXELS, METHODS, SCALES, ANGLES, OFFSETS, HERE,
                      FREQUENCIES, PHASES, bank)
import argparse
from collections import Counter
import csv
import json
import time


def true_signal(sc, p, direction):
    fx, fy = direction[0]*FREQUENCIES/sc, direction[1]*FREQUENCIES
    # Use a real integral of the actual truncated normal and a separate uniform.
    x, w = np.polynomial.legendre.leggauss(96)
    g = w*np.exp(-32*x*x)
    def axis(f):
        phase = 2*np.pi*f[:, None]*x
        return ((np.cos(6*phase)@(g/g.sum()))*(np.cos(.45*phase)@(w/2)))[:, None, None]
    amp = .46*axis(fx)*axis(fy)
    phase = PHASES[None, :, None]+2*np.pi*(
        fx[:, None, None]*(sc*p[0]+.9*PIXELS[:, 0])+fy[:, None, None]*(p[1]+.9*PIXELS[:, 1]))
    wc = 1.2*np.pi*fx[:, None, None]
    C = amp*np.cos(phase)
    D = -amp*np.sin(phase)
    return C, D, wc, amp


def projection_readout(kernels, material):
    # Effective coefficients after the common pivot adjustment. Direct real material.
    W = np.zeros((2, 27, len(GRID)))
    for i, k in enumerate(kernels):
        idx = np.ravel_multi_index(k.index, (37, 37))
        if len(set(idx)) != len(idx):
            raise ValueError("nonunique support")
        a = idx[abs(k.w).argmax()]
        W[0, i, idx] = k.w
        W[1, i, idx] = k.dw
        W[0, i, a] += 1-k.w.sum()
        W[1, i, a] -= k.dw.sum()
    return (W@material).transpose(0, 2, 1).reshape(2, 77, 8, 27)


def inner(a, b):
    return np.sum(a*b, axis=-1, keepdims=True)


def count(c, label, condition):
    c[label] += int(np.count_nonzero(condition))


def recount(summary):
    materials = [.46*np.cos(2*np.pi*(GRID@np.array(e))[:, None, None]
                             *FREQUENCIES[:, None]+PHASES).reshape(len(GRID), -1)
                 for e in ANGLES]
    total = {m: Counter() for m in METHODS}
    # n, failures, reversed, nonweak reversed, no bias reversed, true J reversed, pass25
    comparison = {m: np.zeros((77, 7), dtype=int) for m in METHODS}
    strength_gap = dict(B=1., J=1., change=1., oracle=1.)
    for sc in SCALES:
        for p in OFFSETS:
            K, bad = bank(sc, p)
            if bad or len(K) != len(METHODS):
                raise ArithmeticError("unexpected kernel rejection")
            for a, e in enumerate(ANGLES):
                C, D, omega, B = true_signal(sc, p, e)
                J = D*omega
                E = inner(J, J)
                u = .02
                sn, cm = np.sin(u*omega), -2*np.sin(.5*u*omega)**2
                dt = np.stack((C*cm-D*sn, C*cm+D*sn))
                j = np.sqrt(E/27)
                signal = np.sqrt(inner(dt, dt)/27)
                sign = np.array([-1., 1.])[:, None, None, None]
                good = (B >= .02) & (j >= .05) & (signal >= .001)
                oracle_error = abs(inner(dt, J)*sign/np.maximum(E*u, 1.e-22)-1)
                strong = good & (oracle_error < .25)
                pair = strong.all(axis=0)
                for label, vals in (("B", B-.02), ("J", j-.05),
                                    ("change", signal-.001), ("oracle", oracle_error[good]-.25)):
                    strength_gap[label] = min(strength_gap[label], float(np.min(abs(vals), initial=1.)))
                for m, kernels in K.items():
                    c = total[m]
                    value, g = projection_readout(kernels, materials[a])
                    H = inner(g, g)
                    ok = H > 1.e-20
                    valid = ok & strong
                    zero = C-value
                    odd = inner(g, D)*sn
                    even_bias = inner(g, zero)
                    even_curv = inner(g, C)*cm
                    even = even_bias+even_curv
                    oriented = odd+sign*even
                    flip = valid & (oriented < 0)
                    fixed = valid & (odd+sign*even_curv < 0)
                    inv = strong & (inner(J, zero+dt)*sign < 0)
                    accepted = valid & (abs(oriented-u*H) < .25*u*H)
                    for k, cond in enumerate((strong, strong & ~ok, flip, flip & (H >= 27*.02**2),
                                              fixed, inv, accepted)):
                        comparison[m][:, k] += np.count_nonzero(cond, axis=(0, 2, 3))
                    count(c, "strong_both", pair)
                    count(c, "strong_one", strong[0] ^ strong[1])
                    count(c, "valid_both", pair & ok)
                    count(c, "both_reverse", pair & ok & (odd < -abs(even)))
                    count(c, "both_forward", pair & ok & (odd > abs(even)))
                    count(c, "split", pair & ok & (abs(odd) < abs(even)))
                    count(c, "tie", pair & ok & (abs(odd) == abs(even)))
                    count(c, "both_pass25", pair & ok & (abs(odd-u*H)+abs(even) < .25*u*H))
                    count(c, "flip_survives_linearization", flip & (u*inner(g, J)+sign*even_bias < 0))
                    count(c, "flip_survives_zero_swap", flip & fixed)
                    count(c, "flip_survives_J_swap", flip & inv)
                    count(c, "flip_survives_both_separate_swaps", flip & inv & fixed)
                    count(c, "flip_negative_inner", flip & (inner(g, J) < 0))
                    count(c, "negative_inner", valid & (inner(g, J) < 0))
                    count(c, "folded_detector", strong & (.9*max(e[0]/sc, e[1])
                                                          *FREQUENCIES[:, None, None] >= .5-1.e-12))
                    count(c, "zero_samples_at_boundary", strong & ~ok &
                          (FREQUENCIES[:, None, None] == .50) & (PHASES[:, None] == np.pi/2) & (a == 0))
                    if np.any(pair & ok & ((odd < -abs(even)) != flip.all(axis=0))):
                        raise ArithmeticError("paired reverse")
                    if np.any(pair & ok & ((abs(odd-u*H)+abs(even) < .25*u*H) != accepted.all(axis=0))):
                        raise ArithmeticError("paired acceptance")
    rows = 0
    with (HERE/"frequency.csv").open(encoding="ascii", newline="") as f:
        for row in csv.DictReader(f):
            rows += 1
            vals = comparison[row["method"]][int(row["centi"])-4].tolist()
            if vals != [int(row[k]) for k in ("strong", "s_fail", "s_rev", "s_rev_nonweak",
                                                "s_no_bias_rev", "s_real_J_rev", "s_pass25")]:
                raise ArithmeticError((row, vals))
    if rows != 847:
        raise ArithmeticError("missing records")
    for m, c in total.items():
        stat = summary["counts"]["strong"][m]
        if (2*c["strong_both"]+c["strong_one"] != stat["n"] or
                c["zero_samples_at_boundary"] != stat["failures"] or
                c["negative_inner"] != stat["gain_negative"]):
            raise ArithmeticError("strong recount")
    return dict(verified_cells=rows*7, minimum_gate_distances=strength_gap, pairs=total)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    p = parser.parse_args()
    start = time.perf_counter()
    out = recount(json.loads((HERE/"summary.json").read_text(encoding="utf-8")))
    print("seconds", round(time.perf_counter()-start, 2), out["verified_cells"], out["pairs"]["positive5"])
    dest = HERE/"paired.json"
    if p.save:
        dest.write_text(json.dumps(out, allow_nan=False, indent=1)+"\n", encoding="utf-8", newline="\n")
    elif json.loads(dest.read_text(encoding="utf-8")) != out:
        raise ArithmeticError("recount changed")


if __name__ == "__main__":
    main()
