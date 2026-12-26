"""Post-sweep enclosures for the four registered, nonempty PF01 strata.

Default replay is pure standard library and needs no fitting or floating trig.
--rebuild exports enclosures of the current numerical kernels. It never changes
the scenes, method parameters, classification or sweep.
"""
import argparse
from fractions import Fraction as F
import json
import math
from pathlib import Path

from intervals import TAU, box, span, decay, sincos

HERE = Path(__file__).resolve().parent
SCALE = 10**11
P = "positive5"
TRIALS = ("0.001", "0.0001", "0.00001", "0.000001", "0")
SHIFT = ("0", ".11", ".25", "-.43")


def dump(name, records):
    (HERE/name).write_text(json.dumps(records, separators=(",", ":"), allow_nan=False)
                           .replace("]],", "]],\n")+"\n", encoding="utf-8", newline="\n")


def load(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def column_weights(kernel, w, total):
    # Exact binary rationals, with the pivot adjustment in the model.
    coeff = [F(0) for _ in range(37)]
    for i, weight in zip(kernel.index[1], w, strict=True):
        coeff[int(i)] += F.from_float(float(weight))
    pivot = int(kernel.index[1][abs(kernel.w).argmax()])
    coeff[pivot] += total-sum(coeff)
    return coeff


def compress(kernels):
    """Keep all three rows within a shared outward enclosure for each x."""
    entries = []
    for i in range(9):
        cols = []
        for k in kernels[i::9]:
            cols.append(column_weights(k, k.w, 1)+column_weights(k, k.dw, 0))
        if len(cols) != 3:
            raise ValueError("incomplete patch")
        center = []
        radius = 0
        for triples in zip(*cols, strict=True):
            lo, hi = SCALE*min(triples), SCALE*max(triples)
            x = round((lo+hi)/2)
            radius = max(radius, math.ceil(max(x-lo, hi-x)))
            center.append(x)
        entries.append([radius, center[:37], center[37:]])
    return entries


def rebuild(summary):
    from physical import np, OFFSETS, ANGLES, GRID, bank, apply, exact, positions
    from search import sources
    if sources() != summary["hashes"]:
        raise RuntimeError("PF01 inputs changed")
    data = {}
    checks = []
    for key, v in summary["witnesses"].items():
        if not v["candidates"]:
            continue
        s = v["scene"]
        sc, offset = s["scale"], OFFSETS[int(s["origin"])]
        if str(offset[0]) != str(float(SHIFT[int(s["origin"])])) or s["angle"] != 0:
            raise ValueError("proof requires the registered axis scenes")
        kernels, failures = bank(sc, offset)
        if failures or set(kernels) != set(v["methods"]):
            raise RuntimeError("failed kernels")
        data[key] = {m: compress(ks) for m, ks in kernels.items()}
        # Direct real-valued, per-pixel readout, independent of over_modes().
        phase, nu, t = np.pi*s["phase"]/8, s["centi"]/100, .02*s["sign"]
        color = .5+.46*np.cos(2*np.pi*nu*GRID[:, 0]+phase)
        args = (sc, positions(sc, offset), ANGLES[0], nu, phase)
        y, j = exact(*args)[:2]
        obs = exact(*args, tau=t)[0]
        for m, group in kernels.items():
            a, g = apply(group, color.reshape(37, 37))
            check = [g@(obs-a)/(g@g), g@(obs-y)/(g@g), j@(obs-a)/(j@j), j@(obs-y)/(j@j)]
            stored = [v["methods"][m][z] for z in ("d", "no_bias", "real_J")]+[s["oracle"]]
            checks.extend(abs(np.array(stored)-check).tolist())
    print("Direct real step checks", len(checks), "max abs error", max(checks))
    if max(checks) > 1.e-10:
        raise ArithmeticError("step agreement")
    return data


def dot(x, y):
    # One enclosure per horizontal coordinate, applied to all three rows.
    return 3*sum(a*b for a, b in zip(x, y, strict=True))


def physical(s, radius):
    if s["angle"] != 0:
        raise ValueError("axis waves only")
    f0 = F(int(s["centi"]), 100)
    freq = span(f0-radius, f0+radius)
    scale = F(str(s["scale"]))
    phase = F(int(s["phase"]), 16)
    offset = F(SHIFT[int(s["origin"])])
    screen = freq/scale
    omega = TAU*F(3, 5)*screen
    z = TAU*F(3, 4)*screen
    half = F(9, 20)*screen
    sinc = sincos(half)[0]/(TAU*half)
    # Error of replacing the truncated Gaussian by the full one, see THEORY.md.
    amp = F(23, 50)*sinc*decay(z*z/2)+span(-3, 3)/10**15
    C, D = [], []
    for i in range(-4, 5):
        sn, cs = sincos(freq*(offset+F(9*i, 10)/scale)+phase)
        C.append(amp*cs)
        D.append(-amp*sn)
    J = [d*omega for d in D]
    E = dot(J, J)
    if E.lo <= 0:
        raise ArithmeticError("small energy")
    # sin(omega*u)/u and (cos(omega*u)-1)/u, 0.01 <= u <= 0.03.
    u = F(3, 100)
    if (u*omega).hi >= box(1).lo or omega.lo <= 0:
        raise ValueError("outside Taylor range")
    sign = int(s["sign"])
    sine = span(omega-omega*omega*omega*u*u/6, omega)
    cosine = sign*span(-omega*omega*u/2, 0)
    def aligned(g):
        return cosine*dot(g, C)+sine*dot(g, D)

    oracle = aligned(J)/E
    # Cauchy: ||Delta||_rms^2 >= u^2 * aligned(J)^2 / (27 E).
    projected = aligned(J)
    if projected.lo <= 0:
        raise ArithmeticError("oracle direction")
    min_change2 = F(1, 50)**2*projected*projected/(27*E)
    strong = (amp.lo >= box(".02").hi and (E/27).lo >= box(".0025").hi
              and min_change2.lo >= box(".000001").hi
              and oracle.lo > box(".75").hi and oracle.hi < box("1.25").lo)
    facts = dict(amplitude=amp.as_text(), true_rms2=(E/27).as_text(),
                 oracle_ratio=oracle.as_text(), change2_lower=min_change2.as_text()[0],
                 strong_02_to_03=strong)
    modes = [F(23, 50)*sincos(freq*i+phase)[1] for i in range(-18, 19)]
    def prove(stencil):
        if len(stencil) != 9:
            raise ValueError("incomplete stencil")
        bias, g = [], []
        for c, (r, centers, derivatives) in zip(C, stencil, strict=True):
            def response(seq):
                return sum(span(F(x-r, SCALE), F(x+r, SCALE))*b
                           for x, b in zip(seq, modes, strict=True))
            bias.append(c-response(centers))
            g.append(response(derivatives))
        inv_t = sign*span(F(100, 3), 100)
        norm = dot(g, g)
        if norm.lo <= 0:
            return {"valid": False}
        ratios = dict(raw=(dot(g, bias)*inv_t+aligned(g))/norm,
                      corrected=aligned(g)/norm,
                      real_J=(dot(J, bias)*inv_t+aligned(J))/E, gain=dot(g, J)/E)
        signs = {k: (1 if a.lo > 0 else -1 if a.hi < 0 else 0) for k, a in ratios.items()}
        return dict(valid=True, nonweak=(norm/27).lo >= box(".0004").hi,
                    est_rms2=(norm/27).as_text(), signs=signs,
                    ratios={k: a.as_text() for k, a in ratios.items()})
    return facts, prove


def certify(summary, data):
    out = {}
    if set(data) != {k for k, v in summary["witnesses"].items() if v["candidates"]}:
        raise ValueError("witness mismatch")
    for key, rows in data.items():
        obj = summary["witnesses"][key]
        if set(rows) != set(obj["methods"]):
            raise ValueError("method mismatch")
        expected = (-1, 1, -1, 1) if key.endswith("/raw") else (-1, -1, 1, -1)
        trials, first = [], None
        for rad in TRIALS:
            facts, prove = physical(obj["scene"], F(rad))
            methods = {m: prove(x) for m, x in rows.items()}
            passing = [m for m, value in methods.items() if value["valid"] and
                       tuple(value["signs"].values()) == expected]
            weak_possible = [m for m, value in methods.items() if not value.get("nonweak")]
            ok = facts["strong_02_to_03"] and P in passing and P not in weak_possible
            trials.append(dict(rad=rad, strong=facts["strong_02_to_03"],
                               uncertain_signs=[m for m in rows if m not in passing],
                               cannot_exclude_weak=weak_possible, primary=ok))
            if first is None and ok and len(passing) == len(rows):
                first = dict(radius=rad, truth=facts, methods=methods)
        out[key] = dict(row=obj["row_id"], trials=trials, joint=first)
        print(key, obj["row_id"], [(x["rad"], x["primary"], len(x["uncertain_signs"]))
                                    for x in trials], "joint", first and first["radius"])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rebuild", action="store_true", help="check current binary64 weights")
    p.add_argument("--save", action="store_true", help="regenerate derived records")
    args = p.parse_args()
    summary = load("summary.json")
    if args.rebuild:
        data = rebuild(summary)
        if args.save:
            dump("stencils.json", data)
        elif load("stencils.json") != data:
            raise ArithmeticError("stencil reproduction")
    else:
        data = load("stencils.json")
    proofs = certify(summary, data)
    if args.save:
        (HERE/"certificates.json").write_text(json.dumps(proofs, indent=1, allow_nan=False)
                                              +"\n", encoding="utf-8", newline="\n")
    elif load("certificates.json") != proofs:
        raise ArithmeticError("interval reproduction")


if __name__ == "__main__":
    main()
