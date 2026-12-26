"""Independent AB02 synthetic, no measured or pre-existing scenes."""
from copy import deepcopy
from fractions import Fraction as Q
from random import Random

from certificate import verify, decide
from gate import Gate
from optical import PSF, projected
from scene import Light, nominal, profile, read, witness
from smooth import Smooth


def synthetic(count=120, seed=27102):
    rng = Random(seed)
    peak, peak_ratio, tested, seen = Q(0), Q(0), 0, 0
    for j in range(count):
        n = (2, 4, 8, 16)[j % 4]
        spec = nominal(n)
        spec["s"] = (-1)**(j//4)
        spec["radius"] = [str(Q(rng.randint(1, 4), 8)) for _ in range(2)]
        xs = list(range(-10, 11))
        heights = [Q(0)]*len(xs)
        heights[10] = Q(rng.randint(-64, 64), 32)
        for i in (*range(9, -1, -1), *range(11, 21)):
            heights[i] = heights[i-1 if i > 10 else i+1]+Q(rng.randint(-4, 4), 32)
        parts = [(Q(x), Q(x+1), heights[i], heights[i+1], Q(rng.randint(1, 19), 20),
                  Q(rng.randint(1, 19), 20)) for i, x in enumerate(xs[:-1])]
        proof = dict(parts=[[str(v) for v in row] for row in parts],
                     shift=str(Q(rng.randint(-5, 5), 250)),
                     actual=[str(Q(r)+Q(rng.randint(-4, 4), 500)) for r in spec["radius"]],
                     bias=[str(Q(rng.randint(-4, 4), 1000)) for _ in range(2)])
        data, anchor = read(proof, spec)
        assert anchor == heights[10]
        gate = Gate(spec, data)
        bins = [k for k in range(gate.bins) if gate.limits(k)[0] <= anchor <= gate.limits(k)[1]]
        assert bins
        # Every registered contrast with positive threshold is checked on each true cell.
        for k in bins:
            for item in gate.criteria:
                assert gate.test(k, item) is None
                tested += 1
        for view in (0, 1):
            s = Q(spec["s"]) if view else Q(0)
            d = Q(proof["shift"]) if view else Q(0)
            p = PSF(spec["radius"][view], n)
            r = Q(spec["radius"][view])
            for width in (1, 3):
                a = Q(rng.randint(-4, 4-width))
                b = a+width
                raw = Light(parts, s, d).integral(a, b, r)
                eff = projected(parts, s, d, PSF(r).block(a, b))
                coarse = projected(parts, s, d, p.block(a, b))
                assert raw == eff
                error = abs(raw-coarse)
                assert error <= p.w1 and error <= width*p.tv
                peak = max(peak, error)
                peak_ratio = max(peak_ratio, error/p.w1)
                seen += 1
    return dict(seed=seed, profiles=count, exact_integrations=seen, true_cell_tests=tested,
                max_mass_error=str(peak), max_fraction_of_w1=str(peak_ratio))


def smooth_checks(spec, data):
    extra = "3/500"
    scenes = [dict(witness(Q(sign, 100)), extra=extra) for sign in (-1, 0, 1)]
    count = 0
    peak = Q(0)
    for raw in scenes:
        parts = [tuple(map(Q, p)) for p in raw["parts"]]
        for i in (0, 1):
            t = Q(raw["shift"]) if i else Q(0)
            s = Q(i)
            light = Light(parts, s, t)
            radius = Q(raw["actual"][i])
            kernel = Smooth(radius, Q(extra))
            assert kernel.optical(Light([(Q(-8), Q(8), 0, 0, 1, 1)], Q(0), Q(0)), Q(0), Q(1)) == 1
            assert all(kernel.density(u) >= 0 for u in kernel.knots+[Q(0)])
            for j in range(-4, 4):
                a, b = Q(j), Q(j+1)
                y = kernel.optical(light, a, b)
                independent = kernel.effective(parts, s, t, a, b)
                assert independent == y
                peak = max(peak, abs(y-light.integral(a, b, radius)))
                count += 1
    same = [read(raw, spec)[0] == data for raw in scenes]
    return dict(exact_integrations=count, same_codes=same, peak_prequant_change=str(peak)), scenes


def periodic():
    results = []
    xs = [Q(i, 2) for i in range(-20, 21)]
    for altitude in (Q(0), Q(1, 2)):
        values = [Q(1, 4) if x.denominator == 1 else Q(3, 4) for x in xs]
        parts = [(x, y, altitude, altitude, a, b)
                 for x, y, a, b in zip(xs, xs[1:], values, values[1:])]
        for i, r in enumerate((Q(1, 4), Q(3, 8))):
            light = Light(parts, Q(i), Q(0))
            for j in range(-4, 4):
                results.append(light.integral(Q(j), Q(j+1), r))
                results.append(Smooth(r, Q(3, 500)).optical(light, Q(j), Q(j+1)))
    assert set(results) == {Q(1, 2)}
    return dict(tests=len(results), value="1/2", candidate_gain=["-1/4", "1/4"])


def sharpness():
    rows = []
    for n in (2, 4, 8, 16):
        for r in (Q(1, 4), Q(3, 8)):
            step, exact = PSF(r, n), PSF(r)
            # The signed CDF error is of fixed sign on each half. At the two
            # separated pixel edges those signs are opposite.
            centers = [Q(0), Q(1)]
            cuts = sorted({x for c in centers for x in (c-r, c, c+r)})
            parts = []
            for l, h in zip(cuts, cuts[1:]):
                u = l+(h-l)/3
                v = Q(int(exact.block(0, 1).at(u) > step.block(0, 1).at(u)))
                parts.append((l, h, Q(0), Q(0), v, v))
            y = projected(parts, Q(0), Q(0), exact.block(0, 1))
            z = projected(parts, Q(0), Q(0), step.block(0, 1))
            assert y-z == step.w1
            rows.append([n, str(r), str(step.tv), str(step.w1), str(y-z)])
    return rows


def negatives(packet):
    count = 0
    for name in ("data", "proof", "witness", "shift"):
        fake = deepcopy(packet)
        if name == "data":
            fake["data"][0][3] = "0"
        elif name == "proof":
            fake["exclusions"][0]["upper"] = "0"
        elif name == "witness":
            fake["witnesses"][0]["parts"][0][3] = "4"
        else:
            fake["witnesses"][0]["shift"] = "1/2"
        try:
            verify(**fake)
        except ValueError:
            count += 1
    assert count == 4
    report = verify(packet["spec"], packet["data"], packet["exclusions"])
    assert decide(report, 0, "1/2")["status"] == "unresolved"
    return count


def histogram():
    from optical import Histogram
    from gate import envelope, pieces, _affine
    from certificate import exclude
    f = Histogram(["-3/2", "-1/2", "1/2", "3/2"], ["9/20", "1/20", "1/2"])
    g = Histogram(["-1/10", "1/10"], [1])
    source, target = f.block("-1/2", "1/2"), g.block("-1/2", "1/2")
    ev = [Q(-4), Q(-1, 4), Q(1, 4), Q(4)]
    parts = [(x, y, Q(0), Q(0), Q(i == 1), Q(i == 1))
             for i, (x, y) in enumerate(zip(ev, ev[1:]))]
    a, b = Q(-1, 2), Q(1, 2)
    left = f.optical(Light(parts, Q(0), Q(0)), a, b)
    right = g.optical(Light(parts, Q(1), Q(0)), a, b)
    assert left == projected(parts, Q(0), Q(0), source)
    assert right == projected(parts, Q(1), Q(0), target)
    args = source, target, Q(1), Q(0), Q(0), Q(-1), Q(1)
    cuts, fn, _ = pieces(*args)

    def endpoints(v):
        y, low, high = fn(v)
        return (y-4*low, y-4*high)

    wrong = sum(_affine(v-u, endpoints(u), endpoints(v)) for u, v in zip(cuts, cuts[1:]))
    bound = envelope(*args, Q(4))
    actual = right-4*left
    assert wrong == 0 and wrong < actual <= bound
    spec = nominal()
    del spec["radius"], spec["n"], spec["treatment"]
    spec["histograms"] = [
        dict(edges=["-1/3", "-1/6", 0, "1/6", "1/3"], mass=["1/8", "1/4", "1/2", "1/8"]),
        dict(edges=["-2/5", "-1/6", "1/6", "2/5"], mass=["2/5", "1/10", "1/2"])]
    proof = witness()
    del proof["actual"]
    observed, h = read(proof, spec)
    report = verify(spec, observed, exclude(spec, observed), [proof])
    for i, entry in enumerate(spec["histograms"]):
        psf = Histogram(**entry)
        parts = profile()
        light = Light(parts, Q(i), Q(0))
        for j in range(-4, 4):
            p, q = Q(j), Q(j+1)
            assert psf.optical(light, p, q) == projected(parts, Q(i), Q(0), psf.block(p, q))
    return dict(measured=str(actual), endpoint_only=str(wrong), corrected=str(bound),
                source=str(left), target=str(right), asymmetric_report=report,
                direct_checks=18, h0=str(h))
