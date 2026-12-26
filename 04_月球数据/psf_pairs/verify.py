"""Run from 04_月球数据 with python -B -m psf_pairs.verify. Development only."""
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from math import factorial

from mpmath import mp
import numpy as np

from . import generate
from ._truth import _C, _S, sample


_MASTER = bytes(range(32))
_LEVELS = ("step", "mixed", "segments", "crater", "weak", "flat")
_D = (-1/64, 1/64, -1/8, 1/8, -3/8, 3/8)
_EPS = (2**-28, 2**-10)
_ARRAYS = ("y", "z", "ideal_y", "ideal_z", "dy", "dz")
_EXPECTED = "ca1241f2dc10fe55e93ef92ad3c139404bddf7cdffdf5e2d8a78ff4ceeea09c3"


def _bounds():
    # Machin's identity and two adjacent alternating-series sums.
    def atan(q, n):
        return sum(Fraction((-1)**j, (2*j+1) * q**(2*j+1)) for j in range(n))

    lo = 16 * atan(5, 70) - 4 * atan(239, 71)
    hi = 16 * atan(5, 71) - 4 * atan(239, 70)
    c = Fraction(_C, _S)
    assert 2 * hi * c**2 < 1 < 2 * lo * (c + Fraction(1, 2**190))**2
    e = sum(Fraction(1, factorial(i)) for i in range(10))
    assert 2**103 < e**72 < (e + Fraction(2, factorial(10)))**72 < 2**104
    assert 72**321 * 2**234 < factorial(321)


def _reference():
    """Independent interval masses via erfc and complex frequency response."""
    sigma = mp.mpf(3) / 4

    @lru_cache(maxsize=4096)
    def boundary(k):
        def normal(t):
            p = mp.erfc(-t / (mp.sqrt(2) * sigma)) / 2
            return p, t * p + sigma * mp.npdf(t / sigma)

        p, a = normal(mp.mpf(k + 32) / 64)
        q, b = normal(mp.mpf(k - 32) / 64)
        return a - b, p - q

    def response(scene, k):
        # Integrate each interval, with the two exterior half-lines included.
        limits = [(mp.one, mp.zero)]
        limits.extend(boundary(k - edge) for edge in scene["edges64"])
        limits.append((mp.zero, mp.zero))
        value = slope = mp.zero
        for j, height in enumerate(scene["values262144"]):
            value += height * (limits[j][0] - limits[j+1][0])
            slope += height * (limits[j][1] - limits[j+1][1])
        for amp, freq, phase in scene["modes"]:
            w = mp.mpf(freq) / 128
            response = mp.exp(-((sigma*w)**2) / 2) * mp.sinc(w/2)
            field = response * amp * mp.exp(mp.j * (w*k/64 + mp.mpf(phase)/128))
            value += field.real
            slope += (mp.j * w * field).real
        return value / 2**18, slope / 2**18

    return response


def _manual():
    # Direct quadrature of a discontinuous profile with an above-Nyquist mode.
    profile = {"edges64": [-11], "values262144": [2**16, 3 * 2**16],
               "modes": [[2**14, 640, 32]]}
    out, grad = sample(profile, 8)
    x, edge = mp.mpf(1)/8, -mp.mpf(11)/64

    def integrand(u):
        f = (1 if u < edge else 3) / mp.mpf(4) + mp.cos(5*u+mp.mpf(1)/4) / 16
        a, b = (x-u+mp.mpf(1)/2)*4/3, (x-u-mp.mpf(1)/2)*4/3
        return f*((mp.ncdf(a)-mp.ncdf(b)) + mp.j*(mp.npdf(a)-mp.npdf(b))*4/3)

    v = mp.quad(integrand, [-mp.inf, -8, edge, 8, mp.inf])
    assert abs(mp.mpf(float(out[8])) - v.real) < 2**-48
    assert abs(mp.mpf(float(grad[8])) - v.imag) < 2**-48


def _validate_worlds(scenes):
    for level, s in scenes.items():
        edges, v, modes = s["edges64"], s["values262144"], s["modes"]
        assert len(v) == len(edges)+1 and edges == sorted(set(edges))
        amp = sum(abs(a) for a, _, _ in modes)
        assert amp <= min(v) <= max(v) <= 2**18 - amp
        if level not in ("mixed", "weak"):
            assert modes == []
        if level in ("step", "segments"):
            if level == "step":
                assert len(edges) == 1 and abs(edges[0]) <= 128
            else:
                assert len(edges) == 25
                assert all(abs(a - 64*(j-12)) <= 24 for j, a in enumerate(edges))
            for a, b in zip(v, v[1:]):
                assert 16*1024 <= min(a,b) <= 39*1024 < 217*1024 <= max(a,b) <= 240*1024
        if level == "crater":
            assert len(edges) == 17 and abs(edges[8]) <= 32
            assert 16 <= edges[1]-edges[0] <= 32 and len(set(np.diff(edges))) == 1
            assert v[-1] == v[0] and 120*1024 <= v[0] <= 136*1024
            profile = [40,68,46,12,-22,-40,-49,-52,-51,-46,-38,-29,-16,-10,-18,-11]
            assert [(h-v[0])/1024 for h in v[1:-1]] in (profile, profile[::-1])

    strong, weak, flat = (scenes[k] for k in ("mixed", "weak", "flat"))
    assert flat["edges64"] == []
    base, = flat["values262144"]
    assert 120*1024 <= base <= 136*1024
    assert weak["edges64"] == strong["edges64"] and len(weak["edges64"]) == 1
    assert abs(weak["edges64"][0]) <= 128
    assert sorted(weak["values262144"]) == [base-8, base+8]
    assert strong["values262144"] == [base+(v-base)*1024 for v in weak["values262144"]]
    assert strong["modes"] == [[a*1024,w,p] for a,w,p in weak["modes"]]
    assert [a for a,_,_ in weak["modes"]] == [20,16,12,10,8]
    bands = [(32,64),(128,192),(264,352),(436,576),(640,768)]
    for (_, w, p), (lo, hi) in zip(weak["modes"], bands, strict=True):
        assert lo <= w <= hi and 0 <= p <= 767

def _digest(rows):
    h = sha256()
    for row in rows:
        header = {k: row[k] for k in ("level", "d", "eps", "metadata")}
        h.update(json.dumps(header, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
        h.update(b"\n")
        for key in _ARRAYS:
            h.update(row[key].astype("<f8", copy=False).tobytes())
    return h.digest()


def _development():
    response = _reference()
    batch = sha256()
    worst_v = worst_g = worst_noise = mp.zero
    for group in range(4):
        rows = generate(_MASTER, group)
        digest = _digest(rows)
        assert digest == _digest(generate(_MASTER, group))
        batch.update(digest)
        assert [(r["level"], r["d"], r["eps"]) for r in rows] == list(product(_LEVELS, _D, _EPS))
        arrays = [r[key] for r in rows for key in _ARRAYS]
        assert len({id(a) for a in arrays}) == len(arrays)
        assert all(a.shape == (17,) and a.dtype == np.float64 and a.flags.owndata
                   and a.flags.c_contiguous and np.isfinite(a).all() for a in arrays)
        for key in ("scene", "noise4096"):
            assert len({id(r["metadata"][key]) for r in rows}) == 72

        first = {r["level"]: r["metadata"] for r in rows[::12]}
        _validate_worlds({level: meta["scene"] for level, meta in first.items()})
        assert first["mixed"]["noise4096"] == first["weak"]["noise4096"] == first["flat"]["noise4096"]
        reference, paired = {}, {}
        for r in rows:
            level, d, eps, meta = (r[k] for k in ("level", "d", "eps", "metadata"))
            assert meta == first[level] and meta["group"] == group and meta["version"] == 1
            noise = np.asarray(meta["noise4096"])
            assert noise.shape == (2,17) and noise.dtype.kind == "i" and abs(noise).max() <= 3072
            for index, (frame, offset) in enumerate((("y",0), ("z",d))):
                obs, ideal, deriv = (r[p + frame] for p in ("","ideal_","d"))
                assert np.all((obs >= 0) & (obs <= 1))
                np.testing.assert_array_equal((obs - ideal)*4096/eps, noise[index])
                for a in (obs, ideal, deriv):
                    assert np.array_equal(a * 2**48, np.rint(a * 2**48))
                pair = (level, eps, frame, 0 if level == "flat" else offset)
                np.testing.assert_array_equal(obs, paired.setdefault(pair, obs))
                if level == "flat":
                    assert np.all(deriv == 0) and np.all(ideal == ideal[0])

                key = (level, offset)
                if key not in reference:
                    reference[key] = {i: response(meta["scene"], i*64+int(offset*64))
                                      for i in range(-8,9)}
                for m, window in ((4, slice(4,13)), (8, slice(0,17))):
                    data = zip(range(-m,m+1), obs[window], ideal[window], deriv[window], strict=True)
                    for i, a, v, g in data:
                        truth, slope = reference[key][i]
                        dv = abs(mp.mpf(float(v)) - truth)
                        dg = abs(mp.mpf(float(g)) - slope)
                        dn = abs(mp.mpf(float(a)) - truth) / eps
                        assert dv < 2**-48 and dg < 2**-48 and dn < 1
                        worst_v, worst_g = max(worst_v,dv), max(worst_g,dg)
                        worst_noise = max(worst_noise,dn)
        assert len(reference) == 42
    print("sha256", batch.hexdigest())
    print("max |A_error|, |slope_error|, |obs_error|/eps",
          *(mp.nstr(v, 14) for v in (worst_v,worst_g,worst_noise)))
    assert batch.hexdigest() == _EXPECTED


def main():
    if not __debug__:
        raise RuntimeError("This verification requires assertions")
    for bad in ((b"", 0), (bytearray(_MASTER), 0), (_MASTER, True), (_MASTER, -1), (_MASTER, 2**64)):
        try:
            generate(*bad)
        except ValueError:
            continue
        raise AssertionError("accepted malformed seed or group")
    with mp.workdps(70):
        _bounds()
        _manual()
        _development()


if __name__ == "__main__":
    main()
