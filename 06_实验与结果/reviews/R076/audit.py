"""R076. Independent synthetic checks, no author modules, no interval claims."""
from __future__ import annotations

import json
from pathlib import Path

from mpmath import mp


def cheb(z, count):
    a, b = mp.one, z
    for _ in range(count):
        yield a
        a, b = b, 2 * z * b - a


def weights(R, L, eps):
    """Use exact-degree midpoint quadrature in the physical frequency x."""
    # [0,pi] means of W_k, (1-cos x)W_k, (1-cos x)T_k(-s).
    n = R + 2
    d = [mp.zero] * (R + 1)
    odd = [mp.zero] * R
    j = [mp.zero] * R
    for i in range(n):
        c = mp.cospi((i + mp.mpf(".5")) / n)
        w = mp.zero
        for k, p in enumerate(cheb(1 + (c - 1) / L, R + 1)):
            w += (2 if k else 1) * p
            d[k] -= 2 * eps * w / n
            if k < R:
                odd[k] += 2 * eps * (1-c) * w / n
                j[k] += (-1)**k * (1-c) * p / n
    e = []
    w = mp.zero
    for k, p in enumerate(cheb(1 - 2/L, R + 1)):
        w += (2 if k else 1) * p
        e.append(2 * eps * w)
    return d, odd, e, j


def check(frac, t, R, count):
    B = mp.pi * frac
    q = mp.tan(B/4)**2
    h = mp.cos(B/2)
    L = 1 - h*h
    eps = q**R
    d, odd, e, j = weights(R, L, eps)
    targets = [(-2 if n == 0 else (2 if n > 0 else -2)*(-1)**(abs(n)+1),
                2*(-1)**abs(n)) for n in range(-R, R+1)]
    outputs = [[mp.zero, mp.zero] for _ in targets]
    total, gain, tv1, tv2 = mp.zero, mp.zero, mp.zero, mp.zero
    for i in range(count):
        phi = mp.pi * (i + mp.mpf(".5")) / count
        r = mp.sin(phi/2)
        x = 2*mp.asin(mp.sqrt(L)*r)
        b = mp.cos(x/2)
        # Direct projection for A_R, independent of the sinh representation.
        z = -mp.cos(phi)
        ps = list(cheb(z, R))
        gain += x / mp.sin(x) * (2*mp.fdot(j, ps) - j[0]) / count
        # Use the difference of two half-integer sines in the lift.
        cur = mp.exp(mp.j * phi/2)
        end = cur**(4*R+3)
        step = cur*cur
        terms = []
        for k in range(R+1):
            terms.append((cur-end).imag)
            cur *= step
            end /= step
        D = (2*r*mp.fdot(d, terms) - mp.j*mp.fdot(odd, terms[:-1])/(mp.sqrt(L)*b))/count
        E = 2*r*mp.fdot(e, terms)/count
        H = mp.exp(-9*x*x/32)*mp.sinc(x/2)
        shift = mp.exp(mp.j*t*x)
        f = (E - shift.conjugate()*D)/(2*mp.j*shift.imag*H)
        g = (E - shift*D)/(2*mp.j*shift.imag*H)
        tv1 += abs(f)
        tv2 += abs(g)
        total += (mp.j*x*H*f).real
        take1 = H*(f-g)
        take2 = H*(shift*f-shift.conjugate()*g)
        step = mp.exp(mp.j*x)
        phase = step**(-R)
        for pair in outputs:
            pair[0] += (phase*take1).real
            pair[1] += (phase*take2).real
            phase *= step
    err = max(abs(value/eps-target) for row, want in zip(outputs, targets)
              for value, target in zip(row, want))
    if err >= mp.mpf("1e-50"):
        raise ArithmeticError((R, frac, err))
    return gain, total/eps, max(tv1, tv2)


def rows():
    mp.dps = 152
    for frac, t in [(mp.mpf(1)/4, mp.mpf(1)/2),
                    (mp.mpf(1)/2, mp.mpf(1)/4),
                    (mp.mpf(3)/4, mp.mpf(1)/64)]:
        kappa = mp.euler - mp.log(mp.cospi(frac/2))
        K = mp.pi/mp.sinpi(t) + mp.quad(
            lambda x: x*mp.cot(t*x) if x else 1/t, [0, mp.pi])/mp.pi
        for R in [8, 24, 48]:
            lo = check(frac, t, R, 5*R+96)
            hi = check(frac, t, R, 7*R+144)
            if max(abs(a-b) for a, b in zip(lo[:2], hi[:2])) > mp.mpf("1e-20"):
                raise ArithmeticError((R, frac, lo, hi))
            gain, lift, tv = hi
            yield dict(B_pi=str(frac), t=str(t), R=R,
                       kappa=mp.nstr(kappa, 13), K=mp.nstr(K, 13),
                       gain=mp.nstr(gain, 13),
                       gain_minus_logR_kappa=mp.nstr(gain-mp.log(R)-kappa, 11),
                       lift_over_eps=mp.nstr(lift, 13),
                       lift_minus_gain_K=mp.nstr(lift-gain-K, 11),
                       finite_quadrature_material_tv=mp.nstr(tv, 10))


if __name__ == "__main__":
    content = json.dumps(list(rows()), indent=2, ensure_ascii=False) + "\n"
    path = Path(__file__).with_name("audit.json")
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise RuntimeError("audit.json does not match")
        print("R076: 9 diagnostic rows agree")
    else:
        path.write_text(content, encoding="utf-8", newline="\n")
        print(content)
