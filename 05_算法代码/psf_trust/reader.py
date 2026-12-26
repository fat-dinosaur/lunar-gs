"""Sampling and proposal adapters. No imports of camera, truth or evaluation code."""
from dataclasses import dataclass
from math import fsum

from psf_quadrature import fit as moment

from .guard import INPUT_ERROR, certify, decide


@dataclass(frozen=True)
class Bundle:
    spacing: float
    envelopes: tuple
    positive5: tuple
    inv_high10: tuple


def _read(kernel, materials):
    # Match the existing centered binary64 proposal, including its pivot.
    c = materials[kernel.index]
    base = c[abs(kernel.w).argmax()]
    return float(base+kernel.w@(c-base)), float(kernel.dw@(c-base))


def prepare(P,dP,C,centers,h,bounds,*,compare=True):
    """Build one certificate per query. The two proposals share the same guard."""
    if compare:
        from psf_baseline import fit as inverse
    primary, baseline, envelopes = [], [], []
    for q in centers:
        k = moment(P,dP,q,h,area=True,method="positive5")
        i = k.index
        envelopes.append(certify(P[i],dP[i],C[i],k.w,k.dw,q,h,bounds))
        primary.append(_read(k,C))
        if compare:
            alt = inverse(P,dP,q,h,area=True,method="inv_high10")
            baseline.append(_read(alt,C))
    return Bundle(h,tuple(envelopes),tuple(primary),tuple(baseline))


def step(pairs,obs):
    energy = fsum(g*g for _,g in pairs)
    if energy <= 1e-20:
        return 0.
    return fsum(g*(float(y)-a) for (a,g),y in zip(pairs,obs,strict=True))/energy


def propose(bundle,obs,eps):
    if not bundle.inv_high10:
        raise ValueError("comparison bundle required")
    guard = decide(bundle.envelopes,obs,bundle.spacing,eps)
    p,i = step(bundle.positive5,obs),step(bundle.inv_high10,obs)
    return guard, {"positive5":p, "inv_high10":i,
                   "guard_positive5":guard.protect(p), "guard_inv_high10":guard.protect(i)}


def safe_step(P,dP,C,centers,h,bounds,obs,eps=INPUT_ERROR,*,proposal=None):
    """Fail closed. A supplied proposal is only clipped, never used for certification."""
    try:
        if len(centers) != 8 or len(obs) != 8:
            return "invalid", 0.
        data = prepare(P,dP,C,centers,h,bounds,compare=False)
        guard = decide(data.envelopes,obs,h,eps)
        suggestion = step(data.positive5,obs) if proposal is None else float(proposal)
        return guard.status, guard.protect(suggestion)
    except (ValueError, IndexError, ArithmeticError, TypeError):
        return "invalid", 0.
