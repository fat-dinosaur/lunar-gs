"""E028. Predict all fixed margins on one E026 observation, without a label."""
import numpy as np
from blind_linear_risk import bank, engine, waves
from guarded_detail import choose
from guarded_detail.operators import check, need, dual
from .bounds import METHODS, margins

VARIANTS = ("full","no_phase")


def compare(y, *, noise="calibrated"):
    """Return {(method, variant): ({"plane": b, "update": z}, info)}.

    Each key has its own coverage, never choose a winner using its score.
    """
    return _compare(y,noise,margins)


def _compare(y,noise,margin_function):
    need(noise in engine.MODES, "noise")
    data = engine.terms(y,bank.ACTIVE)
    b,d,c,v,_,_ = data
    ref,doc = engine.apply(y,bank.ACTIVE,data,noise)
    lo,hi = doc["interval"]
    fee = margin_function(v,noise=="calibrated",lo,hi)
    need(np.array_equal(fee["det"],np.array(doc["upper"])[:,:7]),"reference margins")
    extra,charge,ids = waves.pooled(y,b,lo,hi,.008)
    need(ids==doc["waves"],"phase set")
    if ids:
        extra,charge = extra/len(ids),charge/len(ids)
    columns = np.concatenate([d,extra[None]])
    score = np.column_stack((c,(dual(extra)*(y-b)).sum(axis=(-1,-2))))
    result = {}
    for name in fee:
        full = np.column_stack((fee[name],charge))
        for variant,n in (("full",8),("no_phase",7)):
            upper = full[:,:n]
            safe = score[:,:n]-upper-1e-10
            step,note = choose(columns[:n],safe)
            proposal = b+step
            check(proposal)
            note.update(noise=noise,method=name,variant=variant,names=doc["names"][:n],
                        interval=[lo,hi],upper=upper.tolist(),slopes=safe.tolist(),
                        moved=bool(any(note["weights"])),waves=ids if n==8 else [],
                        cost=doc["cost"],group_delta=.05,wave_delta=.008,
                        calibration_delta=doc["calibration_delta"])
            if name=="det" and n==8:
                need(np.array_equal(ref["update"],proposal) and
                     all(note[k]==val for k,val in doc.items()), "E026 full")
            if name=="det" and n==7:
                plain,original = choose(d,np.array(doc["slopes"])[:,:-1])
                need(np.array_equal(plain,step) and all(note[k]==val for k,val in
                                                       original.items()),"E026 no_phase")
            result[name,variant] = ({"plane":b,"update":proposal},note)
    return result


def predict(y, *, method, variant="full", noise="calibrated"):
    """Single, prespecified comparison. Same interface as blind_linear_risk.predict."""
    need(method in METHODS and variant in VARIANTS,"unknown comparison")
    return compare(y,noise=noise)[method,variant]
