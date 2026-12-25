from itertools import product

import numpy as np
import pytest

from lunargs import cohort, score_cohort as sc
from lunargs.records import config


def test_registered_draw_keeps_all_terrains_unseen():
    cfg = config("E006")
    assert len(cohort.plan(cfg,"evaluation"))==256
    assert len(cohort.indices(cfg))==len(set(cohort.indices(cfg)))==12
    assert len(cohort.signatures(cfg))==len(cohort.SOURCES)
    cfg["roles"]["evaluation"][0]="texture-9"
    with pytest.raises(ValueError,match="roster"):
        cohort.plan(cfg,"evaluation")


def test_oscillation_does_not_cancel_common_bias():
    assert sc.losses([.5,.5,.5]).tolist()==[.5,.5,.5,0.,0.,0.]
    for e in product([-.9,-.3,0.,.1,.5],repeat=3):
        v = sc.losses(e).max()
        assert v==np.ptp([0.,*e])
        assert max(map(abs,e))<=v<=2*max(map(abs,e))


def sample(e):
    p,m,f = e
    return dict(status="ok",e_P=p,e_M=m,e_F=f,R=sc.losses(e).max())


def test_block_guards_and_missing_not_wins():
    spec = config("E006")["primary"]
    base = [sample([.9,.1,.1])]*8
    better = [sample([.5,.1,.1])]*8
    assert sc.assess(spec,base,better,.05)["win"]
    # M and F are much worse, even though R is still smaller.
    x = sc.assess(spec,base,[sample([.5,.4,.4])]*8,.05)
    assert x["gain"] and not x["protected"] and not x["win"]
    bad = better[:-1]+[sample([1.3,.1,.1])]
    x = sc.assess(spec,base,bad,.05)
    assert x["gain"] and x["protected"] and not x["cell"] and not x["win"]
    missing = base[1:]+[dict(status="F",R=None)]
    x = sc.assess(spec,missing,better,.05)
    assert x["capped"]<0 and not x["win"] and not x["complete"]
    with pytest.raises(ValueError):
        sc.assess(spec,base[:7],better,.05)


def test_holm_rejection_is_monotone():
    from scipy.stats import binomtest
    p = {k:binomtest(k,128,.5,alternative="greater").pvalue for k in (74,76,77,78)}
    assert all(x["passed"] for x in sc.holm(p,.05).values())
    p[78] = p[77]
    assert not any(x["passed"] for x in sc.holm(p,.05).values())
    with pytest.raises(ValueError):
        sc.holm({"bad":np.nan},.05)


def test_empty_mask_only_affects_own_condition():
    cfg = config("E006")
    job = cohort.Job(3,16)
    fields = {m:np.zeros((12,64,64)) for m in cfg["methods"]}
    fields["anchor"][0,18,19] = np.nan
    fields["uniform"][1,26,26] = 3.1
    fields["curvature"][:,0,:] = np.nan  # outside the fixed target
    rows = list(sc.scan(cfg,job,fields))
    assert len(rows)==32
    assert {r["method"] for r in rows if r["R"] is None}=={"anchor","uniform"}
    assert sum(r["status"]!="ok" for r in rows)==2
    with pytest.raises(ValueError):
        sc.summarize(cfg,rows,"development")


def test_detection_of_cache_corruption(tmp_path):
    cfg = config("E006")
    t = cohort.Job(3,16)
    path = tmp_path/"bundle.npz"
    x = np.zeros((12,2,64,64),dtype="f4")
    y = {m:np.zeros((12,64,64),dtype="f4") for m in cfg["methods"]}
    cohort.store(path,t,"sig",x,y,{})
    cohort.checked(path,t,"sig",cfg)
    with pytest.raises(ValueError):
        cohort.checked(path,t,"other",cfg)
    with np.load(path) as f:
        copied = dict(f)
    copied["anchor"][3,4,5]=.125
    np.savez(path,**copied)
    with pytest.raises(ValueError,match="output array"):
        cohort.checked(path,t,"sig",cfg)
