"""No response on an evaluation seed is generated in this unit-test suite."""
from copy import deepcopy

import numpy as np
import pytest

from lunargs import challenge as ch
from lunargs import score_challenge as sc
from lunargs.records import config
from lunargs.terrain import Terrain


def test_block_counts():
    cfg=config("E003")
    plan=ch.plan(cfg)
    assert len(plan)==384
    assert sum(k[0]=="main" for k in plan)==192
    assert len({k[1] for k in plan})==32
    assert len(ch.plan(cfg,"development"))==36
    broken=deepcopy(cfg)
    broken["conditions"].append(broken["conditions"][0])
    with pytest.raises(ValueError):
        ch.plan(broken)


def test_displacement_before_noise():
    a=ch.Displaced(3,12,64,.5,.35)
    h=Terrain.make(3,12)
    x,y=np.meshgrid(np.arange(-6,6),np.arange(-4,4))
    for angle in (-16,16):
        pos=a.intersect("P",x,y,angle)
        offset=.175 if angle==16 else 0
        np.testing.assert_allclose(pos,h.intersect("P",x-offset,y,angle),atol=1.e-12)
    cfg=config("E003")
    condition=cfg["conditions"][0]
    key=("main",3,8,"P")
    _,i=ch.generate(cfg,key,condition)
    _,j=ch.generate(cfg,key,dict(reversed(list(condition.items()))))
    assert ch.sha(i)==ch.sha(j)


def test_cache_refuses_changed_image_and_height(tmp_path):
    cfg=config("E003")
    cfg["methods"]=["sweep"]
    ims=np.ones((2,64,64))
    key=("main",3,8,"P")
    z=np.ones((64,64))
    file=tmp_path/(ch.tag(key)+".npz")
    ch.save(tmp_path,key,"sig",ims,dict(sweep=z),dict(sweep="ok"),dict(sweep=.2))
    assert ch.load(file,cfg,key,"sig",ims)[2]==.2
    for s,a in [("sig",ims+.01),("changed",ims)]:
        with pytest.raises(ValueError):
            ch.load(file,cfg,key,s,a)
    with np.load(file,allow_pickle=False) as saved:
        data=dict(saved)
    data["sweep"][0,0]=2.
    np.savez_compressed(file,**data)
    with pytest.raises(ValueError):
        ch.load(file,cfg,key,"sig",ims)


def estimates(cfg,scene):
    return {w:{m:scene.ground(w).copy() for m in cfg["methods"]} for w in sc.WORLDS}


def test_other_methods_do_not_affect_target():
    cfg=config("E003")
    scene=Terrain.make(3,8)
    estimates_by_world=estimates(cfg,scene)
    key=("main",3,8)
    def compare():
        return sc.paired(cfg,key,scene,estimates_by_world,"init_mean","refined")
    correct=compare()
    assert correct["status"]=="ok" and correct["loss_m"]==0
    estimates_by_world["M"]["sweep"][:]=np.nan
    assert compare()==correct
    estimates_by_world["M"]["refined"][scene.regions()[1]]=np.nan
    assert compare()["status"]=="floor" and compare()["loss_m"] is None


def test_paired_change_does_not_reward_mistaking_paint_for_shape():
    cfg=config("E003")
    scene=Terrain.make(9,12)
    est=estimates(cfg,scene)
    for w in "PM":
        est[w]["refined"][scene.regions()[1]]-=.45
    pair=sc.paired(cfg,("main",9,12),scene,est,"init_mean","refined")
    assert abs(pair["loss_m"])<1.e-10
    for f in ("pit_m","mimic_m","paint_m"):
        assert pair[f]==pytest.approx(.45)


def test_empty_methods_are_reported():
    cfg=config("E003")
    scene=Terrain.make(3,8)
    fields={m:np.full((64,64),np.nan) for m in cfg["methods"]}
    rows=list(sc.own(cfg,("main",3,8,"F"),scene,fields,dict.fromkeys(fields,"empty"),"sample"))
    assert all(row["status"]=="empty" and row["depth_m"] is None and
               row["mae_m"] is None and row["n"]==0 for row in rows)


def test_exact_success_threshold_and_missing():
    spec=config("E003")["primary"]
    good=dict(loss_m=-.05,pit_m=.025,mimic_m=0.,flat_m=0.)
    bad=good|dict(pit_m=.02500001)
    assert not sc.decision(spec,[good]*21+[bad]*11,32)["passed"]
    assert sc.decision(spec,[good]*22,32)["passed"]
    assert sc.decision(spec,[],32)["wins"]==0


def test_no_fake_denominator_for_duplicate_or_missing():
    cfg=config("E003")
    cfg["conditions"]=cfg["conditions"][:1]
    cfg["conditions"][0]["diameters"]=[8]
    cfg["primary"]["bootstrap_draws"]=200
    def examples():
        for k in ch.plan(cfg,"development"):
            _,seed,d,w=k
            scene=Terrain.make(seed,d)
            fields=estimates(cfg,scene)[w]
            yield k,scene,fields,dict.fromkeys(fields,"ok"),"sample",0.
    rows=list(sc.rows_for(cfg,examples()))
    assert sc.summarize(cfg,rows,"development")["decision"]["complete"]==2
    for broken in (rows[:-1],rows+rows[:1]):
        with pytest.raises(ValueError):
            sc.summarize(cfg,broken,"development")
