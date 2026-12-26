import numpy as np
import pytest

from lunargs import rectify, score_field as sf
from lunargs.records import config


def test_mirror_rectified_rows_before_native_map():
    # Native sample depends on both x and y; reversing native image rows is incorrect.
    b = np.array([[108.,208.],[108.,208.]])
    a = np.array([[[1,0,-.1],[0,1,0]],[[1,.5,.1],[0,1,0]]])
    pair = rectify.Pair.from_cameras(b,a)
    cfg = dict(n=8,gsd_m=1,stereo={"max_abs_m":1.0},margin_px=1)
    y,x = np.indices((18,18))
    rows = (x+2*y)/50
    raw = [(rows, [100,200], {"low_iof":0, "high_iof":1})]*2
    z = np.zeros((8,8))
    images = np.broadcast_to(np.arange(8)[None,:,None]/8, (2,8,8))
    vis,q,valid = sf.project(cfg,pair,images,raw,z,flip=True)
    normal = sf.project(cfg,pair,images,raw,z)[1]
    assert valid[vis.target].all()
    assert q["native"][1,2,4] == pytest.approx(.1+.8*(8.5+.5*1.5+2*9.5)/50)
    assert q["true"][1,2,4] == pytest.approx(.1+.8*(8.5-.5*1.5+2*6.5)/50)
    np.testing.assert_allclose(q["true"],normal["native"])
    np.testing.assert_allclose(q["ortho"][:,2,4],[.25,.625])
    assert vis.reversed_edges.sum() == 0


def test_flat_correlation_no_silent_point_deletion():
    m = np.ones(100,bool)
    v = np.stack([np.full(100,.3),np.full(100,.2)])
    assert sf.brightness(v,m,100)==(pytest.approx(.1),None)
    v[0,1] = np.nan
    with pytest.raises(ValueError):
        sf.brightness(v,m,100)
    m[1] = False
    assert sf.brightness(v,m,100)==(None,None)


def test_pairwise_changes_and_missing_products():
    cfg = dict(sites=["g13","g20","g22"],reuse="g13",methods=["a","b"],pairs=[["a","b"]])
    rows = []
    for i,key in enumerate(cfg["sites"]):
        records = sf.evaluate(cfg,key,{"status":"rejected"},None)
        rows.extend(records)
        if i==2:
            continue
        for row in records:
            row.update(status="ok",n_common=30,n_edges=50)
            m = row["method"]=="b"
            row["sampleable_native_mae"] = .2+.1*m
            row["increment_mae_m"] = 3.0+(-2 if i else 1)*m
    s = sf.summarize(cfg,rows)
    assert s["independent"] is False
    v = s["all"]["pairs"]["a_to_b"]
    assert v["increment_mae_m"]==dict(n=2,mean=-.5,median=-.5,
                                      down=1,tied=0,up=1,base_mean=3.,candidate_mean=2.5)
    assert v["sampleable_native_mae_vs_increment"]["base_lower_im_higher_diff"]==1
    assert s["excluding_reuse"]["pairs"]["a_to_b"]["increment_mae_m"]["mean"]==-2.
    with pytest.raises(ValueError,match="duplicate"):
        sf.summarize(cfg,rows+rows[:1])
    rows[-1]["n_common"]=31
    with pytest.raises(ValueError,match="unequal"):
        sf.summarize(cfg,rows)


def test_full_planned_grid_has_675_rows_on_rejection():
    cfg = config("E004")
    rows = [r for s in cfg["sites"] for r in sf.evaluate(cfg,s,dict(status="no_pair"),None)]
    assert len(rows)==len(set(r["case"] for r in rows))==675
    s = sf.summarize(cfg,rows)
    assert s["all"]["pairs"]["init_to_refined"]["increment_mae_m"]["mean"] is None
