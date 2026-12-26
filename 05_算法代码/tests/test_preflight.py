from io import BytesIO
import struct
import pytest
from lunargs import preflight as p
from lunargs.records import config, read_json


class Guard(BytesIO):
    def read(self,n=-1):
        assert n==8 and self.tell()==416
        return super().read(n)


def test_exact_geography_subset_only():
    raw = Guard(b"\x00"*416+struct.pack("<ii",234560000,4450000)+b"not readable")
    assert p.lola_xy(raw,130,2,131,4)==(23.456,.445)
    for r,b in [(129,1),(132,1),(131,6),(131,0)]:
        with pytest.raises(ValueError):
            p.lola_xy(raw,130,2,r,b)


def test_geometry_policy_no_lost_orbits(tmp_path):
    cfg = config("E005")
    split = read_json(p.SPLIT/"split.json")
    sites = [p.Target(p.WEST,20080307,k,0,"LC",23.38,.54+k/1000,k<9) for k in range(17)]
    for o,(n,frames) in cfg["south_counts"].items():
        sites.extend(p.Target(p.SOUTH,int(o),k%frames,1+k//frames,"LC",23.41+k/1e6,.46+int(o)*1e-7,True)
                     for k in range(n))
    rows = [dict(case=t.key,role=t.role,orbit=t.orbit,record=t.record,prior=int(t.prior),
                 status="ok" if t.prior else "prior_footprint",geometry="ok") for t in sites]
    s = p.summarize(rows,cfg,split)
    assert s["west_minimum"] and s["south_minimum"] and not s["south_after_audit"]
    assert s["orbits"]["3469"]["n"]==s["orbits"]["5555"]["n"]==0
    assert s["unexposed_here"]==[1383,5729]
    with pytest.raises(ValueError):
        p.summarize(rows[1:],cfg,split)
    p.export_jobs(cfg,sites,rows,tmp_path)
    assert len(read_json(tmp_path/"west_lalt.json")["blocks"])==9
    rows[1]["status"]="bad"
    with pytest.raises(ValueError,match="roster"):
        p.export_jobs(cfg,sites,rows,tmp_path)


def test_policy_digests_pinned():
    assert len(p.checked_sources(config("E005")))>15


def test_both_projections_retained_after_primary_rejection():
    from types import SimpleNamespace
    cfg = config("E005")
    split = read_json(p.SPLIT/"split.json")
    t = p.Target(p.WEST,20080307,1,0,"LC",23.381,.5,False)
    ignore = lambda *args: None
    api = SimpleNamespace(P={"scene_prefix":["a","b"]},R=1737400,
                          pb=SimpleNamespace(geocentric=ignore),build=SimpleNamespace(basis=ignore),
                          contain=ignore,planning_points=ignore,LINE_BIAS={"a":0,"b":12},
                          plan_view=lambda *args:{"box":[23.374,23.38,.49,.5]})
    row = p.check_one(api,{k+"LC":SimpleNamespace(pid=k) for k in "ab"},cfg,split,t)
    assert row["status"]=="prior_footprint" and row["geometry"]=="ok"
    assert 181 < row["width_m0"]==row["width_m1"] < 182
