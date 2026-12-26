"""Synthetic byte streams only. Never accepts locations of input products."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from r63base import GATE, HERE, PROTO, SCHEMA, encode, fingerprint, need, parse, reference, sha
import r63gate
import r63release
from review63 import check_target, coverage, eligibility_digest, target_links, verify_batch


def demo_gate(ten):
    def row(arm,group):
        q = (4 if group=="b" else 5) if arm=="new" else 0
        loss = int(arm=="new" and group=="a" and not ten)
        return dict(n=5,dangerous=0,rejected=0,qualified=q,qualified10=q-loss,extension_losses=loss,
                    summary_sha256=sha(encode([arm,group])),prediction_sha256=sha(encode([group,arm])))
    arms = {}
    for name,engine in (("old","eimmart_pair"),("new","aperture_pair")):
        groups = {k:row(name,k) for k in "ab"}
        a = dict(schema=GATE,split="test",arm=name,engine=engine,groups=groups,
                 prediction_sha256=sha(encode(name)))
        a.update({k:sum(g[k] for g in groups.values())
                  for k in ("n","dangerous","rejected","qualified","qualified10","extension_losses")})
        a["summary_sha256"] = sha(encode(a))
        arms[name] = a
    domains = {k:dict(strict=9,equal=1,decreased=0,paired_pass=True,
                      new_total=8+int(ok),new_by_group=dict(a=4+int(ok),b=4),quota_pass=ok)
               for k,ok in (("common6",True),("common",ten))}
    return dict(schema=GATE,split="test",n=10,primary="common6",diagnostic=False,dangerous=0,
                qualified=9,qualified10=8+int(ten),extension_losses=int(not ten),paired_pass=True,
                paired_pass10=True,extension_pass=ten,proceed=True,arms=arms,domains=domains,
                identities=dict(both_chosen=10,chosen_equal=10,status_equal=10,sparse_equal=9),
                artifacts=dict(pairs="1"*64,matched="2"*64),prediction_sha256="3"*64)


def mock_lock(pins,ten):
    raw = encode(demo_gate(ten))
    gate = dict(summary="06_实验与结果/replication/E022_artificial/summary.json",
                summary_sha256=sha(raw),prediction_sha256="3"*64)
    grant = dict(id="E022",scope="image_run",approved=True,protocol_sha256=pins["files"][PROTO],
                 summary_sha256=sha(raw))
    frozen = encode(dict(id="E022",prediction=pins["files"],assets_sha256=sha(encode(pins["inputs"])),
                         gate=gate,authorization=grant))
    return dict(freeze_raw=frozen,freeze_sha256=sha(frozen),summary_raw=raw)


def draw(ref,pins,mode):
    s = ref.m.synthetic
    ten = mode!="empty"
    mock = mock_lock(pins,ten)
    example = r63gate.check_lock(pins=pins,**mock)
    env = s.job()["environment"]
    s.job = lambda: dict(example,environment=env)
    s.toy_geometry = lambda n:tuple(ref.old.layout.table(ref.files,k) for k in ("centers","spots","edges"))
    pack = s.pack
    s.pack = lambda a:pack({k:a[k] for k in sorted(a)})
    def choose(i):
        if mode=="all" or (mode=="mixed" and i%28==0):
            return "ok"
        return "no_overlap" if i%2 else "plane_support"
    src = s.Fixture([choose(i) for i in range(364)])
    manifest = parse(src.public("prediction.json"))
    windows = ref.old.declarations.rows(ref.files[ref.old.declarations.WINDOW])
    for record,window in zip(manifest["records"],windows,strict=True):
        key = record["key"]
        r = parse(src.public(key+".json"))
        zero = {pid:dict(line=float(window[f"l{i}"]),sample=float(window[f"s{i}"]),
                         inside=True,reason="ok") for i,pid in enumerate(ref.old.frozen.VIEWS,1)}
        line0 = [round(z["line"])-200 for z in zero.values()]
        r["sensor"] = dict(zero_height=zero,line0=line0,actual_line0=line0,finite=[2000000]*2,
                           strip_sha256=[sha(encode(["artificial",i,v])) for i,v in enumerate(line0)])
        raw = src.public_data[key+".json"] = src.local_data[key]["receipt.json"] = encode(r)
        record["receipt_sha256"] = sha(raw)
    manifest_raw = src.public_data["prediction.json"] = encode(manifest)
    return src,dict(mock,job_sha256=src.job,prediction_sha256=sha(manifest_raw),synthetic=True)


def expect_failure(call,fragment=""):
    try:
        call()
    except (ValueError,TypeError,KeyError,OSError) as exc:
        need(fragment in str(exc),"unexpected rejection "+str(exc))
        return 1
    raise ValueError("unexpected acceptance")


def layout(ref,src,path):
    out,mirror = path/"out",path/"published"
    sealed = out/"sealed"
    for folder in (sealed,mirror):
        folder.mkdir(parents=True)
        for k,v in src.public_data.items():
            (folder/k).write_bytes(v)
    for key,parts in src.local_data.items():
        (out/key).mkdir()
        for k,v in parts.items():
            (out/key/k).write_bytes(v)
    reader = ref.m.witness.Sources(out,mirror)
    # Preserve the toy source type and toy declaration, but route every byte through the real reader.
    src.public,src.local,src.mirror = reader.public,reader.local,reader.mirror
    return out,mirror


def run(mode):
    with reference() as ref,TemporaryDirectory(prefix=".fixture-",dir=HERE) as folder:
        pins,record = r63release.inventory(ref)
        src,opts = draw(ref,pins,mode)
        out,mirror = layout(ref,src,Path(folder))
        del src.public_data,src.local_data
        result,eligible = verify_batch(ref,pins,record,src,**opts)
        need(result["status"]=="unapproved" and result["synthetic_only"] is True and
             result["public_mirror"] and result["max_zero_projection_error_px"]==0. and
             result["scope"]==("six" if mode=="empty" else "ten"),"wrong scope")
        total = result["totals"]
        phases = result["phase_counts"]
        mapped = dict(all=364,empty=0,mixed=13)[mode]
        n = result["eligible_count"]
        need(phases.get("mapped",0)==mapped and total["array_count"]==364*4+40*mapped and
             n==sum(row["spots"] for row in result["reviews"] if row["status"]=="ok") and
             total["valid_nodes"]==n*289 and total["total_nodes"]==975086 and
             result["max_pressure_error_m"]<1e-11,"fake job arithmetic")
        digest = result["eligible_sha256"]
        pairs = [[x,eligible[x]] for x in ref.keys]
        need(digest==sha(json.dumps(pairs,separators=(",",":")).encode("ascii")),
             "independent ordered digest")
        abridged_links = projection(result,eligible)
        print(mode,phases,n,digest,flush=True)
        abridged = dict(phases=phases,totals=total,eligible_count=n,eligible_sha256=digest,
                        max_pressure_error_m=result["max_pressure_error_m"],scope=result["scope"],
                        target_faults=abridged_links)
        if mode=="mixed":
            abridged["faults"] = faults(ref,pins,src,opts,result,eligible,out,mirror)
        return abridged,record


def projection(report,eligible):
    from r63base import PROTOCOL_REV
    body = {k:report[k] for k in ("trial","source_trial","scope","engine","freeze_sha256",
            "gate_sha256","prediction_sha256","review_contract_sha256","eligible_sha256","eligible_count")}
    adm = dict(report["paired_counts"],six_passed=True,ten_passed=report["eligibility"]["common"],
               paired_sha256="2"*64)
    body.update(protocol_commit=PROTOCOL_REV,admission=adm,packet_set_sha256="3"*64,
                preflight_sha256="4"*64,engine_files_sha256="5"*64)
    def check(obj):
        digest = fingerprint(obj)
        check_target(report,eligible,dict(obj,target_sha256=digest),digest)
    check(body)
    mutations = [dict(eligible_count=True),dict(scope="old"),dict(source_trial="E022"),
                 dict(eligible_sha256="f"*64),dict(prediction_sha256="f"*64),dict(extra=1),
                 dict(admission=adm|dict(six=[4,4])),dict(admission=adm|dict(six_passed=False))]
    return sum(expect_failure(lambda:check(body|patch)) for patch in mutations)


def faults(ref,pins,src,opts,result,eligible,out,mirror):
    from types import SimpleNamespace
    m,expect = ref.m,expect_failure
    groups = {}
    keys = ref.keys
    # Keys must include even the rejected windows.
    d = eligibility_digest(keys,eligible)
    def wrong(mask):
        return expect(lambda:eligibility_digest(keys,mask),"full boolean")
    fewer = eligible.copy()
    del fewer[keys[0]]
    groups["malformed_mask"] = wrong(fewer)+wrong(dict(eligible,x=False))+wrong(
        eligible|{keys[0]:1})+wrong(eligible|{keys[0]:m.identity.np.bool_(True)})
    need(eligibility_digest(keys,dict(reversed(list(eligible.items()))))==d and
         eligibility_digest(keys,eligible|{keys[0]:not eligible[keys[0]]})!=d and
         eligibility_digest(keys[::-1],eligible)!=d,"eligibility order")
    # 1.5 m inside the boundary still supports a point, but not the D5 disk.
    np = m.identity.np
    a,_ = m.synthetic.charts()
    edge = m.discs.endpoint(np.zeros((10,129,129)),m.discs.Domain(a["fixed"]),np.array([88.5,0.]))
    need(edge["point_full"] and not edge["disc_full"],"point versus D5")
    test = deepcopy(result)
    bits = test["reviews"][0]["bits"]
    for k in ("fixed","common6","common"):
        bits[k] = "0"+bits[k][1:]
    need(coverage(test,ref.stations)==eligible,"D5 incorrectly restricted corresponding point")
    bits["common"] = "1"+bits["common"][1:]
    groups["nonnested_support"] = expect(lambda:coverage(test,ref.stations),"support order")
    groups["toy_export"] = expect(lambda:target_links(result,eligible,{},report_sha256=sha(encode(result)),
                                                       target_sha256="0"*64),"review pin or status")
    body = parse(src.public("prediction.json"))
    def check_manifest(obj,job,manifest):
        return m.identity.manifest(encode(obj),manifest,job,ref.stations)
    count = 0
    for key in ("prediction","assets"):
        for name in pins["files" if key=="prediction" else "inputs"]:
            changed = deepcopy(body["job"])
            changed[key][name] = "0"*64
            count += expect(lambda:m.identity.check_job(changed,sha(encode(changed))),"external freeze/gate")
    groups["recommitted_wrong_sources"] = count
    count = 0
    for k,v in (("schema","E020.image-only.1"),("eligibility",dict(common6=True,common=False)),
                ("authorization",{}),("freeze_sha256","0"*64),("gate",{})):
        bad = body["job"]|{k:v}
        count += expect(lambda:m.identity.check_job(bad,sha(encode(bad))),"external freeze/gate")
    groups["authorization"] = count
    count = expect(lambda:check_manifest(body,src.job,"0"*64),"external prediction")
    count += expect(lambda:check_manifest(body,"0"*64,opts["prediction_sha256"]),"job mismatch")
    rec = body["records"]
    for wrong_records in (rec[:-1],rec[::-1],[rec[0],*rec[:-1]]):
        wrong = body|dict(records=wrong_records)
        count += expect(lambda:check_manifest(wrong,src.job,sha(encode(wrong))))
    groups["manifest"] = count
    count = 0
    for k,v in (("schema","E020.double-right.synthetic.1"),("diagnostic",True),
                ("dangerous",False),("qualified",8),("extension_pass",False),("proceed",1)):
        count += expect(lambda:r63gate.summary(demo_gate(True)|{k:v}))
    for name,patch in (("common6",dict(strict=8,equal=2)),("common6",dict(decreased=1,equal=0)),
                       ("common",dict(decreased=1,equal=0)),("common",dict(new_total=10)),
                       ("common6",dict(new_by_group=dict(a=True,b=4)))):
        bad = demo_gate(True)
        bad["domains"][name].update(patch)
        count += expect(lambda:r63gate.summary(bad))
    bad = demo_gate(True)
    bad["domains"]["common"].update(decreased=1,equal=0,paired_pass=False)
    bad.update(paired_pass10=False,extension_pass=False)
    need(r63gate.summary(bad)==dict(common=False,common6=True),"legitimate downgrade")
    for k,v in (("both_chosen",9),("chosen_equal",9),("status_equal",9)):
        bad = demo_gate(True)
        bad["identities"][k]=v
        count += expect(lambda:r63gate.summary(bad))
    bad = demo_gate(True)
    bad["arms"]["new"]["groups"]["a"]["dangerous"] = 1
    count += expect(lambda:r63gate.summary(bad))
    groups["gate"] = count
    data = {k:opts[k] for k in ("freeze_raw","freeze_sha256","summary_raw")}
    lock = parse(data["freeze_raw"])
    count = expect(lambda:r63gate.check_lock(pins=pins,**(data|dict(freeze_sha256="0"*64))))
    for patch in (dict(id="E020"),dict(assets_sha256="0"*64),dict(authorization={}),
                  dict(gate=lock["gate"]|dict(summary="06_实验与结果/replication/E020_other/summary.json"))):
        frozen = encode(lock|patch)
        count += expect(lambda:r63gate.check_lock(frozen,sha(frozen),data["summary_raw"],pins))
    groups["freeze"] = count
    # Mutate archived quantities, including all advertised hashes, then redo the station audit.
    def station(key="001",change=lambda r:None,maps=None,pressure=None):
        j = int(key)-1
        r = parse(src.public(key+".json"))
        parts = {}
        for name,op in (("maps.npz",maps),("pressure.npz",pressure)):
            b = src.local(key,name)
            if op:
                import io
                with np.load(io.BytesIO(b),allow_pickle=False) as z:
                    arrays = {k:z[k] for k in z.files}
                op(arrays)
                b,r["files"][name] = m.synthetic.pack(arrays)
            parts[name] = b
        change(r)
        parts["receipt.json"] = raw = encode(r)
        fake = SimpleNamespace(public=lambda _:raw,local=lambda _,file:parts[file])
        entry = rec[j]|dict(receipt_sha256=sha(raw))
        return m.witness.station_check(fake,ref.stations[j],entry,src.job,{})
    count = expect(lambda:station(change=lambda r:r["same_edges"][0].update(bin15=44)),"bin15")
    count += expect(lambda:station(change=lambda r:r["result"]["chosen"].update(height_m=7.)),
                    "dense substitution")
    count += expect(lambda:station(change=lambda r:r["spots"][0]["fixed"].update(point_full=False)),
                    "point_full")
    count += expect(lambda:station(key="002",change=lambda r:r.update(projected_images_sha256="f"*64)),
                    "image retained")
    count += expect(lambda:station(maps=lambda a:a["common6"].__setitem__((12,12),False)),"shared domains")
    count += expect(lambda:station(pressure=lambda a:a["disc_m"].__setitem__((0,1,2,3),100.)),
                    "pressure values")
    count += expect(lambda:station(pressure=lambda a:a["full"].__setitem__((0,1,2),False)),"pressure mask")
    count += expect(lambda:station(key="002",pressure=lambda a:a["disc_m"].__setitem__((0,0,0,0),1.)),
                    "pressure missingness")
    groups["resealed_stations"] = count
    # Filesystem faults are isolated to a fresh directory created only for this test.
    (mirror/"001.json").write_bytes(b"{}")
    count = expect(lambda:src.public("001.json"),"published copy")
    (out/"002"/"receipt.json").unlink()
    count += expect(lambda:src.local("002","receipt.json"),"station contents")
    (out/"003"/"maps.npz.part").write_bytes(b"")
    count += expect(lambda:src.local("003","receipt.json"),"station contents")
    (out/"sealed"/"extra.json").write_bytes(b"")
    count += expect(lambda:m.witness.Sources(out,mirror),"seal inventory")
    (out/"365").mkdir()
    count += expect(lambda:m.witness.Sources(out,mirror),"missing or extra")
    groups["directory"] = count
    return groups


if __name__=="__main__":
    import sys
    if len(sys.argv)==2:
        need(sys.argv[1] in ("all","empty","mixed"),"unknown test")
        run(sys.argv[1])
    else:
        checks = {}
        for mode in ("mixed","empty","all"):
            checks[mode],record = run(mode)
        need(not record.get("unreleased"),"awaiting source lock")
        for name,value in [("release",record),("tests",dict(official_review=False,synthetic_only=True,
                              real_data_opened=False,tests=checks))]:
            path = HERE/(name+".json")
            data = encode(value)
            if path.exists():
                need(path.read_bytes()==data,"test drift")
            else:
                with path.open("xb") as stream:
                    stream.write(data)
            print(name,sha(data))
