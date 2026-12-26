"""Negative interface tests. Never opens a real package or a geometry/shot table."""
from compare import HERE,contract,pop,patch,metadata,packet,frame,seal,JOB_SHA
from recount import wire,digest,recount,read_seal,reference,relative_table,rehearse
from copy import deepcopy
import csv
from io import StringIO
import sys

def check(fn):
    try:
        fn()
    except (KeyError,TypeError,ValueError,OverflowError):
        return "reject"
    return "accept"


def main():
    assert sys.argv[1:] in ([],["--record"])
    tables=metadata()
    rows,refs=packet("full",tables)
    order,edges=frame(tables)
    records={}
    def test(name,mutate,expected):
        r=deepcopy(rows[0])
        mutate(r)
        trial=[r]+rows[1:]
        p=r["binding"]["position"]
        result=[check(lambda:contract.verify_receipt(r,contract.binding(p,JOB_SHA))),
                check(lambda:pop.observations(trial)),
                check(lambda:recount(trial,refs,extension=False,order=order,expected_edges=edges))]
        records[name]=result
        assert "".join("Y" if t=="accept" else "N" for t in result)==expected,(name,result)

    with patch.object(pop,"read",new=lambda name: tables[name]):
        def spot(r,domain="common6"):
            return r["spots"][0][domain]
        def no_disc(r,d="common6"):
            spot(r,d).update(disc_full=False,disc_m=[None]*(6 if d=="common6" else 10),
                             clearance_m=1.,reason="edge")
        def forbidden_fill(r):
            no_disc(r,"fixed")
            no_disc(r)
            no_disc(r,"common")
            spot(r)["disc_m"]=[0.]*6
        def point_hole(r):
            spot(r).update(point_full=False,point_m=[None]*6)
        test("non_nested",lambda r:no_disc(r),"NNN")
        test("disc_without_point",point_hole,"NNN")
        test("imputed_zero",forbidden_fill,"NNN")
        test("numeric_flag",lambda r:spot(r).update(disc_full=1),"NNN")
        test("non_finite",lambda r:spot(r).update(disc_m=[float("nan")]*6),"NNN")
        test("status_denied_with_predictions",lambda r:r["result"].update(status="reject"),"NYN")
        test("tangent_disc",lambda r:spot(r).update(clearance_m=2.5),"YYN")
        test("different_sector",lambda r:r["same_edges"][0].update(bin15=1),"YYN")
        test("different_weight",lambda r:r["same_edges"][0].update(inv_weight=64),"YYN")
        test("wrong_order",lambda r:r["spots"].reverse(),"NNN")
        test("wrong_signature",lambda r:r.update(signature="1"*64),"NYN")
        test("cross_domain_value_changed",lambda r:spot(r)["disc_m"].__setitem__(2,42.),"YYY")
        # Public() separately guards weights, but observations alone does not.
        def fake_public(r):
            trial=[r]+rows[1:]
            with patch.object(pop,"read_seal",new=lambda folder,pin:({},trial)):
                return pop.public("synthetic-placeholder","0"*64)
        for field,value,want in (("bin15",1,"accept"),("inv_weight",64,"reject")):
            r=deepcopy(rows[0])
            r["same_edges"][0][field]=value
            result=check(lambda:fake_public(r))
            records["public_after_contract_"+field]=result
            assert result==want
        _,eligible,_,_=pop.observations(rows)
    spots={s["key"]:s for r in rows for s in r["spots"]}
    def mal(name,changes,want):
        altered=list(refs)
        for i,delta in changes.items():
            altered[i]=dict(altered[i],**delta)
        result=[check(lambda:pop.references(order,eligible,altered)),
                check(lambda:reference(altered,order,spots))]
        records[name]=result
        assert result==want,(name,result)
    deny=["reject","reject"]
    gap=["accept","reject"]
    mal("first_nonzero",{0:dict(relative_mm=1)},deny)
    mal("bool_in_mm",{1:dict(relative_mm=False)},deny)
    mal("wrong_key",{1:dict(local_id="0/0/0")},deny)
    mal("wrong_reason",{1:dict(relative_mm=None,reason="prediction_missing")},deny)
    mal("bad_signed_range",{1:dict(relative_mm=2**31)},gap)
    # First larger window after 16 selected doublets.
    mal("individually_legal_impossible_span",
        {33:dict(relative_mm=2**30),34:dict(relative_mm=-2**30)},gap)
    mal("first_valid_late",{0:dict(relative_mm=None,reason="radius_nonpositive"),
                            1:dict(relative_mm=0)},["accept","accept"])
    files,pin=seal(rows)
    def opened(payload,registered=JOB_SHA):
        return read_seal(payload,prediction_sha256=pin,job_sha256=registered)
    assert len(opened(files))==436
    assert check(lambda:opened(files,"f"*64))=="reject"
    assert check(lambda:opened({**files,"001.json":files["001.json"]+b" "}))=="reject"
    assert check(lambda:opened({k:v for k,v in files.items() if k!="436.json"}))=="reject"
    records["external_pins"]="wrong job, changed receipt and missing file rejected"
    static=rehearse(rows,order=order,expected_edges=edges)
    assert static["artificial_all_eligible"]["common6"]["available"]==4202
    assert static["artificial_empty"]["common"]["available"]==0
    r=deepcopy(rows[0])
    r["spots"][0]["common6"]["disc_m"][2]=42.
    note=recount([r]+rows[1:],refs,extension=False)["disc_overlap"]
    assert note["common/common6"]["max_abs_m"]==42
    buf=StringIO()
    writer=csv.DictWriter(buf,fieldnames=["window","local_id","relative_mm","reason"])
    writer.writeheader()
    writer.writerows(refs)
    blob=buf.getvalue().encode()
    assert relative_table(blob,digest(blob),"csv")==refs
    assert check(lambda: relative_table(blob,"0"*64,"csv"))=="reject"
    raw=wire(records)
    dst=HERE/"pressure.json"
    if sys.argv[1:]==["--record"] and not dst.exists():
        with dst.open("xb") as f:
            f.write(raw)
    assert dst.read_bytes()==raw
    print(dst.name,digest(raw))


if __name__=="__main__":
    main()
