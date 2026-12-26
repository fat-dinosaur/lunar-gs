"""Post hoc E016 checks specified in AFTER.md. Calculations use the same synthetic line."""
from audit import (HERE, C, Y, Q, F, HALF, cube, predict, conditions,
                   assess,diagnostics,csv_bytes,signature,
                   catalogue,nominal_positive_bound,truth_check,np,sys,json,sha256)
from worlds import World


def strengthen(meta):
    # Bound the total overlap of A's box 16 and B's box 16 in B coordinates.
    # X is the pre-crosstalk mean times Q, c is nearest integer with |c-KX|<=1.
    a,b = signature()
    small = 8*(a[14]+1)       # A15 <= small
    large = 8*(Q-b[18]+1)     # Q-B17 <= large
    white_deficit = F(8*(Q-a[16]+1)-Q+small,6)
    black_excess = F(8*(b[16]+1)-Q+large,6)
    e = (F(9,7)*white_deficit+black_excess)/Q
    d = F(1,16)
    *_,coarse = nominal_positive_bound()
    assert 0<=e<min(F(7,9), (1+F(7,9))*(HALF+coarse/2-d))
    lb = 1-2*d-F(9,8)*e
    projected = meta["profiles"]["projection"][C]
    risk = meta["profiles"]["point_risk"]
    shift = (risk[C]-1)/2
    candidate = World("realizable",risk,(shift,-shift))
    slope,distance,change,_ = truth_check(candidate)
    assert slope<=F(1,4) and distance<=d and change==0
    assert lb>projected and lb<=risk[C]
    return dict(deficit_A16=white_deficit,excess_B16=black_excess,e=e,coarse=coarse,
                lower=lb,projection_centre=projected,excluded_by=lb-projected,
                feasible_profile=risk,constant_shifts=candidate.d,
                max_dx=slope,codes_reproduced=True)


def run():
    detail,observed={},[]
    original = json.loads((HERE/"witness.json").read_bytes())
    for k in (2,3):
        data = cube({Y:C})
        data[:,:k,:]=0
        data[:,-k:,:]=Q
        assert np.all(data[:,Y,:]==signature())
        assert np.all(data[:,k:Y,:]==Q//2) and np.all(data[:,Y+1:-k,:]==Q//2)
        other = data.copy()
        other[:,Y,:]=0
        assert (other==other[:,:,:1]).all() and (other[0]==other[1]).all()
        span = np.quantile(data.astype(float)/Q,[.1,.9],axis=(1,2))
        actions,m,pair = predict(data)
        assert [str(v) for v in m["lo"]]==original["lo"]
        assert [str(v) for v in m["hi"]]==original["hi"]
        assert all([str(v) for v in x]==original["profiles"][name]
                   for name,x in actions.items() if name not in ("raw","short") and not name.endswith("_gs"))
        tests = list(catalogue())
        checks = {w.name:conditions(w,m,pair) for w in tests}
        for name,x in actions.items():
            for w in tests:
                vals = assess(w,name,x,m,checks[w.name])
                observed.append(dict(k=k,**vals))
        detail[k]=dict(sha256=m["sha256"],span=(span[1]-span[0]).tolist(),
                       proposal_sha256=m["proposal_sha256"],profiles=m["profiles"],
                       other_moves=m["proposal_other_rows_moves"],
                       other_l1=m["proposal_other_rows_L1"],
                       diagnostic=[diagnostics(name,x,m) for name,x in actions.items()])
    return dict(stronger_bound=strengthen(m),extra=detail),observed


if __name__=="__main__":
    assert sys.argv[1:] in ([],["--record"])
    detail,tests = run()
    files = {"additional.json":(json.dumps(detail,default=str,indent=2,sort_keys=True)+"\n").encode(),
             "additional.csv":csv_bytes(tests)}
    for name,raw in files.items():
        dest = HERE/name
        if sys.argv[1:]==["--record"] and not dest.exists():
            with dest.open("xb") as f:
                f.write(raw)
        assert dest.read_bytes()==raw,name
        print(name,len(raw),sha256(raw).hexdigest())
    print(detail["stronger_bound"])
    for k,d in detail["extra"].items():
        print(k,d["span"],d["other_moves"])
        for line in d["diagnostic"]:
            if line["method"] in ("raw","short","point_gs","sparse_gs"):
                print(line)
