"""R305. Conditional and unconditional transitions on the same locked addresses."""
import numpy as np
from predict import LOWS, MISSING, RANGES, need


def count(*masks):
    a = masks[0]
    for x in masks[1:]:
        a = a & x
    return int(np.count_nonzero(a))


def mean(total,n):
    return total/n if n else None


def transition(area,domain,arm,q,old,new,dt,zt,fb,common):
    lo,hi = RANGES[arm]
    # For fixed, q includes all Q (including both unsupported and newly supported).
    # For nine, q is restricted to the intersection of all nine supports.
    orig = q & old.valid
    pair = orig & new.valid
    lost = orig & ~new.valid
    gain = q & ~old.valid & new.valid
    fixed = count(orig)
    miss = count(lost)
    saved = count(pair,old.gross,~new.gross)
    fresh = count(pair,~old.gross,new.gross)
    unanswered_good = count(lost,~old.gross)
    zold = float(old.err[pair].sum())
    znew = float(new.err[pair].sum())
    n = count(pair)
    fine = pair & old.fine
    # Reachability is a necessary range test, not a claim about OpenCV's outputs.
    outside = (dt<lo)|(dt>hi)
    impossible = (zt>fb/lo+1.)|(zt<fb/hi-1.)
    row = dict(area=area,domain=domain,arm=arm,q=count(q),n=fixed,
               fine=count(orig,old.fine),gross=count(orig,old.gross),nine=count(q,common),
               covered=count(q,new.valid),overlap=n,added=count(gain),added_gross=count(gain,new.gross),
               added_fine=count(gain,new.fine),lost=miss,lost_fine=count(lost,old.fine),
               lost_mid=count(lost,~old.fine,~old.gross),lost_gross=count(lost,old.gross),
               **{key:count(orig,new.code==v) for v,key in MISSING.items()},
               ref_below=count(orig,dt<lo),ref_above=count(orig,dt>hi),
               outside=count(orig,outside),outside_gross=count(orig,outside,old.gross),
               impossible=count(orig,impossible),impossible_oldgood=count(orig,impossible,~old.gross),
               same=count(pair,new.code==old.code),pair_gross=count(pair,new.gross),
               remain=count(pair,old.gross,new.gross),rescued=saved,to_fine=count(pair,old.gross,new.fine),
               new=fresh,from_fine=count(fine,new.gross),fine_kept=count(fine,new.fine),
               fine_lost=count(orig,old.fine,~new.fine),at_low=count(pair,new.code==lo*16),
               low_gross=count(pair,new.edge,new.gross),
               edge_from_nonedge=count(pair,new.edge,new.gross,~(old.edge&old.gross)),
               high_gross=count(pair,new.gross,new.code>=(hi-1)*16),
               pair_delta=fresh-saved,failures=count(pair,new.gross)+miss,
               failure_delta=fresh+unanswered_good-saved,
               old_sum_m=zold,new_sum_m=znew,pair_fine=count(fine),
               old_fine_sum_m=float(old.err[fine].sum()),new_fine_sum_m=float(new.err[fine].sum()))
    validate_summary(row)
    return row


def validate_summary(r):
    need(r["n"]==r["overlap"]+r["lost"] and r["covered"]==r["overlap"]+r["added"],"support")
    need(r["lost"]==sum(r[k] for k in MISSING.values())==
         r["lost_fine"]+r["lost_mid"]+r["lost_gross"],"lost")
    need(r["gross"]==r["lost_gross"]+r["rescued"]+r["remain"],"original")
    need(r["failures"]-r["gross"]==r["failure_delta"] and
         r["pair_gross"]==r["remain"]+r["new"]==r["pair_delta"]+r["gross"]-r["lost_gross"],
         "failures")
    need(r["fine"]==r["fine_kept"]+r["fine_lost"]==r["pair_fine"]+r["lost_fine"],"fine")
    need(r["domain"]!="nine" or r["q"]==r["nine"]==r["n"]==r["covered"],"common")


def rates(r):
    for name in ("old_","new_"):
        for key,n in (("","overlap"),("fine_","pair_fine")):
            r[name+key+"mae_mm"] = mean(1000*r[name+key+"sum_m"],r[n])


def edge_row(area,domain,arm,base,old,v,dt):
    low,_ = RANGES[arm]
    keep = base & v.valid
    follow = keep & v.edge
    stable = keep & (abs(v.code-old.code)<=16)
    residual = keep & ~follow & ~stable
    row = dict(area=area,domain=domain,arm=arm,n=count(base),covered=count(keep),
               old64=count(base,old.code==64*16),missing=count(base,~v.valid),
               follow=count(follow),at_min=count(keep,v.code==low*16),
               follow_gross=count(follow,v.gross),stable=count(stable),
               stable_gross=count(stable,v.gross),exact=count(keep,v.code==old.code),
               other=count(residual),other_gross=count(residual,v.gross),
               gross=count(keep,v.gross),rescued=count(keep,~v.gross),fine=count(keep,v.fine),
               ref_out=count(base,(dt<low)|(dt>RANGES[arm][1])),
               dropped_below_old=count(keep,v.code<64*16),
               shift_sum_px=float((v.code[keep].astype(float)-old.code[keep]).sum()/16),
               old_sum_m=float(old.err[keep].sum()),new_sum_m=float(v.err[keep].sum()))
    need(row["covered"]==row["follow"]+row["stable"]+row["other"] and
         row["n"]==row["gross"]+row["rescued"]+row["missing"] and
         row["gross"]==row["follow_gross"]+row["stable_gross"]+row["other_gross"],"edge")
    return row


def responses(states):
    """Partition the original near-minimum gross cohort by the two H decreases."""
    old = states["base"]
    a,b = states["H32"],states["H48"]
    both = a.valid & b.valid
    follow = a.edge & b.edge
    stable = both & (abs(a.code-old.code)<=16) & (abs(b.code-old.code)<=16)
    stay_bad = stable & a.gross & b.gross
    weak = (~a.valid) & (~b.valid)
    masks = dict(follow=follow,stable_bad=stay_bad,rest_live=both&~follow&~stay_bad,
                 one_missing=~both&~weak,both_missing=weak)
    need(np.all(sum(x.astype(np.int8) for x in masks.values())==1),"response partition")
    return masks


def pathway(area,domain,base,states,types):
    a,b = states["H32"],states["H48"]
    old = states["base"]
    f = types["follow"]
    also = states["N32"].edge & states["N48"].edge
    allh = f & states["H80"].edge & states["H96"].edge
    alln = also & states["N80"].edge & states["N96"].edge
    row = dict(area=area,domain=domain,n=count(base),at64=count(base,old.code==1024),
               **{key:count(base,v) for key,v in types.items()},
               follow_from64=count(base,f,old.code==1024),follow_both_exact=count(base,
                   a.code==32*16,b.code==48*16),follow_both_bad=count(base,f,a.gross,b.gross),
               both_live=count(base,a.valid,b.valid),both_rescued=count(base,a.valid,b.valid,
                   ~a.gross,~b.gross),both_fine=count(base,a.fine,b.fine),
               either_near_old=count(base,(abs(a.code-old.code)<=16)|(abs(b.code-old.code)<=16)),
               both_near_old=count(base,abs(a.code-old.code)<=16,abs(b.code-old.code)<=16),
               both_exact_old=count(base,a.code==old.code,b.code==old.code),
               n_follow=count(base,also),both_families=count(base,f,also),
               all_h=count(base,allh),all_n=count(base,alln),all_eight=count(base,allh,alln))
    need(row["n"]==sum(row[k] for k in types),"pathway")
    return row


def comparison(area,m,scope,q,h,n):
    joint = q & h.valid & n.valid
    a = dict(area=area,low=m,origin=scope,n=count(q),joint=count(joint),
             h_only=count(q,h.valid,~n.valid),n_only=count(q,n.valid,~h.valid),
             neither=count(q,~h.valid,~n.valid),same=count(joint,h.code==n.code),
             within1=count(joint,abs(h.code-n.code)<=16),
             h_follow=count(q,h.edge),n_follow=count(q,n.edge),both_follow=count(q,h.edge,n.edge),
             h_gross_only=count(joint,h.gross,~n.gross),n_gross_only=count(joint,n.gross,~h.gross))
    need(a["n"]==a["joint"]+a["h_only"]+a["n_only"]+a["neither"],"arm agreement")
    return a


def analyze(regions,states,dt,zt,fb):
    old = states["base"]
    common = np.logical_and.reduce([v.valid for v in states.values()])
    types = responses(states)
    tables = dict(transition=[],edge=[],pathways=[],agreement=[])
    for area,region in regions.items():
        for name,q in (("fixed",region),("nine",region&common)):
            base = q & old.edge & old.gross
            tables["pathways"].append(pathway(area,name,base,states,types))
            for arm,v in states.items():
                tables["transition"].append(transition(area,name,arm,q,old,v,dt,zt,fb,common))
                if arm!="base":
                    tables["edge"].append(edge_row(area,name,arm,base,old,v,dt))
        for m in LOWS:
            for kind,sel in (("original",old.valid),("edge",old.edge&old.gross)):
                tables["agreement"].append(comparison(area,m,kind,region&sel,states[f"H{m}"],
                                                       states[f"N{m}"]))
    return tables
