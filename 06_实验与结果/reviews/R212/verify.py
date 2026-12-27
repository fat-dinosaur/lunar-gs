"""R212. A single fixed first round, both third views, an entire closed lighting arc."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from interval import (I,S,SOURCE,ONE,TWO,R,add,sub,mul,dot,norm,need,number,exp_pos,third,emit)


G = sub(TWO.g,ONE.g)
C = -1/dot(G,sub(ONE.a,TWO.a))
need(C.l>0,"positive Hessian")
EPS = I(".01")
U = I(".0095")
V = I(".0087")
TAU = I(".037")
VP = I(".00995")
TAUP = I(".0394")


def H(v):
    return mul(C*dot(G,v),G)


def size(x,y):
    return I.raw(max(x.l,y.l),max(x.h,y.h))


def log_abs(x,y):
    """|log(x/y)| by integrating 1/t; positive arguments only."""
    need(min(x.l,y.l)>0,"log domain")
    delta = abs(x-y)
    return I.raw((delta/size(x,y)).l,(delta/I.raw(min(x.l,y.l),min(x.h,y.h))).h)


def remainder(x,y):
    """Second-order term via the norm of the symmetrized rank-one product."""
    m = R*size(norm(x),norm(y))
    need(m.h<S,"log")
    diff,total = sub(x,y),add(x,y)
    second = R.sq()*(norm(diff)*norm(total)+abs(dot(diff,total)))/4
    higher = R*norm(diff)*m.sq()/(1-m)
    return second+higher


def residual(beam):
    """Upper enclosure for |r_j-r_1-F(P_j X)+F(P_1 X)|."""
    slope = R*norm(sub(sub(beam.g,ONE.g),H(sub(beam.a,ONE.a))))
    numerator = remainder(beam.b,ONE.b)
    denominator = remainder(beam.w,ONE.w)
    shift = abs(dot(beam.a,H(beam.a))-dot(ONE.a,H(ONE.a)))/512
    return slope,numerator,denominator,shift


def old_budget():
    parts = residual(TWO)
    gap = sum(parts)
    flat = log_abs(ONE.D,TWO.D)
    need((U+gap).h<EPS.l and (V+flat).h<EPS.l and VP.h<EPS.l,"first round")
    for tau,v in ((TAU,V),(TAUP,VP)):
        need(0<(tau-U-v).l and (tau-U-v).h<2*EPS.l,"final round")
    # F = C (G.u)^2 / 2048, |u_i| <= 66 in all old/new comparisons.
    Fmax = C*(66*(abs(G[0])+abs(G[1]))).sq()/2048
    r1 = R*norm(ONE.g)/(1-R*size(norm(ONE.b),norm(ONE.w)))
    need(ONE.D.l>S,"normalization")
    contrast = [exp_pos(Fmax+2*(r1+U)),ONE.D*exp_pos(Fmax+2*V),exp_pos(Fmax+2*VP)]
    need(max(x.h for x in contrast)<I("6.1").l,"contrast")
    return dict(old_residual_parts=[number(x.h) for x in parts],old_residual=number(gap.h),
                old_log_ratio=number(flat.h),old_hill_bound=number((U+gap).h),
                old_plane_bound=number((V+flat).h),old_pure_plane=number(VP.h),
                final_mixed=number((TAU-U-V).h),final_pure=number((TAUP-U-VP).h),
                F_bound=number(Fmax.h),contrast_upper=[number(x.h) for x in contrast])


def partition(sign):
    records = []
    cut = I(".562").l
    lo,hi = I(".35").l,I(".58").h
    def cover(left,right,depth):
        beam = third(I.raw(left,right),sign)
        need(all(norm(sub(beam.a,obj.a)).h<S for obj in (ONE,TWO)),"66 m pad")
        err = sum(residual(beam))
        delta = log_abs(ONE.D,beam.D)/2
        mixed = (err-delta).h
        pure = left>=cut
        if mixed<TAU.l and (not pure or err.h<TAUP.l):
            records.append((sign,left,right,depth,err.h,delta.l,mixed,int(pure)))
            return
        mid = (left+right)//2
        need(left<mid<right and depth<24,("undecided interval",sign,left,right,mixed))
        cover(left,mid,depth+1)
        cover(mid,right,depth+1)
    cover(lo,cut,0)
    cover(cut,hi,0)
    need(records[0][1]==lo and records[-1][2]==hi and
         all(x[2]==y[1] for x,y in zip(records,records[1:])),"arc coverage")
    need(first(records,True)[1]==cut,"pure coverage")
    return records


def first(rows,pure):
    return next(x for x in rows if x[-1]==pure)


def run():
    info = dict(vectors=SOURCE,scale=S,R=R.pair(),
                H=[[x.pair() for x in mul(C*g,G)] for g in G],old=old_budget())
    need(norm(sub(ONE.a,TWO.a)).h<S,"original padding")
    csv = ["sign,left,right,depth,residual_upper,half_log_lower,mixed_upper,pure_verified"]
    for sign in (1,-1):
        rows = partition(sign)
        info[str(sign)] = dict(cells=len(rows),depth=max(x[3] for x in rows),
            mixed_upper=number(max(x[6] for x in rows)),
            pure_upper=number(max(x[4] for x in rows if x[-1])),
            pure_cells=sum(x[-1] for x in rows),
            at_578=number(sum(residual(third(I(".578"),sign))).h))
        for s,left,right,depth,err,d,mix,pure in rows:
            csv.append(",".join(map(str,(s,number(left),number(right),depth,
                                         number(err),number(d),number(mix),pure))))
    return {"certificate.json":info,"cells.csv":"\n".join(csv)+"\n"}


if __name__=="__main__":
    emit(run())
