"""Direct witnesses and exact multiples for the disk/annulus and slope-only examples."""
from fractions import Fraction as F
from itertools import product
from geometry import (X,Y,I,O,DEN,np,check,disk,check_move,bounds,row_envelopes,
                      box_disk,between)


def ticks(value):
    return str(F(int(value),DEN))


def simplex():
    z = X+Y-32
    r = np.maximum(abs(X-16),abs(Y-16))
    a = np.where(r <= 4, 4, 0)
    a.ravel()[I[12]] = 0
    a[16,[15,17]] = 8
    b = a.copy()
    b.ravel()[O[12]] = 1
    check(abs(z+a)<=256,"low")
    check(abs(z+b)<=256,"high")
    check((z+b)[:,1:]-(z+a)[:,:-1]<=16,"all right slopes")
    check((z+b)[:,:-1]-(z+a)[:,1:]<=16,"all left slopes")
    lo,hi = box_disk(a,b)
    added = [len(set(idx)-set(I[12])) for j,idx in enumerate(I) if j!=12]
    check(min(added)==5 and lo[12]==3*216, "disk overlap")
    u,w,*_ = bounds(z+a,z+b)
    check((u==lo)&(w==hi), "slope extremes")
    moves = []
    for i,j in product(range(9),repeat=2):
        v = np.zeros_like(z)
        v[16,[15,17]] = [i,j]
        ok = np.all(between(disk(v),lo,hi))
        check(ok == (i+j<=3),"triangle")
        if ok:
            check_move(v,z,a,b,lo,hi)
            moves.append((i,j))
    check(len(moves)==10, "count")
    v = np.zeros_like(z)
    v[16,[15,17]] = 8
    check_move(v,z,a,b)
    check(disk(v)[12]==16*216 and disk(b)[12]==3*216,"raw maximum failure")
    return dict(central_min_ticks=ticks(lo[12]), central_max_ticks=ticks(hi[12]),
                min_new_disk_cells=min(added), lattice_projection=moves,
                unguarded_error_ratio="13/3")


def slope_unlock():
    z = X+Y-32
    a = np.where((abs(Y-16)<=4)&(Y!=16),8,0)
    b = a.copy()
    b[16,:] = 240
    check(np.max(abs(z+b)) <= 256,"height")
    pa,pb = row_envelopes(z+a,z+b)
    check((pa==z+a)&(pb==z+b), "already propagated")
    lo,hi = box_disk(a,b)
    l,h,minimizers,maximizers = bounds(pa,pb)
    check((l>=lo)&(h<=hi), "nested")
    check(lo[12]<0<hi[12] and l[12]>0, "unlocked")
    move = np.where(a!=0,1,0)  # half ticks
    check_move(move,2*z,2*a,2*b,2*l,2*h,b=32,cap=512)
    check(disk(move)>0, "strict across 25")
    return dict(central_box_ticks=[ticks(lo[12]),ticks(hi[12])],
                central_joint_ticks=[ticks(l[12]),ticks(h[12])],
                central_move_ticks=str(F(int(disk(move)[12]),2*DEN)),
                min_gain_all_ticks=str(F(int(disk(move).min()),2*DEN)),
                min_slack_all_ticks=str(F(int((2*l-disk(move)).min()),2*DEN)),
                ring_residual_at_min=(minimizers[12,16,[2,3,29,30]]-z[16,[2,3,29,30]]).tolist())


def brute():
    """3-value, 5-column exhaustive check independent of the large mask formulas."""
    n = 5
    values = np.array(list(product(range(3),repeat=n)))
    values = values[(abs(np.diff(values,axis=1))<=1).all(1)]
    choices = [(a,b) for a in range(3) for b in range(a,3)]
    # Both 1 and 3 inner cells. Two negative leaves, strictly less total weight.
    W = np.array([[-1,0,3,0,-1], [-1,3,3,3,-1]])
    legal = empty = 0
    for box in product(choices,repeat=n):
        lo,hi = np.array(box).T
        ok = ((values>=lo)&(values<=hi)).all(1)
        try:
            a,z = row_envelopes(lo[None,:],hi[None,:],1)
        except ValueError:
            check(not ok.any(),"false rejection")
            empty += 1
            continue
        check(ok.any(), "false acceptance")
        legal += 1
        for w in W:
            low,high = z.copy(),a.copy()
            for i in np.flatnonzero(w>0):
                cost = abs(np.arange(n)-i)
                low = np.minimum(low,a[0,i]+cost)
                high = np.maximum(high,z[0,i]-cost)
            objective = values[ok] @ w
            check(low @ w == objective.min(),"min")
            check(high @ w == objective.max(),"max")
    return dict(nonempty=legal,empty=empty,extremes_checked=4*legal)


if __name__=="__main__":
    print(simplex(),slope_unlock(),brute())
