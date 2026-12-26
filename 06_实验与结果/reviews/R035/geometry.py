"""Independent symmetric-camera elimination, without the production difference array."""
from fixture import np, F, bind, save
from terrain import frame,Q
from itertools import product
from functools import lru_cache

C,T = 1024,256
R = 896


def groups(lo,hi):
    for width in (1,2,4,8):
        for j in range(34-width):
            D = sum(int(v) for v in hi[j:j+width])
            E = width*Q-sum(int(v) for v in lo[j:j+width])
            yield 2*j-1,2*(j+width)-1,width,D,E


def equations(low,high):
    # We keep 1/896 tick subunits to the end. Camera exchange negates t.
    rays = [list(groups(a,b)) for a,b in zip(low,high)]
    for flip in (0,1):
        for left,right in product(rays[flip],rays[1-flip]):
            l,r,w,A,I = left
            c,d,v,B,J = right
            e = min(9*A+7*J,9*I+7*B)
            if 9*e >= 49*Q*w or e >= 7*Q*v:
                continue
            low0 = R*(16*(9*c-7*r)+32)+9*e
            low1 = R*(16*(7*c-9*r)+32)+7*e
            hi0 = R*(16*(9*d-7*l)-32)-9*e
            hi1 = R*(16*(7*d-9*l)-32)-7*e
            if low0 < hi0 and low1 < hi1:
                yield low0,low1,hi0,hi1,flip


def allowed(eq,x):
    cuts = []
    loss = 0
    for a,b,c,d,flip in eq:
        shift = R*64*x
        left,right = max(a-shift,b+shift),min(c-shift,d+shift)
        if flip:
            left,right = -right,-left
        if left >= right or left >= C*R or right <= -C*R:
            continue
        l,u = -(-left//R), right//R
        loss = max(loss,R*l-left,right-R*u)
        if l<u:
            cuts.append((l,u))
    # Direct complement of a union of strict intervals preserves every contact.
    result = []
    cursor = -C
    for l,u in sorted(cuts):
        if cursor>C:
            break
        if l>=cursor:
            result.append((cursor,l))
        cursor = max(cursor,u)
    if cursor <= C:
        result.append((cursor,C))
    return tuple(result),loss


def boolgrid(row):
    bools = np.zeros((33,4*C+1),dtype=bool)
    for j,pieces in enumerate(row):
        for a,b in pieces:
            assert -C<=a<=b<=C
            bools[j,2*(C+a):2*(C+b)+1] = True
    return bools


def chain(row):
    states = boolgrid(row)
    for idx,sign in ((range(1,33),1),(range(31,-1,-1),-1)):
        for j in idx:
            dilation = np.pad(states[j-sign],(129,128)).cumsum()
            states[j] &= dilation[257:]>dilation[:-257]
    return states


def check(inv,base):
    checks,rawmulti,nparts,corner = 0,0,0,0
    peak=0
    summary = []
    for i,pair in enumerate([(-8,8),(8,-8),(2,7),(-7,-1)]):
        data,x,h,z,eps = frame(i,"mixed",pair)
        coarse,tight = inv.box_bounds(data)
        # Keep a single row of each different texture in this synthetic experiment.
        lo,hi = [v[:,:9,:] for v in tight]
        ab = base.scan(lo,hi,linked=False,shift_m=("1/16","1/16"))
        linked = base.propagate(ab)
        rev = base.scan(lo[::-1],hi[::-1],shift_m=("1/16","1/16"))
        loose = base.scan(*[v[:,:9,:] for v in coarse],shift_m=("1/16","1/16"))
        single = base.scan(lo,hi,scales=(1,),shift_m=("1/16","1/16"))
        for j in range(9):
            pieces = []
            eq = list(equations(lo[:,j],hi[:,j]))
            for k in range(33):
                intervals,slack = allowed(eq,k)
                peak = max(peak,slack)
                assert intervals == ab.rows[j][k]
                check = any(4*a<=h[j,k]<=4*b for a,b in intervals)
                assert check
                rawmulti += int(len(intervals)>1)
                corner += sum(int(a==b) for a,b in intervals)
                pieces.append(intervals)
            state = chain(pieces)
            assert np.array_equal(state,boolgrid(linked.rows[j]))
            assert np.array_equal(state[:,::-1],boolgrid(rev.rows[j]))
            for wider in (loose,single):
                assert not (state & ~boolgrid(wider.rows[j])).any()
            nparts += sum(len(x)>1 for x in linked.rows[j])
            checks += state.size
            summary.append((i,j,len(eq),int(state.sum())))
    assert peak<R
    return dict(queries=36*33,halfslots=checks,multi_before=rawmulti,multi_after=nparts,
                singletons=corner,max_round_m=F(peak,R*T),rows=summary)


def exact_endpoints(base):
    # Independent open-interval membership for every half tick.
    from random import Random
    r = Random(350271)
    cnt = 0
    singleton = 0
    from certified_patch.scan import _remaining
    for i in range(250):
        cap = r.randint(0,20)
        knots = np.array([(r.randint(-30,30),r.randint(-30,30)) for _ in range(i%19)]
                         +[(-4,0),(0,7)],dtype=np.int64)
        got = _remaining(knots[:,0],knots[:,1],cap)
        for t in range(-2*cap,2*cap+1):
            assert any(2*l<=t<=2*u for l,u in got) == (not any(2*a<t<2*b for a,b in knots))
            cnt+=1
        singleton += sum(a==b for a,b in got)
    assert singleton > 0
    return dict(points=cnt,singletons=singleton)


if __name__ == "__main__":
    inv,base = bind()
    result = check(inv,base)
    result["contacts"] = exact_endpoints(base)
    print({k:v for k,v in result.items() if k!="rows"})
    save("geometry",result)
