"""Additional tests after finding abstract ties. No solver or experimental input."""
from fractions import Fraction as F
from itertools import product
from examples import DEN,S,N,C,STAR,ZERO,graph,failures,all_truths_ok,line,boxes
from check import signmerge,record,move
import sys


def tilted():
    """33-column test with a 1/64 along-row initial tilt and nonzero box widths."""
    z = tuple(j-C for j in range(N))
    B = tuple((a+6,a+8) if j==14 else (a-8,a-6) if j==15 else (a-1,a+1)
              for j,a in enumerate(z))
    assert all_truths_ok(B)
    p = tuple(a+u for a,u in zip(z,line(0,{14:12,15:-5})))
    r = tuple(a+u for a,u in zip(z,line(0,{14:5,15:-12})))
    w = signmerge(z,p,r)
    assert all(not failures(x,z,B,q=2) for x in (p,r))
    assert failures(w,z,B,q=2)==[("slope",14,15)]
    assert graph(z,B,STAR,S,2,DEN)[2]==w
    g = graph(z,B,STAR,S,1,DEN)[2]
    assert not failures(g,z,B,q=1)
    assert move(z,g)==12
    assert move(z,p)==move(z,r)==17
    assert move(z,signmerge(z,p,r,False))==10
    return dict(z=z,box=B,A=p,B_action=r,join=w,onefold=g,sum_optimum=17)


def continuum():
    """Substitute in exact fractional continuous cameras, object x in [-1,33]."""
    D = F(1,16)
    def h(x):
        # Bounded continuous 1/4-Lipschitz function on all of R.
        return min(F(15,4),max(-F(15,4),(x-16)/4))
    def grey(x):
        return int(7<=x<19 or x>=23)
    count=0
    height_pairs=0
    closed=0
    for da,db in product((F(-1,16),F(-1,128),F(0),F(1,128),F(1,16)),repeat=2):
        shift = -(da+db)/2
        gauges=[]
        for s in (-1,1):
            eta=db-da+s*2*D
            a,b=da+shift+eta/2,db+shift-eta/2
            assert (a,b)==(s*D,-s*D)
            def mapped(x):
                return h(x+shift)+eta
            # Check every grid node, translated material break, and midpoints.
            for x in [F(j,2) for j in range(-2,67)]+[v-shift for v in (7,19,23)]:
                orig=x+shift
                assert abs(mapped(x))<=4
                for sign,d,updated in ((-1,da,a),(1,db,b)):
                    assert x+sign*mapped(x)/2+updated==orig+sign*h(orig)/2+d
                    shifted_grey=int(7-shift<=x<19-shift or x>=23-shift)
                    assert shifted_grey==grey(orig)
                    count+=1
            gauges.append(tuple(mapped(F(j)) for j in range(N)))
        # Test boxes given by the two witnesses alone, not a claim that
        # these are the full physical outer sets. Wider boxes still overlap.
        lo,hi=gauges
        assert all(b-a==4*D for a,b in zip(lo,hi))
        assert all(max(lo[i],lo[i+1])<=min(hi[i],hi[i+1]) for i in range(N-1))
        height_pairs+=N-1
        den=1024
        B = tuple((int(a*den),int(b*den)) for a,b in zip(lo,hi))
        assert all(F(a,den)==lo[i] and F(b,den)==hi[i] for i,(a,b) in enumerate(B))
        for z in (ZERO,tuple((j-C)*16 for j in range(N))):
            assert not graph(z,B,STAR,den//4,2,den)[3]
            closed+=1
    return dict(camera_pairs=25,projection_identities=count,overlap_checks=height_pairs,
                q2_greatest_checks=closed)


def overlapped_failure_of_accuracy():
    B=boxes((8,24),{})
    _,_,g1,bad1=graph(ZERO,B,STAR,S,1,DEN)
    _,_,g2,bad2=graph(ZERO,B,STAR,S,2,DEN)
    assert all_truths_ok(B) and not bad1 and not bad2
    assert set(g1)=={8} and set(g2)=={16}
    assert not failures(g1,ZERO,B,q=2)
    assert all(abs(8-b)>abs(8-a) for a,b in zip(g1,g2))
    return dict(box=(8,24),truth=8,q1_per_cell=8,q2_per_cell=16)


if __name__=="__main__":
    assert sys.argv[1:] in ([],["--record"])
    record("extensions.json",dict(tilted_ticks64=tilted(),gauge=continuum(),
                                   overlap_ticks64=overlapped_failure_of_accuracy()))
