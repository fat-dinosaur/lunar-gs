"""Near-zero contradictions and boundary slack. Search prefilter is never trusted."""
from fixture import np, F, bind, save
from poly import exact, constant, prefix
from itertools import product
from random import Random


def search(target):
    # Deterministic adversarial prefix, only the first few codes are nonzero.
    # First prefilter in floating point, then verify every claim on integer API
    # and exact rational projection. A missed candidate only weakens the search.
    rng = Random(350271)
    first = list(product(range(10),repeat=4))
    second = [(rng.randrange(508,540),rng.randrange(6),rng.randrange(25),rng.randrange(6))
              for _ in range(4000)]
    allcases = np.zeros((len(first)+len(second),33),dtype=np.int64)
    allcases[:,:4] = first+second
    w = np.array(target.ADJ,dtype=float)/float(target.DET)
    lower = 8*allcases@w.T - 8*np.abs(w).sum(axis=1) - 4096*np.maximum(w[:,[0,-1]],0).sum(axis=1)
    upper = 8*allcases@w.T + 8*np.abs(w).sum(axis=1) - 4096*np.minimum(w[:,[0,-1]],0).sum(axis=1)
    lo,hi = np.maximum(lower,0),np.minimum(upper,4096)
    def sums(a,pad):
        x = np.pad(a,((0,0),(1,1)),constant_values=pad)
        return x[:,2:]+x[:,:-2]
    for _ in range(16):
        lo,hi = (np.maximum(lo,(8*(allcases-1)-sums(hi,4096))/6),
                 np.minimum(hi,(8*(allcases+1)-sums(lo,0))/6))
    shortlist = allcases[(lo<=hi+1e-4).all(axis=1)]
    # The fifth observation is zero. Its left neighbor x3 must therefore be <=8.
    attempts = 0
    for row in shortlist:
        attempts += 1
        if prefix(row[:5]) is None:
            try:
                result = target.box_bounds(constant(row))[1]
            except target.Inconsistent:
                continue
            assert not exact(row)
            return dict(tested=attempts,candidates=len(shortlist),prefix=row[:5].tolist(),
                        received=[p[0,0,:6].tolist() for p in result])
    return dict(tested=attempts,candidates=len(shortlist),prefix=None)


def main():
    inv,base = bind()
    row = [512]+[0]*32
    z = exact(row)[0]
    a,b = [int(x[0,0,0]) for x in inv.box_bounds(constant(row))[1]]
    assert z==(0,8) and (a,b)==(0,684)
    bad = search(inv)
    if bad["prefix"] is not None:
        c = constant(bad["prefix"]+[0]*28)
        tight = inv.box_bounds(c)[1]
        g = base.scan(*tight,shift_m=("1/16","1/16"))
        bad["scan_empty"] = g.empty
    print("admission",bad)
    return dict(first=(a,b),exact=z,admission=bad)


if __name__ == "__main__":
    save("edge",main())
