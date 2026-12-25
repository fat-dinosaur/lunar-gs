"""Exhibit a data-only joint contradiction that survives all disclosed outer sets."""
from fixture import np, F, bind, save
from terrain import frame,Q


def main():
    inv,base,guard,_ = bind(solver=True)
    c,_,_,z,_ = frame(2,"pit",(-8,-8))
    c[0,0,:],c[1,0,:] = 1408,2688
    # Certified scanner admits the entire prior for the conflicting row.
    for width_a in (1,2,4,8):
        for width_b in (1,2,4,8):
            limit = (F(9,7)*width_a+width_b)*F(11,32)
            assert limit >= min(F(7,9)*width_a,width_b)
    coarse,tight = inv.box_bounds(c)
    for boxes,widths in ((coarse,(1,2,4,8)),(tight,(1,)),(tight,(1,2,4,8))):
        outer = base.scan(*boxes,shift_m=("1/16","1/16"),scales=widths)
        assert not outer.empty and all(t==((-1024,1024),) for t in outer.rows[0])
    out = guard.predict(c,z)
    assert all(np.isfinite(a).all() for a in out.values())
    assert all(np.array_equal(out[key],z) for key in ("loose","single","guard"))
    # Do not assert verified_nonempty here. Infer the number of changes that
    # misuse of that switch would allow using the unconditional diagnostic fields.
    proposal = out["proposal"]
    moved = ((proposal>z)&(out["lower"]>z))|((proposal<z)&(out["upper"]<z))
    assert not moved[0].any()
    # Any contracted scene covers x in [2,30] in both detectors.
    measured = F(33*(2688-1408),Q)
    minimum = measured-F(1,2)-F(66,Q)
    allowed = 33-28*F(7,8)
    assert minimum > allowed
    print("joint gap",minimum-allowed,"potential movement if misused",moved.sum())
    return dict(measured=measured,required_clean_gap=minimum,maximum_clean_gap=allowed,
                contradiction=minimum-allowed,hypothetical_if_misused=int(moved.sum()))


if __name__ == "__main__":
    save("conflict",main())
