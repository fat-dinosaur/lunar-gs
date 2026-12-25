"""Input attacks, synthetic same-image opposites and authorization checks."""
from fixture import F, bind, np, save
from terrain import N,P,Q,line,SEED,frame
from itertools import product


def detached_grid():
    # h(0)=0, h(1)=1/128, extend constantly at both ends. Intensity 1 only
    # on subsegments k=0,4 inside [0,1]. U_B=x+h/2+1/128.
    def edge(k):
        return (F(k,16)+F(k,4096)+F(1,128))*P
    assert 0 < edge(0) < edge(5) < P//2
    def measure(fn):
        width = sum(fn(edge(k+1))-fn(edge(k)) for k in (0,4))
        return F(6*Q,8*P)*width
    true,rounded = measure(lambda t:t),measure(round)
    assert true == F(771,2) and rounded == 384 and true-rounded>1
    return dict(actual=true,rounded=rounded,error=true-rounded)


def same_image(inv,base,pred):
    # Period four; absolute heights +4 and -4 yield projections 4 m apart
    # in each camera. Shifts are nonzero in both worlds.
    c1,x1,t,e = line(SEED,"periodic",(5,-6),True,[4096]*41)
    c2,x2,_,_ = line(SEED,"periodic",(5,-6),True,[-4096]*41)
    assert x1==x2 and c1==c2
    obs = np.repeat(np.array(c1,np.int32)[:,None,:],33,axis=1)
    z = np.full((N,N),1/64,np.float64)
    outer = base.scan(*inv.box_bounds(obs)[1],shift_m=("1/16","1/16"))
    assert all(p[0][0]==-1024 and p[-1][1]==1024 for row in outer.rows for p in row)
    off = pred.predict(obs,z,verified_nonempty=True)
    assert all(np.array_equal(off[k],z) for k in ("guard","loose","single"))
    return dict(components=max(len(p) for p in outer.rows[0]),
                proposal_n=int((off["proposal"]!=z).sum()), protected=0)


def reject(inv,base,pred):
    raw,_,_,init,_ = frame(3,"zero",(2,-3))
    failures = []
    def invalid(kind,codes,z,flag,which):
        try:
            pred.predict(codes,z,verified_nonempty=flag)
        except which:
            failures.append(kind)
        else:
            raise AssertionError(kind)
    for typ in (np.int16,np.int64,np.uint32,np.float32):
        invalid(str(typ),raw.astype(typ),init,False,TypeError)
    invalid("masked codes",np.ma.array(raw),init,False,TypeError)
    invalid("masked init",raw,np.ma.array(init),False,TypeError)
    invalid("short",raw[:,:,:-1],init,False,ValueError)
    invalid("mis-shaped",raw,init.T[:-1],False,ValueError)
    invalid("float32-init",raw,init.astype(np.float32),False,TypeError)
    for flag in (0,1,"true",np.bool_(True),None):
        invalid(str(type(flag))+" "+str(flag),raw,init,flag,TypeError)
    for v in (-2147483648,-2,4098,2147483647):
        c = raw.copy()
        c[-1,-1,-1] = v
        invalid(str(v),c,init,False,ValueError)
    for z in (float("nan"),float("inf"),-float("inf"),60+1/64,-60-1/64):
        u = init.copy()
        u[0,-1] = z
        invalid(str(z),raw,u,False,ValueError)

    pure = np.full_like(raw,2048)
    for a,v in ((-1,0),(4097,Q)):
        # These extremes are legal for the public interface alone.
        tight = inv.box_bounds(np.full_like(raw,a))[1]
        assert all((z==v).all() for z in tight)
    for c in (pure,pure.astype(">i4"),pure[:,:,::-1]):
        c.flags.writeable=False
        start = np.full_like(init,60)
        start[:,1::2] = -60
        out = pred.predict(c,start)
        assert np.array_equal(out["proposal"],start)
        assert all(np.array_equal(out[k],start) for k in ("loose","single","guard"))
    # Flat legal no-change case with a nonzero initial; full proposal is not a delta.
    z = np.full_like(init,3/64)
    flat = pred.predict(pure,z,verified_nonempty=True)
    assert all(np.array_equal(flat[k],z) for k in ("proposal","half","loose","single","guard"))
    # Fabricated sensor contradiction and a rigid geometry contradiction. No claims of nonempty.
    for typ in ("sensor","geometry"):
        bad = raw.copy()
        if typ=="sensor":
            bad[0,0] = np.arange(N)%2*Q
            try:
                inv.box_bounds(bad)
            except inv.Inconsistent:
                pass
            else:
                raise AssertionError(typ)
        else:
            bad[0,0,:],bad[1,0,:] = 0,Q
            assert base.scan(*inv.box_bounds(bad)[1],shift_m=("1/16","1/16")).empty
        out = pred.predict(bad,init)
        assert all(np.isnan(out[k]).all() for k in ("lower","upper"))
        assert all(np.array_equal(out[k],init) for k in ("loose","single","guard"))
    return failures


def numeric(base):
    from certified_patch.scan import _q
    nested = F(np.int64(5621900002),np.int64(3307000001))
    h = _q(nested)
    assert type(h.numerator) is type(h.denominator) is int
    assert h*h == F(5621900002**2,3307000001**2)
    # Extreme test of float diagnostics, using an artificial proposal (not from GS).
    z = np.array([[0.,1/64,.5,np.nextafter(.5,0)]],float)
    c = np.nextafter(z,np.inf)
    c[0,0] = 2.**-60
    outer = base.Outer(((((128,256),),)*4,))
    y = base.shorten(outer,z,c,verified_nonempty=True)
    assert (y>z).tolist()==[[True,True,False,True]]
    # Truth 1 is contained; rounding in floating errors can erase a real decrease.
    assert abs(1-y[0,0])==1 and F.from_float(float(y[0,0]))>0
    assert np.array_equal(base.shorten(outer,z,c),z)
    for v in (np.nan,np.inf,-np.inf):
        assert np.array_equal(base.shorten(outer,z,np.full_like(c,v),verified_nonempty=True),z)
    return dict(artificial_change=F.from_float(float(y[0,0])),reported_delta=0)


if __name__ == "__main__":
    inv,base,pred,relief = bind(solver=True)
    obj = dict(detached=detached_grid(),numeric=numeric(base),opposites=same_image(inv,base,pred),
               rejected=reject(inv,base,pred))
    print(obj)
    save("api_checks",obj)
