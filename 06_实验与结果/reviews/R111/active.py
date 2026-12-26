"""R111 active version. Public code plus deterministic operators, no study data."""
import check as old
from check import (np, math, Path, sys, subprocess, hashlib, types, json, ROOT, E026,
                   A, X, Y, N, project, nominal, stress, reference_dual, reference_loss,
                   check, require, err, discount, aligned)
import gc

REV = "9cddbef11df4467f266d82ff501fa5eb188b568d"
TARGET = "active_audit"
OUT = Path(__file__).with_name("active.json")
PINS = {"bank":"746502bac230936c0476400cc92e6bd03aebfacf",
        "engine":"d23d205fbf4a39a3674ba961ce76cdf311c747a1",
        "waves":"5a4130205b75a1b36307e1782ef2465dfb13ab53"}


def activate():
    # R104 dependencies must match both snapshots, not just the working tree.
    for f,pin in old.PINS.items():
        if not f.startswith(E026):
            blob = subprocess.check_output(["git","rev-parse",REV+":"+f],cwd=ROOT)
            require(blob.decode().strip()==pin, f)
    module = types.ModuleType(TARGET)
    module.__path__ = []
    module.__package__ = TARGET
    sys.modules[TARGET] = module
    for key in ("bank","waves","engine"):
        path = E026+key+".py"
        data = subprocess.check_output(["git","show",REV+":"+path],cwd=ROOT)
        require(hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()==PINS[key], key)
        child = types.ModuleType(TARGET+"."+key)
        child.__package__ = TARGET
        sys.modules[child.__name__] = child
        setattr(module,key,child)
        exec(compile(data,path,"exec"),child.__dict__)
    return module.bank, module.waves, module.engine


bank, waves, engine = activate()
COSTS = (math.log(56/.042), math.log(56/.032))


def fixture():
    i,j = np.indices((N,N))
    return (0.09*X-0.13*Y+2.+3*np.cos(2*np.pi*(18*i+21*j)/N+0.73)
            + 4*np.sin(2*np.pi*(22*i-25*j)/N-0.39)
            + 2*np.sin(2*np.pi*(4*i+8*j)/N+0.28)
            + 1.2*np.cos(.29*X-.47*Y))


def frequency_check(y,b):
    labels = [(k,l) for k in range(1,33) for l in range(-32,33) if l]
    require(list(zip(waves.K,waves.J,strict=True))==labels, "FFT ordering")
    require(waves.DIM==2048 and len(set((k%N,l%N) for k,l in labels+
                                       [(-k,-l) for k,l in labels]))==4096, "conjugacy")
    table = waves.covariances()
    ref = np.zeros_like(table)
    q = reference_dual(y-b)
    zdir = np.empty((2048,2))
    coeff = np.empty((2,2048,2))
    radius = math.sqrt(2*math.log(8*2048/.008))
    # Separate phase addition identities, no synthesis using an FFT here.
    def pairs(index):
        kj = np.array(labels)[index]
        f,g = (t[:,None]*A[None,:]*(2*np.pi/N) for t in kj.T)
        cf,sf,cg,sg = np.cos(f),np.sin(f),np.cos(g),np.sin(g)
        outer = lambda a,b: a[:,:,None]*b[:,None,:]
        return np.stack((outer(cf,cg)-outer(sf,sg),outer(sf,cg)+outer(cf,sg)),
                        axis=1)*(math.sqrt(2)/N)
    for start in range(0,2048,32):
        sl = slice(start,start+32)
        atoms = pairs(sl)
        zdir[sl] = np.einsum("naij,ij->na",atoms,y)
        coeff[:,sl] = np.einsum("naij,mij->mna",atoms,q)
        flat = atoms.reshape(32,2,-1)
        check("phase_gram",flat @ flat.swapaxes(-2,-1),np.tile(np.eye(2),(32,1,1)),2e-13)
        check("phase_plane", flat @ old.XY.T, np.zeros((32,2,3)),5e-11)
        d = reference_dual(atoms)
        for e,op in enumerate((nominal,stress)):
            Ld = op(d)
            ref[e,:,sl] = np.einsum("mjaik,mjbik->mjab",Ld,Ld)
    check("phase_covariance",table,ref,1e-18)
    check("phase_analysis",waves.coefficients(y),zdir,5e-12)
    check("phase_adjoint",waves.coefficients(old.op.dual(y-b)),coeff,1e-13)
    v = np.sum((ref @ zdir[...,None])[...,0]*zdir,axis=-1)
    score = np.sum(zdir*coeff,axis=-1)
    keep = {}
    for l,h in ((0.,0.),(1.,1.),(0.,1.),(.2,.7),(.431,.431)):
        vr = np.maximum((1-l)*v[0]+l*v[1], (1-h)*v[0]+h*v[1])
        upper = radius*np.sqrt(vr)
        ids = np.flatnonzero((score-upper>1e-10).all(axis=0))
        _, bound = waves.limits(y,l,h,.008)
        check("phase_radius",bound,upper,5e-12)
        raw, fee, got = waves.pooled(y,b,l,h,.008)
        require(got==list(ids) and len(got)>=2,"phase pool")
        single = (zdir[ids,:,None,None]*pairs(ids)).sum(axis=1)
        check("phase_sum",raw,single.sum(axis=0),1e-11)
        check("phase_fee",fee,upper[:,ids].sum(axis=-1),1e-12)
        check("phase_score",score[:,ids],np.sum(reference_dual(single)*(y-b),axis=(-2,-1)),
              1e-11)
        for t in np.linspace(l,h,5):
            vv = (1-t)*np.sum(nominal(reference_dual(single))**2,axis=(-2,-1))
            vv += t*np.sum(stress(reference_dual(single))**2,axis=(-2,-1))
            require(np.min(upper[:,ids]-radius*np.sqrt(vv))>-1e-11,"interior variance")
        keep[(l,h)] = (single,upper[:,ids],got)
    empty = waves.pooled(y,y,0.,1.,.008)
    require(not empty[0].any() and not empty[1].any() and empty[2]==[], "empty")
    return keep, dict(count=len(labels),radius=radius,
                      selected=keep[(0.,1.)][2], min_eval=float(np.min(np.linalg.eigvalsh(ref))))


def independent(name):
    if name=="hybrid":
        left,right=independent("outer"),independent("inner")
        return np.vstack((left[0],right[0])), np.r_[left[1], right[1]]
    if name in ("low","detail","outer"):
        return old.make_basis(name)
    f = A*math.pi/N
    co = np.cos(f[:,None]*np.arange(-3,4)).mean(axis=1)
    gain = np.outer(co,co)
    resp = (16+12*np.cos(f)+2*np.cos(2*f))/30
    R = np.outer(resp,resp)
    radial = np.sqrt(A[:,None]**2+A[None,:]**2)
    win = np.ones((N,N))
    sat = lambda s: np.minimum(1.,np.maximum(0.,s))
    if name=="inner":
        mask = (radial>0)&(radial<28)
        h = .33*(1-gain)*np.exp(-.5*(math.pi/N*radial)**2)
        win = sat((26-1.5*np.hypot(X,Y))/12)
    if name in ("anti","ring"):
        mask = (radial>0)&(radial<36)&(abs(gain)>.05)
        h = -gain/R
        if name=="ring":
            win = sat((1.5*np.hypot(X,Y)-18)/14)
    if name=="boost":
        mask = (radial>=20)&(radial<37)
        h = (1-gain)*sat((radial-13)/10)*sat((40-radial)/12)
    if name=="east_boost":
        mask = (radial>=20)&(radial<42)&(A[None,:]>=17)
        h = (1-gain)*sat((radial-14)/9)*sat((45-radial)/9)
        h *= (.168/(R*resp[None,:]))**1.5
    ii,jj = np.where(mask)
    U = np.cos(f[:,None]*(A+.5))*math.sqrt(2/N)
    U[0] = 1/math.sqrt(N)
    out = np.empty((len(ii),4225))
    for start in range(0,len(ii),32):
        sl = slice(start,start+32)
        raw = win*U[ii[sl],:,None]*U[jj[sl],None,:]
        out[sl] = project(raw).reshape(-1,4225)*np.sqrt(abs(h[ii[sl],jj[sl]]))[:,None]
    return out,np.sign(h[ii,jj])


def records(y):
    rows, cols, eig, fro = [],[],[],[]
    for key in bank.ACTIVE:
        actual, signs, spectra, sq = bank.bank(key)
        bank.bank.cache_clear()
        w, expected = independent(key)
        check("basis",actual,w,1e-13)
        check("sign",signs,expected,0.)
        col = ((actual @ y.ravel())*signs) @ actual
        cols.append(col.reshape(N,N))
        check("direction",col,w.T @ (expected*(w @ y.ravel())),1e-10)
        eig.append(spectra)
        fro.append(sq)
        del actual
        r = len(w)
        M = np.empty((2,2,r,r))
        for e, op in enumerate((nominal,stress)):
            left = np.empty_like(w)
            right = np.empty((2,*w.shape))
            for start in range(0,r,24):
                sl = slice(start,start+24)
                maps = w[sl].reshape(-1,N,N)
                left[sl] = op(maps).reshape(-1,4225)
                right[:,sl] = op(reference_dual(maps)).reshape(2,-1,4225)*signs[None,sl,None]
            gram = left @ left.T
            for m in range(2):
                M[e,m] = left @ right[m].T
                fro2 = (gram * (right[m] @ right[m].T)).sum()
                check("fro",sq[e,m],fro2,1e-12)
                S = (M[e,m]+M[e,m].T)/2
                check("spec",spectra[e,m],np.linalg.eigvalsh(S),2e-13)
            del left,right,gram,S
        q = reference_dual(col.reshape(N,N))
        vs = np.array([(op(q)**2).sum(axis=(-2,-1)) for op in (nominal,stress)])
        for cost in COSTS:
            beta,pen = engine.schedule([key],[spectra],sq[:,:,None],cost)
            up = engine.envelope(beta,pen,vs[:,:,None],0.,1.)
            for m in range(2):
                spec = spectra[:,m]
                f = sq[:,m]
                b = beta[:,m,0]
                var = vs[:,m]
                k2 = f/b**2
                B = max(*k2,min(3.314*k2[0]*b[0]/b[1],k2[1]*b[1]/(.132*b[0])))
                tr = spec.sum(axis=1)/b
                ell = -max(tr) if max(tr)<0 else min(tr)-B/2
                factor = discount(spec,f,b)
                flag = (max(tr)<0 and r<=360 and ell>=25 and B<=7) or (
                        min(tr)>0 and r<=556 and ell>=28 and B<=4)
                exact = []
                for t in (0.,.41,1.):
                    bt = (1-t)*b[0]+t*b[1]
                    mat = ((1-t)*M[0,m]+t*M[1,m])/bt
                    sign, logdet = np.linalg.slogdet(np.eye(r)-mat)
                    require(sign==1,"sign")
                    fee = bt*(cost-logdet)+((1-t)*var[0]+t*var[1])/(2*bt)
                    exact.append(float(fee))
                new = aligned(spec,b,cost,var)
                require(max(exact)<=new+1e-10 and new<=up[m,0]+1e-10,"segment bound")
                rows.append(dict(name=key,m=m,cal=cost==COSTS[1],r=r,nneg=int(np.sum(signs<0)),
                                 B=float(B),ell=float(ell),T=tr.tolist(),factor=float(factor),
                                 early_quarter=bool(flag),upper=float(up[m,0]),aligned=float(new),
                                 direct_fees=exact))
        print(key, r, [(round(v["factor"],4),v["early_quarter"]) for v in rows[-4:]],flush=True)
        del M,w
        gc.collect()
    stack = np.stack(cols)
    b = old.op.base(y)
    q = old.op.dual(stack)
    c = np.sum(q*(y-b),axis=(-2,-1))
    v = np.stack([np.sum(L(q)**2,axis=(-2,-1)) for L in (old.op.factor,old.op.stress)])
    return rows,(b,stack,c,v,eig,np.stack(fro,axis=-1))


def actions(y, data, keep):
    base,cols = data[:2]
    stats = []
    require(tuple(bank.ACTIVE)==("low","anti","ring","hybrid","boost","detail","east_boost"),
            "active dictionary")
    require(len(old.gd.bank(8))==204, "ray count")
    for mode in engine.MODES:
        out,note = engine.apply(y,bank.ACTIVE,data,mode)
        lo,hi = note["interval"]
        single,bounds,ids = keep[lo,hi]
        require(ids==note["waves"] and note["names"]==[*bank.ACTIVE,"waves"],"selected")
        require(note["wave_delta"]==.008 and note["group_delta"]==.05 and
                note["calibration_delta"]==(.01 if mode=="calibrated" else 0.),"budget")
        check("cost",note["cost"],COSTS[mode=="calibrated"],2e-15)
        w = np.array(note["weights"])
        full = np.concatenate([cols,single])
        expanded = np.r_[w[:-1],np.full(len(ids),w[-1]/len(ids))]
        require(expanded.min()>=0 and expanded.sum()<=1+1e-12,"expanded weights")
        check("weight_mass",expanded.sum(),w.sum(),1e-13)
        step = np.einsum("j,jik->ik",expanded,full)
        check("step",out["update"],base+step,1e-11)
        upper = np.column_stack((np.asarray(note["upper"])[:,:7],bounds.mean(axis=1)))
        check("averaged_fee",np.asarray(note["upper"])[:,-1],bounds.mean(axis=1),1e-13)
        c = np.sum(reference_dual(full)*(y-base),axis=(-2,-1))
        slopes = np.column_stack((c[:,:7],c[:,7:].mean(axis=1)))-upper-1e-10
        check("slopes",note["slopes"],slopes,1e-10)
        slopes_full = c-np.column_stack((upper[:,:7],bounds))-1e-10
        check("expanded_lb",note["lb"],2*slopes_full@expanded-reference_loss(step),1e-10)
        stats.append(dict(mode=mode,interval=[lo,hi],ids=ids,cost=note["cost"],
                          wave_weight=float(w[-1]),sum_weight=float(expanded.sum()),
                          lower=note["lb"]))
    require(any(row["wave_weight"]>0 for row in stats),"vacuous weight test")
    # Negative control: a list equal in entries does not select ACTIVE tuple semantics.
    _,note = engine.apply(y,list(bank.ACTIVE),data,"segment")
    single,bounds,ids = keep[0.,1.]
    check("list_sum",np.asarray(note["upper"])[:,-1],bounds.sum(axis=1),1e-13)
    w = note["weights"]
    require(sum(w[:-1])+w[-1]*len(ids)>2., 'list counterexample')
    return stats, dict(count=len(ids),wave_weight=w[-1],
                       expanded_mass=sum(w[:-1])+w[-1]*len(ids))


def compare(before,after):
    if isinstance(before,dict):
        require(before.keys()==after.keys(),"json keys")
        for k,v in before.items():
            compare(v,after[k])
    elif isinstance(before,list):
        for u,v in zip(before,after,strict=True):
            compare(u,v)
    elif isinstance(before,float):
        require(math.isclose(before,after,abs_tol=2e-10,rel_tol=2e-10),(before,after))
    else:
        require(before==after,(before,after))


def main():
    y = fixture()
    keep,info = frequency_check(y,old.op.base(y))
    rows,data = records(y)
    reports,negative = actions(y,data,keep)
    result = dict(revision=REV,phase=info,rows=rows,adapters=reports,
                  list_control=negative,max_errors=err)
    if sys.argv[1:]==["--record"]:
        with OUT.open("xb") as fp:
            fp.write((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    elif sys.argv[1:]:
        raise ValueError("usage: active.py [--record]")
    compare(json.loads(OUT.read_text(encoding="utf-8")),result)
    print(info, reports, negative, err, sep="\n")


if __name__=="__main__":
    main()
