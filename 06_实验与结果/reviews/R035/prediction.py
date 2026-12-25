"""Frozen production path on fresh images, with independent witness checks."""
from fixture import np, save, bind, F
from terrain import Q,N,P,frame,line,SEED,SHIFTS
from itertools import combinations, product
from hashlib import sha256

KEYS = ["proposal","half","loose","single","guard","lower","upper"]


def canonical(out,z,codes):
    assert set(out)==set(KEYS)
    for val in out.values():
        assert val.shape==z.shape and val.dtype==np.float64
        assert not np.shares_memory(val,z) and not np.shares_memory(val,codes)
    for v,w in combinations(out.values(),2):
        assert not np.shares_memory(v,w)
    assert np.array_equal(out["half"],(z+out["proposal"])/2)


def inspect(out,truth,init):
    h = truth/1024
    a,b = out["lower"],out["upper"]
    c = out["proposal"]
    assert all(np.isfinite(v).all() for v in out.values())
    assert ((-4<=a)&(a<=h)&(h<=b)&(b<=4)).all()
    assert (a*256 % 1 == 0).all() and (b*256 % 1==0).all()
    assert np.array_equal(np.clip(np.clip(init,a,b),np.minimum(init,c),np.maximum(init,c)),out["guard"])
    summary = {}
    for name in ("loose","single","guard"):
        y = out[name]
        for dest in (h,c,out["guard"]):
            assert ((np.minimum(init,dest)<=y)&(y<=np.maximum(init,dest))).all()
        full = partial = up = down = 0
        gain = F()
        for j in zip(init.flat,y.flat,h.flat,c.flat):
            x,v,t,u = map(lambda k:F.from_float(float(k)),j)
            assert abs(t-x)-abs(t-v)==abs(x-v)
            assert (t-x)**2-(t-v)**2 >= (x-v)**2
            if x != v:
                full += int(v==u)
                partial += int(v!=u)
                up += int(v>x)
                down += int(v<x)
                gain += abs(v-x)
        summary[name] = dict(full=full,partial=partial,up=up,down=down,abs_reduction_m=gain)
    summary["separated"] = int(np.sum((a>init)|(b<init)))
    summary["wrong_way_or_no_step"] = summary["separated"]-summary["guard"]["up"]-summary["guard"]["down"]
    return summary


def raw_test(inverse,codes,raw):
    coarse,tight = inverse.box_bounds(codes)
    a,b = tight
    assert all(v.dtype==np.int64 for v in (*coarse,*tight))
    truth = raw[:,:,1:-1]
    assert ((0<=coarse[0]) & (coarse[0]<=a)&(a*P<=truth)&(truth<=b*P)&(b<=coarse[1])&(coarse[1]<=Q)).all()
    return tight


def shifts_test(inverse,base):
    # Independent 1-row experiments grouped only to amortize the inverse.
    cases = []
    for i,(a,b) in enumerate(product(SHIFTS,repeat=2)):
        c,x,t,e = line(SEED+i,("random","pit","hill","noise","plus","minus")[i%6],(a,b),True)
        cases.append((c,x,t,e))
    touched = multi = 0
    for start in range(0,256,N):
        block = cases[start:start+N]
        pad = block+[block[-1]]*(N-len(block))
        c = np.array([u[0] for u in pad],np.int32).transpose(1,0,2).copy()
        raw = np.array([u[1] for u in pad],np.int64).transpose(1,0,2).copy()
        tight = raw_test(inverse,c,raw)
        outer = base.scan(*tight,shift_m=("1/16","1/16"))
        for r,(_,_,t,_) in enumerate(block):
            for h,parts in zip(t,outer.rows[r],strict=True):
                assert any(4*l<=h<=4*u for l,u in parts)
                touched += int(h%4!=0)
                multi += int(len(parts)>1)
    return dict(lines=len(cases),checked_clean=len(cases)*2*33,checked_height=len(cases)*33,
                non_tick=touched,multi=multi,noise_endpoints=sum(abs(x)==8*P for *_,e in cases for x in e))


def main():
    inverse,base,predictor,gs = bind(solver=True)
    import torch,sys
    env = dict(py=sys.version.split()[0],numpy=np.__version__,torch=str(torch.__version__),
               threads=torch.get_num_threads(),interop=torch.get_num_interop_threads())
    assert env["threads"]==env["interop"]==1
    print("runtime",env,flush=True)
    small = shifts_test(inverse,base)
    print("shifted rows",small,flush=True)
    scenes = []
    for i,(kind,shift) in enumerate([("mixed",(-8,8)),("mixed",(8,-8)),("pit",(-8,-8)),("hill",(8,8)),
                                      ("random",(1,-3)),("flat",(-1,1)),("periodic",(3,5)),("halo",(8,-8))]):
        codes,raw,t,z,eps = frame(i,kind,shift)
        assert codes.dtype==np.int32 and z.dtype==np.float64 and 0<=codes.min()<=codes.max()<=4096
        assert (z*64%1==0).all()
        tight = raw_test(inverse,codes,raw)
        snap = [a.copy() for a in (codes,z)]
        # Entire model is independently witnessed above, including the two halos.
        out = predictor.predict(codes,z,verified_nonempty=True)
        canonical(out,z,codes)
        stats = inspect(out,t,z)
        if i in (0,5):
            off = predictor.predict(codes,z)
            canonical(off,z,codes)
            for name in KEYS:
                assert np.array_equal(off[name], z if name in ("loose","single","guard") else out[name])
            frozen = gs.refine(codes.astype(float)/Q,z,[[-.5,0],[.5,0]],gsd_m=1.,steps=40,device="cpu")
            assert np.array_equal(out["proposal"],frozen["residual_m"])
            if i==5:
                # Even constant brightness can be deliberately dithered by the one-code budget.
                assert np.array_equal(out["guard"],z)
        assert all(np.array_equal(a,b) for a,b in zip(snap,(codes,z)))
        stats.update(kind=kind,d=shift,code_hash=sha256(codes.tobytes()).hexdigest(),
                     error_minus=eps.count(-8*P),error_plus=eps.count(8*P),
                     clean_width_max=int((tight[1]-tight[0]).max()))
        scenes.append(stats)
        print(i,kind,stats["guard"],stats["separated"],flush=True)
    assert min(sum(r["guard"][k] for r in scenes) for k in ("up","down","partial","full")) > 0
    return dict(runtime=env,shifts=small,scenes=scenes)


if __name__ == "__main__":
    save("prediction",main())
