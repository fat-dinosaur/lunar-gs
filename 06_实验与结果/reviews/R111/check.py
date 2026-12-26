"""R111. Pinned public sources; no scenario or noise generation."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[name] = "1"

import hashlib
import json
import math
from pathlib import Path
import sys
import types
import numpy as np
import subprocess
import scipy

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).with_name("results.json")
TARGET = "05_算法代码/guarded_detail/"
REV = "03bf16f74abe7ccba9f9fd33a240a50c85e20566"
E026 = "05_算法代码/blind_linear_risk/"
PINS = {
    E026+"bank.py": "b3ca871c860df45a0f72fe6d3d54469097123312",
    E026+"engine.py": "6058637d8d6ce387a292a7597e34186c7f6c8547",
    TARGET+"segments.py": "e360c0c9a890a31b832759b95726723430cb6379",
    TARGET+"operators.py": "867b1fa9d3d88275a1a12fee6a0dd40475c4345a",
    TARGET+"__init__.py": "ae426ec8ab23caa0c80824e192a8d2c4c9c31114",
    "05_算法代码/paired_innovation/__init__.py": "a527ec2f1996f3176d746fa6b9fd5a5774910dfe",
    "04_月球数据/relief_fission/public.py": "88bbd37560619cbc1bceb5824a7813366740b063",
}
N = 65
A = np.arange(N)
J = A-32
Y, X = np.meshgrid(J, J, indexing="ij")
XY = np.array([np.ones_like(X), X, Y], dtype=float).reshape(3, -1)
K = np.array([[{0:16., 1:6., 2:1.}.get(min(abs(i-j), N-abs(i-j)), 0.)
               for j in A] for i in A])
K2, K3 = K @ K, K @ K @ K
a0 = .65/330
a1 = .975/math.sqrt(330*201670)
scales = (.85, 1.35, 2.15, 3.8, 7.5)
err = {}


def require(ok, reason):
    if not ok:
        raise AssertionError(reason)


def check(label, actual, ref, atol):
    x, y = np.asarray(actual), np.asarray(ref)
    require(x.shape == y.shape, (label, x.shape, y.shape))
    delta = float(np.max(abs(x-y)))
    require(delta <= atol, (label, delta, atol))
    err[label] = max(delta, err.get(label, 0.))


def sources():
    # Check normalized Git blob identities, not paths in a loaded parent package.
    content = {}
    for file, pin in PINS.items():
        data = subprocess.check_output(["git","show",REV+":"+file], cwd=ROOT)
        require(hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest() == pin, file)
        content[file] = data
    for ns in ("blind_linear_risk","relief_fission", "paired_innovation", "guarded_detail"):
        require(not any(k == ns or k.startswith(ns+".") for k in sys.modules), "fresh process")
    for package in ("blind_linear_risk","relief_fission", "guarded_detail"):
        module = types.ModuleType(package)
        module.__path__ = []
        module.__package__ = package
        sys.modules[package] = module

    def execute(name, file):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__package__ = name.rpartition(".")[0]
            sys.modules[name] = module
            if "." in name:
                setattr(sys.modules[module.__package__], name.split(".")[-1], module)
        module = sys.modules[name]
        module.__file__ = str(ROOT/file)
        exec(compile(content[file], module.__file__, "exec"), module.__dict__)
        return module

    execute("paired_innovation", "05_算法代码/paired_innovation/__init__.py")
    execute("relief_fission.public", "04_月球数据/relief_fission/public.py")
    ops = execute("guarded_detail.operators", TARGET+"operators.py")
    seg = execute("guarded_detail.segments", TARGET+"segments.py")
    mod = execute("guarded_detail", TARGET+"__init__.py")
    require(set(k for k in sys.modules if k.startswith("relief_fission")) ==
            {"relief_fission", "relief_fission.public"}, "source isolation")
    bank = execute("blind_linear_risk.bank", E026+"bank.py")
    engine = execute("blind_linear_risk.engine", E026+"engine.py")
    return mod, ops, seg, bank, engine


gd, op, seg, bank, engine = sources()

def nominal(z):
    return a0*(K @ z @ K)


def stress(z):
    return a1*(K @ z @ K2)


def tilt(z):
    return a1**2/a0*(K @ z @ K3)


def project(z):
    rows = z.reshape(-1, N*N)
    fits = np.linalg.lstsq(XY.T, rows.T, rcond=None)[0].T
    return (rows - fits @ XY).reshape(z.shape)


def dc(z):
    # Direct enumeration of the complete means and edge pairs.
    q = sum(z[..., i:i+63, j:j+63] for i in range(3) for j in range(3))/9
    return np.concatenate([(q[..., 4:, :]-q[..., :-4, :]).reshape(*q.shape[:-2], -1),
                           (q[..., :, 4:]-q[..., :, :-4]).reshape(*q.shape[:-2], -1)], axis=-1)


def reference_loss(z):
    u = project(z)
    return np.stack((np.sum(u*u, axis=(-2,-1))/(65*65),
                     np.sum(dc(u)**2, axis=-1)/7434), axis=-1)


def reference_dual(z):
    u = project(z)
    edge = dc(u)
    v = edge[..., :3717].reshape(*u.shape[:-2], 59, 63)
    h = edge[..., 3717:].reshape(*u.shape[:-2], 63, 59)
    r = np.zeros_like(u)
    for i in range(3):
        for j in range(3):
            r[..., i+4:i+63, j:j+63] += v
            r[..., i:i+59, j:j+63] -= v
            r[..., i:i+63, j+4:j+63] += h
            r[..., i:i+63, j:j+59] -= h
    return np.stack((u/4225, project(r)/(9*7434)))



def constant_bound(count, ell, k2, negative, L=4., n=1024):
    """Real-arithmetic left sum plus a closed integrable majorant at infinity."""
    if ell <= 0:
        return 1.
    def inv_fourth(x):
        b = count+4*x*x*k2
        if negative:
            b += 4*ell+4*k2
        return np.exp(-x*x*ell*ell/b)
    grid = np.linspace(0.,L,n+1)
    v = inv_fourth(grid)
    finite = np.dot(v[:-1], np.diff(np.arcsinh(grid)))
    if v[-1] >= 1:
        return 1.
    tail = 2*v[-1]/(1-v[-1]**4)**0.25
    return min(1.,(finite+tail)/math.pi)


def discount(spec, fro, beta, exact_cross=None):
    """Uniform for all t, computed without y. Optionally supply a mixed Frobenius term."""
    size = spec.shape[-1]
    k2 = fro/(beta*beta)
    # w_min and w_max safely enclose both the continuous and discrete extrema.
    mix = min(3.314*k2[0]*beta[0]/beta[1], k2[1]*beta[1]/(.132*beta[0]))
    if exact_cross is not None:
        require(exact_cross <= mix+1e-10, "mixed product")
        mix = exact_cross
    tr = np.sum(spec,axis=-1)/beta
    bound = max(*k2,mix)
    negative = np.max(tr)<0
    ell = -max(tr) if negative else min(tr)-bound/2
    return constant_bound(size,ell,bound,negative)


def chord_max(beta, p, v):
    A = np.diff(p)[0]
    D = (v[1]*beta[0]-v[0]*beta[1])/2
    b = beta[1]-beta[0]
    pts = [0.,1.]
    if A*D<0 and b != 0:
        x = (math.sqrt(-D/A)-beta[0])/b
        if 0 < x < 1:
            pts.append(x)
    return max((1-s)*p[0]+s*p[1]+((1-s)*v[0]+s*v[1])/(2*((1-s)*beta[0]+s*beta[1]))
               for s in pts)


def aligned(spec, beta, a, v, lo=0., hi=1.):
    t = np.linspace(lo,hi,65)
    b = (1-t)*beta[0]+t*beta[1]
    r = (1-t)*v[0]+t*v[1]
    grid = ((1-t[:,None])*spec[0]+t[:,None]*spec[1])/b[:,None]
    p = b*(a-np.log1p(-grid).sum(axis=1))
    return max(chord_max(b[i:i+2],p[i:i+2],r[i:i+2]) for i in range(64))


def small():
    # Singular rectangular noise factor, signed rows, non-symmetric compression.
    L = np.array([[1.,-1.,0.,2.],[.5,1.,0.,1.],[1.,2.,0.,0.]])
    W = np.array([[1.,0.,1.],[1.,2.,-2.]])
    J0 = np.diag([1.,-1.])
    Q = np.array([[2.,1.,0.],[1.,3.,1.],[0.,1.,2.]])
    C = J0 @ W @ Q @ L
    A0 = W @ L
    H = W.T @ J0 @ W
    K0 = L.T @ Q @ H @ L
    M = W @ L @ L.T @ Q @ W.T @ J0
    check("signed_K", K0, C.T @ A0, 1e-13)
    check("signed_M", M, A0 @ C.T, 1e-13)
    check("signed_fro", (K0*K0).sum(), ((C@C.T)*(A0@A0.T)).sum(),1e-12)
    beta = 2*max(1.,np.linalg.eigvalsh((M+M.T)/2)[-1])
    F = np.eye(4)-K0/beta
    check("sylvester",np.linalg.det(F),np.linalg.det(np.eye(2)-M/beta),1e-12)
    # Exact Gaussian expectation by completing the square, using nonzero intercept h.
    h = L.T @ Q @ H @ np.array([2.,-3.,1.])
    c = F.T @ h/beta
    R = F.T @ F
    log_mean = (np.linalg.slogdet(F)[1]-.5*np.linalg.slogdet(R)[1] +
                .5*(c @ np.linalg.solve(R,c)-h@h/beta**2))
    check("change_of_measure", log_mean, 0., 2e-12)
    # Non-symmetric endpoint logdet counterexample.
    eye = np.eye(2)
    J = np.array([[0.,-1.],[1.,0.]])
    Q = np.vstack((eye,J)) @ np.hstack((eye,J.T))
    det = []
    for t in [0.,.5,1.]:
        Sigma = np.block([[eye,t/2*eye],[t/2*eye,eye]])
        det.append(np.linalg.det(eye-(Sigma@Q)[:2,:2]/2))
    require(det[1] < math.sqrt(det[0]*det[2]),"non-symmetric chord")
    check("counter_det",det,[1/4,17/64,5/16],2e-15)
    p,b,v = np.array([4.,3.]),np.array([1.,2.]),np.array([4.,12.])
    peak = chord_max(b,p,v)
    original = engine.envelope(b[:,None,None],p[:,None,None],v[:,None,None],0.,1.)[0,0]
    check("counter_peak", peak, 9-2*math.sqrt(2),2e-15)
    require(original > peak > 6.,"fraction counter")
    return dict(signed_det=float(np.linalg.det(F)),nonsym=det,
                peak=peak,original_upper=original)


def make_basis(name):
    # Analytic cosine rows, explicit finite sums for the 7-point box response.
    freq = np.pi*A/N
    box = np.cos(freq[:,None]*np.arange(-3,4)).mean(axis=1)
    gain = np.outer(box,box)
    sq = freq[:,None]**2+freq[None,:]**2
    h = -np.maximum(0.,gain)
    if "band" in name:
        h *= 1-np.exp(-18*sq)
    if name=="detail":
        h = (1-gain)*np.exp(-0.605*sq)
    d2 = A[:,None]**2+A[None,:]**2
    i,j = np.where((d2>0)&(d2<=26**2)&(abs(h)>1e-6))
    transform = np.cos(freq[:,None]*(A+0.5))*math.sqrt(2/N)
    transform[0] = 1/math.sqrt(N)
    window = np.clip((1.5*np.hypot(X,Y)-20)/12,0,1) if "outer" in name else 1.
    raw = transform[i,:,None]*transform[j,None,:]*window
    W = project(raw*np.sqrt(abs(h[i,j]))[:,None,None])
    return W.reshape(len(i),-1),np.sign(h[i,j])


def manual_factors(w, signs):
    left = np.empty((2,*w.shape))
    right = np.empty((2,2,*w.shape))
    for first in range(0,len(w),24):
        section = slice(first,first+24)
        a = w[section].reshape(-1,65,65)
        q = reference_dual(a)
        for e,op0 in enumerate((nominal,stress)):
            left[e,section] = op0(a).reshape(-1,4225)
            right[e,:,section] = (op0(q).reshape(2,-1,4225)*signs[None,section,None])
    return left,right


def bank_checks():
    # One deterministic analytic plane plus texture fixture, no generated noise or test set.
    y = .03*X-.05*Y + 3*np.cos(.47*Y+.12*X) - 2*np.cos(.37*X-.11*Y)
    data = engine.terms(y,bank.ACTIVE)
    base,cols,scores,v,ev,fro = data
    q = reference_dual(cols)
    check("score",scores,(q*(y-base)).sum(axis=(-2,-1)),1e-11)
    check("variance",v,np.stack([(f(q)**2).sum(axis=(-2,-1)) for f in (nominal,stress)]),1e-12)
    rows = []
    for j,key in enumerate(bank.ACTIVE):
        w,signs = make_basis(key)
        orig,sgn,_,_ = bank.bank(key)
        check("W",w,orig,3e-14)
        check("J",signs,sgn,0.)
        check("filter",cols[j].ravel(), w.T @ (signs*(w @ y.ravel())),1e-11)
        require(len(w) == (556 if key=="detail" else 360), "public rank")
        left,right = manual_factors(w,signs)
        Lgram = left @ left.transpose(0,2,1)
        for m in range(2):
            M = left @ right[:,m].transpose(0,2,1)
            S = (M+M.transpose(0,2,1))/2
            Rgram = right[:,m] @ right[:,m].transpose(0,2,1)
            sq = np.einsum("ijk,ljk->il",Lgram,Rgram)
            check("gram_fro",sq.diagonal(),fro[:,m,j],1e-13)
            spec = np.linalg.eigvalsh(S)
            check("symmetric_eig",spec,ev[j][:,m],1e-13)
            var = v[:,m,j]
            for budget in (800,1000):
                a = math.log(budget)
                beta,pen = engine.schedule(bank.ACTIVE,ev,fro,a)
                b,p = beta[:,m,j],pen[:,m,j]
                checks = b*(a-np.linalg.slogdet(np.eye(len(w))-S/b[:,None,None])[1])
                check("symmetric_logdet",p,checks,2e-12)
                bound0 = engine.envelope(beta,pen,v,0.,1.)[m,j]
                bound1 = aligned(spec,b,a,var)
                bound2 = aligned(spec,b,a-math.log(4),var)
                require(bound1<=bound0+1e-12 and
                        bound2<=bound1-min(b)*math.log(4)+1e-12, "dominance")
                k2 = sq.diagonal()/b**2
                mixed = min(3.314*k2[0]*b[0]/b[1],k2[1]*b[1]/(.132*b[0]))
                B = max(*k2,mixed)
                trace = spec.sum(axis=-1)/b
                ell = min(trace)-B/2 if key=="detail" else -max(trace)
                require((B<=4 and ell>=28) if key=="detail" else (B<=7 and ell>=25),
                        "rational conditions")
                c = discount(spec,sq.diagonal(),b)
                cross = (sq[0,1]+sq[1,0])/(2*b[0]*b[1])
                require(discount(spec,sq.diagonal(),b,cross)<=c+1e-13,"cross bound")
                for t in (0.,0.37,1.):
                    bt = np.array([1-t,t]) @ b
                    true_M = (1-t)*M[0]+t*M[1]
                    sign,exact = np.linalg.slogdet(np.eye(len(w))-true_M/bt)
                    require(sign==1,"determinant sign")
                    aligned_log = np.log1p(-((1-t)*spec[0]+t*spec[1])/bt).sum()
                    require(exact>=aligned_log-1e-10,"determinant ordering")
                    true_fee = bt*(a-exact)+((1-t)*var[0]+t*var[1])/(2*bt)
                    require(true_fee<=bound1+1e-11,"segment bound")
                rows.append(dict(name=key,m=m,exp_cost=budget,r=len(w),B=float(B),
                                 ell=float(ell),factor=float(c),min_beta=float(min(b)),
                                 segment=float(bound0),aligned=float(bound1),quarter=float(bound2)))
        del left,right,w
    # The sole fixture runs through all adapters. Never choose a winning mode.
    for mode in engine.MODES:
        out,log = engine.apply(y,bank.ACTIVE,data,mode)
        weights = np.array(log["weights"])
        direction = (weights @ cols.reshape(5,-1)).reshape(65,65)
        check("actual_step",out["update"],base+direction,1e-12)
        correction = 2*np.array(log["slopes"]) @ weights-reference_loss(direction)
        check("action",log["lb"],correction,1e-11)
        require(np.all(weights>=0) and weights.sum()<=1+1e-12,"weights")
        check("fixed_cost",log["cost"],math.log(1000 if mode=="calibrated" else 800),0.)
    return rows


def main():
    result = dict(revision=REV, fixtures=small(), rows=bank_checks(), max_errors=err)
    if sys.argv[1:] == ["--record"]:
        with OUT.open("xb") as fp:
            fp.write((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    elif sys.argv[1:]:
        raise ValueError("usage: check.py [--record]")
    prior = json.loads(OUT.read_text(encoding="utf-8"))
    require(prior["revision"]==REV and len(prior["rows"])==len(result["rows"]), "metadata")
    for old,new in zip(prior["rows"],result["rows"],strict=True):
        for tag,x in old.items():
            if isinstance(x,float):
                require(math.isclose(x,new[tag],abs_tol=2e-10,rel_tol=2e-10), tag)
            else:
                require(x==new[tag], tag)
    print("early version", REV[:7], np.__version__, scipy.__version__)
    for key in ("factor","ell","B","min_beta"):
        print(key, min(r[key] for r in result["rows"]), max(r[key] for r in result["rows"]))
    for key in ("aligned","quarter"):
        differences = [r["segment"]-r[key] for r in result["rows"]]
        print(key, min(differences),max(differences))
    print(result["fixtures"])
    print(err)


if __name__=="__main__":
    main()
