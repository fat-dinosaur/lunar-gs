"""R104: deterministic synthetic audit, pin the five public Python sources.
Run with -B. No data files, package initializers from the data side, or generators.
"""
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
import scipy
from scipy.stats import chi2, norm

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).with_name("results.json")
TARGET = "05_算法代码/guarded_detail/"
PINS = {
    TARGET+"segments.py": "e360c0c9a890a31b832759b95726723430cb6379",
    TARGET+"operators.py": "867b1fa9d3d88275a1a12fee6a0dd40475c4345a",
    TARGET+"__init__.py": "ae426ec8ab23caa0c80824e192a8d2c4c9c31114",
    "05_算法代码/paired_innovation/__init__.py": "a527ec2f1996f3176d746fa6b9fd5a5774910dfe",
    "04_月球数据/relief_fission/public.py": "88bbd37560619cbc1bceb5824a7813366740b063",
}
SEED = 104025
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
        data = (ROOT/file).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest() == pin, file)
        content[file] = data
    for ns in ("relief_fission", "paired_innovation", "guarded_detail"):
        require(not any(k == ns or k.startswith(ns+".") for k in sys.modules), "fresh process")
    for package in ("relief_fission", "guarded_detail"):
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
    return mod, ops, seg


gd, op, seg = sources()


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


def robust(z):
    # Solve with centered pixel offsets and explicit weighted 3x3 normal systems.
    v = np.lib.stride_tricks.sliding_window_view
    Z = v(np.pad(z, 3), (7,7)).reshape(4225,49)
    k = np.arange(-3, 4)
    reg = np.stack([np.ones(49), np.tile(k,7), np.repeat(k,7)], axis=-1)
    w = np.ones_like(z)
    for it in range(3):
        wt = v(np.pad(w, 3), (7,7)).reshape(4225,49)
        tr = reg.T[None, :, :]*wt[:,None,:]
        fit = np.linalg.solve(tr @ reg, tr @ Z[:, :, None])[:, 0, 0].reshape(65,65)
        r = z-fit
        scale = max(0.05, 1.4826*np.median(abs(r-np.median(r))))
        w = 1.5*scale/np.maximum(abs(r), 1.5*scale)
    return fit


def linear_kernel(scale, tent):
    x = np.arange(-64., 65.)
    k = np.exp(-0.5*(x/scale)**2)
    m = (k @ (x*x))/k.sum()
    if tent:
        # Solve analytically for the width on each possible integer support.
        for size in range(1,64):
            idx = abs(x) <= size
            s = x[idx]**2-m
            if s.sum() > 0:
                width = (abs(x[idx]) @ s)/s.sum()
                if size <= width <= size+1:
                    break
        else:
            raise ArithmeticError("tent support")
        k = np.maximum(0., width-abs(x))
    mat = []
    for i in A:
        a = k[A-i+64]
        design = np.stack((np.ones(N), A-i))
        mat.append(np.linalg.solve((a*design) @ design.T, a*design)[0])
    return np.asarray(mat), m


def algebra(rng):
    impulses = np.zeros((3,N,N))
    for z, pos in zip(impulses, ((0,0),(32,32),(1,63))):
        z[pos] = 1.
    Z = np.concatenate([impulses, XY.reshape(3,N,N), rng.normal(size=(5,N,N))])
    for tag, method, expected in (("L0",op.factor,nominal), ("L1",op.stress,stress),
                                  ("other",op.other,tilt)):
        check(tag, method(Z), expected(Z), 3e-13)
    check("L0_other_eq_Sigma1", op.factor(op.other(Z)), stress(stress(Z)), 2e-12)
    check("projection", op.remove(Z), project(Z), 2e-12)
    check("dual", op.dual(Z), reference_dual(Z), 1e-14)
    check("loss", op.metrics(Z), reference_loss(Z), 1e-12)
    check("projection_loss_zero", op.metrics(Z[3:6]), np.zeros((3,2)), 1e-21)
    V = rng.normal(size=(3,59,63))
    H = rng.normal(size=(3,63,59))
    observed = np.sum(op.transpose(V,H)*Z[:3], axis=(-2,-1))
    expected = np.sum(np.hstack((V.reshape(3,-1),H.reshape(3,-1)))*dc(Z[:3]), axis=1)
    check("transpose", observed, expected, 1e-13)
    ker, boundary = [], []
    for tent in (False, True):
        for scale in scales:
            k, target = linear_kernel(scale, tent)
            mat = op.kernel(scale, "tent" if tent else "gauss")
            check("local_linear", mat, k, 5e-13)
            check("plane_reproduction", mat @ Z[3:6] @ mat.T, Z[3:6], 1e-11)
            ker.append(k)
            boundary.append((target, k[0] @ (A*A), k[32] @ (J*J)))
    return np.stack(ker), dict(target_and_effective_moments=np.round(boundary, 9).tolist())

# Real orthonormal sine/cosine basis, unlike the target's complex FFT.
basis, freq = [np.ones(N)/math.sqrt(N)], [0]
for k in range(1,33):
    phase = 2*np.pi*k*A/N
    basis.extend((np.cos(phase)*math.sqrt(2/N), np.sin(phase)*math.sqrt(2/N)))
    freq.extend((k,k))
basis, freq = np.asarray(basis), np.asarray(freq)
spec = np.diag(basis @ K @ basis.T)
sqrt0 = a0*np.outer(spec, spec)
sqrt1 = a1*np.outer(spec, spec**2)
rho = (sqrt1/sqrt0)**2
low = (freq[:,None] >= 20) & ((freq[None,:] >= 1) & (freq[None,:] <= 10))
high = (freq[:,None] >= 1) & (freq[None,:] >= 21)
critical = lambda df: df-2*math.sqrt(7*df)


def root_set(y, true=None):
    p = (basis @ y @ basis.T / sqrt0)**2
    ends, passes = [], True
    for sign, mask in ((1, low), (-1,high)):
        # Search directly from the excluded edge until the first passing node.
        nodes = range(128,-1,-1) if sign == 1 else range(129)
        measure = p[mask]
        var = rho[mask]-1
        need = critical(len(measure))-1e-9
        if true is not None:
            passes &= np.sum(measure/(1+true*var)) >= need
        for index in nodes:
            if np.sum(measure/(1+(index/128)*var)) >= need:
                ends.append(min(1., max(0., (index+sign)/128)))
                break
        else:
            return (0., 1.), False
    right, left = ends
    return ((left, right) if left <= right else (0., 1.)), passes


def fourier(rng):
    check("basis", basis @ basis.T, np.eye(N), 2e-14)
    check("spectral_factor", basis @ K @ basis.T, np.diag(spec), 2e-13)
    require((low.sum(), high.sum()) == (520,1536), "dof")
    for m, actual in ((low, seg.LOW), (high, seg.HIGH)):
        require(actual.sum() == m.sum() and np.array_equal(actual, actual[np.ix_((-A)%N,(-A)%N)]),
                "conjugate pairs")
    check("orthogonal_plane", (basis @ (3.+X-Y) @ basis.T)[low|high],
          np.zeros(2056), 2e-12)
    lo = critical(520)
    hi = critical(1536)
    idx_l, idx_h = (39,1), (1,41)
    require(low[idx_l] and high[idx_h], "modes")
    def edge_image(left, right):
        z = np.zeros((N,N))
        z[idx_l] = math.sqrt(lo*(1+right*(rho[idx_l]-1)))
        z[idx_h] = math.sqrt(hi*(1+left*(rho[idx_h]-1)))
        return basis.T @ (z*sqrt0) @ basis
    require(seg.window(np.zeros((N,N))) == (0.,1.), "empty")
    # A pass exactly at each node must not erode the interval.
    total = 0
    for node in range(129):
        for offset in (-0.0031, 0., 0.0031):
            t = np.clip(node/128+offset,0.,1.)
            y = edge_image(t, t)
            bounds, valid = root_set(y, t)
            require(valid and bounds == seg.window(y) and bounds[0] <= t <= bounds[1],
                    ("outward", t, bounds, seg.window(y)))
            total += 1
    require(seg.window(edge_image(.8,.2)) == (0.,1.), "crossing fallback")
    require(seg.window(edge_image(65/128,63/128)) == (.5,.5), "singleton")
    mixed = 0
    # Check every one of the 65 x 65 real Fourier modes through a full basis identity.
    check("mode_L0", nominal(basis.T @ np.ones((N,N)) @ basis),
          basis.T @ sqrt0 @ basis, 2e-13)
    check("mode_L1", stress(basis.T @ np.ones((N,N)) @ basis),
          basis.T @ sqrt1 @ basis, 2e-13)
    for t in np.arange(257)/256:
        e = rng.standard_normal((N,N))
        z = rng.standard_normal((N,N))
        y = basis.T @ (e*np.sqrt((1-t)*sqrt0**2+t*sqrt1**2)) @ basis
        y += (11+X/20-Y/10) + (0.08*z if mixed % 2 else 0.)
        expected, passes = root_set(y,t)
        got = seg.window(y)
        require(expected == got, ("real-basis", expected, got))
        if passes:
            require(got[0] <= t <= got[1], "coverage implication")
        mixed += 1
    # Independent central lower tails via a positive Poisson series for integer shape.
    tails = []
    for nu in (520,1536):
        a = nu//2
        x = critical(nu)/2
        term = math.exp(-x+a*math.log(x)-math.lgamma(a+1))
        terms = [term]
        while term > 1e-35:
            a += 1
            term *= x/a
            terms.append(term)
        p = math.fsum(terms)
        tails.append(p)
        check("cdf", p, chi2.cdf(critical(nu),nu), 1e-15)
    split = 160*norm.sf(3.5)
    return dict(node_cases=total, continuous_cases=mixed, tails=tails,
                group_nominal=split+4*tails[1], group_pressure=split+4*tails[0],
                group_all=split+4*sum(tails), code=split+8*math.exp(-7))


def products(a,b):
    return np.einsum("...ij,...ij->...", a,b)


def oracle_split(y,z,b,ker):
    training = np.stack((y+nominal(z), y-nominal(z)))
    fits = [robust(t) for t in training]
    d = np.stack([ker @ t @ ker.swapaxes(-2,-1)-fit for t,fit in zip(training, fits)])
    h = reference_dual(d)
    f, g, r = nominal(h), stress(h), tilt(h)
    left = 2*products(f,f)
    right = products(g,g)+products(r,r)
    cross = (products(f,f)+products(g,g))/2+products(f,r)
    # Bernstein form gives a distinct evaluation of each variance polynomial.
    def var(t):
        return (1-t)**2*left+t*t*right+2*t*(1-t)*cross
    def score(t):
        dz = (1-t)*nominal(z)+t*tilt(z)
        return products(h, np.stack((y-b-dz, y-b+dz))[:,None])
    def sweep(a,bnd):
        knots = np.linspace(a,bnd,17)
        pairs = np.array([score(t) for t in knots])
        floors = []
        for j,(t1,t2) in enumerate(zip(knots[:-1],knots[1:])):
            den = np.sqrt(np.maximum(var((t1+t2)/2),1e-30))
            for k,t in enumerate((t1,t2)):
                # Equivalent penalty, computed via the exact radius and square slack.
                radius = np.sqrt(np.maximum(0.,var(t)))
                excess = (radius-den)**2/(2*den)
                floors.append(np.mean(pairs[j+k]-3.5*(radius+excess),axis=1))
        lb = np.min(floors,axis=0)
        for t in np.linspace(a,bnd,161):
            direct = (score(t)-3.5*np.sqrt(np.maximum(var(t),0))).mean(axis=1)
            require(np.max(lb-direct) < 1e-12, "bound above sampled score")
        return lb
    all_scores = sweep(0.,1.)
    narrow = sweep(*root_set(y)[0])
    single = score(0)-3.5*np.sqrt(left)
    return (d,single[:,0],score(0).mean(axis=1),single.mean(axis=1),
            all_scores,np.maximum(narrow,all_scores))


def optimize(d,score):
    # Independently solve max min of the two gains by interval feasibility.
    n = len(d)
    rays = np.vstack([np.eye(n)]+[np.eye(n)[i]*u/8+np.eye(n)[j]*(8-u)/8
                     for i in range(n) for j in range(i+1,n) for u in range(1,8)])
    a = 2*rays @ score.T
    g = reference_loss((rays @ d.reshape(n,-1)).reshape(-1,65,65))
    lo, hi = 0., np.max(abs(a))+1.
    for _ in range(64):
        value = 0.5*(lo+hi)
        disc = a*a-4*g*value
        root = np.sqrt(np.maximum(disc,0.))
        den = a+root
        first = 2*value/np.maximum(den,1.e-100)
        last = np.where(g>0, den/(2*np.maximum(g,1e-100)), np.inf)
        valid = ((disc>=0)&(a>0)).all(axis=1) & (
            first.max(axis=1) <= np.minimum(1.,last.min(axis=1)))
        if valid.any():
            lo = value
        else:
            hi = value
    return lo if lo>=1e-8 else 0.

def examine_updates(rng, ker):
    record = []
    methods = ("reuse","untaxed","single","paired","guard","tent","calibrated","control")
    for index,t in enumerate((0., 0.03125, 0.137, 0.5, 0.862, 0.96875, 1.)):
        x = (np.cos(.41*X-.19*Y)+np.sin(.23*Y+.05*X))*(0. if index in (1,5) else 2.)
        x += (0.25*X-0.12*Y+4.)*np.exp(-((X+8)**2+Y**2)/100)
        mu = x+3+.02*X+.09*Y
        # Independent real spectral coordinates. No use of the data generator.
        xi,z = rng.standard_normal((2,N,N))
        e = basis.T @ (xi*np.sqrt((1-t)*sqrt0**2+t*sqrt1**2)) @ basis
        y = mu+e
        out, notes = gd.predict(y,z)
        b = robust(y)
        check("base",out["plane"],b,3e-10)
        lo,hi = root_set(y,t)[0]
        require((lo,hi) == seg.window(y), "coverage grid")
        raw = gd.split(y,z,out["plane"])
        expected = oracle_split(y,z,b,ker)
        for j, (actual, ref) in enumerate(zip(raw,expected)):
            check("directions" if j == 0 else "scores", actual, ref, 3e-10 if j == 0 else 5e-12)
        d,single,untaxed,pair,guard,narrow = expected
        common = d.mean(axis=0)
        full = ker[:5] @ y @ ker[:5].transpose(0,2,1)-b
        lists = ((full,products(reference_dual(full),y-b)),(common[:5],untaxed[:,:5]),
                 (d[0,:5],single[:,:5]),(common[:5],pair[:,:5]),(common[:5],guard[:,:5]),
                 (common[5:],guard[:,5:]),(common[:5],narrow[:,:5]),(common[5:],narrow[:,5:]))
        # Independent evaluation of (2) at true t, including the sign of the correction.
        h = reference_dual(d)
        A = (1-t)*nominal(h)+t*tilt(h)
        var = (1-t)*np.sum(nominal(h)**2, axis=(-2,-1))+t*np.sum(stress(h)**2, axis=(-2,-1))
        var += np.sum(A*A, axis=(-2,-1))
        delta = (1-t)*nominal(z)+t*tilt(z)
        noise = products(h,np.stack((e-delta,e+delta))[:,None])
        event = bool(np.all(noise <= 3.5*np.sqrt(var)))
        covered = bool(lo <= t <= hi)
        passing = []
        for key, (cols, proxy) in zip(methods, lists):
            alpha = np.array(notes[key]["weights"])
            step = np.einsum("i,ijk->jk", alpha, cols)
            lb = np.array(notes[key]["lb"])
            ref_lb = 2*proxy @ alpha-reference_loss(step)
            check("output", out[key], b+step, 3e-10)
            check("lb", lb, ref_lb, 1e-11)
            check("best", min(lb), optimize(cols,proxy), 1e-11)
            require(np.min(alpha) >= 0 and np.sum(alpha) <= 1+1e-12 and
                    np.count_nonzero(alpha)<=2, "mixture")
            if alpha.any():
                passing.append(key)
            observed = reference_loss(x-out["plane"])-reference_loss(x-out[key])
            exact = 2*products(reference_dual(step),x-b)-reference_loss(step)
            check("identity", observed, exact, 1e-11)
            if event and ((key in ("guard","tent")) or
                          (covered and key in ("calibrated","control")) or
                          (t == 0 and key in ("single","paired"))):
                require(np.all(observed >= lb-1e-11), ("false LB", key))
        record.append(dict(theta=t, window=[lo,hi], pivots=event, covered=covered,
                           nonzero_weights=passing))
    return record


def edges():
    z = np.random.default_rng(SEED).standard_normal((N,N))
    zero = np.zeros((N,N))
    out, notes = gd.predict(zero,z)
    # A witness against deterministic or pointwise claims. The joint probability
    # statement permits this outcome. Keep it even though exact y=0 has zero mass.
    flat = dict(lower=notes["guard"]["lb"], max_abs_increment=float(np.max(abs(out["guard"]))),
                sum_weights=sum(notes["guard"]["weights"]))
    require(flat["max_abs_increment"]==0 and min(flat["lower"])>1e-2, "exact cancellation")
    y = np.where(X>0,9999.,-9999.)
    op.check(y)
    global_max = float(np.max(abs(y-op.remove(y))))
    require(global_max > 1.e4, "counterexample magnitude")
    try:
        gd.predict(y,z)
    except ValueError as ex:
        require("input shape" in str(ex), "unexpected rejection")
    else:
        raise AssertionError("output range not enforced")
    for bad in (zero.astype(np.float32), zero.astype(np.float16), zero[:64],
                np.full_like(z,1.e4), np.full_like(z,np.nan)):
        try:
            op.check(bad)
        except ValueError:
            continue
        raise AssertionError("type/range")
    # Unit test of choose() only: fabricate consistent ray curvature with a
    # nonzero step and synthetic slopes giving a maximum at exactly lambda=1.
    probe = zero.copy()
    probe[32,32] = 1e-5
    gains = np.sum(op.dual(probe)*probe, axis=(-2,-1))
    cuts = [np.nextafter(1.e-8,0.),1.e-8,np.nextafter(1.e-8,np.inf)]
    threshold = []
    for c in cuts:
        score = ((c+gains)/2)[:,None]
        step, note = gd.choose(probe[None],score)
        threshold.append(dict(c=float(c), weight=note["weights"][0], lb=min(note["lb"])))
    require([v["weight"] for v in threshold] == [0.,1.,1.], "ULP threshold")
    # At z=y=0 all directional radii vanish. The artificial floor must not release a step.
    baseline = op.base(zero)
    ans = gd.split(zero,zero,baseline)
    check("floor",ans[4],np.full((2,10),-1.75e-15),1.e-27)
    _, unchanged = gd.predict(zero,zero)
    require(not any(any(row["weights"]) for row in unchanged.values()), "empty update")
    return dict(exact_cancellation=flat, rejected_step_global_max=global_max,
                cut=threshold, zero_floor=float(ans[4][0,0]))


def main():
    rng = np.random.default_rng(SEED)
    ker, moments = algebra(rng)
    result = dict(seed=SEED, pins=PINS, fourier=fourier(rng),
                  updates=examine_updates(rng, ker), edges=edges(),
                  **moments, max_abs_error=err)
    if sys.argv[1:] == ["--record"]:
        with OUT.open("xb") as stream:
            stream.write((json.dumps(result, indent=2, allow_nan=False)+"\n").encode())
    elif sys.argv[1:]:
        raise ValueError("usage: audit.py [--record]")
    original = json.loads(OUT.read_text(encoding="utf-8"))
    for rec in (result, original):
        # Rounding near zero can depend on the BLAS implementation.
        require(set(rec.pop("max_abs_error")) == set(err), "check set drift")
    def compare(a,b):
        if isinstance(a,dict):
            return set(a)==set(b) and all(compare(a[k], b[k]) for k in a)
        if isinstance(a,list):
            return len(a)==len(b) and all(compare(i,j) for i,j in zip(a,b))
        if isinstance(a,float):
            return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)
        return a == b
    require(compare(result,original), "report changed")
    print("R104 replay OK", np.__version__, "SciPy",scipy.__version__, "bounds",err["lb"],
          "objective", err["best"], "identity",err["identity"])


if __name__ == "__main__":
    main()
