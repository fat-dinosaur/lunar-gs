"""R201. Only public primary A central ENU geometry. No images or upstream code."""
import csv
from hashlib import sha256
import io
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
GEOM = HERE.parents[2] / "04_月球数据/repeat_geometry/nominal.csv"
LAWS = ("Lambert","LS","mix")
LIMIT = .96
RMS = .003
RATIOS = ((1,1),(3,1),(1,3))


def require(good,msg):
    if not good:
        raise ValueError(msg)


def normalize(v):
    return v / np.linalg.norm(v,axis=-1,keepdims=True)


def central():
    with GEOM.open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):
            if row["site"]=="primary" and float(row["east"])==float(row["north"])==0:
                keys = [f"A{i}_{suffix}" for i in (1,2)
                        for suffix in ("inc","em","phase","sun_e","sun_n","sun_u")]
                return {k:float(row[k]) for k in keys+["A_slope_e","A_slope_n","A_convergence"]}
    raise ValueError("no primary A centre")


def angle(x,y):
    return math.degrees(math.acos(np.dot(x,y)))


def geometry():
    row = central()
    suns, options = [], []
    for i in (1,2):
        name = f"A{i}_"
        s = normalize(np.array([row[name+"sun_"+j] for j in "enu"]))
        require(abs(angle(s,[0,0,1])-row[name+"inc"])<1e-6,"sun incidence")
        suns.append(s)
        z = math.cos(math.radians(row[name+"em"]))
        u = normalize(s[:2])
        q = np.array([-u[1],u[0]])
        along = (math.cos(math.radians(row[name+"phase"]))-s[2]*z)/np.linalg.norm(s[:2])
        perp = math.sqrt(1-z*z-along*along)
        options.append([np.r_[along*u+sign*perp*q,z] for sign in (-1,1)])
    target = np.array([row["A_slope_e"],row["A_slope_n"]])
    candidates = []
    for v1,v2 in itertools.product(*options):
        delta = v1[:2]/v1[2]-v2[:2]/v2[2]-target
        candidates.append((float(np.linalg.norm(delta)),[v1,v2]))
    candidates.sort(key=lambda p:p[0])
    err,vs = candidates[0]
    require(err<1e-7 and candidates[1][0]>.001,"nonunique orientation")
    require(abs(angle(*vs)-row["A_convergence"])<1e-6,"convergence")
    return np.array(suns),np.array(vs),[c[0] for c in candidates]


S,V,ERRORS = geometry()
VIEW = V[:,:2]/V[:,2:]
SUN = S[:,:2]/S[:,2:]
B = (S[:,:2]+V[:,:2])/(S[:,2:]+V[:,2:])
G = B-SUN
BIS = normalize(normalize(G).sum(axis=0))
BASIS = np.array([BIS,[-BIS[1],BIS[0]]])
GRAD = np.stack((-SUN,G,(G-SUN)/2))


def corr(g,cov,material=0.,cross=None):
    """Centered linearized relative radiances. material is a variance."""
    if cross is None:
        cross = np.zeros(2)
    M = np.zeros((3,3))
    M[:2,:2] = cov
    M[2,:2] = M[:2,2] = cross
    M[2,2] = material
    require(np.linalg.eigvalsh(M).min()>=-1e-12,"invalid joint covariance")
    j = np.c_[g,[1.,1.]]
    A = j@M@j.T
    require(A[0,0]>0 and A[1,1]>0,"undefined")
    return float(A[0,1]/np.sqrt(A[0,0]*A[1,1]))


def isotropic(g):
    # Units of one unit slope component variance.
    x,y = np.sum(g*g,axis=1)
    z = g[0]@g[1]
    d = LIMIT**2
    coeff = [1-d,2*z-d*(x+y),z*z-d*x*y]
    roots = np.roots(coeff)
    good = [float(v.real) for v in roots if np.isreal(v) and v>=0 and v+z>0]
    return dict(corr=corr(g,np.eye(2)),angle_deg=angle(*normalize(g)),
                polynomial=list(coeff),nonnegative_roots=sorted(good))


def exact_ls(slopes):
    return 1+(slopes@G.T)/(1-slopes@B.T)


def weighted(y,w):
    mean = w@y
    centered = y-mean
    C = (centered.T*w)@centered
    return float(C[0,1]/math.sqrt(C[0,0]*C[1,1]))


def theory():
    direct = {law:isotropic(g) for law,g in zip(LAWS,GRAD,strict=True)}
    inner = float(normalize(G)[0]@normalize(G)[1])
    threshold = (1+LIMIT)*(1-inner)/((1-LIMIT)*(1+inner))
    examples = []
    for law,g in zip(LAWS,GRAD,strict=True):
        for a,b in RATIOS:
            cov = BASIS.T@np.diag(np.square([a,b])*(.16**2/(2*(a*a+b*b))))@BASIS
            for name,var,cross in [("plain",0.,np.zeros(2)),("sines",.12**2,np.zeros(2)),
                                   ("plus",.12**2/2,.12*.16*a/(2*math.hypot(a,b))*BIS),
                                   ("minus",.12**2/2,-.12*.16*a/(2*math.hypot(a,b))*BIS)]:
                examples.append(dict(law=law,ratio=f"{a}_{b}",material=name,
                                     linear=corr(g,cov,var,cross)))
    return dict(isotropic=direct,LS_variance_ratio_at_threshold=threshold,
                LS_material_sd_over_slope_sd=math.sqrt(direct["LS"]["nonnegative_roots"][-1]),
                first_order=examples)


def directions():
    return dict(source=central(),solar=S.tolist(),views=V.tolist(),parallax_errors=ERRORS,
                convergence_deg=angle(*V),view_shear=VIEW.tolist(),B=B.tolist(),
                gradients=GRAD.tolist(),basis=BASIS.tolist())


def encode(name,values):
    if name.endswith(".json"):
        return json.dumps(values,indent=2,sort_keys=True,allow_nan=False,ensure_ascii=False)+"\n"
    buf = io.StringIO()
    writer = csv.DictWriter(buf,list(values[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(values)
    return buf.getvalue()


def emit(payload):
    require(sys.argv[1:] in ([],["--create"]),"no arguments or --create")
    create = len(sys.argv)>1
    if create:
        require(not any((HERE/name).exists() for name in payload),"refuse overwrite")
    for name,values in payload.items():
        path = HERE/name
        content = encode(name,values)
        if create:
            with path.open("x",encoding="utf-8",newline="") as f:
                f.write(content)
        else:
            require(path.read_text(encoding="utf-8")==content,"mismatch "+name)
        print(name,len(values),sha256(content.encode()).hexdigest()[:16])


if __name__=="__main__":
    emit({"directions.json":directions(),"theory.json":theory()})
