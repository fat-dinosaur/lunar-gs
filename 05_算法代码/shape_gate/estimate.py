"""One pair at a time. Camera maps shared across calls, no seed or scene labels."""
from dataclasses import dataclass
import numpy as np
import native_profile
import law_cone
from unknown_law import layout, prepare, ratios, finish, solve


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def immutable(data):
    a=np.array(data,dtype=np.float64,order="C",copy=True,subok=False)
    need(np.isfinite(a).all(),"non-finite array")
    a.flags.writeable=False
    return a


@dataclass(frozen=True,slots=True,eq=False)
class Public:
    width:float
    center:tuple
    sun:np.ndarray
    view:np.ndarray
    shell:np.ndarray
    log_map:object


def geometry(width,center,projectors,suns,views,shell):
    """Only numerical geometry is retained. Separate from synthesis and inference."""
    grid=layout(width_m=width,center_m=center,projectors=projectors)
    return tuple(Public(float(width),tuple(map(float,center)),immutable(s),immutable(views),
                immutable(shell),prepare(grid,suns=s,observers=views)) for s in suns)


def controls(images,geom):
    y=ratios(images,geom)
    plain=finish(y,geom)[0]
    profile=solve(y,geom)[0]
    options=[finish(y-a,geom)[0] for a in
             (geom.lambert,geom.lambert+geom.law_axis)]
    endpoint=min(options,key=lambda e:e.mse)
    return (float(plain.depth_m),float(endpoint.depth_m),float(profile.depth_m))


def estimate(images,g):
    image=immutable(images)
    need(image.shape==(2,96,96) and image.min()>0 and type(g) is Public,"pair")
    error=(ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError)
    result={}
    try:
        ds=controls(image,g.log_map)
        need(all(-1.<=v<=3. for v in ds),"profile")
        result.update(geom=ds[0],endpoint=ds[1],profile=ds[2],control_error="")
    except error as exc:
        result.update(geom=0.,endpoint=0.,profile=0.,control_error=type(exc).__name__)
    try:
        c=law_cone.solve(image,g.log_map)
        need(-1.<=c.depth_m<=3. and 0<=c.score<np.inf,"cone")
        result.update(cone=float(c.depth_m),cone_score=float(c.score),cone_raw=float(c.raw_m),
                      cone_edge=int(c.edge),cone_error="")
    except error as exc:
        result.update(cone=0.,cone_score=0.,cone_raw=0.,cone_edge=0,cone_error=type(exc).__name__)
    try:
        q=native_profile.predict(image,g.sun,g.view,g.width,g.center,g.shell)
        d,s=float(q["depth_m"]),float(q["score"])
        need(-3<=d<=3 and 0<=s<np.inf,"native")
        result.update(native=d,native_score=s,status=q["status"],converged=int(q["converged"]),
                      winner=int(q["winner_converged"]),native_error="")
    except error as exc:
        result.update(native=0.,native_score=0.,status="error",converged=0,winner=0,
                      native_error=type(exc).__name__)
    return result
