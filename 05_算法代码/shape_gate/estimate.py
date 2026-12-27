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


ERRORS=(ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError)


def controls(images,geom):
    result={}
    try:
        y=ratios(images,geom)
    except ERRORS as exc:
        for name in ("geom","endpoint","profile"):
            result[name]=0.
            result[name+"_error"]=type(exc).__name__
        return result
    for name in ("geom","endpoint","profile"):
        try:
            if name=="geom":
                candidate=finish(y,geom)[0]
            elif name=="profile":
                candidate=solve(y,geom)[0]
            else:
                options=[finish(y-a,geom)[0] for a in
                         (geom.lambert,geom.lambert+geom.law_axis)]
                candidate=min(options,key=lambda e:e.mse)
            v=float(candidate.depth_m)
            need(-1.<=v<=3.,"profile")
            result[name]=v
            result[name+"_error"]=""
        except ERRORS as exc:
            result[name]=0.
            result[name+"_error"]=type(exc).__name__
    return result


def estimate(images,g):
    image=immutable(images)
    need(image.shape==(2,96,96) and image.min()>0 and type(g) is Public,"pair")
    result=controls(image,g.log_map)
    try:
        c=law_cone.solve(image,g.log_map)
        need(-1.<=c.depth_m<=3. and -1.<=c.raw_m<=3. and 0<=c.score<np.inf,"cone")
        result.update(cone=float(c.depth_m),cone_score=float(c.score),cone_raw=float(c.raw_m),
                      cone_edge=int(c.edge),cone_error="")
    except ERRORS as exc:
        result.update(cone=0.,cone_score=0.,cone_raw=0.,cone_edge=0,cone_error=type(exc).__name__)
    try:
        q=native_profile.predict(image,g.sun,g.view,g.width,g.center,g.shell)
        d,s=float(q["depth_m"]),float(q["score"])
        need(-3<=d<=3 and 0<=s<np.inf,"native")
        pos,neg=q["branches"] or ("skip","skip")
        result.update(native=d,native_score=s,status=q["status"],converged=int(q["converged"]),
                      winner=int(q["winner_converged"]),native_error="",
                      flat0=q["initial_flat_status"],flat=q["flat_status"],pos=pos,neg=neg,
                      at_gain=int(q["at_gain_bound"]),at_depth=int(q["at_depth_bound"]),
                      negative_fraction=float(q["negative_fraction"]),evals=int(q["evals"]))
    except ERRORS as exc:
        result.update(native=0.,native_score=0.,status="error",converged=0,winner=0,
                      native_error=type(exc).__name__,flat0="error",flat="error",pos="error",neg="error",
                      at_gain=0,at_depth=0,negative_fraction=0.,evals=0)
    return result
