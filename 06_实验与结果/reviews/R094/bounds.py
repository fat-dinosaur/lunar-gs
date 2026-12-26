"""R094. Statistical bounds only, with no storage or simulation dependencies."""
from statistics import NormalDist
import math
import numpy as np

DELTA = .05
CELLS = 6
LOG_BUDGET = math.log(2*CELLS/DELTA)
Z = NormalDist().inv_cdf(1-DELTA/(2*CELLS))
RATES = np.array([1/8,1/4,1/2,3/4,1,3/2])
WEIGHTS = np.array([.03,.12,.28,.37,.15,.05])


def projected_radius(rank):
    """Ranks are a priori upper bounds on dim span of all possible noise directions."""
    if rank == 0:
        return 0.
    if rank == 1:
        return Z
    if rank == 2:
        return math.sqrt(2*math.log(CELLS/DELTA))
    # Chi-square Laurent-Massart bound without a special-function dependency.
    t=math.log(CELLS/DELTA)
    return math.sqrt(rank+2*math.sqrt(rank*t)+2*t)


class Determinant:
    """One fixed affine direction in noise coordinates, g = h + K xi.

    Parameter h need not be known; it must be fixed or independent of xi.
    No post-hoc choice of K or of the rate grid. U for either sign may be negative.
    """
    def __init__(self,K):
        K=np.asarray(K,dtype=float)
        if K.ndim!=2 or K.shape[0]!=K.shape[1] or not np.isfinite(K).all():
            raise ValueError("fixed finite square noise map")
        size=np.linalg.norm(K,"fro")
        self.zero=not K.any()
        self.grid=[]
        if self.zero:
            return
        if not (0<size<math.inf):
            raise ValueError("numerical scale")
        rates=RATES*(math.sqrt(LOG_BUDGET)/size)
        for sign in (1,-1):
            args=[]
            for rate,w in zip(rates,WEIGHTS,strict=True):
                mat=np.eye(len(K))-sign*rate*K
                sv=np.linalg.svd(mat,compute_uv=False)
                if sv[-1]<1e-9*max(1.,sv[0]):
                    continue       # No weight redistribution.
                det_sign,logabs=np.linalg.slogdet(mat)
                if det_sign==0 or not math.isfinite(logabs):
                    continue
                # Floating cushion, NOT a proof of outward rounding.
                args.append((rate,math.log(w)+logabs-1e-10*(1+abs(logabs))-LOG_BUDGET))
            if not args:
                raise ArithmeticError("abstain: no usable atom")
            self.grid.append(np.asarray(args).T)

    @staticmethod
    def _invert(norm2,rate,base):
        # Solve sum exp(base + rate * u - rate^2 * norm2/2) = 1.
        # At hi one atom equals 1. At lo all are <= 1 / number of atoms.
        b=base[:,None]-.5*(rate[:,None]**2)*norm2
        lam=rate[:,None]
        hi=np.min(-b/lam,axis=0)
        lo=np.min((-b-math.log(len(rate)))/lam,axis=0)
        for _ in range(42):
            mid=(hi+lo)*.5
            above=np.exp(b+lam*mid).sum(axis=0)>=1
            hi=np.where(above,mid,hi)
            lo=np.where(above,lo,mid)
        return np.nextafter(hi,np.inf)

    def bounds(self,norm2):
        """Batched squared observed norms. Return U+ and U- so that -U- <= g'xi <= U+."""
        x=np.asarray(norm2,dtype=float)
        if x.ndim!=1 or not np.isfinite(x).all() or np.any(x<0):
            raise ValueError("squared norms")
        if self.zero:
            u=Z*np.sqrt(x)
            return u,u.copy()
        result=[]
        for rate,base in self.grid:
            v=self._invert(x,rate,base)
            if not np.isfinite(v).all():
                raise ArithmeticError("nonfinite interval")
            result.append(np.where(x==0,0.,v))
        return tuple(result)


def rays(linear,curvature):
    """(2 metrics, J rays, N trials) -> best nonnegative SINGLE ray or no step."""
    if linear.shape!=curvature.shape or linear.ndim!=3 or linear.shape[0]!=2:
        raise ValueError("shape")
    n=linear.shape[2]
    best=np.zeros(n)
    act=np.zeros(n)
    selected=np.zeros(n,dtype=int)
    for j in range(linear.shape[1]):
        a,b=linear[:,j]
        h,k=curvature[:,j]
        for top,bot in ((np.ones(n),np.ones(n)),(a,h),(b,k),(2*(a-b),h-k)):
            step=np.clip(np.divide(top,bot,out=np.zeros(n),where=bot!=0),0.,1.)
            lower=step*np.minimum(2*a-h*step,2*b-k*step)
            take=lower>best+1e-12
            best[take]=lower[take]
            act[take]=step[take]
            selected[take]=j
    return selected,act,best
