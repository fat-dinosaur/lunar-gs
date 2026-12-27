"""R221 exact moving boxes on R201 synthetic surfaces. No input images."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
cfg = json.loads((ROOT.parent/"R201"/"directions.json").read_bytes())
A = np.array(cfg["view_shear"])
B = np.array(cfg["basis"])
S,V = np.array(cfg["solar"]),np.array(cfg["views"])
b = A[0]-A[1]
e = b/np.linalg.norm(b)
axes = np.array([e,[-e[1],e[0]]])
ab = A@B.T
sb = (S[:,:2]/S[:,2:])@B.T
q = B@axes.T
k = np.pi/18
grid = ((-64,-44,-20,0,20,44,64),(-54,-32,-10,10,32,54))
X = np.array([(x,y) for g in grid for y in g for x in g])
NAMES = ("true","flat","up4","down4","up8","co4")
LAWS = ("Lambert","LS","mix")
MATS = ("plain","sines","plus","minus")
RATIOS = ((1,3),(1,1),(3,1))
SHIFTS = dict(six=4*b,zero=np.zeros(2),small=np.array([.5,1])@axes,big=1.6*e)


def setup(j,ratio):
    return (2*np.pi*np.array([((5*j+1)%13)/13,((7*j*j+3*j+2)%17)/17]),
            .16*np.array(ratio)/np.linalg.norm(ratio))


def boxes(n):
    u,w = np.polynomial.legendre.leggauss(n)
    return np.stack(np.meshgrid(u,u),axis=-1).reshape(-1,2)/2,np.outer(w,w).ravel()/4


def response(theta,amp,view,mat=None,law=None,grad=False):
    """theta[...,2] are phases on the zero-height chart, before intersecting the graph."""
    a,c = ab[view]
    U,W = sb[view]
    t,r = theta[...,0],theta[...,1]
    x,y = amp
    h = 0.
    # h = k*z. Newton for the single scalar ray equation.
    for _ in range(3):
        l,m = t+a*h,r+c*h
        h = h-(h-x*np.sin(l)-y*np.sin(m))/(1-a*x*np.cos(l)-c*y*np.cos(m))
    l,m = t+a*h,r+c*h
    sl,sm = np.sin(l),np.sin(m)
    cl,cm = np.cos(l),np.cos(m)
    p,w = x*cl,y*cm
    inc,em = 1-U*p-W*w,1-a*p-c*w
    norm = np.sqrt(1+p*p+w*w)
    s,v = S[view,2],V[view,2]
    denom = (s*inc+v*em)/(s+v)
    L,T = inc/norm,inc/denom
    if mat is None:
        if np.max(abs(h-x*sl-y*sm))>2e-13:
            raise ArithmeticError("inverse")
        return np.stack((L,T),axis=-1)
    rho,dl,dm = ((1.,0.,0.),(1+.12*(sl+sm),.12*cl,.12*cm),
                 (1+.12*cl,-.12*sl,0.),(1-.12*cl,.12*sl,0.))[mat]
    alpha = (1.,0.,.5)[law]
    F = alpha*L+(1-alpha)*T
    if not grad:
        return rho*F
    # Derivatives of radiance wrt the two phases at the actual intersection.
    def part(sun,eye,component):
        dL = (-sun-L*component/norm)/norm
        dT = (-sun+T*((s*sun+v*eye)/(s+v)))/denom
        return alpha*dL+(1-alpha)*dT
    f = dl*F-rho*part(U,a,p)*x*sl
    g = dm*F-rho*part(W,c,w)*y*sm
    mix = (a*f+c*g)/em
    return np.stack((rho*F,k*(f+p*mix),k*(g+w*mix)),axis=-1)


class Trial:
    def __init__(self,j,ratio,mode,n=3):
        self.phase,self.amp = setup(j,ratio)
        self.shift = SHIFTS[mode]
        self.num = 6 if mode=="six" else 5
        off,self.w = boxes(n)
        self.origins,self.unit = [],[]
        for i in (0,1):
            rows,units = [],[]
            for h,move in ((0,0),(None,0),(4,0),(-4,0),(8,0),(4,4*A[0]))[:self.num]:
                z = np.zeros(len(X)) if h is None else h+np.sin(k*((X-move)@B.T)+self.phase)@self.amp/k
                ray = (X-z[:,None]*A[i])[:,None,:]+off
                angles = k*(ray@B.T)+self.phase
                rows.append(angles if i==0 else angles-k*(self.shift@B.T))
                if h is None:
                    units.append(np.ones((len(X),2)))
                else:
                    intrinsic = angles+k*((h*A[i]-move)@B.T)
                    resp = response(intrinsic,self.amp,i)
                    units.append(np.einsum("naj,a->nj",resp,self.w))
            self.origins.append(np.array(rows))
            self.unit.append(np.array(units))

    def anonymous(self,idx,mat,law):
        weights,amp = self.w,self.amp
        left = np.log(response(self.origins[0][idx],amp,0,mat,law)@weights)
        base = self.origins[1][idx]
        def right(p,deriv=False):
            z = response(base+k*(p@q.T),amp,1,mat,law,deriv)
            if not deriv:
                return np.log(z@weights)
            val = np.einsum("naj,a->nj",z,weights)
            return np.log(val[:,0]),(val[:,1:]@q)/val[:,0,None]
        return left,self.unit[0][idx],self.unit[1][idx],right
