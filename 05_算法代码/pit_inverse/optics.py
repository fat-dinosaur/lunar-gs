"""E029. Only analytic shape, camera and radiometric operator enter these matrices."""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
from scipy.sparse import coo_matrix

from pit_forward import profile, reflectance
from repeat_projection import intersect

ROOT = Path(__file__).resolve().parents[2]
R = 1737400.
HALF = 20
SIGMA = .55
CUTOFF = 4.
SIDE = 2*HALF+1
X, Y = (w.flatten().astype(float) for w in np.meshgrid(
    np.arange(-HALF,HALF+1), np.arange(-HALF,HALF+1)))
MODELS = ("height_geom", "height", "splat_geom", "splat", "transport", "ray_light")
LON, LAT = np.deg2rad(json.loads((ROOT/"04_月球数据/repeat_geometry/sources.json")
                    .read_text(encoding="utf8"))["sites"]["primary"]["center"])
EAST = np.array([-np.sin(LON),np.cos(LON),0.])
NORTH = np.array([-np.cos(LON)*np.sin(LAT),-np.sin(LON)*np.sin(LAT),np.cos(LAT)])


def check(value, name):
    if not value:
        raise ValueError(name)


def on_image(view, x, y, z):
    u,v,ok = view.local(x,y,z)
    check(np.all(ok), "numerical projection outside crop")
    return np.array([u,v])


def normalized(row, col, weights, pixels, n):
    part = np.bincount(row, weights, minlength=len(pixels))
    check(np.min(part)>1.e-8 and np.isfinite(part).all(), "empty Gaussian coverage")
    return stencil(pixels[row], col, weights/part[row]/4, n)


@dataclass
class Stencil:
    rows: np.ndarray
    cols: np.ndarray
    values: np.ndarray
    n: int
    base: object

    def apply(self, light):
        return coo_matrix((self.values*light,(self.rows,self.cols)),
                          shape=(self.n,len(X))).tocsr()


def stencil(rows, cols, values, n):
    s = Stencil(rows,cols,values,n,None)
    s.base = s.apply(1.)
    check(abs(s.base.sum(axis=1).A1-1.).max()<2.e-13, "DC normalization")
    return s


class Frame:
    """Fixed native support. Pixel centres are integer. Each pixel has four samples."""
    def __init__(self, view, holdout=False):
        u,v = np.meshgrid(np.arange(28,68),np.arange(28,68))
        take = (u-48)**2+(v-48)**2 <= 17**2 if holdout else np.ones(u.shape,bool)
        self.col,self.row = u[take],v[take]
        self.n = len(self.col)
        self.u = (self.col[:,None]+np.array([-.25,.25,-.25,.25])).ravel()
        self.v = (self.row[:,None]+np.array([-.25,-.25,.25,.25])).ravel()
        self.pixel = np.repeat(np.arange(self.n),4)
        self.key = (view.pid,view.sample0,view.line0,view.rotation_deg)
        self.view = view
        self.holdout = holdout
        # Two sphere intersections are enough to start each height-field solve.
        self.ray0 = self.at_height(0.)
        x1,y1 = self.at_height(1.)
        self.sx,self.sy = x1-self.ray0[0],y1-self.ray0[1]

    def at_height(self,h):
        v = self.view
        xyz,ok = intersect(v.camera,self.u+v.sample0,self.v+v.line0,h)
        check(ok.all(), "missing subpixel ray")
        rot = np.deg2rad(v.rotation_deg)
        c,s = np.cos(rot),np.sin(rot)
        return ((xyz @ (c*EAST-s*NORTH))*R/(R+h),
                (xyz @ (s*EAST+c*NORTH))*R/(R+h))

    def hits(self, depth, shape):
        # Picard on a secant, followed by exact ray/sphere closure.
        x0,y0 = self.ray0
        x,y = x0,y0
        for _ in range(12):
            h = profile(x,y,depth,shape)[0]
            x,y = x0 + self.sx*h, y0 + self.sy*h
        for _ in range(10):
            h = profile(x,y,depth,shape)[0]
            x,y = self.at_height(h)
            hh,p,q = profile(x,y,depth,shape)
            if np.max(abs(hh-h)) < 5.e-9:
                return x,y,p,q
        raise ValueError("ray iteration did not close")

    def height_field(self, depth, shape):
        x,y,p,q = self.hits(depth,shape)
        i,j = np.floor(x).astype(int),np.floor(y).astype(int)
        check(min(i.min(),j.min())>=-HALF and max(i.max(),j.max())<HALF, "hat support")
        base = (j+HALF)*SIDE+i+HALF
        a,b = x-i,y-j
        weights = np.array([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b])
        s = stencil(np.tile(self.pixel,4), (base[None,:]+np.array(
            [0,1,SIDE,SIDE+1])[:,None]).ravel(),weights.ravel()/4,self.n)
        return s,p,q

    def jets(self,depth,shape):
        z,p,q = profile(X,Y,depth,shape)
        uv = on_image(self.view,X,Y,z)
        delta = .025
        partial = []
        for x,y,h in ((delta,0.,0.),(0.,delta,0.),(0.,0.,delta)):
            right = on_image(self.view,X+x,Y+y,z+h)
            left = on_image(self.view,X-x,Y-y,z-h)
            partial.append((right-left)/(2*delta))
        az = partial[2]
        a,c = partial[0]+p*az
        b,d = partial[1]+q*az
        det = a*d-c*b
        check(np.min(abs(det))>.6 and np.ptp(np.sign(det))==0., "singular footprint")
        return z,p,q,uv,a,b,c,d,az,det

    def gaussians(self,depth,shape):
        check(not self.holdout, "splat design is a fitting operator")
        z,p,q,uv,a,b,c,d,az,det = self.jets(depth,shape)
        # Enumerate only the projected bounding boxes on the 80 x 80 subpixel lattice.
        half = SIGMA*CUTOFF*np.array([np.hypot(a,b),np.hypot(c,d)])
        x0,y0 = np.clip(np.ceil(2*(uv-half-27.75)).astype(int),0,80)
        x1,y1 = np.clip(np.floor(2*(uv+half-27.75)).astype(int)+1,0,80)
        width = x1-x0
        count = width*(y1-y0)
        j = np.repeat(np.arange(len(z)),count)
        m = np.arange(len(j))-(np.cumsum(count)-count)[j]
        ix,iy = x0[j]+m%width[j],y0[j]+m//width[j]
        sub = 4*(40*(iy//2)+(ix//2))+2*(iy%2)+ix%2
        du,dv = self.u[sub]-uv[0,j],self.v[sub]-uv[1,j]
        dx = (d[j]*du-b[j]*dv)/det[j]
        dy = (a[j]*dv-c[j]*du)/det[j]
        dist = (dx*dx+dy*dy)/(SIGMA*SIGMA)
        keep = dist<=CUTOFF**2
        j,sub,dx,dy = j[keep],sub[keep],dx[keep],dy[keep]
        s = normalized(sub,j,np.exp(-.5*dist[keep]),self.pixel,self.n)
        # An inverse tangent patch gives a first point. Correct only the height defect.
        gx,gy = X[j]+dx,Y[j]+dy
        err = profile(gx,gy,depth,shape)[0]-(z[j]+p[j]*dx+q[j]*dy)
        tx = gx-((d*az[0]-b*az[1])/det)[j]*err
        ty = gy-((a*az[1]-c*az[0])/det)[j]*err
        _,tp,tq = profile(tx,ty,depth,shape)
        return s,sub,p,q,tp,tq,gx,gy,tx,ty


class Design:
    def __init__(self, frame, depth, shape, ray_only=False):
        self.frame = frame
        self.hat,self.p,self.q = frame.height_field(depth,shape)
        self.ray_only = ray_only
        if not ray_only:
            (self.gauss,self.sub,self.np,self.nq,self.tp,self.tq,
             self.gx,self.gy,self.tx,self.ty) = frame.gaussians(depth,shape)

    def matrix(self, view, model, law):
        check((view.pid,view.sample0,view.line0,view.rotation_deg)==self.frame.key, "stale camera")
        def light(p,q):
            x = reflectance(p,q,view.sun,view.view,law)
            check(np.min(x)>.02 and np.isfinite(x).all(), "unlit element")
            return x
        if model=="height":
            return self.hat.apply(np.tile(light(self.p,self.q),4))
        if model=="height_geom":
            return self.hat.base*float(light(0.,0.))
        if model=="splat_geom":
            return self.gauss.base*float(light(0.,0.))
        if model=="splat":
            return self.gauss.base.multiply(light(self.np,self.nq)).tocsr()
        if model=="transport":
            return self.gauss.apply(light(self.tp,self.tq))
        if model=="ray_light":
            return self.gauss.apply(light(self.p,self.q)[self.sub])
        raise ValueError("unknown model")
