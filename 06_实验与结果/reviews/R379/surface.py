"""Orthographic first hits of the actual 1-sigma ellipsoids; units in mm."""
import numpy as np
from evidence import axes, require

LOW, HIGH = 3.63, 3.69
BG = '#f1f5f7'
RAMP = np.array([[63,61,139],[23,110,168],[10,161,177],[93,201,189],[216,234,150]])
ORI = (65, 28)


def basis(az, el):
    a,b = np.radians([az,el])
    c,s = np.cos(a),np.sin(a)
    u,t = np.cos(b),np.sin(b)
    B = np.array([[c,0,s],[t*s,u,-t*c],[-u*s,t,u*c]])
    require(np.allclose(B@B.T, np.eye(3)) and np.linalg.det(B)>0, 'basis')
    return B


def objects(states, indices):
    origin = states['base']['xyz'][indices[0]].astype(float)
    return {name:[dict(id=int(f['id'][i]), p=(f['xyz'][i]-origin)*1000,
                  L=axes(f,i)*1000, z=float(f['xyz'][i,2]), a=float(f['alpha'][i]),
                  gray=float(f['gray'][i])) for i in indices] for name,f in states.items()}


def layout(scene, B, aspect):
    boxes = [(B@o['p'], np.linalg.norm(B@o['L'],axis=1)) for group in scene.values() for o in group]
    lo,hi = np.min([p-r for p,r in boxes],0),np.max([p+r for p,r in boxes],0)
    span = max(hi[0]-lo[0],(hi[1]-lo[1])*aspect)*1.08
    return (lo+hi)[:2]/2,span


def paint(group, B, centre, width, w=840, h=600):
    pitch = width/w
    co = centre-[w*pitch/2,h*pitch/2]
    depths = np.full((h,w),np.inf)
    owner = np.full((h,w),-1)
    rgb = np.zeros((h,w,3))
    rgb[:] = [241,245,247]
    light = np.array([-.38,-.63,-.68])
    light /= np.linalg.norm(light)
    residual = 0.
    for k,o in enumerate(group):
        p = B@o['p']
        L = B@o['L']
        R = np.linalg.norm(L[:2],axis=1)
        Q = np.linalg.inv(L@L.T)
        left,top = np.maximum(0,np.floor((p[:2]-R-co)/pitch).astype(int))
        right,bottom = np.minimum([w,h],np.ceil((p[:2]+R-co)/pitch).astype(int))
        if left>=right or top>=bottom:
            continue
        y,x = np.ogrid[top:bottom,left:right]
        u,v = (x+.5)*pitch+co[0]-p[0],(y+.5)*pitch+co[1]-p[1]
        b = Q[0,2]*u+Q[1,2]*v
        disc = b*b-Q[2,2]*(Q[0,0]*u*u+2*Q[0,1]*u*v+Q[1,1]*v*v-1)
        dz = (-b-np.sqrt(np.maximum(disc,0)))/Q[2,2]
        depth = depths[top:bottom,left:right]
        yy,xx = np.nonzero((disc>=0) & (dz+p[2]<depth))
        if not len(xx):
            continue
        dp = np.stack((u[0,xx],v[yy,0],dz[yy,xx]))
        N = Q@dp
        residual = max(residual,np.abs((N*dp).sum(0)-1).max())
        N /= np.linalg.norm(N,axis=0)
        shade = .44+.50*np.maximum(light@N,0)+.10*np.maximum(-N[2],0)
        half = light-[0,0,1]
        gloss = np.maximum(half@N/np.linalg.norm(half),0)**26
        base = np.array([np.interp(o['z'],np.linspace(LOW,HIGH,len(a)),a) for a in RAMP.T])
        rgb[yy+top,xx+left] = shade[:,None]*base+gloss[:,None]*51
        depth[yy,xx] = dp[2]+p[2]
        owner[yy+top,xx+left] = k
    require(residual<1e-8, 'intersection residual')
    return rgb.clip(0,255).astype(np.uint8),owner
