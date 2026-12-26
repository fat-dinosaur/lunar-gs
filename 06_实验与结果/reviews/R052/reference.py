"""R052. Independent analytic rays and high-precision Chebyshev cubature.

No implementation under review is imported. Only the public CSV reader is used.
"""
from functools import lru_cache
import json
from math import comb

from mpmath import mp

from audit import H, HERE, analyze, require


@lru_cache(maxsize=None)
def rule(n, dps):
    """Integrate the interpolating polynomial against exact detector moments."""
    require(mp.dps == dps and n % 2 == 0)
    sigma, half, radius = mp.mpf(3)/4, mp.mpf(9)/20, mp.mpf(129)/20
    gamma = lambda k: mp.gammainc(mp.mpf(k+1)/2, 0, 32)
    g = {k: (2*sigma**2)**(k//2)*gamma(k)/gamma(0) for k in range(0,n,2)}
    moments = [mp.zero]*n
    for k in range(0,n,2):
        moments[k] = mp.fsum(comb(k,j)*g[j]*half**(k-j)/(k-j+1)
                             for j in range(0,k+1,2)) / radius**k
    left, right = [1], [0,1]
    cheb = [mp.one,mp.zero]
    for k in range(2,n):
        p = [0] + [2*c for c in right]
        for i,c in enumerate(left):
            p[i] -= c
        cheb.append(mp.fdot(p,moments[:k+1]))
        left, right = right, p
    nodes = []
    for j in range(n):
        angle = mp.pi*(j+mp.mpf(1)/2)/n
        weight = (1+2*mp.fsum(cheb[k]*mp.cos(k*angle) for k in range(2,n,2)))/n
        nodes.append((radius*mp.cos(angle), weight))
    for k in (0,2,8,n-2):
        require(abs(mp.fsum(w*(x/radius)**k for x,w in nodes)-moments[k]) < mp.mpf("1e-44"))
    return nodes


def _as_mp(text):
    return tuple(mp.mpf(x) for x in text.split())


def integrate(key, n, step="0"):
    """Camera-frame depth coordinate, not elevation, parameterizes the ray."""
    h,s,a,p = key
    h,t = mp.mpf(h),mp.mpf(step)
    px,py,xx,xy,yy = _as_mp((".19 -.26 0 0 0","-.22 .28 .038 -.021 -.034",
                             ".31 .08 -.028 .037 .045")[s])
    theta,phi = (mp.radians(k) for k in ((12,0),(32,51),(42,141))[a])
    c,d,l,r = mp.cos(theta),mp.sin(theta),mp.cos(phi),mp.sin(phi)
    x,y = _as_mp(("0 0",".5 .5",".11 -.29","-.43 .17",".25 .4",
                  "-.06 -.47",".38 -.23","-.32 .31")[p])
    x,y = h*x,h*y
    z = px*x+py*y+(xx*x*x+2*xy*x*y+yy*y*y)/2
    scale = 1-(d*(l*x+r*y)+c*z)/60
    u0,v0 = (c*(l*x+r*y)-d*z)/scale,(l*y-r*x)/scale
    modes = [_as_mp(text) for text in (".22 1.2 -.4 .7",".16 -1.8 2.15 -.85",".08 3.1 1.45 1.42")]
    nodes = rule(n,mp.dps)
    values, slopes = [], []
    for du, wu in nodes:
        u = u0+h*du
        az,bz = -u*d,c+u*d/60
        for dv, wv in nodes:
            v = v0+h*dv
            ax,ay = u*c*l-v*r,u*c*r+v*l
            bx,by = d*l-ax/60,d*r-ay/60
            kx,ky = xx*ax+xy*ay,xy*ax+yy*ay
            C = az-t-px*ax-py*ay-(ax*kx+ay*ky)/2
            B = bz-bx*(px+kx)-by*(py+ky)
            M = xx*bx*bx+2*xy*bx*by+yy*by*by
            root = mp.sqrt(B*B+2*C*M)
            depth = -2*C/(B+root)
            x,y = ax+depth*bx,ay+depth*by
            require(root > 0 and max(abs(x),abs(y)) < 18*h)
            f,j = mp.zero,mp.zero
            for amp,k1,k2,phase in modes:
                arg = k1*x+k2*y+phase
                f += amp*mp.sin(arg)
                j += amp*mp.cos(arg)*(k1*bx+k2*by)
            values.append(wu*wv*f)
            slopes.append(wu*wv*j/root)
    return mp.mpf(".49")+mp.fsum(values),mp.fsum(slopes)


def check(layers, result):
    selected = {}
    for method in ("positive5","inv_high10"):
        for h in (H[0],H[-1]):
            r = max(layers[method,1,0,h],key=lambda r:abs(r.b-r.j))
            selected[method+"_"+str(h)] = ((h,r.surface,r.camera,r.phase),r)
    h,s,c,sign = result["methods"]["positive5"]["inversions"]["full"]["worst"]
    group = [r for r in layers["positive5",1,0,h] if r.surface==s and r.camera==c]
    top = max(group,key=lambda r:abs(r.b*(r.v-r.a)))
    selected["bias"] = ((h,s,c,top.phase),top)
    out = {}
    for name,(key,r) in selected.items():
        n = 64 if key[0] == H[0] else 32
        first = integrate(key,n-12)
        v,j = integrate(key,n)
        out[name] = dict(key=key, orders=[n-12,n], truth=[mp.nstr(x,32) for x in (v,j)],
                         order_difference=[float(abs(a-b)) for a,b in zip(first,(v,j))],
                         stored_minus_new=[float(r.v-v),float(r.j-j)],
                         estimate_minus_new=[float(r.a-v),float(r.b-j)])
        print(name,out[name],flush=True)
    # Reintegrate just one eight-phase set, including a much smaller true step.
    energy = mp.fsum(mp.mpf(r.b)**2 for r in group)
    data = []
    for t in ("0", "0.00001", "0.01"):
        obs = [integrate((h,s,c,r.phase),64,t)[0] for r in group]
        step = mp.fsum(mp.mpf(r.b)*(y-r.a) for r,y in zip(group,obs)) / energy
        item = dict(t=t, step=mp.nstr(step,28))
        if t != "0.00001":
            item["max_stored_error"] = float(max(abs(y-(r.v if t=="0" else r.high))
                                                 for r,y in zip(group,obs)))
        data.append(item)
        print(item,flush=True)
    return dict(selected=out, small_step=data)


if __name__ == "__main__":
    result, _, _, layers = analyze()
    with mp.workdps(72):
        data = check(layers,result)
    text = json.dumps(data,sort_keys=True,indent=2)+"\n"
    path = HERE / "reference.json"
    if path.exists():
        require(path.read_text() == text)
    else:
        path.write_text(text,encoding="ascii",newline="\n")
