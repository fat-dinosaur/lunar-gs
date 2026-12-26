"""Independent optical rendering of three exact ambiguity families. No author imports."""
import json
from pathlib import Path
import mpmath as m


def need(ok,msg):
    if not ok:
        raise ArithmeticError(msg)


def render(r,p,b,step,j):
    N = r+2 if p==2 else r+1
    B = b*m.pi
    h = m.cos(B/2)
    q = m.tan(B/4)**2
    t = step
    d = t*j
    response = lambda w:m.exp(-9*w*w/32)*m.sinc(w/2)
    constants = [response(B)*m.cot(B/2)/2,d*response(B)*h/2,d*response(B)/2]
    a = constants[p]
    # Collapse equal frequencies before summation. Coefficients are always constructed
    # in the pre-PSF radiance. Real part of complex exponentials gives each reading.
    amp,frequencies,terms = [],[],[]
    for k in range(N+1):
        w = 0 if k==N else 2*m.asin(m.sin(B/2)*m.cospi(m.mpf(k)/(2*N)))
        c = a*(-1)**k/(N*(2 if k in (0,N) else 1))/response(w)
        if w:
            u = (1-m.cos(w))/2
            if p==0:
                pos = -c*u/m.sin(w)*(m.tan(w*d/2)+1j)
            elif p==1:
                pos = c*u*m.exp(-1j*w*d)/(m.sin(w)*m.sin(w*d))
            else:
                pos = -1j*c*u/m.sin(w*d)
        else:
            pos = c/(4*d) if p==1 else m.mpc(0)
        neg = m.conj(pos) if p==0 else pos
        frequencies.append(w)
        amp.append(abs(pos))
        terms.append((response(w)*pos,response(w)*neg))
    grad = abs(j*m.fsum([-w*c.imag for w,(c,_) in zip(frequencies,terms)]))
    diff = abs(j*m.fsum([-m.sin(w)*c.imag for w,(c,_) in zip(frequencies,terms)]))
    # Evaluate both frames at every integer. Update only the sample phase by recurrence.
    profiles = []
    for world,offset in [(0,0),(1,0),(0,d*(2 if p==1 else 1)),(1,0 if p==1 else -d)]:
        values = [m.mpf("0.5")]*(2*r+1)
        for w,co in zip(frequencies,terms,strict=True):
            phase = m.exp(1j*w*(offset-r))*co[world]
            factor = m.exp(1j*w)
            for i in range(2*r+1):
                values[i] += phase.real
                phase *= factor
        profiles.append(values)
    mismatch = max(abs(x-y) for a0 in (0,2) for x,y in zip(profiles[a0],profiles[a0+1]))
    scaled = (1-m.mpf(1)/N)*(1-h*h)
    power = ((1-m.sqrt(1-scaled))/(1+m.sqrt(1-scaled)))**N
    if p==2:
        lower = j*d*d*response(B)*power/(6*N*N)
        need(diff>=a*j*power/(160*d*N**4),"discrete lower")
    else:
        lower = a*j*power/(2*m.sqrt(N))
    need(grad>lower>0 and m.fsum(amp)<m.mpf(".5"),"derivative or radiance")
    need(mismatch<m.mpf("1e-380"),"rendering disagreement")
    prec = lambda x:m.nstr(x,16)
    return dict(p=p,R=r,t=prec(step),B_pi=prec(b),v_j=prec(j),budget=prec(m.fsum(amp)),
                derivative=prec(grad),lower=prec(lower),root=prec(m.root(grad,r)),
                root_target=prec(q*m.root(t**p,r)),central=prec(diff))


def oblique():
    rows = []
    s = m.pi/4
    for r in (4,16,32,64,128):
        for base in (m.mpf(0),m.pi/4):
            for c in (m.mpf(2),m.mpf(8)):
                theta = base+c**(-r)/8
                a,b = m.cos(theta),m.sin(theta)
                raw = abs(a*m.sin(s*b)-b*m.sin(s*a))
                k = abs(a*b*(a*a-b*b))
                need(s**3*k/(3*m.pi)<raw<s**3*k/6,"oblique scale")
                rows.append(dict(R=r,near="diagonal" if base else "axis",c=int(c),
                                 unscaled_projection=m.nstr(raw,16),shape_factor=m.nstr(k,16)))
    return rows


def run():
    m.mp.dps = 400
    rows = []
    for p in (0,1,2):
        for r in (4,16,32,64,128):
            row = render(r,p,m.mpf(".5"),m.mpf(4)**(-r),m.sqrt(m.mpf(".5")))
            rows.append(row)
            print(p,r,row["root"],row["root_target"],flush=True)
        for b,step,j in [(1,1,m.mpf(1)),(7,2,m.mpf(".8")),(4,1,m.sqrt(m.mpf(".5")))]:
            t = m.mpf(step)/8
            if p!=1 and b==4:
                t = m.mpf(".5")-m.mpf(2)**(-80)
            rows.append(render(16,p,m.mpf(b)/8,t,j))
    return dict(working_digits=400,both_frames_max_error_below="1e-380",
                cases=rows,oblique=oblique())


if __name__=="__main__":
    data = (json.dumps(run(),indent=2,sort_keys=True)+"\n").encode()
    dest = Path(__file__).with_suffix(".json")
    if dest.exists():
        need(dest.read_bytes()==data,"diagnostic drift")
    else:
        with dest.open("xb") as f:
            f.write(data)
