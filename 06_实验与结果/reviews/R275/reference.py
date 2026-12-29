"""Bounds with a shared additive scan error. Decimal table inputs treated as exact fractions."""
from fractions import Fraction as Fr
from tables import PAIRS, review, index, require, close, dump

PHASES = ((0,0,0),(0,12,0),(0,16,Fr("2.5")),(70,70,70),(95,95,95),(0,95,0))
METHODS = ("IP","IQ","AL","IL","BL")
MEAN = lambda v:sum(v,Fr(0))/len(v)


def mm(x,key):
    return 1000*Fr(x[key])


def chord(c,x,f,y,g):
    require(x<=c<=y and x<y,x,y,c)
    return f+(c-x)*(g-f)/(y-x)


def envelope(x,c):
    """Upper and lower bounds for E|r-c|, 0 <= c <= 100, fine only, no residual over 1 m."""
    require(x["layer"]=="fine" and int(x["gross"])==0 and 0<=c<=100,x["mode"],c)
    a,m,b,d = (mm(x,k) for k in ("mae","fine_offset","bias","debiased"))
    require(abs(b)<=a and abs(b-m)<=d and d<=a<=d+abs(m),x["mode"])
    q = lambda t: 1-Fr(int(x["lt"+str(t)]),int(x["n"]))
    require(0<=q(100)<=q(20)<=1,x["mode"])
    cap = 100-b+1800*q(100)
    upper = [a+c,d+abs(c-m),chord(c,0,a,100,cap)]
    if 0<m<100:
        upper.append(chord(c,0,a,m,d) if c<=m else chord(c,m,d,100,cap))
    if 20<=c:
        upper.append(c-b+2*(100-c)*q(20)+1800*q(100))
    lower = [d,abs(c-b),a-c]
    if m<0:
        lower.append(a+c*(a-d)/(-m))
    if c==0:
        lower.append(a)
    require(max(lower)<=min(upper),x["mode"],c)
    return max(lower),min(upper)


def exact_limits(r,t,delta):
    """For paired signed residuals, arbitrary shared pointwise errors; used by tests."""
    require(delta>=0,"radius")
    clip = lambda x:max(-delta,min(delta,x))
    value = lambda c:abs(r-c)-abs(t-c)
    return value(clip(r)),value(clip(t))


def bounds(b):
    raw = {p:b.row(54,p,"raw","fine") for p in PAIRS}
    geom = index(review("R253/geometry"),("pair",))
    for p,a in raw.items():
        g = geom[p,]
        require(a["n"]==g["fine"],p)
        for t,z in (("bias","bias_mm"),("mae","mae_mm"),("fine_offset","median_mm")):
            close(float(mm(a,t)),float(g[z]),p,t)
    rows = []
    for m in METHODS:
        new = {p:b.row(54,p,m,"fine") for p in PAIRS}
        for p in PAIRS:
            u = new[p]
            close(float(mm(u,"bias")-mm(raw[p],"bias")),
                  float(mm(u,"center_minus_raw")+mm(u,"read_minus_center")),p,m)
        gain = {p:mm(raw[p],"mae")-mm(new[p],"mae") for p in PAIRS}
        for cs in PHASES:
            offsets = dict(zip("ABC",cs,strict=True))
            lo,hi = {},{}
            for p in PAIRS:
                c = Fr(offsets[p[0]])
                a0,a1 = envelope(raw[p],c)
                t0,t1 = envelope(new[p],c)
                lo[p],hi[p] = a0-t1,a1-t0
                require(lo[p]<=hi[p] and gain[p]-2*c<=lo[p] and hi[p]<=gain[p]+2*c,p,m,cs)
            for group,ps in (("six",PAIRS),("B",PAIRS[2:4])):
                mean = lambda d:MEAN([d[p] for p in ps])
                g = mean(gain)
                require(g>0,m,group)
                out = dict(new=m,group=group,A_mm=float(cs[0]),B_mm=float(cs[1]),C_mm=float(cs[2]),
                           gain=float(g),safe_radius=float(g/2),lo=float(mean(lo)),hi=float(mean(hi)),
                           strict_flip=int(mean(hi)<0))
                out.update({p+"_hi":float(hi[p]) if p in ps else None for p in PAIRS})
                rows.append(out)
    return rows


def run(b):
    data = bounds(b)
    return {"reference.csv":dump(data)}
