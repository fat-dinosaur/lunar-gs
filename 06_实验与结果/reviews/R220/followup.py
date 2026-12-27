"""Post-table checks only, interval verification by default."""
from pathlib import Path
import sys
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verify as z
from verify import S, I, need, hit, D, ac, directions, HERE

decay=z.L["M"]["decay"]


def propose():
    import scan as m
    import numpy as np
    out=[]
    for west in (True,False):
        w,inf=m.solve(.36,west,6)
        A,B,*_=m.build(.36,west,6)
        _,_,_,y,_,margin=m.test(A.T.tocsr(),B.T.tocsr(),not west,-(inf["guess"]+.00003))
        need(margin>1e-7,"margin")
        out.append(dict(w=w.tolist(),dual=np.rint(y*1e10).astype(np.int64).tolist()))
    return out


def exp(x):
    if x.b<=0:
        return decay(-x)
    if x.a>=0:
        return 1/decay(x)
    return I.raw(exp(x.lo()).a,exp(x.hi()).b)


def bump(x):
    v=1-x.sq()/100
    return I.raw(max(0,v.a),max(0,v.b)).sq()


def smooth(west):
    slope=I("-.05" if west else ".05")
    c=I(-30 if west else 30)
    target=I(".04255" if west else ".04382")
    # Compare old/new kernel ratios after cancelling exp(slope*(u-c)).
    def eval_pair(x):
        u=c+x
        f=z.factor(u,west)
        b=bump(x)
        shifted=[]
        for j,(cam,_,_) in enumerate(directions):
            d=(1-2*j)*D*hit(u,cam if west else ac)[0]/2
            if not west:
                d=-d
            shifted.append(exp(slope*d)*bump(x+d))
        if west:
            return sum(shifted),b*sum(f)
        return sum(v*w for v,w in zip(f,shifted,strict=True)),2*b

    def check(x,n):
        a,b=eval_pair(x)
        if a.a>(b*exp(target)).b:
            return 1
        need(n>0,"unresolved interval")
        cut=(x.a+x.b)//2
        return check(I.raw(x.a,cut),n-1)+check(I.raw(cut,x.b),n-1)
    count=check(I(-10,10),26)
    a,b=eval_pair(I("2.14" if west else "-1.36"))
    bound=z.ln(a/b)
    need(bound.a>target.b,"interior test point")
    return I.raw(target.a,bound.b),count


if __name__=="__main__":
    path=HERE/"contrast360.json"
    if sys.argv[1:]==["--create"]:
        cases=propose()
        with path.open("x",encoding="ascii",newline="\n") as f:
            f.write(json.dumps(cases,separators=(",",":"))+"\n")
    else:
        cases=json.loads(path.read_text())
    a,b=[z.certify(z.parts(360,i==0),i==0,"6",row,row["dual"]) for i,row in enumerate(cases)]
    print("360 mm R6",a.fmt(),b.fmt(),(a+b).fmt())
    (w,n),(e,m)=map(smooth,(True,False))
    print("smooth",w.fmt(),e.fmt(),(w+e).fmt(),"leaves",n,m)
