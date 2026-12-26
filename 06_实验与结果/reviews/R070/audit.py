"""Independent 130-digit cross-check. Distinguish exact inequalities from diagnostics."""
from fractions import Fraction
from functools import cache
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import mpmath as m

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
AUTHOR = "01_基础知识/bandlimited_upper/"
REV = "c09e6e5a40434f65c1054759e2b3ea857b07281f"
m.mp.dps = 130
PI = m.pi
AMP = m.exp(-PI**2/32)/2
OMEGA = PI/3
DELTA = AMP*m.sin(PI/12)/OMEGA


def need(ok,why):
    if not ok:
        raise ArithmeticError(why)


def source(name):
    data = subprocess.check_output(["git","--no-lazy-fetch","--no-replace-objects",
                                    "cat-file","blob",REV+":"+AUTHOR+name],cwd=ROOT)
    need(data==(ROOT/AUTHOR/name).read_bytes(),"version "+name)
    return data


def val(x):
    z = Fraction(x)
    return m.mpf(z.numerator)/z.denominator


def compare_rate(row):
    B = PI*val(row["B_pi"])
    R = row["R"]
    q,h = m.tan(B/4)**2,m.cos(B/2)
    L = m.sin(B/2)**2
    # Sum geometric series and its derivative as separate contributions.
    T = lambda r:32*q**r*((r+1)/(1-q)+q/(1-q)**2)/(h*m.sqrt(L))
    upper = 28*(1/h+T(1))*T(R)
    n = R+2
    a = m.asin(m.sqrt(L*(n-1)/n))
    lower = m.tan(a/2)**(2*n)/(10000*n*n)
    need(0<val(row["lower"])<=lower<upper<=val(row["upper_d2"]),"rate")
    need(val(row["q"][0])<q<val(row["q"][1]),"rate base")


@cache
def full_window(b,r):
    a = PI*(1-val(b))/8
    def P(j):
        n = max(j,int(m.ceil(1/a)))
        return (m.digamma(n+m.mpf(".5"))-m.digamma(j+m.mpf(".5"))+1/(2*(a*n)**2))*2/PI
    return 1+P(0),P(r)/m.cosh(6*a*(r+m.mpf(".5")))


def window(b,r,d):
    c,t = full_window(b,r)
    return c**d,d*c**(d-1)*t


def compare_noise(row):
    b,r,d = (row[k] for k in ("B_pi","R","d"))
    e = val(row["eps"])
    c,t = window(b,r,d)
    cost = e*(1+c)+t/2
    gap = DELTA-2*cost
    need(val(row["single_residual_upper"])>=cost and
         val(row["uniform_wrong_gap_lower"])<=gap and
         val(row["sample_witness_positive_dx_lower"])<=max(0,gap/AMP),"certificate constants")
    mult = 3*PI/(4*m.sin(3*PI/8))
    lam = m.sin(PI*val(b)/3)**2
    estimates = [mult*(4*e*c+2*window(b,r-(2*k+2)//3,d)[1]+lam**(k+1))
                 for k in range(3*r//2+1)]
    k = row["interior_filter_degree"]
    best = estimates.index(min(estimates))
    need(0<=k<len(estimates) and estimates[k]<=val(row["directional_derivative_upper"]),
         "published filter degree")
    if k!=best:
        return dict(B_pi=b,d=d,R=r,eps=row["eps"],published=k,ideal=best,
                    excess=m.nstr(estimates[k]-estimates[best],10))


def weights(b,r,x):
    a = (1-val(b))*PI/8
    span = r+m.mpf(".5")
    def kernel(z):
        return m.sincpi(z)*m.sinc(a*z)**2*m.cosh(6*a*m.sqrt(span**2-z*z))/m.cosh(6*a*span)
    return [kernel(i-x) for i in range(-r,r+1)]


def boxes(row):
    b,r,d = row["B_pi"],row["R"],row["d"]
    _,tail = window(b,r,d)
    def gap(x,y):
        w = weights(b,r,x)
        h = weights(b,r,y) if d==2 else [m.mpf(1)]
        observed = m.fsum(v*m.sin(i*OMEGA) for i,v in zip(range(-r,r+1),w))*AMP/OMEGA*m.fsum(h)
        norm = m.fsum(map(abs,w))*m.fsum(map(abs,h))
        return abs(DELTA-observed)-(1+norm)/1024-tail/2-val("7/80")
    # Tile [-.5,0] by widths 1/4, [-.5,.5] by widths 1/10.
    queries = product([val("-1/8"),val("-3/8")],
                      [m.mpf(i)/20 for i in range(-9,10,2)] if d==2 else [0])
    values = [gap(x,y) for x,y in queries]
    need(len(values)==row["boxes"] and min(values)>val(row["gap_lower"])>0,"wrong-side boxes")
    return min(values)


def probe_coefficients():
    sys.path.insert(0,str(ROOT/AUTHOR))
    try:
        import certificate as author
        need(Path(author.__file__).resolve()==ROOT/AUTHOR/"certificate.py","module identity")
        count = 0
        for b,r,x in product(("1/8","1/2","3/4","7/8","1023/1024"),(0,1,4,16,32,64),
                             ("0","-1/2","1/2","-1/8","1/10000000000000000000000000")):
            target = weights(b,r,val(x))
            for i,y in zip(range(-r,r+1),target,strict=True):
                l,u = author.coefficient(Fraction(i)-Fraction(x),Fraction(b),r)
                # Only exact mathematical zeros and ones are rounded here.
                if x=="0":
                    y = int(i==0)
                need(val(l)/author.S<=y<=val(u)/author.S,"out-of-interval weight")
                count += 1
        return count
    finally:
        sys.path.pop(0)


def run():
    for name in ("README.md","RATE.md","LOWER.md","STABILITY.md","certificate.py","bounds.py","test_e023.py"):
        source(name)
    published = json.loads(source("bounds.json"))
    tests = json.loads(source("tests.json"))
    for cmd,target in (("bounds.py",published),("test_e023.py",tests)):
        data = subprocess.check_output([sys.executable,"-B",cmd],cwd=ROOT/AUTHOR)
        need(json.loads(data)==target,"published script reproducibility")
    rates = published["rates_t_1_4"]
    noise = published["noise_t_1_4"]
    need(len(rates)==18 and len(noise)==72,"row count")
    for row in rates:
        compare_rate(row)
    degree = [delta for row in noise if (delta:=compare_noise(row))]
    gaps = [boxes(row) for row in tests["exclusions"]]
    return dict(revision=REV,decimal_precision=m.mp.dps,replayed=True,rates=len(rates),noise=len(noise),
                changed_ideal_degrees=degree,ideal_min_gap=m.nstr(min(gaps),18),
                shifted_boxes=sum(row["boxes"] for row in tests["exclusions"]),
                weight_checks=probe_coefficients())


if __name__=="__main__":
    data = (json.dumps(run(),indent=2,sort_keys=True)+"\n").encode()
    print(data.decode())
    path = HERE/"audit.json"
    if path.exists():
        need(data==path.read_bytes(),"diagnostics drift")
    else:
        with path.open("xb") as f:
            f.write(data)
