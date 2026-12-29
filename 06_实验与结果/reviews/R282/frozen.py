"""Read two frozen Git objects. Verify ratios and challenge the square witnesses."""
import json
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
REV = "ce45ad4d621780bff1ca4c14b22f175ea7a31967"
PATH = "06_实验与结果/reviews/R274/"
J0 = isqrt(2*10**80)
JLOW = F(24,17)-F(4*(J0+1),17*10**40)
JHIGH = F(24,17)-F(4*J0,17*10**40)


def check(x, label):
    if not x:
        raise ArithmeticError(label)


def read(name):
    return json.loads(subprocess.check_output(
        ["git", "show", REV+":"+PATH+name+".json"], cwd=ROOT))


def lower(x, y, label, upper=False):
    d = (F(x)-y) if upper else (y-F(x))
    check(0 <= d < F(1,10**12), label)


def digits(t, up=False):
    z = (-1 if up else 1)*t
    v = (z*10**9)//1
    v = -v if up else v
    check(v >= 0, "positive results")
    return f"{v//10**9}.{v%10**9:09d}"


def positive_tail(poly, start):
    # A quadratic is nonnegative on all integers >=start if its first
    # value and first two forward differences are nonnegative.
    a,b,c = (poly(i) for i in range(start,start+3))
    return min(a,b-a,c-2*b+a) >= 0


def case(rect, sq, theta, safe, power, k):
    e,u = F(rect["e"]), F(rect["u"])
    n = rect["last"]
    check(k == rect["k"] == sq["k"] and n == sq["last"], "alignment")
    check((u-F(1,10**k))**2 < F(1,2) < u*u and (u*10**k).denominator==1,
          "rational approach")
    check(2*u*u-1 == 2*e*(1+u)*(1+2*u) and 0<e<F(1,2), "critical tuning")
    check((n-1)*e**power < 1 <= n*e**power, "size")
    check(rect["direct"] == (k==1) and sq["direct"] == (n<=40), "audit flags")

    def H(i):
        return e*(1+i*u)

    def L(i):
        return 1/(1/H(i)+2)

    d0,d1,d2 = [H(i)-L(i) for i in range(3)]
    check(0 < d0 < d1 and d2 == 2*d1 < 2*e*u, "width and slopes")
    lift = (d0+d2)/2

    def old(i):
        return L(0)+F(i,2)*(L(2)-L(0))

    check(old(1)+lift == H(1) and L(2)>L(0), "old locks")
    k_r = (L(2)+n*lift)/L(0)
    k_s = (1+2*e)*(1+n*u)+2*e*(n-1)
    check(k_s*L(0) == old(n)+n*lift and k_s*L(0)>H(n)+(n-2)*d0/2, "square corner")
    lower(rect["kappa_upper"],k_r,"rectangle kappa",True)
    lower(sq["kappa_upper"],k_s,"square kappa",True)

    def hi(i):
        return H(i)+(i-2)*d0/2

    def lo(i):
        return H(i)-i*d1

    def width(i):
        return 2*lo(i)*hi(i)-(hi(i)-lo(i))

    check(width(2)==0 and positive_tail(width,2), "all integer columns")
    lower(sq["gap3_over_e2"],width(3)/e**2,"third column")

    def locks(t):
        a = 2-t
        b,c = 1+u,1+2*u
        g = e**2*(a*u*u-(t-a)*b*b-a*(t-a)*e*b*c)/(
            (1+t*e*b)*(1+a*e)*(1+a*e*c))
        def q(i):
            return (1-F(i,2))/(1/H(0)+a)+F(i,2)/(1/H(2)+a)
        check(q(1)+g==1/(1/H(1)+t) and 0<g<lift, "forced slope")
        return g,q

    g,q = locks(theta)
    weak = 1/L(1)-1/(q(1)+n*g)
    strong = 1/L(0)-1/(q(0)+n*g)
    check(strong > weak > 1 and rect["R_lower"]==sq["R_lower"], "last row")
    lower(rect["row_scaled_lower"],g/e**(power+1),"scaled slope")
    lower(rect["R_lower"],weak,"published lower")
    lower(rect["R_over_kappa_lower"],weak/k_r,"ratio lower")
    lower(rect["eR_lower"],e*weak,"scaled lower")

    # Stronger independent test. Construct the 3-lock plane at a slightly
    # smaller budget, then extend it. Only sufficient checks, no optimization.
    G,Q = locks(safe)
    bound = 1/L(0)-1/(Q(0)+n*G)
    check(bound >= max(strong,safe), "ordered optimum bracket")
    check(Q(2)>Q(0)>=L(0) and Q(2)+G<=old(2)+lift and Q(0)+G<=old(0)+lift,
          "first square band")
    for i in range(3):
        for z in (1/L(i),1/H(i)):
            check((1/Q(i)-z)**2 <= (1/old(i)-z)**2 + safe**2,"row 0 protection")
            check(1/(Q(i)+G)<=1/H(i)+safe,"row 1 near extreme")
            check(max(abs(1/(Q(i)+j*G)-z) for j in (0,n))<=bound,"first three radius")
    # For i>=3, Q(i)+jG <= old(i)+j*lift is the branch where
    # the proposed depth increases. In this branch the nearest truth
    # is the most restrictive. On the other branch the farthest is.
    def crossing(i):
        return (Q(i)-old(i))/(lift-G)

    def worst_q(i):
        return Q(i)+G*crossing(i)

    def far_margin(i,z):
        return safe*lo(i)*z-(z-lo(i))

    tests = dict(
        box=Q(n)+n*G<=k_s*L(0),
        near=positive_tail(lambda i:safe*hi(i)*Q(i)+Q(i)-hi(i),3),
        far3=far_margin(3,Q(3)+G*(crossing(3)//1))>=0,
        far4=positive_tail(lambda i:far_margin(i,worst_q(i)),4),
        radius=positive_tail(lambda i:bound*lo(i)*(Q(i)+n*G)-(Q(i)+n*G-lo(i)),3))
    # At column i=3 the radius-only sufficient condition can fail. Check
    # the actual squared-damage inequality rather than discarding the case.
    refined = not tests["far3"]
    if refined:
        end = crossing(3)//1
        check(0 <= end <= 3 and end <= n, "short correction")
        tests["far3"] = all(
            (1/(Q(3)+j*G)-1/lo(3))**2 <= (1/(old(3)+j*lift)-1/lo(3))**2+safe**2
            for j in range(end+1))
    failed = [key for key,ok in tests.items() if not ok]
    return dict(k=k, last=n, R_lower_both=digits(strong), R_upper_both=digits(bound,True),
                far3_needs_damage=refined, square_upper_verified=not failed, inconclusive=failed)


def run():
    a,b=read("checks"),read("squares")
    proxy=F(a["critical_proxy"])
    check(1<JLOW<JHIGH<proxy<2,"relaxation direction")
    t=a["constants"]["theta"]
    check(F(t[0]) <= JLOW and JHIGH <= F(t[1]),"J")
    check(set(a["cases"]) == set(b) == {"1","1.05","critical"}, "groups")
    ans={}
    for key,records in a["cases"].items():
        check(len(records)==len(b[key])==7,"size of group")
        par=(proxy,JLOW,2) if key=="critical" else (F(key),F(key),1)
        ans[key]=[case(r,s,*par,k) for k,(r,s) in
                  enumerate(zip(records,b[key],strict=True),1)]
    check(all(rec["square_upper_verified"] for group in ans.values() for rec in group),
          "inconclusive extra constraint")
    return ans


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,indent=2))
