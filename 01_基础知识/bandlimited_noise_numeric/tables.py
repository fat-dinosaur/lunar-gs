"""Outward-formatted intervals and the subcritical profile. Python standard library."""
from fractions import Fraction as F
import json

from check import EPS,HERE,RADII,Q,S,need,run


def fmt(x,up=False):
    need(x>=0,"nonnegative result")
    if x==0:
        return "0"
    factor = 0
    while x<1:
        x *= 10
        factor -= 1
    while x>=10:
        x /= 10
        factor += 1
    v = x*10**6
    y = -( (-v)//1 ) if up else v//1
    if y==10**7:
        y,factor = 10**6,factor+1
    return f"{y//10**6}.{y%10**6:06d}"+(f"e{factor:+d}" if factor else "")


def interval(low,high):
    a,b = fmt(low),fmt(high,True)
    need(F(a)<=low<=high<=F(b),"decimal direction")
    return f"[{a}, {b}]"


def tables(result,data):
    values = {}
    names = {EPS[0]:"0",EPS[1]:"$q^R$",EPS[2]:"$2^{-10}$",EPS[3]:"$2^{-28}$"}
    main = ["|R|误差|真实导数最优值区间|除以误差|间隙上限 ppm|","|---:|---|---:|---:|---:|"]
    side = ["|R|临界增幅 $M(q^R)/q^R$|临界割线斜率|对偶系数绝对和|",
            "|---:|---:|---:|---:|"]
    log_lo = sum(F(2,3**(2*k+1)*(2*k+1)) for k in range(32))
    log_hi = log_lo+F(9,4*65*3**65)
    max_gap = 0
    for row,w in zip(result["rows"],data,strict=True):
        r,label = row["r"],row["eps"]
        h = F(sum(map(abs,w["p"])),Q)
        epsilon = F(int(row["eps_lo"]),S),F(int(row["eps_hi"]),S)
        l,u = F(int(row["lo"]),S),F(int(row["hi"]),S)
        for (prev,kind),prior in values.items():
            if prev==r and prior["p"]==w["p"]:
                u = min(u,prior["uniform"]+h*epsilon[1])
        gap = -((-(u-l)*10**6)//l)
        max_gap = max(max_gap,gap)
        need(l<=u and gap<=row["gap_ppm"],"invalid tightening")
        if r>4 and label in EPS[2:]:
            need(u<values[r//2,label]["l"],"fixed noise monotonicity")
        values[r,label] = dict(l=l,u=u,p=w["p"],uniform=F(int(row["uniform"]),S))
        ratio = "—" if not epsilon[0] else interval(l/epsilon[1],u/epsilon[0])
        main.append(f"|{r}|{names[label]}|{interval(l,u)}|{ratio}|{gap}|")
        if label==EPS[1]:
            old = values[r,"zero"]
            need(old["u"]*10**6<=old["l"]*1000850 and
                 (old["u"]+epsilon[1]*h)*10**6<=l*1000850,"subcritical envelope")
            need(old["p"]==w["p"],"common subcritical dual")
            slope = interval((l-old["u"])/epsilon[1],(u-old["l"])/epsilon[0])
            need((l-old["u"])/epsilon[1]<=h,"secant lower and dual norm")
            side.append(f"|{r}|{ratio}|{slope}|{interval(h,h)}|")
            low,high = l/epsilon[1],u/epsilon[0]
            k = r.bit_length()-1
            need(r==2**k and low>k*log_hi+F(96,100) and high<k*log_lo+F(118,100),
                 "critical increment")
            need(r*(old["l"]/epsilon[1])**2>F(23,100)**2 and
                 r*(old["u"]/epsilon[0])**2<F(253,1000)**2,"zero noise ratio")
            if r>4:
                need(last<low,"strict critical growth")
            last = high
    return "\n".join(["# 连续频率子类的严格区间","",
        "导数单位为归一亮度每格。每档均含 2R+1 个一维位置，两帧。区间端点向外保留七位有效数字。"
        "间隙以原始有理上下界差除以下界，向上取整至百万分之一。显示端点会略微加宽区间。",
        "",*main,"","## 从无噪到临界档","",
        "割线斜率为 $(M(q^R)-M(0))/q^R$。两档使用同一组对偶系数。表中对该组复用较小的无噪余项上界。",
        "",*side,"",f"全表最大相对间隙上限为 {max_gap} ppm。",""])


if __name__=="__main__":
    result = run()
    need(json.loads((HERE/"intervals.json").read_bytes())==result,"integer enclosure drift")
    data = json.loads((HERE/"witness.json").read_bytes())
    raw = tables(result,data).encode()
    target = HERE/"TABLES.md"
    if target.exists():
        need(target.read_bytes()==raw,"table drift")
    else:
        with target.open("xb") as f:
            f.write(raw)
    print(raw.decode())
