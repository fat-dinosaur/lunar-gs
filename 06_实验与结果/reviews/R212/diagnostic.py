"""Independent normalization for a joint first-order surrogate, not the physical oracle."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from interval import (I,S,SOURCE,ONE,TWO,R,add,sub,mul,dot,norm,need,number,exp_pos,third,emit)

LAMBDA = {1: ("1.19","1.96","1.91"), -1: ("1.18","1.88","2.05")}
N = 8
BUDGET = I(".04")


def det(x,y):
    return x[0]*y[1]-x[1]*y[0]


def evaluate(sign):
    three = third(I(".578"),sign)
    u,v = sub(TWO.a,ONE.a),sub(three.a,ONE.a)
    U,V = sub(TWO.g,ONE.g),sub(three.g,ONE.g)
    omega = dot(U,v)-dot(V,u)
    area2 = abs(det(u,v))
    edges2 = [dot(x,x) for x in (u,v,sub(u,v))]
    need(area2.l>0 and omega.l>0 and 2*max(x.h for x in edges2)<sum(edges2).l,"triangle")
    length = ((sum(edges2)+2*I(3).sqrt()*area2)/2).sqrt()
    quad = R*omega/(length*BUDGET)
    a,b,c = map(I,LAMBDA[sign])
    prod = a*b+b*c+c*a
    edges = (mul(a,u),mul(b,sub(u,v)),mul(-c,v))
    x = mul(I("-.5"),add(edges[0],add(edges[1],edges[2])))
    x0 = x
    trap,mid,area,line = I(0),I(0),I(0),I(0)
    rad = 0
    def weight(p):
        return exp_pos(dot(p,p)/2)
    for direction in (1,-1):
        for scale,d,L in zip((a,b,c),edges,(U,sub(U,V),mul(-1,V)),strict=True):
            d,L = mul(direction,d),mul(direction,L)
            rad = max(rad,norm(x).h)
            line += scale*dot(add(x,mul(I(".5"),d)),L)
            area += det(x,d)/2
            for k in range(N):
                x1 = add(x,mul(I(k)/N,d))
                x2 = add(x,mul(I(k+1)/N,d))
                trap += scale*(weight(x1)+weight(x2))/(2*N)
                mid += scale*weight(mul(I(".5"),add(x1,x2)))/N
            x = add(x,d)
    numerator = omega*prod
    need(max(abs(t).h for t in sub(x,x0))<10**5 and 32*rad<40*S,"closed polygon and radius")
    need((abs(area)-prod*area2).l<=0<=(abs(area)-prod*area2).h,"polygon area")
    need((abs(line)-numerator).l<=0<=(abs(line)-numerator).h,"line integral")
    lower = numerator/(16*BUDGET*trap)
    discrete = numerator/(16*BUDGET*mid)
    need(I(".5").h<lower.l<lower.h<discrete.l<discrete.h<quad.l<quad.h<I(".6").l,"comparison")
    return dict(omega=omega.pair(),determinant_abs=area2.pair(),fermat_sum=length.pair(),
                quadratic_optimum=quad.pair(),half_sides=LAMBDA[sign],radius_upper_m=number(32*rad),
                area_abs=abs(area).pair(),line_abs=abs(line).pair(),midpoint_sum=mid.pair(),
                trapezoid_sum=trap.pair(),trapezoid_lower=lower.pair(),cycle_optimum=discrete.pair())


def run():
    return {"linear.json":{"vectors":SOURCE,"t_U":".578","panels_per_edge":N,
                           "1":evaluate(1),"-1":evaluate(-1)}}


if __name__=="__main__":
    emit(run())
