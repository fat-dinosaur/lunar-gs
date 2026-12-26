"""Certified sample interpolation, discrete-flow fit and square-wave value."""
from math import isqrt
import json
from exact import (Q, PUBLIC, read, ETA, values, dot, defect, rowsum, preconditioner,
                   bounds, up, down, require, check_interval, PI_LO, PI_HI, series, ONE)

TABLE = read(PUBLIC/"examples.json")


def line(rec):
    m, gain = rec["m"], rec["kind"] == "gain"
    h, alpha, r, ext = {4: ("0.07","0.007","1.067","1.25"),
                        8: ("0.04","0.004","1.036","1")}[m]
    h, alpha, r, ext = map(Q,(h,alpha,r,ext))
    n = 4*m+3
    stations = [Q(j,2) for j in range(-2*m-1,2*m+2)]
    scale = 10**30
    width = 2*m+1+2*ext
    edges = [Q(round(scale*width*(2*j+2-n)/(2*(n-1))), scale) for j in range(n-1)]
    P = []
    for x in stations:
        v = [0]+[values(e-x)[2] for e in edges]+[1]
        P.append([b-a for a,b in zip(v,v[1:])])
    C = preconditioner(P)
    L, norm = defect(C,P), rowsum(C)
    require(norm < Q(rec["inverse_norm_upper"]) and L + norm*ETA < Q(1,2))

    R = 10**60
    q = 2-Q(isqrt(5*R*R), R)
    E = 1+(r**2-r**-2)/4
    params = (E/r,E*r,Q(0)) if gain else (Q(1), Q(1), h)
    gp, gm, bm = params
    require(gp == Q(rec["g_plus"]) and gm == Q(rec["g_minus"]))
    require(Q(".75") <= min(gp,gm) <= max(gp,gm) <= Q("1.25") and bm <= Q(".125"))
    target = [Q(".45")*r**int(2*x) if gain else Q(".5")+h*x for x in stations]
    Z = [gp*z for z in target[2::2]]
    require(Z == [gm*z+bm for z in target[0:-1:2]])
    for i in range(2*m+1):
        target[2*i+1] += alpha*q**(2*m-i)
    Y = target[1::2]
    require(min(Y+Z)-ETA > Q(".05") and max(Y+Z)+ETA < Q(".95"))
    rhs = [v-Q(".5") for v in target]
    w = [Q(round(dot(c,rhs)*R),R) for c in C]
    residual = max(abs(dot(row,w)-z) for row,z in zip(P,rhs,strict=True))
    raw = max(map(abs,w))
    require(raw < Q(".5"))
    rad = raw+2*norm*(residual+2*ETA)
    require(rad < Q(rec["brightness_radius_upper"]) < Q(".475"))

    def step(vals):
        return min(b-a for a,b in zip(vals,vals[1:]))
    Ymin, Zmin = step(Y), step(Z)
    gap = min(z-y for z,y in zip(Z,Y,strict=True))
    a,b,c = Y[-4:-1]
    p = [c-b, a-c, b-a]
    D = [(u-v)/2 for u,v in zip(Y[2:],Y)]
    rho = abs(dot(p,D[-3:]))/(2*sum(map(abs,p)))
    require(sum(map(abs,p)) > Q(".071"))
    for key,value in (("Y_step_lower",Ymin),("Z_step_lower",Zmin),("Z_minus_Y_lower",gap),
                      ("nonpositive_fit_error_lower",rho),("robust_Linf_noise_below",8*rho/43)):
        require(value-Q(1,10**40) > Q(rec[key]),m,gain,key)
    # Exact check avoiding any sqrt approximations.
    x = Q(rec["robust_LS_noise_below"])
    u = 8*(rho-Q(1,10**40))-23*x
    require(u>0 and u**2 > (2*m-1)*(20*x)**2)
    return {"m":m,"kind":rec["kind"],"brightness_radius_upper":up(rad),
            "inverse_candidate_norm_upper":up(norm,6),"rho_lower":down(rho-Q(1,10**40))}


def square():
    # S = 8/pi^2 sum_{n=1,3,...} exp(-9*pi^2*n^2/32)/n^2.
    lower, upper = Q(), Q()
    for n in (1,3,5):
        a = series(9*PI_LO**2*n*n/16,0)[0]
        b = series(9*PI_HI**2*n*n/16,0)[1]
        lower += 8*ONE/(PI_HI**2*n*n*b)
        upper += 8*ONE/(PI_LO**2*n*n*a)
    upper += Q(1,10**54)
    v,err = (lower+upper)/2, (upper-lower)/2
    for name,f in (("step_Y",1),("step_Z",Q(9,8)),("interframe_difference",Q(1,16))):
        check_interval(f*v,f*err,TABLE["continuum"][name])
    return bounds(v,err,45)


if __name__ == "__main__":
    print(json.dumps({"flow":[line(rec) for rec in TABLE["full_rank"]],"S":square()},indent=2))
