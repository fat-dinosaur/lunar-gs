"""Deterministic tests. All exclusion decisions use the rational checker."""
import json
from itertools import product
from math import pi, sin, exp, cos, fsum, sqrt, asin
from bounds import Q, BANDS, P, U, alt, scientific, need
from certificate import certificate


def stripe_test():
    # Rationally rounded observations of f=.5+.5*sin(pi*x/3), true shift (.25,0).
    data = []
    e = Q(1,1024)
    a = alt(U**2/32, -1, False)*3/(2*U)
    for d in (1,2):
        for b, r in zip(BANDS, (8,16,32)):
            amplitudes = [0,1,1,0,-1,-1]
            val = a*alt(P/3,1,False)
            patch = {pos: Q(1,2)+val*amplitudes[pos[0]%6]
                     for pos in product(range(-r,r+1), repeat=d)}
            z = Q(1,2)+a*alt(P/12,1,False)
            true = (Q(1,4),)+(0,)*(d-1)
            reference = certificate(patch,z,true,b,r,e)
            need(reference["gap"] <= 0)
            gap = []
            for x in (Q(-1,8),Q(-3,8)):
                for y in range(10 if d == 2 else 1):
                    shift = (x,Q(2*y-9,20))[:d]
                    result = certificate(patch,z,shift,b,r,e,Q(7,40))
                    gap.append(result["gap"])
            need(min(gap)>0)
            data.append({"d": d, "B_pi": str(b), "R": r, "boxes": len(gap),
                         "gap_lower": scientific(min(gap),False)})
    return data


def wave_test(r,b,t,v):
    n = r+2
    B = b*pi
    delta = abs(t*v)
    def transfer(x):
        return exp(-9*x*x/32)*sin(x/2)/(x/2) if x else 1
    amp = delta*transfer(B)/2
    waves = []
    for j in range(2*n):
        u = sin(B/2)**2*(1+cos(pi*j/n))/2
        x = 2*asin(sqrt(u))
        if x:
            waves.append((x,amp*(-1)**j*u/(2*n*sin(delta*x))))
    def image(x):
        return .5+fsum(a*sin(x*w) for w,a in waves)
    cost = fsum(abs(a)/transfer(w) for w,a in waves)
    err = max(abs(image(i+delta)-image(i-delta)) for i in range(-r,r+1))
    grad = abs(v*fsum(a*w for w,a in waves))
    center = abs(v*(image(1)-image(-1))/2)
    need(err < 1e-10 and cost < .5 and min(grad,center)>1e-12)
    return {"R":r,"B_pi":b,"max_frame_disagreement":err,"true_projection":grad,
            "center_projection":center,"radiance_cost":cost}


if __name__ == "__main__":
    print(json.dumps({"exclusions":stripe_test(),
                      "waves":[wave_test(r,float(b),.25,.8) for b in BANDS for r in (4,8)]},
                     indent=2))
