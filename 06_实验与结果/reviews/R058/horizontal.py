"""Independent half-line center-difference optimality checks, using prior integer arithmetic."""
from distance import S, basis, sign, inverse, dot, norm, candidate_inverse_check, need
from fixed import endpoint
import json

T, H, R, TAU = S//4, S//2, S//10**23, S//10**24


def profile(x, r, s):
    t = x-T
    a = sign(len(r))*(1-s)*S-basis(-t, S)[2]+s*basis(t, S)[2]
    row = []
    for j, u in enumerate(r):
        v, _, f = basis(u-t, S)
        w, _, g = basis(u+t, S)
        a += 2*sign(j)*(f-s*g)
        row.append(2*sign(j)*(v-s*w))
    return a, row


def diff(x, y, s=1):
    return (x[0]-s*y[0], [u-s*v for u, v in zip(x[1], y[1], strict=True)])


def solve(m, s):
    r = [j*S+(H if s < 0 else 4*S//5) for j in range(m+1)]
    if m >= 8:
        # Radius seeds from the declared geometric taper, no saved solutions.
        r = [j*S+(H if s > 0 else 0)+int((.3 if s > 0 else .41)*.6**j*S)
             +int((.21 if s > 0 else .31)*.5**(m-j)*S) for j in range(m+1)]
    for _ in range(16):
        eq = [diff(profile(i*S, r, s), profile(i*S+H, r, s), s) for i in range(m+1)]
        f, jac = zip(*eq, strict=True)
        aux = inverse(list(jac))
        residual = max(abs(dot(row, f)) for row in aux)
        if residual*100 < S*R:
            break
        r = [x-dot(row, f)//S for x, row in zip(r, aux, strict=True)]
    need(r[0] > R and all(u+2*R < v for u, v in zip(r, r[1:])))
    need(norm(aux) <= 10000*S and candidate_inverse_check(jac, aux) <= TAU*S)
    # Each F_i has error <= (8k+4)*100/S, each derivative <= 800/S.
    k = m+1
    ef = (8*k+4)*100
    ej = k*(8*R+800)
    need(100*(TAU*S+ej*norm(aux)) < S*S)
    need(2*(residual+norm(aux)*ef) < S*R)
    obj, grad = diff(profile(S, r, s), profile(-S, r, s))
    err = ef+8*k*R
    need(abs(obj) > err)
    # Recover Lagrange multipliers for stationarity on the half-line.
    at, jt = list(zip(*aux)), list(zip(*jac))
    need(norm(at) <= 10000*S and candidate_inverse_check(jt, at) <= TAU*S)
    need(100*(TAU*S+ej*norm(at)) < S*S)
    lam = [-dot(row, grad)//S for row in at]
    lmres = max(abs(S*v+dot(row, lam)) for v, row in zip(grad, jt, strict=True))
    delta = 1+2*norm(at)*(lmres+ej*(S+max(map(abs, lam))))//(S*S)
    # Coefficients doubled before division to avoid half units.
    c = []
    for i in range(-m, m+1):
        h = S*((i == 1)-(i == -1))
        z = (1 if i else 2)*lam[abs(i)]
        c.extend([h+z, s*(h-z)])
    heights = []
    for i, (a, b) in enumerate(zip([0]+c, c+[0], strict=True)):
        if s == 1 and i % 2 and abs(i//2-m) != 1:
            need(a+b == 0)
        else:
            need(abs(a+b) > 4*delta)
            heights.append(a+b)
    switches = sum(a*b < 0 for a, b in zip(heights, heights[1:]))
    need(switches == 2*k+(s == 1))
    noise = (sum(map(abs, c))+len(c)*2*delta)//4+1
    return {"value": [endpoint((abs(obj)-err)//4, False, 20),
                      endpoint((abs(obj)+err)//4+1, True, 20)],
            "noise_upper": endpoint(noise, True, 10), "changes": switches}


if __name__ == "__main__":
    print(json.dumps({f"{m}/{s}": solve(m, s) for m in (1, 2, 3, 4, 8, 12, 16)
                      for s in (-1, 1)}, indent=2))
