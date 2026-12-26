"""E021. Rigorous finite interpolation, affine LS margin and positive test."""
from fractions import Fraction as Q
from math import isqrt
import json
from sharp import S, ETA, norm, basis, dot, inverse, candidate_inverse_check, need, enclosure, endpoint


def down(x, digits=9):
    return endpoint(x.numerator*S//x.denominator, False, digits)


def line_example(m, gain):
    h, ext, amp, root = {
        4: (Q('.07'), Q('1.25'), Q('.007'), Q('1.067')),
        8: (Q('.04'), Q('1'), Q('.004'), Q('1.036'))
    }[m]
    n = 4*m+3
    r = root*root
    beta = Q(2*S-isqrt(5*S*S), S)
    E = 1+(r-1/r)/4
    gplus, gminus = (E/root, E*root) if gain else (Q(1), Q(1))
    need(Q(3, 4) <= gplus < Q(5, 4) and Q(3, 4) < gminus <= Q(5, 4) and h < Q(1, 8))
    z = [Q('.45')*E*r**i if gain else Q(1, 2)+h*(Q(1, 2)+i) for i in range(-m, m+1)]
    x = list(range(-2*m-1, 2*m+2))
    vals = [Q('.45')*root**j if gain else Q(1, 2)+h*j/2 for j in x]
    for i in range(2*m+1):
        vals[2*i+1] += amp*beta**(2*m-i)
    y = vals[1::2]
    need(min(y+z) > Q('.05') and max(y+z) < Q('.95'))
    dy = min(b-a for a, b in zip(y, y[1:]))
    dz = min(b-a for a, b in zip(z, z[1:]))
    gap = min(b-a for a, b in zip(y, z))
    need(min(dy, dz, gap) > Q('.005'))
    if not gain:
        need(min(dy, dz) > (Q('.06') if m == 4 else Q('.035')))
    # Witness supporting a positive l-infinity distance to all nonpositive LS fits.
    D = [(y[i+1]-y[i-1])/2 for i in range(1, len(y)-1)]
    a, b, c = y[-4:-1]
    p = [c-b, a-c, b-a]
    margin = abs(dot(p, D[-3:]))/(2*sum(map(abs, p)))
    need(margin > Q(1, 5000))
    # Constant replacement field on ordered intervals, two unbounded tails.
    L = m+Q(1, 2)+ext
    edges = [round(S*L*Q(2*j+1-(n-1), n-1)) for j in range(n-1)]
    mat = []
    for j in x:
        cdf = [0]+[basis(t-j*S//2, S)[2] for t in edges]+[S]
        mat.append([b-a for a, b in zip(cdf, cdf[1:])])
    rhs = [round(S*(y-Q(1, 2))) for y in vals]
    B = inverse(mat)
    # One Newton-Schulz correction. Acceptance uses the residual after truncation.
    cols = list(zip(*mat, strict=True))
    defect = [[int(i == j)*S*S-dot(row, col) for j, col in enumerate(cols)]
              for i, row in enumerate(B)]
    bt = list(zip(*B, strict=True))
    B = [[x+dot(row, col)//(S*S) for x, col in zip(b, bt, strict=True)]
         for row, b in zip(defect, B, strict=True)]
    normB = norm(B)
    need(candidate_inverse_check(mat, B) < ETA*S and normB < 10**10*S)
    need(2*(ETA*S+normB*ETA) < S*S)
    w = [dot(row, rhs)//S for row in B]
    res = max(abs(dot(row, w)-v*S) for row, v in zip(mat, rhs, strict=True))
    need(max(map(abs, w)) < S//2 and res < ETA*S)
    err = 1+6*normB*ETA//S
    rad = max(map(abs, w))+err
    need(rad < S//2)
    return {"m": m, "kind": "gain" if gain else "offset",
            "g_plus": str(gplus), "g_minus": str(gminus),
            "brightness_radius_upper": endpoint(rad, True, 10),
            "inverse_norm_upper": endpoint(normB, True, 2),
            "Y_step_lower": down(dy-Q(1, 10**20)), "Z_step_lower": down(dz-Q(1, 10**20)),
            "Z_minus_Y_lower": down(gap-Q(1, 10**20)),
            "nonpositive_fit_error_lower": down(margin-Q(1, 10**18)),
            "robust_Linf_noise_below": down((margin-Q(1, 10**18))*Q(8, 43)),
            "robust_LS_noise_below": down((margin-Q(1, 10**18))*Q(8, 83 if m == 4 else 103))}


def pulse():
    # Radiance 1_{[-2,2]}, g=1, b=0, d=+1/2. Endpoints are immaterial.
    def A(t):
        return basis(t+2*S, S)[2]-basis(t-2*S, S)[2]
    def K(t):
        return basis(t, S)[0]
    y = [A(j*S) for j in range(-4, 5)]
    z = [A(j*S+S//2) for j in range(-4, 5)]
    need(K(3*S//2) < 10*S//100 and K(S//2)-K(7*S//2) > 40*S//100)
    need(2*K(0) < 991*S//1000)
    L = Q(991, 1000)
    C = Q(861, 1000)
    e = Q(1, 1024)
    G = Q(5, 4)
    a = Q(y[3]-y[7], S)-Q(1, 10**20)
    diff = Q(z[2]-z[6], S)-Q(1, 10**20)
    minus = max(Q(), C-a)**2/(4*C)
    pos = ((diff-4*e)/G-4*e)/L
    need(a > Q('.785') and diff > Q('.465') and minus < Q('.002'))
    need(diff-4*e > G*(4*e+minus) and pos > Q('.368'))
    return {"outer_chord_lower": down(a), "frame_Z_edge_contrast_lower": down(diff),
            "noise": str(e), "displacement_lower": down(pos),
            "global_inflation_zero_motion_witness_upper": endpoint(K(0)//2+1000, True, 6)}


def square():
    acc = sum((-1)**(j%2)*(basis(j*S+S//2, S)[2]-basis(j*S-S//2, S)[2])
              for j in range(-12, 13))
    need(S//20 < acc < 51*S//1000)
    return {"step_Y": enclosure(acc, 10**5, 18),
            "step_Z": enclosure(9*acc//8, 2*10**5, 18),
            "interframe_difference": enclosure(acc//16, 10**5, 18)}


if __name__ == "__main__":
    print(json.dumps({"full_rank": [line_example(m, g) for m in (4, 8) for g in (False, True)],
                      "identifiable": pulse(), "continuum": square()}, indent=2))
