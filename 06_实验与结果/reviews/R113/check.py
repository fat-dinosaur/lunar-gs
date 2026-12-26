"""Deterministic checks of R113. No data, estimator calls, simulations or seeds."""
from pathlib import Path
from math import exp, factorial, fsum, isclose, log, sqrt
from statistics import NormalDist
import argparse
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bounds import anchor_range, energy, extrema, gain, projection


def check(ok):
    if not ok:
        raise ArithmeticError("independent check failed")


def close(x, y):
    check(isclose(x, y, abs_tol=2e-12, rel_tol=2e-12))


def three_operators():
    """Build local residuals by direct weighted least squares, independent of shape.py."""
    row, col = np.indices((65,65))-32
    pattern = np.array([1.,.5,-.5,-1.,-.5,.5])
    x, z = pattern[col % 6], pattern[row % 6]
    plane = 2.1 + .017*row - .023*col
    b = .75*x + z
    fields = np.stack([x, z, b+plane, .5*b-plane], axis=2)
    design = np.stack([np.ones_like(row), row, col], axis=2)

    def residual(mat, y):
        return y-mat @ np.linalg.lstsq(mat, y, rcond=None)[0]

    p = residual(design.reshape(-1, 3), fields.reshape(-1, 4)).reshape(65,65,4)
    h = p.reshape(-1,4)/65
    v = sum(p[i:i+63,j:j+63] for i in range(3) for j in range(3))/9
    d = np.concatenate([(v[4:]-v[:-4]).reshape(-1,4),
                        (v[:,4:]-v[:,:-4]).reshape(-1,4)])/sqrt(7434)
    count = np.zeros_like(x)
    for i,j in np.ndindex(61,61):
        count[i:i+5,j:j+5] += 1
    blocks = []
    for i,j in np.ndindex(61,61):
        sl = np.s_[i:i+5,j:j+5]
        w = 1/np.sqrt(count[sl].reshape(25,1))
        blocks.append(residual(w*design[sl].reshape(25,3), w*fields[sl].reshape(25,4))/65)
    f = np.concatenate(blocks)
    report = {}
    for name, mat in [("global",h),("mean_difference",d),("local",f)]:
        u, g, old, new = mat.T
        close(u @ g, 0.)
        close(u @ u, g @ g)
        k = float(u @ u)
        old_loss, new_loss = [float((v-u) @ (v-u)) for v in (old,new)]
        close(old_loss,17*k/16)
        close(new_loss/old_loss,41/68)
        report[name] = dict(k_m2=k, old_m2=old_loss, new_m2=new_loss, fraction=new_loss/old_loss)
    a = sqrt(k)
    b0, b1 = float(u @ old)/a, float(u @ new)/a
    close(b0/a,.75)
    close(b1/a,.375)
    close(((a-b0)**2-(a-b1)**2)/k,-21/64)
    report["amplitude"] = dict(a_m=a, before_m=b0, after_m=b1, gain_m2=(a-b0)**2-(a-b1)**2)
    return report


def energy_examples():
    # Isotropic artificial covariance in 4222 orthonormal coordinates of range(F).
    p = 4222
    sigmas = (.01,.011)
    spectra = [(p*s*s,p*s**4,s*s) for s in sigmas]
    # Squared truth norm .16 and squared perpendicular noise .44.
    q = .60
    output = {}
    for label, spec in (("known",spectra[:1]),("segment",spectra)):
        e = energy(q,spec,.025,.025)
        check(e.lo <= .4 <= e.hi and e.nlo <= .44 <= e.nhi)
        db = projection(e,.25,(0.,0.))
        gap = projection(e,.625,(0.,0.),True)
        improvement = gain(db,gap)
        check(0 < db[0] <= .1 <= db[1])
        check(0 < improvement[0] <= .03 <= improvement[1])
        # Whole ball admits a nearer truth on the central ray where improvement fails.
        ball = sqrt(max(t+2*sqrt(v2*log(20))+2*op*log(20) for t,v2,op in spec))
        near = sqrt(q)-ball
        check(0 < near < .625*sqrt(q) and ball < sqrt(e.nhi))
        # A second update symmetric about y has no directional certificate of G.
        centered = gain(projection(e,.2,(0.,0.)), projection(e,1.,(0.,0.),True))
        check(centered[0] < 0 < centered[1])
        output[label] = dict(a_interval=[e.lo,e.hi], h=e.h, whole_ball_05=ball,
                             noise_radius_sub_event=sqrt(e.nhi),
                             change=db, gain_m2=improvement, symmetric_gain_m2=centered)
    e = energy(.40,spectra,.025,.025)
    check(e.lo == 0 and projection(e,1,(0.,0.)) is None)
    check(energy(0.,spectra,.025,.025) is None)
    check(energy(1.,[(0.,0.,0.)],.025,.025).lo == 1.)
    output["low_signal_abstained"] = True
    return output


def verify_profile():
    # Known deterministic v, anchors and two residuals, including a negative coefficient.
    u = np.array([.75,.5,-.25])
    n = np.array([-.02,.03,.01])
    v = u+n
    e = energy(float(v @ v),[(.0012,3*.02**4,.0004)], .02,.02)
    check(e.lo <= np.linalg.norm(u) <= e.hi and e.nlo <= n @ n <= e.nhi)
    close(extrema(e,1.,.9**2,0.)[0],1.8)
    z = -NormalDist().inv_cdf(.01/4)
    atom = np.array([[1.,0.,0.],[0.,.6,-.8]])
    steps = 0
    for c in (-1.,0.,.6,1.):
        for coeff in ([.3,-.1],[-.7,.5]):
            for r in (np.zeros(3), .01*v[::-1]):
                j = anchor_range(e,[(w,float(v @ a)-z*.02,float(v @ a)+z*.02)
                                    for w,a in zip(coeff, atom)], float(v @ r), float(np.linalg.norm(r)))
                g = c*v+coeff @ atom+r
                target = (u @ g)/np.linalg.norm(u)
                for gap in (True,False):
                    lo, hi = projection(e,c,j,gap)
                    val = np.linalg.norm(u)-target if gap else target
                    check(lo-1e-14 <= val <= hi+1e-14)
                    steps += 1
    return steps


def split_example():
    k0 = np.array([[.30,.02],[.02,.11]])
    k1 = np.array([[.12,-.07],[-.07,.80]])
    s = np.array([[1.,.1],[-.2,.6]])
    h = np.array([.4,-.8])
    z = np.array([1.,-2.])
    v = np.array([-1.,.5])
    covs, centers = [], []
    for t in (0.,1.,.25,.5,.75):
        k = (1-t)*k0+t*k1
        w = np.linalg.solve(s, k).T
        check(np.linalg.norm(k-s @ w.T) < 1e-14)
        covs.append(float(h @ (k+w @ w.T) @ h))
        centers.append(float(h @ (v-w @ z)))
    check(max(covs) == max(covs[:2]) and min(centers) == min(centers[:2]) and
          max(centers) == max(centers[:2]))
    f = lambda k: sqrt(k+k*k)-1.1*k
    close(f(1/3),.3)
    close(f(9/7),.3)
    peak = f((11/sqrt(21)-1)/2)
    close(peak,(11-sqrt(21))/20)
    check(peak > .3)
    return dict(endpoint_max=.3, inside_max=peak, split_variances=covs)


def ambiguity():
    normal = NormalDist()
    eps = 1/64
    distance = sqrt(2)*eps
    # If the two F-orthogonal coordinates have independent unit noise.
    size = .05
    rate = normal.cdf(3)*exp(-32)*fsum(32**j/factorial(j) for j in range(64))
    check(rate > .99864 and (8-1-3)/sqrt(2)-2 > .5)
    # Midpoint gives G=0. Halving the assumed SD halves a two-sigma threshold.
    return dict(sd_underestimated_factor_two_false_rate=normal.cdf(-1.), opposite_gains_m2=[-1+2*eps,1-2*eps], distance=distance,
                bayes_error=normal.cdf(-distance/2), max_power_at_size_05=normal.cdf(normal.inv_cdf(size)+distance),
                adaptive_false_positive_lower=rate, fixed_one_sided_tail=normal.cdf(-2.))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit",action="store_true")
    args = parser.parse_args()
    data = dict(three=three_operators(), energy=energy_examples(), profile_cases=verify_profile(),
                split=split_example(), ambiguity=ambiguity())
    path = HERE/"examples.json"
    if args.emit:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")
    else:
        def compare(x,y):
            if isinstance(x,dict):
                check(x.keys()==y.keys())
                for key in x:
                    compare(x[key],y[key])
            elif isinstance(x,(list, tuple)):
                check(isinstance(y,list))
                for a,b in zip(x,y,strict=True):
                    compare(a,b)
            elif isinstance(x,(bool,int)):
                check(type(x) is type(y) and x == y)
            else:
                close(x,y)
        compare(data,json.loads(path.read_text(encoding="utf-8")))
    print("R113 deterministic checks passed")


if __name__ == "__main__":
    main()
