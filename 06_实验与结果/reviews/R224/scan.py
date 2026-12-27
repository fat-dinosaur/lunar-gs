"""R224 offline comparison. Each candidate uses one scene-wide log gain."""
import sys
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "R219"))
from test219 import a, b, w, Q, phi

DIRECTIONS = [(-.18, -.24), (0., -.30), (.18, -.24)]


def make(d, step=1, L=64):
    t = np.arange(-L, L+step, step, dtype=np.float64)
    x, y = np.meshgrid(t, t)
    z = 2*np.exp(-(x*x+y*y)/2048)
    points = []
    for j in range(3):
        xx = x-a[j, 0]*z+(d[0] if j == 2 else 0)
        yy = y-a[j, 1]*z+(d[1] if j == 2 else 0)
        def r(u):
            return np.log1p((u[j, 0]*x+u[j, 1]*y)*z/1024)
        points.append((xx, yy, r(b)-r(w)))
    points.append((x, y, 0.))
    base = [r-phi(xx, yy, 0.) for xx, yy, r in points]
    coef = [-yy*np.sin(np.pi*xx/64) for xx, yy, _ in points]
    powers = [yy**6 for _, yy, _ in points]

    def at(Y):
        return [k/(1+h/Y**6)**(1/6) for k, h in zip(coef, powers)]
    return x, y, base, at


def measure(m):
    u, v, r, minus_flat = m
    if not all(np.isfinite(s).all() for s in m):
        raise ArithmeticError("nonfinite profile")
    low = min((r-u).min(), (r-v).min())
    high = max((r-u).max(), (r-v).max())
    old = np.abs(u-v).max()
    return max(old, (high-low)/2), np.exp(np.ptp(minus_flat)), -(low+high)/2


def coarse(d):
    x, y, base, at = make(d)
    rows = []
    for Y in range(12, 41):
        k = at(Y)
        for i in range(36, 81):
            C = i/2000
            val, flat, gain = measure([p+C*f for p, f in zip(base, k)])
            rows.append((val, flat, gain, C, Y))
    return rows


def exact(d, C, Y, step=.25, L=64, fixed=None):
    x, y, base, at = make(d, step, L)
    m = [p+C*f for p, f in zip(base, at(Y))]
    best, flat, gain = measure(m)
    u, v, r, t = m
    if fixed is not None:
        gain = fixed
    r += gain
    hi = np.maximum.reduce([u, v, r])
    lo = np.minimum.reduce([u, v, r])
    X = np.unravel_index(np.argmax(hi-lo), x.shape)
    return dict(offset=list(d), C=C, Y=Y, gain=gain, best=best, diameter=(hi-lo)[X],
                old=np.abs(u-v).max(), worst=[x[X], y[X]], m=[u[X], v[X], r[X]],
                flat=flat, midpoint=np.exp(np.ptp((hi+lo)*.5)))


def run():
    tables = []
    for delta in DIRECTIONS:
        rows = coarse(delta)
        restricted = [v for v in rows if .023 <= v[3] <= .028]
        def winner(data):
            _, _, _, C, Y = min(data)
            return exact(delta, C, Y)
        tables.append(dict(direction=list(delta), n=len(rows), restricted_n=len(restricted),
                           target=winner(restricted),
                           low_contrast=winner(v for v in restricted if v[1] <= 4.6),
                           broad=winner(rows), matched=exact(delta, .028, 23),
                           prior=exact(delta, .032, 23)))
    # Match the two analytic witnesses and show the sign of each material term.
    witness = []
    for s in [-32., 32.]:
        z = 2*np.exp(-s*s/2048)
        xx = s-a[2, 0]*z
        yy = -a[2, 1]*z
        def fg(d):
            x, y = xx+d[0], yy+d[1]
            return np.array([phi(x, y, 0.), .028*y*np.sin(np.pi*x/64)/(1+(y/23)**6)**(1/6)])
        f, g = fg(DIRECTIONS[1])-fg(DIRECTIONS[0])
        witness.append(dict(s=s, F_s=Q[0, 0]*s, minus_delta_F=f, minus_delta_G=g, net=f+g))
    return dict(conditions=tables, certified_choice=exact(DIRECTIONS[0], .028, 23, fixed=.001052),
                axial_breakdown=witness)


def rounded(x):
    if isinstance(x, dict):
        return {k:rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(float(x), 10)


if __name__ == "__main__":
    data = run()
    path = HERE/"grid.json"
    text = json.dumps(rounded(data), allow_nan=False, indent=2)+"\n"
    if sys.argv[1:] == ["--create"]:
        with path.open("x", encoding="ascii", newline="") as f:
            f.write(text)
    if text != path.read_text("ascii"):
        raise ArithmeticError("grid mismatch")
    for item in data["conditions"]:
        for name in ("target", "low_contrast", "broad", "matched", "prior"):
            row = item[name]
            print(name, *(row[k] for k in ("offset", "C", "Y", "gain", "best", "flat", "midpoint")))
    print(data["certified_choice"], data["axial_breakdown"])
