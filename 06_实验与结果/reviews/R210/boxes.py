"""R210: integer interval check of full-cell weights. No solver is used here."""
from bisect import bisect_left, bisect_right
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys


HERE = Path(__file__).resolve().parent
source = HERE.parent/"R208"/"area.py"
digest = sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
if digest != "0b25e591229c934107e37a40df2c2dd680be0d3112f91e7bc8046a8d9e894be4":
    raise ArithmeticError("check R208 dependency")
data = runpy.run_path(str(source))
I, S, need, unit, decay, height2 = (data[name] for name in ("I", "S", "need", "unit", "decay", "sq"))
dot, sub, mul, add = (data[name] for name in ("dot", "sub", "mul", "add"))
s1, s2, v1, v2, a1, a2 = (data[name] for name in ("s1", "s2", "v1", "v2", "a1", "a2"))
hull = data["M"]["hull"]
ONE = I(1)
ZERO = I(0)


def plane(x):
    return x[0], x[1]


def attenuation(r2):
    """exp(-r^2/2048), r in metres. Outward after each square."""
    return decay(r2/8192).sq().sq()


class Geometry:
    """All three reference-plane images use one orthonormal ray frame."""
    def __init__(self, lam="0.3"):
        q = I(lam)
        a3 = add(mul(1-q, a1), mul(q, a2))
        v3 = unit((*a3, ONE))
        u = s1[2]+v1[2]-v3[2]
        n = s1[1]+(u-s1[2])*77/63
        t = -(1-n.sq()-u.sq()).sqrt(), n, u
        need((77*t[1]+63*t[2]).a > 0 and u.a > I(".35").b, "solar arc")
        axis = unit(sub(a1, a2))
        normal = -axis[1], axis[0]
        self.axis = axis
        self.light = t
        self.camera = v3
        self.sun = [(dot(axis, f), dot(normal, f), f[2]) for f in (s1, s2, t)]
        self.view = [(dot(axis, f), dot(normal, f), f[2]) for f in (v1, v2, v3)]
        self.b = [dot(axis, a) for a in (a1, a2, a3)]
        self.c = dot(normal, a1)  # exactly the same for a2 and a3, by construction
        self.signals = [s[2]/(s[2]+v[2]) for s, v in zip(self.sun, self.view)]
        for a in (a1, a2, a3):
            need(height2(a).b < I(".42").sq().a, "slope contraction")
        for j in range(3):
            need(min(self.sun[j][2].a, self.view[j][2].a) > I(".35").b, "illumination")
        self.projectors = [(v, self.c) for v in self.b]
        self.incidence = [mul(1/s[2], s) for s in self.sun]
        self.scattering = [mul(1/(s[2]+v[2]), add(s, v)) for s, v in zip(self.sun, self.view)]

    def boundary(self, u, w, j, sign, phase=ZERO):
        """World x minus the common x offset, at one edge, for full intervals of w and offset."""
        if sign == 0:
            return u
        z = sign*I(0, 2)
        for _ in range(8):
            x, y = u+phase+self.b[j]*z, w+self.c*z
            z = 2*sign*attenuation(x.sq()+y.sq())
        return u+self.b[j]*z

    def slope(self, x, w, sign):
        """Physical slope in the orthonormal baseline frame."""
        if not sign:
            return ZERO, ZERO
        y = w+self.c*(sign*I(0, 2))
        # x*exp(-x^2/2048) has just two stationary points.
        vals = [x.lo(), x.hi()]
        for a in (-32, 32):
            if x.a <= a*S <= x.b:
                vals.append(I(a))
        east = hull(*(r*attenuation(r.sq()) for r in vals))*attenuation(y.sq())
        across = y*attenuation(x.sq()+y.sq())
        return -sign*east/512, -sign*across/512

    def coefficients(self, p):
        """Normalized response per unit physical horizontal area, both pure laws."""
        det = [1-b*p[0]-self.c*p[1] for b in self.b]
        i = [s[2]-dot(s, p) for s in self.sun]
        e = [v[2]-dot(v, p) for v in self.view]
        need(min(r.a for r in det+i+e) > 0, "grazing")
        # The L-only common 1/sqrt(1+|p|^2) cancels between views.
        L = [i[j]*det[j]/self.signals[j] for j in range(3)]
        LS = [L[j]/(i[j]+e[j]) for j in range(3)]
        return L, LS

    def ratios(self, p):
        # Bound the derivative of the log of the *whole* response ratio;
        # separate numerator bounds would lose the small angular cancellation.
        mid = tuple(I.raw((x.a+x.b)//2, (x.a+x.b)//2) for x in p)
        diff = sub(p, mid)
        L, LS = self.coefficients(mid)
        def grad(k):
            return [mul(1/(1-dot(z, p)), z) for z in k]
        d, i, w = (grad(k) for k in (self.projectors, self.incidence, self.scattering))
        out = [[], []]
        for j in (0, 1):
            gl = add(sub(d[2], d[j]), sub(i[2], i[j]))
            gs = add(gl, sub(w[j], w[2]))
            for index, (z, g) in enumerate(((L, gl), (LS, gs))):
                delta = dot(diff, g).absmax()
                # 1-t <= exp(-t) <= exp(t) <= 1/(1-t) for 0 <= t < 1.
                out[index].append((z[j]/z[2])*hull(1-delta, 1/(1-delta)))
        return out

    def pieces(self, h, start, count, sign, w, phase=ZERO):
        """Cover all potentially active tuples including contributions beyond the two ends."""
        pad = int(2/F(h))+2
        grid = [(I(i)-I(".5"))*h for i in range(start-pad, start+count+pad+1)]
        if sign == 0:
            for i in range(count):
                yield (i, i, i), hull(grid[i+pad], grid[i+pad+1])
            return
        edges = [[self.boundary(u, w, j, sign, phase) for u in grid] for j in range(3)]
        low = [[edge.a for edge in row[:-1]] for row in edges]
        high = [[edge.b for edge in row[1:]] for row in edges]
        for row in edges:
            need(all(x.b < y.a for x, y in zip(row, row[1:])), "enclosed boundaries cross")

        def candidates(j, x0, x1):
            return range(bisect_left(high[j], x0), bisect_right(low[j], x1))

        for k in range(len(grid)-1):
            left, right = low[2][k], high[2][k]
            for i in candidates(0, left, right):
                lo, hi = max(left, low[0][i]), min(right, high[0][i])
                for j in candidates(1, lo, hi):
                    index = i-pad, j-pad, k-pad
                    if any(0 <= a < count for a in index):
                        yield index, I.raw(max(lo, low[1][j]), min(hi, high[1][j]))

    def rows(self, plan, west, alt, splits=1, extent=None, phase=ZERO):
        """Sign + means the old weighted sum needs an upper bound."""
        h = F(plan["step"])
        wid = F(extent) if extent is not None else h
        start, count = plan["start"], plan["count"]
        direction = 1 if west else -1
        for sign, sense in ((1, direction), (alt, -direction)):
            for k in range(splits if sign else 1):
                w = I(wid*(F(k, splits)-F(1, 2)), wid*(F(k+1, splits)-F(1, 2)))
                for index, x in self.pieces(h, start, count, sign, w, phase):
                    p = self.slope(x+phase, w, sign)
                    for kind, coefs in enumerate(self.ratios(p)):
                        yield sense, index, coefs, kind, sign


def bound(rows, weights, signals=None):
    """Minimum rational multiplicative separation; zero new exposure needs a separate guard."""
    n = len(weights[0])
    need(len(weights) == 3 and all(len(v) == n and any(v) for v in weights), "weight shape")
    need(all(type(x) is int and x >= 0 for v in weights for x in v), "nonnegative integers")
    best = None
    count = checked = 0
    for sense, index, coefs, kind, sign in rows:
        count += 1
        a, b, c = [v[i] if 0 <= i < n else 0 for i, v in zip(index, weights)]
        if a == b == c == 0:
            continue
        # Saved integers already include the search normalization. Verify them
        # directly against physical (unnormalized) radiance coefficients.
        if signals is not None:
            coefs = [coefs[j]*signals[j]/signals[2] for j in (0, 1)]
        old = coefs[0]*a + coefs[1]*b
        num, den = (c*S, old.b) if sense > 0 else (old.a, c*S)
        if not den:
            continue
        checked += 1
        ratio = F(num, den)
        if best is None or ratio < best[0]:
            best = (ratio, sense, index, kind, sign)
    need(best is not None, "empty")
    return best, count, checked


def plans():
    # Common phase in the along direction; extent is the FULL transverse width.
    for key, h, lam, half, extent, phase in (
        ("original", ".2", ".3", 10, ".6", ".2"),
        ("middle", ".3", ".5", 14, ".6", ".05"),
    ):
        count = 2*round(F(half)/F(h))+1
        mid = round(31/F(h))
        yield key, dict(step=h, lam=lam, count=count, mid=mid, extent=extent, phase=phase)


def bands(plan):
    for alt in (0, -1):
        for west in (True, False):
            name = ("flat" if alt == 0 else "pit")+("_W" if west else "_E")
            yield name, alt, west, plan["mid"]*(-1 if west else 1)-plan["count"]//2


def read_weights():
    return json.loads((HERE/"weights.json").read_text(encoding="ascii"))


def certify():
    weights = read_weights()
    result = dict(source=data["src"], area=digest, interval=data["digest"],
                  weights=sha256((HERE/"weights.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest())
    for key, plan in plans():
        g = Geometry(plan["lam"])
        result[key] = dict(grid=plan, axis=[x.fmt() for x in g.axis],
                           v3=[x.fmt() for x in g.camera], sun3=[x.fmt() for x in g.light])
        records, pairs = {}, {}
        for name, alt, west, start in bands(plan):
            table = weights[key][name]
            need(len(table[0]) == plan["count"], name)
            phase = F(plan["phase"])
            rows = g.rows(dict(plan, start=start), west, alt,
                          phase=I(-phase, phase), extent=plan["extent"])
            (factor, sense, index, kind, sign), num, active = bound(rows, table, g.signals)
            need(factor > 1, (key, name, "factor"))
            records[name] = dict(start=start, nonzero=sum(bool(x) for a in table for x in a),
                                 lower=I(factor).fmt()[0], constraints=num, active=active,
                                 worst=dict(surface=sign, sense=sense, triple=index, law=("L", "LS")[kind]))
            if west:
                west_factor = factor
            else:
                prod = I(west_factor*factor)
                slack = prod.log()-I(".04")
                need(slack.a > 0, (key, name, "readout threshold", slack.fmt()))
                pairs["HO_and_PO" if alt == 0 else "HP"] = dict(product=prod.fmt(),
                            log_slack=slack.fmt(), epsilon_strict=(prod.log()/4).fmt()[0])
        result[key].update(bands=records, pairs=pairs)
    return result


if __name__ == "__main__":
    out = HERE/"certificate.json"
    text = json.dumps(certify(), indent=2, sort_keys=True, allow_nan=False)+"\n"
    if sys.argv[1:] == ["--create"]:
        with out.open("x", encoding="ascii", newline="\n") as f:
            f.write(text)
    elif sys.argv[1:]:
        raise SystemExit("use --create once, or no arguments to check")
    need(out.read_text(encoding="ascii") == text, "archive mismatch")
    print("R210 box certificates verified")
