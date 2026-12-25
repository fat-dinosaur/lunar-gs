"""Physical existence check via affine planes and exact forward polygon area."""
from itertools import combinations, product
from fractions import Fraction as Q

from area import q, row


def polygon_area(vertices):
    return abs(sum(x*v-y*u for (x, y), (u, v) in
                   zip(vertices, vertices[1:]+vertices[:1])))/Q(2)


def classify(window, vertices, support):
    """Only accept full visibility or separation by one window face over a whole PSF lobe."""
    contained = True
    for a, b, lo, hi in window:
        vals = [a*(x+u)+b*(y+v) for (x, y), (u, v) in product(vertices, support)]
        if max(vals) <= lo or min(vals) >= hi:
            return 0
        contained &= lo <= min(vals) and max(vals) <= hi
    if not contained:
        raise ValueError("partial overlap outside this witness checker")
    return 1


def render(spec, world):
    """Check all active views. The material is defined in a free chart u=X-b*h(X)."""
    h0, base = q(world["z"]), q(world["base"])
    x0, y0 = row(world["chart"], 2)
    px, py = row(world["p"], 2)
    Lx, Ly = row(spec["L"], 2)
    det = 1-px*x0-py*y0
    if (not 0 <= base <= 1 or abs(h0) > q(spec["H"]) or abs(px) > Lx or abs(py) > Ly
            or det <= 0 or min(Lx, Ly) < 0):
        raise ValueError("invalid ground or material")
    tiles = [row(item, 5) for item in world["tiles"]]
    for l, r, b, t, g in tiles:
        if l >= r or b >= t or not 0 <= g <= 1:
            raise ValueError("invalid tile")
    for (l, r, b, t, _), (i, j, k, m, _) in combinations(tiles, 2):
        if max(l, i) < min(r, j) and max(b, k) < min(t, m):
            raise ValueError("tiles overlap")

    reports = []
    views = [spec["target"]]+list(spec["sources"])
    for v, psf in zip(views, world["psfs"], strict=True):
        sx, sy = row(v["s"], 2)
        if abs(sx)*Lx+abs(sy)*Ly >= 1 or q(v["shift"]) < 0:
            raise ValueError("invalid geometry")
        frame = tuple(row(face, 4) for face in v["frame"])
        (a, b, l, r), (c, d, u, w) = frame
        if a*d == b*c or l >= r or u >= w:
            raise ValueError("singular window")

        def corners(s, t, e, f):
            return [(s, e), (t, e), (t, f), (s, f)]

        area = polygon_area([((d*x-b*y)/(a*d-b*c), (a*y-c*x)/(a*d-b*c))
                             for x, y in corners(l, r, u, w)])

        def photo(pair):
            x, y = pair
            h = (h0+px*x+py*y)/det
            # Explicit ground intersection followed by forward projection. Zero shift.
            X, Y = x+x0*h, y+y0*h
            if h != h0+px*X+py*Y:
                raise ArithmeticError("ground does not invert")
            return X-sx*h, Y-sy*h

        radius, tau = q(v["radius"]), q(v["tail"])
        if radius < 0 or not 0 <= tau < 1:
            raise ValueError("invalid optical budget")
        mass = bad = Q(0)
        flux = area*base
        included = []
        for raw, triangle in psf:
            prob = q(raw)
            points = [row(pt, 2) for pt in triangle]
            if prob <= 0 or len(points) != 3 or not polygon_area(points):
                raise ValueError("invalid lobe")
            if max(abs(e) for p in points for e in p) > radius:
                bad += prob
            mass += prob
            count = 0
            for l, r, b, t, g in tiles:
                patch = list(map(photo, corners(l, r, b, t)))
                vis = classify(frame, patch, points)
                flux += vis*prob*(g-base)*polygon_area(patch)
                count += vis
            included.append(count)
        if mass != 1 or bad > tau:
            raise ValueError("PSF outside allowed class")
        y = flux/area
        error = q(v["error"])
        if not 0 <= y <= 1 or abs(y-q(v["mean"])) > error:
            raise ValueError("observation not reproduced")
        reports.append(dict(mean=y, flux=flux, area=area, tail_charge=bad, visible_tiles=included))
    return dict(z=h0, reports=reports)
