"""Independent exact checks. Synthetic data only."""
from copy import deepcopy
from fractions import Fraction as Q
from itertools import combinations, product
from random import Random

from area import model, corners, q, verify, exact, exclude
from decision import decide, positive_area
from polygon import core, intersections, screen
from render import render, polygon_area
from scenes import case, world, band, MAIN, PAIR, D, TARGET, patch


def brute_contains(x, t, i, L, H, upper):
    """Forward projections, including both displacement extremes per coordinate."""
    for z, px, py, dx, dy in product((-H, upper), (-L[0], L[0]), (-L[1], L[1]),
                                     (-t.pad, t.pad), (-t.pad, t.pad)):
        u, v = x[0]-dx, x[1]-dy
        h = (z+px*u+py*v)/(1-t.s[0]*px-t.s[1]*py)
        X, Y = u+t.s[0]*h, v+t.s[1]*h
        assert h == z+px*X+py*Y
        for ex, ey in product((-i.pad, i.pad), repeat=2):
            a, b = X-i.s[0]*h+ex, Y-i.s[1]*h+ey
            if not all(l <= r*a+s*b <= hmax for r, s, l, hmax in i.rows):
                return False
    return True


def hull_area(constraints):
    """Intersect every pair of lines and build a convex hull, without polygon clipping."""
    points = set()
    for ((a, b), c), ((d, e), f) in combinations(constraints, 2):
        det = a*e-b*d
        if not det:
            continue
        x, y = (c*e-b*f)/det, (a*f-c*d)/det
        if all(k*x+j*y <= r for (k, j), r in constraints):
            points.add((x, y))

    def chain(seq):
        hull = []
        for x, y in seq:
            while len(hull) >= 2:
                (a, b), (u, v) = hull[-2:]
                if (u-a)*(y-b) > (v-b)*(x-a):
                    break
                hull.pop()
            hull.append((x, y))
        return hull[:-1]

    points = sorted(points)
    return polygon_area(chain(points)+chain(reversed(points)))


def masks():
    geom = case()
    H, L, t, sources, A = model(geom)
    yes = no = equality = faces = integrals = subset = 0
    for z in ["0.432", "0.451", "0.47", "0.57", "0.65"]:
        planes = [core(t, i, L, -H, q(z)) for i in sources]
        masses, shapes = intersections(A, planes)
        target = [((Q(a), Q(b)), Q(1, 2)) for a, b in [(1, 0), (-1, 0), (0, 1), (0, -1)]]
        for n in range(4):
            for ids in combinations(range(3), n):
                constraints = target+[p for j in ids for p in planes[j]]
                brute = hull_area(constraints)
                analytic = sum(v for g, v in masses.items() if set(ids) <= set(g))
                assert brute == analytic
                integrals += 1
        for camera, shape, halfplanes in zip(sources, shapes, planes):
            query = set(shape) | set(corners(A)) | {(Q(0), Q(0))}
            for x in query:
                truth = brute_contains(x, t, camera, L, H, q(z))
                gaps = [r-a*x[0]-b*x[1] for (a, b), r in halfplanes]
                assert truth == (min(gaps) >= 0)
                yes += int(truth)
                no += int(not truth)
                equality += int(min(gaps) == 0)
                faces += len(halfplanes)
    for subset_ids in (MAIN, PAIR):
        for trim in ("0", "0.02", "0.04"):
            spec = case(subset_ids, subset_ids == PAIR)
            b = band(trim, subset_ids)
            H, L, t, sources, _ = model(spec)
            for i, region in zip(sources, b["boxes"]):
                for x, y in corners(tuple(map(q, region))):
                    assert all(a*x+c*y <= r for (a, c), r in core(t, i, L, -H, q(b["upper"])))
                    subset += 1
    assert min(yes, no, equality) > 0
    return dict(brute_inside=yes, brute_outside=no, face_equality=equality,
                inequalities=faces, independent_hull_areas=integrals, trim_vertices=subset)


def synthetic(seed=27103, count=120):
    rng = Random(seed)
    H, L, _, _, _ = model(case())
    for index in range(count):
        px, py = Q(rng.randint(-9, 9), 40), Q(rng.randint(-7, 7), 40)
        z = Q(rng.randint(-2250, 432), 1000)
        base, light = Q(rng.randint(1, 40), 100), Q(rng.randint(41, 94), 100)
        m = (light-base)*Q(81, 100)
        opts = [rng.randint(1, 10) for _ in range(3)]
        weights = [Q(v, sum(opts)) for v in opts]
        spec, w = case(), world()
        w.update(p=[px, py], z=z, base=base,
                 tiles=patch(0, 0, Q(9, 20), light, ["-1/100", "1/100", "1/50", "-1/50"]))
        spec["target"]["mean"] = base+m
        for i, cam in enumerate(spec["sources"], 1):
            dx, dy = D[i]
            ratio = 1-(px*dx+py*dy)/(1-px*TARGET[0]-py*TARGET[1])
            cam["mean"] = base+m*ratio/9
        reports = render(spec, w)["reports"]
        for cam, phot in zip([spec["target"]]+spec["sources"], reports):
            assert cam["mean"] == phot["mean"]
        proof = screen(spec, "0.432", weights)
        assert proof["verdict"] == "unresolved"
        # Arbitrarily oriented affine projections, with actual shifts and asymmetric corners.
        a = Q(rng.randint(-12, 12), 10), Q(rng.randint(-12, 12), 10)
        b = Q(rng.randint(-12, 12), 10), Q(rng.randint(-12, 12), 10)
        polygon = [(Q(-2), Q(-1)), (Q(3), Q(-2)), (Q(4), Q(1)), (Q(-1), Q(2))]
        def project(s):
            u, v = Q(rng.randint(-10, 10), 1000), Q(rng.randint(-10, 10), 1000)
            return [(x-s[0]*(z+px*x+py*y)+u, y-s[1]*(z+px*x+py*y)+v) for x, y in polygon]
        A, B = polygon_area(project(a)), polygon_area(project(b))
        assert B/A == (1-px*b[0]-py*b[1])/(1-px*a[0]-py*a[1])
    return dict(seed=seed, count=count, arbitrary_area_ratios=count,
                rendered_means=4*count, wrong_exclusions=0)


def negative_tests(proof):
    spec, physical = case(), world()
    rejected = []

    def reject(label, op, *args):
        try:
            op(*args)
        except ValueError:
            rejected.append(label)
            return
        raise AssertionError(label)

    class Fixed(int):
        @property
        def numerator(self):
            return self

        @property
        def denominator(self):
            return Fixed(1)

    # A one-argument Rational copy preserves non-native numerator and denominator.
    nested = Q(Fixed(7))
    assert type(nested.numerator) is Fixed
    for x in (True, .5, Fixed(1), nested):
        reject(type(x).__name__, decide, spec, proof, [physical], 0, x)
    reject("weights", screen, spec, 0, [-1, 1, 1])
    reject("tail", screen, case(tail=1), 0, [1, 0, 0])
    folded = case()
    folded["sources"][0]["s"] = [6, 2]
    reject("fold", screen, folded, 0, [1, 0, 0])
    altered = deepcopy(proof)
    altered["slack"] = "1"
    reject("slack", verify, spec, altered)
    reject("budget", verify, case(error="1/20"), proof)
    reject("hidden_lobe", render, spec, world(kind="sidelobe"))
    reject("extra_height", render, spec, dict(physical, z=3))
    assert decide(spec, proof, [], 0, 1) == dict(status="outer_only")
    assert exclude(spec, "0.57", **{k: v for k, v in band(0).items()
                                  if k != "upper"})["verdict"] == "uncovered"
    assert decide(spec, proof, [physical], "0.4", 0)["status"] == "can_harm"
    assert positive_area(Q(1, 8), (Q(0), Q(1, 2))) == Q(1, 2)
    return rejected
