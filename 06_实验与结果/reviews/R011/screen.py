"""Planning bounds for a NEW site. Synthetic demonstrations only. No file I/O."""
import itertools
import numpy as np


def bounds(B, q, ground_half, search_half, terrain_half, guard, halo, extra):
    """Symmetric affine model. Distances from candidate centre, in E,N metres.

    Pixel = B @ (ground - q*h) + offset, h relative to a common planning sphere.
    B in px/m, q in m/m, ground_half in m, guard and extra in m per side.
    halo in px includes pixel edges, rounding, filtering and any line offsets.
    Does not check whether the camera's detector can contain this pixel rectangle.
    """
    B, q, r, h, g, e = [np.array(v, float) for v in (B, q, ground_half, halo, guard, extra)]
    if (B.shape != (2, 2) or any(v.shape != (2,) for v in (q, r, h, g, e))
            or not np.isfinite(np.r_[B.ravel(), q, r, h, g, e, search_half, terrain_half]).all()
            or min(np.r_[r, h, g, e, search_half, terrain_half]) < 0
            or np.linalg.cond(B) > 1.e6):
        raise ValueError("invalid geometry assumptions")
    # Necessary even if the estimator could use fractional detector coordinates.
    # A physical implementation with pixel snapping needs its own discrete bound.
    ideal = r+abs(q)*(search_half+terrain_half)+g
    pixel = abs(B)@r+abs(B@q)*search_half+h
    # Sufficient geographical clearance for the specified complete rectangular
    # read under this affine model, provided 'extra' bounds all remaining errors.
    full = abs(np.linalg.inv(B))@pixel+abs(q)*terrain_half+g+e
    return ideal, pixel, full


def pair_screen(views, clearances, detector_gaps, disparity_error, goal_m):
    """Ground gaps W,E,S,N in m. Each detector's -sample,+sample,-line,+line in px.

    Measure from the offset at the planning sphere to usable boundaries.
    Test both filters before a more precise pushbroom calculation.
    """
    if len(views) != 2 or not np.isfinite([disparity_error, goal_m]).all() or disparity_error < 0 or goal_m <= 0:
        raise ValueError("need two views and a positive sensitivity budget")
    gaps = np.asarray(clearances, float)
    if gaps.shape != (4,) or not np.isfinite(gaps).all():
        raise ValueError("invalid edge distances")
    detector = np.asarray(detector_gaps, float)
    if detector.shape != (2, 4) or not np.isfinite(detector).all():
        raise ValueError("invalid detector distances")
    checks = np.array([bounds(*args) for args in views])
    ideal, _, full = checks.max(axis=0)
    edges = np.array([0, 0, 1, 1])
    fits = (detector > checks[:, 1, :][:, edges]).all(axis=1)
    baseline = float(np.linalg.norm(np.subtract(views[0][1], views[1][1])))
    return {"ideal_half_m": ideal, "full_half_m": full,
            "ideal_inside": bool(np.all(gaps > ideal[edges])),
            "rectangle_inside": bool(np.all(gaps > full[edges])),
            "detector_inside": fits.tolist(),
            "sensitivity_ok": baseline > 0 and baseline*goal_m >= disparity_error}


def selftest():
    # Arbitrary numbers in a flat synthetic domain. No thresholds fitted to Apollo.
    B = np.array([[2., .4], [.1, -1.]])
    r = np.array([20., 14.])
    g, h, e = np.array([8., 6.]), np.array([6., 9.]), np.array([1., 1.])
    views = [(B, np.array([v, .08]), r, 90., 110., g, h, e) for v in (-.25, .35)]
    for args in views:
        ideal, uv, upper = bounds(*args)
        q = args[1]
        reverse = np.linalg.inv(B)
        points, pixels, corners = [], [], []
        for a, b, c, d, f, k in itertools.product((-1, 1), repeat=6):
            p = r*[a, b]
            points.append(p+q*(110*d-90*c))
            pixels.append(B@(p-q*90*c)+h*[f, k])
            corners.append(reverse@(uv*[a, b])+q*110*d)
        np.testing.assert_allclose(ideal, np.max(np.abs(points), axis=0)+g)
        np.testing.assert_allclose(uv, np.max(np.abs(pixels), axis=0))
        np.testing.assert_allclose(upper, np.max(np.abs(corners), axis=0)+g+e)
    detector = np.full((2, 4), 256.)
    ok = pair_screen(views, [200.]*4, detector, .30, 1.)
    if not ok["rectangle_inside"] or not ok["sensitivity_ok"] or not all(ok["detector_inside"]):
        raise AssertionError("wide site")
    clipped = detector.copy()
    clipped[1, 2] = 1.
    edge = pair_screen(views, [200.]*4, clipped, .30, 1.)
    if edge["detector_inside"] != [True, False]:
        raise AssertionError("second detector edge")
    narrow = pair_screen(views, [80., 320., 200., 200.], detector, .30, 1.)
    if narrow["ideal_inside"] or narrow["rectangle_inside"]:
        raise AssertionError("width alone cannot guarantee placement")
    ambiguous = pair_screen(views, [100., 100., 100., 100.], detector, .30, 1.)
    if not ambiguous["ideal_inside"] or ambiguous["rectangle_inside"]:
        raise AssertionError("ideal clearance alone is insufficient")
    weak = pair_screen([views[0]]*2, [200.]*4, detector, .30, 1.)
    if weak["sensitivity_ok"]:
        raise AssertionError("parallel rays")


if __name__ == "__main__":
    selftest()
    print("Synthetic screen tests passed")
