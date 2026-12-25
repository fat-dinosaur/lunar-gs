"""Physical ENU-like coordinates (east, south, up), back-to-front alpha."""
import numpy as np
from numpy.linalg import norm


def composite(order, centers, footprints, opacity, tone):
    yy, xx = np.mgrid[-46:47, -46:47]
    result = np.zeros_like(xx, dtype=float)
    for idx in reversed(order):
        x, y = xx-centers[idx, 0], yy-centers[idx, 1]
        (a, b), (_, c) = footprints[idx]
        exponent = (c*x*x - 2*b*x*y + a*y*y)/(a*c-b*b)
        weight = opacity[idx]*np.exp(-exponent/2)
        result = (1-weight)*result + weight*tone[idx]
    return result


def compare_splats(a, rays, g, x, z):
    result = {}
    local_to_ground = np.eye(3)
    local_to_ground[:, 2] = rays[0]
    projector = np.outer(g, g)/(g@g)
    gamma = .01
    corrected = a.copy()
    corrected[1] = (np.eye(2) - (gamma/(1+gamma))*projector) @ a[1]
    # At a fixed original point X the change in height is gamma * slope @ X.
    slope = g @ a[1] / (g@g)
    change = np.eye(3) + gamma*np.outer(rays[0], slope)
    np.testing.assert_allclose(corrected@change, a, atol=1e-12, rtol=0)
    small = np.array([[0., 0., -2.], [1.6, 0., .2], [-1.6, 0., -.2],
                      [0., 1.6, .36], [0., -1.6, -.36]])
    for group, coords in [("splat", np.c_[x, z]), ("splat_distinct_depths", small)]:
        xyz = coords @ local_to_ground.T
        moved = xyz @ change.T
        num = np.arange(len(coords))
        vals = np.cos(num)
        tone, opacity = .48+.25*np.sin(num), .55+.25*vals
        base = local_to_ground @ np.array([[.93, 0., 0.], [.22, 1.24, 0.], [.16, .3, .38]])
        roots = base * np.sqrt(1+.3*vals)[:, None, None]
        rows = []
        for k in range(2):
            axis = rays[k]/norm(rays[k]) if len(coords) == 5 else np.array([0., 0., 1.])
            depth, updated = xyz@axis, moved@axis
            order, after = np.lexsort((num, -depth)), np.lexsort((num, -updated))
            gap = np.diff(-depth[order])
            rate = (xyz@slope)*(rays[0]@axis)
            closing = np.diff(rate[order])
            future = gap[closing > 0] / closing[closing > 0]
            first = np.min(future) if len(future) else None

            def project(p, factors):
                v = p @ factors
                return v @ v.transpose(0, 2, 1)

            centers, shifted = xyz @ a[k].T, moved @ corrected[k].T
            foot = project(a[k], roots)
            shifted_foot = project(corrected[k], change @ roots)
            orig = composite(order, centers, foot, opacity, tone)

            def error(seq, mat):
                return np.max(abs(orig-composite(seq, shifted, mat, opacity, tone)))

            row = dict(min_initial_sort_gap_m=min(gap), first_crossing_scale_change=first,
                       min_updated_sort_gap_m=min(np.diff(np.sort(updated))),
                       center_max_px=np.max(abs(centers-shifted)),
                       footprint_max_px2=np.max(abs(foot-shifted_foot)),
                       fixed_order_max=error(order, shifted_foot),
                       fixed_covariance_max=error(order, project(corrected[k], roots)),
                       resorted_max=error(after, shifted_foot),
                       changed_order_slots=np.count_nonzero(order != after))
            assert max(row[t] for t in ["center_max_px", "footprint_max_px2", "fixed_order_max"]) < 1e-9
            if k:
                assert row["fixed_covariance_max"] > 1e-6
            if len(coords) == 5:
                assert (first is None or first > gamma) and row["resorted_max"] < 1e-9
            else:
                assert first == 0 and row["resorted_max"] > .01
            rows.append(row)
        result[group] = rows
    return result


def joint_render(a, rays, d, c, gamma=.01):
    """Finite 4-view example. Sorting uses each model's own physical ray."""
    coords = np.array([[0., 0., -2.], [1.6, 0., .2], [-1.6, 0., -.2],
                       [0., 1.6, .36], [0., -1.6, -.36]])
    world = np.eye(3)
    world[:, 2] = rays[0]
    H = np.eye(3)
    H[2] = np.r_[c, 1+gamma]
    roots = np.sqrt(1+.3*np.cos(np.arange(5)))[:, None, None] * np.array(
        [[.93, 0., 0.], [.22, 1.24, 0.], [.16, .3, .38]])
    opacity = .55+.25*np.cos(np.arange(5))
    tone = .48+.25*np.sin(np.arange(5))
    rows = []
    for k in range(len(a)):
        b = a[k, :, :2]
        relative = d[k]/(1+gamma-d[k]@c)
        altered = rays[0] - np.r_[relative, 0.]
        shifted = np.c_[b, -b@altered[:2]]
        matrix = np.eye(2)+np.outer(b@relative, np.linalg.solve(b.T, c))
        original = a[k]@world
        new = np.linalg.solve(matrix, shifted)@world@H

        def render(projection, direction):
            depth = coords@direction
            order = np.argsort(-depth)
            v = projection@roots
            return (order, min(np.diff(np.sort(depth))),
                    composite(order, coords@projection.T, v@v.swapaxes(1, 2), opacity, tone))

        order, gap, original_image = render(original, world.T@rays[k]/norm(rays[k]))
        seq, new_gap, after = render(new, H.T@world.T@altered/norm(altered))
        diff = np.max(abs(after-original_image))
        assert min(gap, new_gap) > 0 and np.array_equal(order, seq) and diff < 1e-9
        rows.append(dict(order=seq, old_gap_m=gap, new_gap_m=new_gap, max_change=diff))
    return rows
