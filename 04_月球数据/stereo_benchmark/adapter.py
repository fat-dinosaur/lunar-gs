"""Image-only anchor and local rectification for orthographic solvers."""
from dataclasses import dataclass
from inputs import np, cv2, norm, unit, R

N, HALF, CENTER = 40, 8., 19.5
LIGHTS = {"AA": (0, 0), "BB": (1, 1), "CC": (2, 2), "AB": (0, 1), "AC": (0, 2)}


def matches(images):
    sift = cv2.SIFT_create(nfeatures=1800, contrastThreshold=.015)
    (l, p), (r, q) = [sift.detectAndCompute(img, None) for img in images]
    if p is None or q is None or min(len(p), len(q)) < 2:
        return np.empty((0, 2, 2))

    def ratio(a, b):
        result = cv2.BFMatcher(cv2.NORM_L2).knnMatch(a, b, k=2)
        return {m.queryIdx: m.trainIdx for m, n in result if m.distance < .75*n.distance}

    lr, rl = ratio(p, q), ratio(q, p)
    return np.array([(l[i].pt, r[j].pt) for i, j in lr.items() if rl.get(j) == i]).reshape(-1, 2, 2)


def anchors(cams, correspondences):
    for uv in correspondences:
        dirs = [a.rays(v) for a, v in zip(cams, uv)]
        M = np.column_stack((dirs[0], -dirs[1]))
        z = np.linalg.lstsq(M, cams[1].C-cams[0].C, rcond=None)[0]
        if min(z) <= 0:
            continue
        point = np.mean([a.C+d*q for a, d, q in zip(cams, z, dirs)], axis=0)
        if abs(norm(point)-R) > 10000:
            continue
        residual = norm(np.array([a.project(point)[0] for a in cams])-uv).max()
        if residual > .75:
            continue
        yield float(norm(uv-255.5).max()), point, float(residual)


@dataclass
class Tile:
    origin: np.ndarray
    basis: np.ndarray  # rows x, y, up
    g: float
    angles: np.ndarray  # radians
    distances: np.ndarray

    def xyz(self, xy, h):
        xy = np.asarray(xy)
        h = np.broadcast_to(h, xy.shape[:-1])
        return self.origin+np.concatenate([xy, h[..., None]], axis=-1)@self.basis

    def grid(self, n=N):
        y, x = np.indices((n, n), dtype=float)-(n-1)/2
        return np.stack([x, y], axis=-1)*self.g

    def virtual(self, xy, h, view, exact=True):
        angle = self.angles[view]
        x = xy[..., 0]*np.cos(angle)-h*np.sin(angle)
        p = np.stack((x, xy[..., 1]), axis=-1)/self.g
        if exact:
            p = p/(1-np.asarray(h)[..., None]/(self.distances[view]*np.cos(angle)))
        return p+CENTER

    def bound(self):
        # Monotone upper bound on displacement in the 20 x 20 scoring domain.
        a = abs(self.angles[0])
        radius = np.hypot(9.5*np.cos(a)+HALF*np.sin(a), 9.5)
        eta = HALF*self.g/(self.distances.min()*np.cos(a))
        return float(radius*eta/(1-eta)) if eta < 1 else np.inf

    def rectification(self, cams):
        maps = []
        for cam, theta in zip(cams, self.angles):
            xy = self.grid()/np.array([np.cos(theta), 1.])
            uv, z = cam.project(self.xyz(xy, 0.))
            if not ((z > 0).all() and (uv >= 1.).all() and (uv < 510.).all()):
                return None
            maps.append(uv.astype(np.float32))
        return maps

    def metadata(self):
        return dict(origin_m=self.origin, basis=self.basis, spacing_m=self.g,
                    angles_deg=np.rad2deg(self.angles), distances_m=self.distances,
                    worst_bound_px=self.bound(), up_tilt_deg=float(np.rad2deg(
                        np.arccos(np.clip(unit(self.origin)@self.basis[2], -1, 1)))))


def make_tile(cams, origin):
    vectors = np.array([a.C-origin for a in cams])
    left, right = unit(vectors)
    if norm(right-left) < 1e-6 or norm(right+left) < 1e-6:
        return None
    up = unit(right+left)
    x = unit(right-left)
    y = unit(np.cross(x, up))  # virtual row down, x cross y = -up
    angles = np.arctan2(vectors@x, vectors@up)
    g = np.mean(norm(vectors)/[a.K[0, 0] for a in cams])
    return Tile(origin, np.stack([x, y, up]), float(g), angles, norm(vectors))


def prepare(cams, images):
    pairs = matches(images[0])
    approx = sorted(anchors(cams, pairs), key=lambda item: item[0])
    info = dict(mutual_matches=len(pairs), triangulations=len(approx))
    for distance, point, residual in approx:
        tile = make_tile(cams, point)
        if tile is None or min(abs(tile.angles)) < np.deg2rad(1.):
            continue
        maps = tile.rectification(cams)
        if maps is None:
            continue
        out = np.array([[cv2.remap(img.astype(np.float32)/255., uv, None, cv2.INTER_LINEAR)
                         for img, uv in zip(pair, maps)] for pair in images])
        info.update(tile.metadata(), max_center_offset_px=distance, seed_reprojection_px=residual)
        return tile, out, info
    return None, None, info


def solve(tile, rectified):
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    from lunargs.matching import estimate
    from lunargs.pyramid import fit_scene
    predictions = {}
    g = tile.g
    angles = np.rad2deg(tile.angles)
    for code, (l, r) in LIGHTS.items():
        images = np.stack([rectified[l, 0], rectified[r, 1]])
        base = estimate(images, angles, g, min_m=-HALF*g, max_m=HALF*g, step_m=.25*g)
        gs = fit_scene(images, angles, g, steps=40, seed=11, device="cpu",
                       max_abs_m=HALF*g, increment_m=.25*g)
        predictions[code] = dict(match=base["height_m"], init=gs["init_m"], gs=gs["mean_m"])
    predictions["median"] = {}
    for key in predictions["AA"]:
        data = np.stack([predictions[p][key] for p in ("AA", "BB", "CC")])
        valid = np.isfinite(data).sum(axis=0) >= 2
        result = np.full((N, N), np.nan)
        result[valid] = np.nanmedian(data[:, valid], axis=0)
        predictions["median"][key] = result
    return predictions
