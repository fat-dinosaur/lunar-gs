"""E014 independent dual-right synthetic generator. No observation input."""
import argparse
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from next_sim import physics as base
from next_sim.physics import np
from next_sim.recipes import CACHE, CFG, candidates, fingerprint, load_cases, require as check, require_release

R = CFG["truth"]["R"]
PIDS = tuple(CFG["camera"])
FRAME = CFG["frame"]
N, NL, NS = CFG["images"]["shape"]
LO, HI = CFG["images"]["detector_span"]


def runtime():
    from next_orbit import runtime as rt
    check(tuple(rt.PIDS) == PIDS and rt.R == R and rt.FRAME == FRAME, "Jackson camera or datum")
    return rt


class Surface(base.Surface):
    """Use the principal longitude internally, returning east longitude in [0,360)."""
    def __init__(self, recipe):
        self.cfg = recipe
        q = candidates()[recipe["site"]]
        self.lon, self.lat = q["lon"], q["lat"]
        self.lon0, self.lat0 = np.deg2rad([(self.lon+180.) % 360. - 180., self.lat])
        self.scale = R*np.cos(self.lat0)
        self.base = recipe["base_m"]
        self.waves = []
        self.lip = math.hypot(*recipe["grade"])
        self.bound = 2000*sum(abs(a) for a in recipe["grade"])
        if recipe["bowl"]:
            _, _, sigma, depth = recipe["bowl"]
            self.lip += (math.exp(-.5)+.33)*depth/sigma
            self.bound += 1.12*depth
        rng = np.random.default_rng([recipe["seed"], 835])
        for peak, period, theta in CFG["roughness"]:
            amplitude = peak*recipe["waves"]
            k = 2*np.pi/period
            dx, dy = k*np.cos(np.deg2rad(theta)), k*np.sin(np.deg2rad(theta))
            self.waves.append((amplitude, dx, dy, rng.uniform(0, 2*np.pi)))
            self.lip += k*amplitude
            self.bound += 2*amplitude
        self.origin = self.relief(0., 0.)[0]
        check(self.lip < .43 and self.bound < 210, "excessive relief")

    def relief(self, x, y):
        z, dx, dy = super().relief(x, y)
        if self.cfg["bowl"]:
            a, b, w, depth = self.cfg["bowl"]
            r2 = (x-a)**2 + (y-b)**2
            t = (r2/(w*w)-4.)/1.6
            rim = .12*depth*np.exp(-.5*t*t)
            dz = -rim*t*2./(1.6*w*w)
            z += rim
            dx += dz*(x-a)
            dy += dz*(y-b)
        return z, dx, dy

    def truth(self):
        q = CFG["truth"]
        axis = q["spacing_m"]*(np.arange(q["n"])-q["n"]//2)
        x, y = np.meshgrid(axis, axis)
        return dict(lon_E=self.lon, lat_N=self.lat, height_m=self.height(x, y),
                    spacing_m=float(q["spacing_m"]), row_bias_px=float(self.cfg["bias_px"]))


class Albedo(base.Albedo):
    def __init__(self, recipe):
        super().__init__(recipe)
        self.scale = recipe["albedo_scale"]
        self.low = recipe["low_texture"]
        rng = np.random.default_rng([recipe["seed"], 122])
        self.cx, self.cy = rng.uniform(-45, 45, 2)

    def __call__(self, x, y):
        reduction = self.low*np.exp(-.5*(((x-self.cx)/36)**2+((y-self.cy)/25)**2))
        return .115 + self.scale*(1.-reduction)*(super().__call__(x, y)-.115)


def solar_offset(point, angles):
    """Synthetic Sun perturbation around the local east and up axes, in that order."""
    mat = np.eye(3)
    for axis, theta in zip(base.esu(point).T[[0, 2]], np.deg2rad(angles)):
        K = np.cross(axis, np.eye(3)).T
        mat = (np.eye(3)+np.sin(theta)*K+(1.-np.cos(theta))*K @ K) @ mat
    check(np.max(abs(mat.T @ mat-np.eye(3))) < 1e-12, "solar rotation")
    return mat


def directions(camera):
    check(camera.span == (LO, HI) and camera.pitch < 0 and camera.ns == NS, "not a right strip")
    yd = camera.pitch*(np.arange(LO, HI)+1-camera.bore)
    y = yd/(1.+camera.k*yd*yd)
    d = np.stack((np.zeros_like(y), y, np.full_like(y, camera.f)), axis=-1)
    return d/np.linalg.norm(d, axis=1, keepdims=True)


def detector(cfg, raw, j):
    """Synthetic nonuniform exposure and nonlinear response, distinct PSFs and fixed-pattern noise."""
    sigma = np.array(cfg["psf"][j])
    halo = cfg["halo"]
    smooth = ((1.-halo)*base.gaussian_filter(raw, sigma=sigma, mode="reflect")
              +halo*base.gaussian_filter(raw, sigma=sigma*3., mode="reflect"))
    rand = np.random.default_rng([cfg["seed"], 5519, j])
    exposure = cfg["gain"][j]*(1.+np.linspace(-.013, .013, NL)[:, None]*(-1 if j else 1))
    gain = 78000./cfg["noise_factor"]**2
    observed = rand.poisson(smooth*gain*exposure)/gain
    observed = .08*(observed/.08)**cfg["gamma"][j]
    observed += rand.normal(0, .00056*cfg["noise_factor"], size=raw.shape)
    observed += rand.normal(0, .00021, size=HI-LO)
    out = np.full((NL, NS), np.nan, dtype=np.float32)
    out[:, LO:HI] = observed
    return out


def render(cams, surface, albedo, j):
    pid = PIDS[j]
    c = cams[pid]
    bias = surface.cfg["bias_px"] if j else 0.
    _, center = c.project(base.world(surface.lon, surface.lat, 0))
    line0 = round(center)-NL//2
    check(0 <= line0 <= c.nl-NL and 0 <= line0-bias and line0+NL-bias <= c.nl, "window extent")
    sp = cams.model.sp
    frame_dirs = directions(c)
    pivot = base.world(surface.lon, surface.lat)
    tilt = solar_offset(pivot, surface.cfg["sun_deg"][j])
    image = np.empty((NL, HI-LO))
    worst_radial, worst_pixel = 0., 0.
    for i in range(0, NL, 8):
        rows = np.arange(i, min(i+8, NL))
        lines = line0+rows-bias
        transforms = [c.pose(l) for l in lines]
        centers = np.array([v[0] for v in transforms])[:, None, :]
        rotations = np.array([v[1] for v in transforms])
        rays = frame_dirs @ np.swapaxes(rotations, 1, 2)
        suns = np.array([sp.spkpos("SUN", c.et(l), FRAME, "NONE", "MOON")[0]
                         for l in lines])[:, None, :]*1000
        points, g, x, y, err = surface.intersect(centers, rays)
        suns = pivot+(suns-pivot) @ tilt.T
        image[rows] = base.radiance(points, g, rays, suns, albedo(x, y), surface)
        worst_radial = max(worst_radial, err)
        for slot, smp in ((0, LO), (3, 2491), (-1, HI-1)):
            ray = c.ray(smp, lines[slot])
            check(math.dist(ray.direction, rays[slot, smp-LO]) <= 2e-15, "ray inconsistency")
            u, v = c.project(points[slot, smp-LO])
            check(math.isfinite(u) and math.isfinite(v), "ray closure is nonfinite")
            worst_pixel = max(worst_pixel, math.hypot(u-smp, v+bias-line0-rows[slot]))
    check(worst_pixel <= CFG["checks"]["ray_roundtrip_max_px"], "pixel closure failed")
    check(worst_radial <= CFG["checks"]["radial_max_m"], "surface closure failed")
    out = detector(surface.cfg, image, j)
    sci = out[:, LO:HI]
    check(np.isfinite(sci).all(), "nonfinite signal")
    return out, line0, dict(max_surface_m=worst_radial, max_roundtrip_px=worst_pixel,
                            min_mean_max_IF=[float(f(sci)) for f in (np.min, np.mean, np.max)])


def support(cams, surface, starts, truth):
    """Check every truth cell on both strips using exact single-root projection."""
    q = CFG["truth"]
    margin = np.inf
    check(np.isfinite(truth["height_m"]).all(), "nonfinite truth")
    for (v, u), z in np.ndenumerate(truth["height_m"]):
        x, y = (np.array([u, v])-q["n"]//2)*q["spacing_m"]
        p = base.world(*surface.coords(x, y), z)
        for j, pid in enumerate(PIDS):
            s, l = cams[pid].project(p)
            check(math.isfinite(s) and math.isfinite(l), "nonfinite projection")
            row = l-starts[j]+(surface.cfg["bias_px"] if j else 0.)
            margin = min(margin, row+.5, NL-.5-row, s-LO+.5, HI-.5-s)
    check(margin > 0, "truth cells outside detector strips")
    return float(margin)


def arrays(cams, case):
    """Return (image, truth, diagnostics). Deliver only image to predictors."""
    check(case == CFG["development"], "development only")
    check(tuple(cams) == PIDS and all(cams[p].pid == p for p in PIDS), "Jackson pair required")
    surface = Surface(case)
    albedo = Albedo(case)
    images, starts, stats = [], [], []
    for j in range(N):
        patch, first, metrics = render(cams, surface, albedo, j)
        images.append(patch)
        starts.append(first)
        stats.append(metrics)
    image = dict(if_image=np.stack(images), pid=np.array(PIDS), line0=np.array(starts, dtype=np.int32),
                 lon_E=np.asarray(surface.lon), lat_N=np.asarray(surface.lat))
    truth = {k:np.asarray(v) for k,v in surface.truth().items()}
    margin = support(cams, surface, starts, truth)
    return image, truth, dict(cameras=stats, line0=starts, min_truth_margin_px=margin)


def generate(cams, split, index, case, verify=False):
    if split != "dev" or index != 1:
        require_release()
    check(case == CFG["development"], "development only")
    rt = runtime()
    check(isinstance(cams, rt.Cameras) and hasattr(cams, "coverage"), "native pair required")
    for pid in PIDS:
        c = cams[pid]
        check((c.pid,c.pitch,c.bore,c.f,c.k,c.ns,c.nl,c.span) ==
              (pid,-.007,2496.,701.57,1.83e-5,5064,52224,(24,5024)), "native right calibration")
    d = CACHE/split/str(index)
    check(d.resolve() == d and (verify or not d.exists()), "existing or redirected output")
    from next_sim.windows import audit
    _, coverage = audit(cams)
    image, truth, report = arrays(cams, case)
    report["support"] = coverage
    from next_sim.checks import inspect, wide_module
    surface = Surface(case)
    views = rt.build(wide_module(), cams, surface.lon, surface.lat)
    report["development"] = inspect(surface, image, truth, views)
    if not verify:
        d.mkdir(parents=True, exist_ok=False)
    for stem, values in (("image", image), ("truth", truth)):
        path = d/(stem+".npz")
        check(path.resolve() == path, "redirected array")
        if verify:
            with np.load(path, allow_pickle=False) as disk:
                check(set(disk.files) == set(values), "keys")
                for key, v in values.items():
                    a = disk[key]
                    check(v.dtype == a.dtype and v.shape == a.shape and
                          v.tobytes() == a.tobytes(), "replay mismatch")
        else:
            with path.open("xb") as f:
                np.savez(f, **values)
        report[stem+"_sha256"] = fingerprint(path.read_bytes())
    text = json.dumps(report, indent=2, allow_nan=False)+"\n"
    path = d/"checks.json"
    if verify:
        check(path.resolve() == path and path.read_bytes() == text.encode(), "diagnostics changed")
    else:
        with path.open("xb") as f:
            f.write(text.encode())
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shared", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--released", type=Path, help="closed pending separate authorization")
    args = p.parse_args()
    split, cases = load_cases(args.released)
    rt = runtime()
    context = rt.pair() if args.shared is None else rt.pair(args.shared)
    with context as cams:
        for index, case in enumerate(cases, 1):
            print(json.dumps(generate(cams, split, index, case, args.verify), indent=2))


if __name__ == "__main__":
    main()
