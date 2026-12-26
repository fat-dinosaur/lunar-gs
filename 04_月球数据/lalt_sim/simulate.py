"""Generate a small synthetic E007 detector scene from a continuous radial surface."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from lalt_orbit import runtime as rt
from lalt_orbit.runtime import check, np
from scipy.ndimage import gaussian_filter, map_coordinates

CACHE = HERE.parents[1]/"local/lalt_sim"
CFG = json.loads((HERE/"protocol.json").read_text(encoding="utf8"))
R = CFG["truth"]["R"]
N, NL, NS = CFG["shape"]
LO, HI = CFG["science_columns"]
check(R == rt.R and tuple(CFG["camera"]) == rt.PIDS and N == 2, "camera selection")


def scalar(a, b):
    return np.einsum("...j,...j->...", a, b)


class Surface:
    """Coordinates are equirectangular on the reference sphere, z is radial."""

    def __init__(self, recipe):
        self.cfg = recipe
        self.lon, self.lat = CFG["anchors_E_N"][recipe["i"]-1]
        self.lon0, self.lat0 = np.deg2rad([self.lon, self.lat])
        self.scale = R*math.cos(self.lat0)
        self.base = recipe["base_m"]
        self.weight = recipe["waves"]
        self.waves = []
        rng = np.random.default_rng(recipe["seed"])
        self.lip = math.hypot(*recipe["grade"])
        self.bound = 2000*sum(abs(a) for a in recipe["grade"])
        if recipe["bowl"]:
            _, _, sigma, depth = recipe["bowl"]
            self.lip += depth/(sigma*math.sqrt(math.e))
            self.bound += depth
        if self.weight:
            for amp, period, theta in CFG["waves_amplitude_period_angle_deg"]:
                dx, dy = (2*np.pi/period)*np.array([np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))])
                self.waves.append((self.weight*amp, dx, dy, rng.uniform(0, 2*np.pi)))
                self.lip += 2*np.pi/period*self.weight*amp
                self.bound += 2*self.weight*amp
        self.origin = self.relief(0., 0.)[0]
        check(self.lip < .42 and self.bound <= 300, "slope or vertical bound")

    def relief(self, x, y):
        e, s = self.cfg["grade"]
        tx, ty = np.tanh(x/2000), np.tanh(y/2000)
        h = 2000*(e*tx+s*ty)
        g, f = e*(1-tx*tx), s*(1-ty*ty)
        if self.cfg["bowl"]:
            cx, cy, w, d = self.cfg["bowl"]
            a, b = x-cx, y-cy
            v = d*np.exp(-.5*(a*a+b*b)/w**2)
            h -= v
            g += v*a/w**2
            f += v*b/w**2
        for amp, dx, dy, phase in self.waves:
            t = dx*x+dy*y+phase
            h += amp*np.sin(t)
            u = amp*np.cos(t)
            g += u*dx
            f += u*dy
        return h, g, f

    def height(self, x, y):
        return self.base+(self.relief(x, y)[0]-self.origin)

    def coords(self, x, y):
        return self.lon+np.rad2deg(x/self.scale), self.lat-np.rad2deg(y/R)

    def residual(self, p):
        """F = radius - R - H(lon,lat). Return F and its Cartesian gradient."""
        X, Y, Z = np.moveaxis(p, -1, 0)
        q = np.sqrt(X*X+Y*Y)
        r = np.sqrt(q*q+Z*Z)
        x = self.scale*(np.arctan2(Y, X)-self.lon0)
        y = R*(self.lat0-np.arctan2(Z, q))
        h, gx, gy = self.relief(x, y)
        alpha = gx*self.scale/q
        beta = gy*R/r
        # East = (-Y/q, X/q, 0), South = (XZ/(qr), YZ/(qr), -q/r)
        w = (q-beta*Z)/(q*r)
        grad = np.stack((X*w+alpha*Y/q, Y*w-alpha*X/q, (Z+beta*q)/r), axis=-1)
        return (r-R-self.base)-(h-self.origin), grad, x, y

    def intersect(self, centers, rays):
        """Newton solve on the near side. A bounded shell contains all possible hits."""
        b = scalar(centers, rays)
        r0 = R+self.base
        c = scalar(centers, centers)-r0*r0
        t = -b-np.sqrt(b*b-c)
        check(np.min(t) > 1000, "not an exterior camera")
        for _ in range(7):
            p = centers+t[..., None]*rays
            err, gradient, x, y = self.residual(p)
            slope = scalar(rays, gradient)
            check(np.max(slope) < -.55, "grazing ray")
            residual = float(np.max(np.abs(err)))
            if residual < CFG["check"]["max_surface_closure_m"]:
                check(np.max(np.abs(x)) < 15000 and np.max(np.abs(y)) < 3000, "outside chart")
                return p, gradient, x, y, residual
            t -= err/slope
        raise ArithmeticError("surface did not converge")

    def truth(self):
        q = CFG["truth"]
        line = (np.arange(q["n"])-q["n"]//2)*q["step_m"]
        x, y = np.meshgrid(line, line)
        return dict(height_m=self.height(x, y), spacing_m=float(q["step_m"]), lat_N=self.lat,
                    lon_E=self.lon, row_bias_px=float(self.cfg["bias_px"]))


class Albedo:
    """Seeded reflectance field shared by both cameras, unrelated to noise draws."""
    def __init__(self, recipe):
        rng = np.random.default_rng([recipe["seed"], 173])
        self.layers = [(k, w, rng.standard_normal((513, 8193), dtype=np.float32))
                       for k, w in zip((3.7, 8.5, 19., 49.), (.55, .43, .27, .16))]
        self.repeat = recipe["repeat"]
        self.phase = rng.uniform(0, 2*np.pi)

    def __call__(self, x, y):
        contrast = np.zeros_like(x)
        for step, w, grid in self.layers:
            contrast += w*map_coordinates(grid, (y/step+256, x/step+4096), order=3,
                                          mode="grid-wrap", prefilter=False)
        if self.repeat:
            # Near-periodic painted ridges create plausible wrong east disparities.
            t = self.phase+x*(2*np.pi/44.)
            contrast = (.45*contrast + .52*np.sin(t) + .23*np.sin(3*t-.4)
                        + .11*np.cos(2*t+y/8.))
        return .115*(1.+.52*np.tanh(contrast))


def directions(camera):
    """Identical left-head distortion and one-based optical origin as NAC.ray."""
    check(camera.span == (LO, HI) and camera.ns == NS and camera.pid in rt.PIDS, "detector mismatch")
    yd = camera.pitch*(np.arange(LO, HI)+1-camera.bore)
    y = yd/(1+camera.k*yd**2)
    d = np.stack((np.zeros_like(y), y, np.full_like(y, camera.f)), axis=-1)
    return d/np.linalg.norm(d, axis=1, keepdims=True)


def radiance(p, vec, rays, suns, reflectance, surface):
    """Sun and observer cosines for the analytic radial normal."""
    to_sun = suns-p
    to_sun /= np.sqrt(scalar(to_sun, to_sun))[..., None]
    normal = vec/np.sqrt(scalar(vec, vec))[..., None]
    cosine_i, cosine_o = scalar(normal, to_sun), -scalar(normal, rays)
    up = p/np.sqrt(scalar(p, p))[..., None]
    sun_up, camera_up = scalar(to_sun, up), -scalar(rays, up)
    # All patches face the Sun. In the annulus the slope bound is strict enough
    # that the outgoing ray climbs faster than the surface until leaving the shell.
    for u in (sun_up, camera_up):
        lower = float(np.min(u))
        check(lower > 0 and lower > 1.05*surface.lip*np.sqrt(1-lower**2), "shadow possible")
    check(min(cosine_i.min(), cosine_o.min()) > 0, "invalid illumination")
    return reflectance*(.55*cosine_i+.45*2*cosine_i/(cosine_i+cosine_o))


def detector(surface, image, j):
    sigma = CFG["psf_sigma_px"]
    smooth = gaussian_filter(image, sigma=sigma, mode="reflect")
    rng = np.random.default_rng([surface.cfg["seed"], 208, j])
    gain = CFG["exposure_gain_e_per_IF"]
    result = rng.poisson(gain*smooth)/gain
    result += rng.normal(0., CFG["gauss_noise_IF"], size=result.shape)
    result += rng.normal(0., CFG["striping_IF"], size=result.shape[1])
    out = np.full((NL, NS), np.nan, dtype=np.float32)
    out[:, LO:HI] = result
    return out


def render(cams, surface, albedo, j):
    pid = rt.PIDS[j]
    c = cams[pid]
    bias = surface.cfg["bias_px"] if j else 0.
    _, center = c.project(rt.world(surface.lon, surface.lat, 0))
    line0 = round(center)-NL//2
    check(0 <= line0-bias and line0+NL-bias <= c.nl, "window extent")
    sp = cams.model.sp
    frame_dirs = directions(c)
    image = np.empty((NL, HI-LO))
    worst_radial, worst_pixel = 0., 0.
    for i in range(0, NL, 8):
        rows = np.arange(i, min(i+8, NL))
        lines = line0+rows-bias
        transforms = [c.pose(l) for l in lines]
        centers = np.array([v[0] for v in transforms])[:, None, :]
        rotations = np.array([v[1] for v in transforms])
        rays = frame_dirs @ np.swapaxes(rotations, 1, 2)
        suns = np.array([sp.spkpos("SUN", c.et(l), rt.FRAME, "NONE", "MOON")[0]
                         for l in lines])[:, None, :]*1000
        points, g, x, y, err = surface.intersect(centers, rays)
        image[rows] = radiance(points, g, rays, suns, albedo(x, y), surface)
        worst_radial = max(worst_radial, err)
        for slot, smp in ((0, LO), (3, 2491), (-1, HI-1)):
            ray = c.ray(smp, lines[slot])
            check(math.dist(ray.direction, rays[slot, smp-LO]) <= 2e-15, "ray inconsistency")
            u, v = c.project(points[slot, smp-LO])
            worst_pixel = max(worst_pixel, math.hypot(u-smp, v+bias-line0-rows[slot]))
    check(worst_pixel <= CFG["check"]["max_roundtrip_px"], "pixel closure failed")
    out = detector(surface, image, j)
    sci = out[:, LO:HI]
    return out, line0, dict(max_surface_m=worst_radial, max_roundtrip_px=worst_pixel,
                            min_mean_max_IF=[float(f(sci)) for f in (np.min, np.mean, np.max)])


def support(cams, surface, starts, truth):
    """Check every truth cell on both strips using exact single-root projection."""
    q = CFG["truth"]
    margin = np.inf
    for (v, u), z in np.ndenumerate(truth["height_m"]):
        x, y = (np.array([u, v])-q["n"]//2)*q["step_m"]
        p = rt.world(*surface.coords(x, y), z)
        for j, pid in enumerate(rt.PIDS):
            s, l = cams[pid].project(p)
            row = l-starts[j]+(surface.cfg["bias_px"] if j else 0.)
            margin = min(margin, row+.5, NL-.5-row, s-LO+.5, HI-.5-s)
    check(margin > 0, "truth cells outside detector strips")
    return float(margin)


def record(path, arrays, verify):
    path.parent.mkdir(parents=True, exist_ok=True)
    if verify:
        with np.load(path, allow_pickle=False) as disk:
            check(set(disk.files) == set(arrays), "fields differ")
            for name, ref in arrays.items():
                expected, got = np.asarray(ref), disk[name]
                check(expected.dtype == got.dtype and expected.shape == got.shape
                      and expected.tobytes() == got.tobytes(), f"changed {path.name} {name}")
    else:
        np.savez(path, **arrays)
    return rt.digest(path)


def generate(cams, split, case, verify=False):
    surf = Surface(case)
    albedo = Albedo(case)
    images, starts, stats = [], [], []
    directory = CACHE/split/str(case["i"])
    for j in range(N):
        patch, line0, report = render(cams, surf, albedo, j)
        images.append(patch)
        starts.append(line0)
        stats.append(report)
        print(split, case["i"], j, line0, report, flush=True)
    image = dict(if_image=np.stack(images), pid=np.array(rt.PIDS), line0=np.array(starts, dtype=np.int32),
                 lon_E=surf.lon, lat_N=surf.lat)
    truth = surf.truth()
    margin = support(cams, surf, starts, truth)
    report = dict(cameras=stats, line0=starts, min_grid_margin_px=margin,
                  image_sha256=record(directory/"image.npz", image, verify),
                  truth_sha256=record(directory/"truth.npz", truth, verify))
    if not verify:
        (directory/"checks.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    print(split, case["i"], "ok", margin, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shared", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--only", type=int, choices=(1, 2, 3))
    p.add_argument("--released", type=Path, help="held manifest after E007 freeze, omit for development")
    args = p.parse_args()
    split, cases = "dev", CFG["dev"]
    if args.released:
        b = args.released.read_bytes()
        check(hashlib.sha256(b).hexdigest() == CFG["held_sha256"], "wrong release")
        split, cases = "test", json.loads(b)["test"]
    with rt.pair(args.shared, CFG["spk"], CFG["clock"]) as cams:
        for case in cases:
            if args.only is None or case["i"] == args.only:
                generate(cams, split, case, args.verify)


if __name__ == "__main__":
    main()
