"""New paired terrain families, independent analytic renderer, no external data."""
from framework import PLAN, gaussian_filter, np

N = PLAN["scenes"]["n"]
GSD = PLAN["scenes"]["gsd_m"]
AXIS = np.arange(N)-(N-1)/2
Y, X = np.meshgrid(AXIS, AXIS, indexing="ij")
CORE = np.s_[10:38, 10:38]


def series(rng, count, low, high):
    freq = rng.uniform(low, high, size=count)*2*np.pi
    phi = rng.uniform(0, 2*np.pi, count)
    angle = rng.uniform(0, 2*np.pi, count)
    return np.stack([freq*np.cos(angle), freq*np.sin(angle), phi], axis=1)


def texture(params, x, y):
    return sum(np.sin(a*x+b*y+c) for a, b, c in params)/np.sqrt(len(params)*.5)


class Family:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.seed = seed
        self.x, self.y = rng.uniform(-.65, .65, 2)
        self.angle = rng.uniform(0, np.pi)
        self.a, self.b = rng.uniform(7.2, 8.), rng.uniform(6., 7.)
        self.depth = rng.uniform(.95, 1.2)
        self.grade = rng.uniform(-.015, .015, 2)
        self.rough = series(rng, 24, .045, .19)
        self.pattern = series(rng, 48, .025, .31)
        self.noise = rng.normal(0., PLAN["scenes"]["noise_sd"], size=(2, N, N))
        self.rho = self.radius(X, Y)
        rms = np.sqrt(np.mean(texture(self.rough, X, Y)[CORE]**2))
        self.scale = PLAN["scenes"]["rough_rms_m"]/rms

    def radius(self, x, y):
        c, s = np.cos(self.angle), np.sin(self.angle)
        x, y = x-self.x, y-self.y
        return np.hypot((c*x+s*y)/self.a, (-s*x+c*y)/self.b)

    def crater(self, x, y):
        r = self.radius(x, y)
        return -self.depth*np.maximum(0., 1-r*r)**2+.14*np.exp(-.5*((r-1.04)/.135)**2)

    def terrain(self, x, y, roughness, shape):
        h = GSD*(self.grade[0]*x+self.grade[1]*y)+.09*np.sin(.12*x+.07*y)
        if roughness == "rough":
            h = h+self.scale*texture(self.rough, x, y)
        if shape == "real":
            h = h+self.crater(x, y)
        return h

    def light(self, x, y, azimuth):
        # A shared appearance template. Height and roughness never enter this function.
        k = .05
        p = (self.crater(x+k, y)-self.crater(x-k, y))/(2*k*GSD)
        q = (self.crater(x, y+k)-self.crater(x, y-k))/(2*k*GSD)
        a = np.deg2rad(azimuth)
        shade = (.82-.62*(p*np.cos(a)+q*np.sin(a)))/np.sqrt(1+p*p+q*q)
        return np.clip((.53+.093*texture(self.pattern, x, y))*shade, .04, .92)

    def photos(self, roughness, shape):
        # 1/8-grid samples for monotone inverse projection, 2x2 pixel quadrature.
        axis = np.arange(-32., 32.001, .125)
        x, y = np.meshgrid(axis, (AXIS[:, None]+np.array([-.25, .25])).ravel())
        z = self.terrain(x, y, roughness, shape)/GSD
        query = (AXIS[:, None]+np.array([-.25, .25])).ravel()
        light = {a: self.light(x, y, a) for a in (18., 30., 42.)}
        frames = {k: [] for k in ("common", "split")}
        margin = np.inf
        for i, angle in enumerate((-20., 20.)):
            a = np.deg2rad(angle)
            cols = np.cos(a)*x-np.sin(a)*z
            margin = min(margin, np.diff(cols, axis=1).min()/.125)
            if margin <= 0 or cols[:, 0].max() >= query[0] or cols[:, -1].min() <= query[-1]:
                raise RuntimeError("fold or missing surface coverage")
            for phase, az in (("common", 30.), ("split", (18., 42.)[i])):
                dense = np.array([np.interp(query, u, v) for u, v in zip(cols, light[az])])
                pixel = dense.reshape(N, 2, N, 2).mean((1, 3))
                filtered = gaussian_filter(pixel, .65, radius=2, mode="nearest")
                frames[phase].append(np.clip(filtered+self.noise[i], 0., 1.))
        return {k: np.stack(v) for k, v in frames.items()}, float(margin)


def metrics(field, truth, rho):
    a, b = np.asarray(field, float)[CORE], truth[CORE]
    diff = a-b
    dx = np.diff(diff, axis=1)/GSD
    dy = np.diff(diff, axis=0)/GSD
    hp = diff-gaussian_filter(diff, 1.5, mode="reflect")
    inner, outer = rho[CORE] <= .4, (rho[CORE] >= 1.2) & (rho[CORE] <= 1.6)
    depth = lambda z: float(z[outer].mean()-z[inner].mean())
    return dict(mae_m=float(np.abs(diff).mean()),
                grad_rms=float(np.sqrt((np.mean(dx*dx)+np.mean(dy*dy))*.5)),
                hp_rms_m=float(np.sqrt(np.mean(hp*hp))),
                depth_error_m=depth(diff), abs_depth_error_m=abs(depth(diff)),
                excess_pit_m=max(0., depth(diff)), depth_m=depth(a), reference_depth_m=depth(b))
