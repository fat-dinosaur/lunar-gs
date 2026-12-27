"""Public directions and developer-only synthetic fixtures. No kernels or image archives."""
from pathlib import Path
import sys
import csv
import importlib.util
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
# Import only the public A-compatible analytic texture generator, no camera runtime.
spec = importlib.util.spec_from_file_location("r158_material", ROOT/"05_算法代码/pit_forward/model.py")
material = importlib.util.module_from_spec(spec)
spec.loader.exec_module(material)
from illumination_rank import responses

N = 41
PITCH = .5
LAWS = ("lambert", "ls", "power", "mixture")


def norm(x):
    return np.linalg.norm(x, axis=-1)


def directions(rotated):
    path = ROOT/"04_月球数据/repeat_geometry/nominal.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        r, = [x for x in csv.DictReader(f) if x["site"] == "primary" and x["k"] == "52"]
    names = ("A1_", "A2_")
    def angle(field):
        return np.deg2rad([float(r[name+field]) for name in names])
    sun = np.array([[float(r[name+"sun_"+k]) for k in "enu"] for name in names])
    sun /= norm(sun)[:, None]
    diff = np.array([float(r["A_slope_"+k]) for k in "en"])  # a1-a2
    em = angle("em")
    b = np.cos(angle("phase"))/np.cos(em)-sun[:, 2]
    b[1] += diff@sun[1, :2]
    rhs = np.r_[b, np.tan(em[0])**2-np.tan(em[1])**2+diff@diff]
    a1 = np.linalg.lstsq(np.vstack((sun[:, :2], 2*diff)), rhs, rcond=None)[0]
    v = np.column_stack((np.stack((a1, a1-diff)), np.ones(2)))
    v /= norm(v)[:, None]
    assert np.max(abs(np.arccos(v[:, 2])-em)) < 2.e-8
    assert np.max(abs(np.arccos((v*sun).sum(1))-angle("phase"))) < 2.e-8
    assert abs(np.rad2deg(np.arccos(v[0]@v[1]))-float(r["A_convergence"])) < 2.e-6
    if rotated:
        t = np.deg2rad(85.)
        c, s = np.cos(t), np.sin(t)
        sun[1, :2] = np.array([[c, -s], [s, c]])@sun[1, :2]
    return sun, v


def coefficients(s, v, law, k=.5):
    D = s[:, 2]+v[:, 2]
    L = -s[:, :2]/s[:, 2, None]
    b = (s[:, :2]+v[:, :2])/D[:, None]
    z = dict(lambert=0., ls=1., power=k, mixture=k/((1.-k)*D+k))[law]
    return L+b*np.broadcast_to(z, (2,))[:, None]


def response(slopes, s, v, law, k=.5):
    den = np.sqrt(1.+np.sum(slopes**2, axis=-1))
    i, e = ((u[2]-slopes@u[:2])/den for u in (s, v))
    assert min(i.min(), e.min()) > 0.
    if law == "lambert":
        return i
    if law == "ls":
        return i/(i+e)
    if law == "power":
        return i/(i+e)**k
    assert law == "mixture"
    return i*(1.-k+k/(i+e))


def grid(sub=3):
    center = (np.arange(N)-N//2)*PITCH
    t = ((np.arange(sub)+.5)/sub-.5)*PITCH
    xy = np.stack(np.meshgrid(center, center), axis=-1)
    shifts = np.stack(np.meshgrid(t, t), axis=-1).reshape(-1, 2)
    return xy[:, :, None, :]+shifts


def hit(q, view, w, center, depth):
    a = view[:2]/view[2]
    x = q
    for _ in range(18):
        t = x-center
        z = -depth*np.exp(-.5*np.sum(t*t, axis=-1)/w**2)
        x = q+z[..., None]*a
    t = x-center
    phi = np.exp(-.5*np.sum(t*t, axis=-1)/w**2)
    assert abs(x-q+(depth*phi)[..., None]*a).max() < 3.e-12
    return x, (depth*phi)[..., None]*t/w**2


def scenes(g):
    assert type(g) is int and 0 <= g < 8
    pit = material.truth(g, "P")
    w, center = pit.shape.w, np.array([pit.shape.cx, pit.shape.cy])
    q = grid()
    noise = np.stack([material._noise(g, "A", j, 96)[28:69, 28:69] for j in range(2)])
    for kind, d in (("F", 0.), ("M", 0.), ("D05", .05), ("D10", .10),
                    ("D20", .20), ("D50", .50)):
        _, v = directions(False)
        hits = [hit(q, o, w, center, d) for o in v]
        rho = [.4*material.texture(g, x[..., 0], x[..., 1]) for x, _ in hits]
        imitation = pit.depth*(q-center)*np.exp(-.5*(norm(q-center)/w)**2)[..., None]/w**2
        for rot in (False, True):
            s, v = directions(rot)
            for law in LAWS:
                factor = 1.
                if kind == "M":
                    factor = response(imitation, s[0], v[0], law)/response(np.zeros(2), s[0], v[0], law)
                clean = np.stack([(rho[j]*factor*response(hits[j][1], s[j], v[j], law)).mean(axis=-1)
                                  for j in range(2)])
                for sd in (0., .002):
                    image = clean+sd*noise
                    assert image.min() > 0.
                    image.flags.writeable = False
                    for bias in (0., .5):
                        args = dict(suns=s, observers=v, width_m=w, center_m=center+[bias, 0.])
                        yield image, args, dict(group=g, world=kind, rotated=int(rot), law=law,
                                                sd=sd, offset_m=bias, actual_m=d)


def strip(rotated):
    s, v = directions(rotated)
    da = v[1, :2]/v[1, 2]-v[0, :2]/v[0, 2]
    a, b, e = responses(s, v)
    # Bounds for the entire response parallelogram. No optimizer needed.
    low = float(a[0]+min(b[0], 0.)+min(e[0], 0.))
    L, W = 1.25, 1.
    bound = np.log(1.5)*(abs(da[0])/L+abs(da[1])/(2*W))
    moment = low*L/2-bound
    floor = max(0., moment)*np.exp(-.5*(L*L+W*W))/7.
    return dict(rotated=int(rotated), delta_e=da[0], delta_n=da[1],
                dc_e_floor=low, nuisance=bound, moment=moment, rms_floor=floor)


def discrete_proof():
    """Rational checks of the material and grid budget. The geometry is a separate hypothesis."""
    from fractions import Fraction as F
    assert F(109, 100)**8 < 2 and sum(F(406, 1000)**k/(1, 1, 2, 6, 24)[k]
                                        for k in range(5)) > F(3, 2)
    b1, b2, b3 = (sum((F(44, 21)*F(100, 109)**j)**k for j in range(24))/96 for k in (1, 2, 3))
    third = b3+3*b1*b2+2*b1**3
    assert b1 < F(".231") and third < F(".644")
    budget = F(".75")*F(5, 8)-F(".47")/16-F(".79")*(F(".406")*F(4, 5)+7*F(".644")/96)
    budget -= F(".04")*7*F(".231")
    assert budget > F(".08")
    r2 = (F(5, 4)+F(3, 16))**2+F(5, 16)**2
    # log(3) = 2 atanh(1/2), positive series.
    assert r2/2 < 2*sum(F(1, 2)**k/k for k in (1, 3, 5))
    s, v = directions(True)
    a, b, e = responses(s, v)
    dc = np.array([a, a+b, a+e, a+b+e])
    diff = v[1, :2]/v[1, 2]-v[0, :2]/v[0, 2]
    assert dc[:, 0].min() > .75 and abs(dc[:, 1]).max() < .47
    assert abs(diff[0]) < .79 and abs(diff[1]) < .04
    # Include square 3x3 averaging on the common translated reference lattice.
    assert b2 < F(".285") and F(".285")+F(".231")**2 < F(".339")
    assert (F(5, 4)+F(11, 48))**2+F(17, 48)**2 < F("1.53")**2
    assert F("1.53")**2/2 < F(4, 3)  # < log(4) via log(2) > 2/3
    assert F(".231")+F("1.53")/4 < F(".62")
    assert F(".62")/2 < F(1, 3)     # < log(1.4)
    assert abs(dc[:, 0]).max() < 2.
    assert 2**2+F(".47")**2 < F("2.06")**2
    assert F(".79")**2+F(".04")**2 < F(".80")**2
    assert F("2.06")/4+7*F(".80")*F(".339") < F("2.42")
    aperture = budget+F(".79")*7*F(".644")/96*F(8, 9)-F(".62")*F("2.42")*F("1.4")/27
    assert aperture > F(".03")
    return dict(grad_bound=float(b1), third_bound=float(third), budget=float(budget),
                discrete_rms_floor=.08*10/(7*3*41), aperture_budget=float(aperture),
                aperture_rms_floor=.03*10/(7*4*41))


def blind():
    # Use the public band midpoints, all directions perpendicular to parallax.
    from illumination_rank import components
    xy = grid(1).reshape(-1, 2)
    s, v = directions(False)
    da = v[1, :2]/v[1, 2]-v[0, :2]/v[0, 2]
    perp = np.array([-da[1], da[0]])/norm(da)
    omega = 2*np.pi/(3.*8.**((np.arange(24)+.5)/24.))
    phase = (xy@perp)[:, None]*omega
    u = .2/24
    grad = ((u*np.cos(phase)@omega)/(1.+u*np.sin(phase).sum(axis=1)))[:, None]*perp
    assert abs(grad@da).max() < 1.e-15
    for rot in (False, True):
        s, v = directions(rot)
        a, b, e = components(xy, grad, 5., (0., 0.), s, v)
        p = xy*np.exp(-.5*(norm(xy)/5.)**2)[:, None]/25.
        for law, k in (("lambert", 0.), ("ls", 1.), ("power", .15), ("mixture", .19)):
            coef = coefficients(s, v, law, k)
            direction = coef[1]-coef[0]
            tangent = p@direction
            yield dict(rotated=int(rot), law=law, k=k, delta_c_e=direction[0],
                       delta_c_n=direction[1], rms=norm(tangent-tangent.mean())/41.,
                       largest_endpoint=max(norm(a), norm(a+b))/41.,
                       ratio=norm(tangent-tangent.mean())/max(norm(a), norm(a+b)),
                       grad_rms=norm(grad.ravel())/41.)
