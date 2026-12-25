"""Registered S1 development tests with no data access outside the two E012 modules."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import torch
import numpy as np
import oracle
import surface

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"ordered_splats"))
import ordered

PLAN = json.loads((HERE/"plan.json").read_bytes())
GEOM = PLAN["geometry"]
EDGES = np.arange(-4.5, 5.)
F64 = torch.float64


def peak(x):
    return float(np.max(abs(x)))


def rmse(x):
    return float(np.sqrt(np.mean(x*x)))


def error_stats(pred, target):
    diff = pred-target
    return dict(max_abs=peak(diff), rms=rmse(diff), relative_l2=rmse(diff)/rmse(target))


def jvp(fn, x, direction):
    val, rate = torch.autograd.functional.jvp(fn, x, direction, strict=True)
    return val.numpy(), rate.numpy()


def finite_error(fn, x, direction, rate):
    step = 1.e-5
    with torch.no_grad():
        diff = (fn(x+step*direction)-fn(x-step*direction)).numpy()/(2*step)
    return peak(diff-rate)


def sample(pitch, camera):
    s, angle, offset = camera
    a = np.linspace(-10., 10., 1+round(20/pitch))
    x, y = np.meshgrid(a, a)
    h, c, g = [torch.from_numpy(oracle.field(PLAN[k], x, y)) for k in ("h", "c", "g")]
    u = torch.linspace(-8., 8., 1+round(16/pitch), dtype=F64)
    mapping = surface.transect(u, azimuth_deg=angle, offset=offset, pitch=pitch, shape=x.shape)
    return mapping, h, c, g


def controls():
    details = []
    for camera in GEOM["views"]:
        s, angle, offset = camera
        fields = oracle.transect_fields(PLAN, angle, offset)
        image, gradient, ref = oracle.reference(fields, s, EDGES)
        tests = []
        for pitch in GEOM["pitches"]:
            m, h, c, g = sample(pitch, camera)
            edges = torch.from_numpy(EDGES)

            def forward(z):
                return surface.render(m, z, c, edges, s=s)

            value, rate = jvp(forward, h, g)
            err = finite_error(forward, h, g, rate)
            approx = oracle.bounds(PLAN, m, s, m.sample(h).numpy(), m.sample(g).numpy())
            flux = weak_flux(m.u.numpy(), m.sample(h).numpy(), m.sample(c).numpy(), m.sample(g).numpy(),
                             s, EDGES)
            tests.append(dict(pitch=pitch, flux_error=peak(flux-rate), image=value.tolist(), derivative=rate.tolist(),
                              image_error=error_stats(value, image), derivative_error=error_stats(rate, gradient),
                              sign_errors=int(np.sum(rate*gradient < 0)), ad_fd_max=err, **approx))
        details.append(dict(camera=camera, reference=image.tolist(), reference_dI=gradient.tolist(),
                            tests=tests, **ref))
    summary = []
    for i, pitch in enumerate(GEOM["pitches"]):
        zs = [z["tests"][i] for z in details]
        row = dict(pitch=pitch, sign_errors=sum(z["sign_errors"] for z in zs))
        for name, truthkey in (("image", "reference"), ("derivative", "reference_dI")):
            target = np.array([x[truthkey] for x in details])
            estimate = np.array([x[name] for x in zs])
            row[name] = error_stats(estimate, target)
            row[name]["bound_max"] = max(z[name+"_bound"] for z in zs)
        summary.append(row)
    for name in ("image", "derivative"):
        summary[-1][name]["order_last3"] = .5*math.log2(summary[-3][name]["max_abs"]/summary[-1][name]["max_abs"])
    return dict(summary=summary, details=details)


def adaptive_test():
    """Continuity at integer detector boundary, constant depth and D' = 0."""
    u = torch.arange(-6., 7., dtype=F64)
    edges = torch.arange(-4., 5., dtype=F64)
    c, g = .5+.1*u.sin(), .7+.1*u.cos()
    rows = []
    for s in (0., .75):
        for h in ((torch.zeros_like(u), s*u) if s != 0. else (torch.zeros_like(u),)):
            def forward(height):
                return surface.projected_line(u, height, c, edges, s=s)
            _, rate = jvp(forward, h, g)
            errors = []
            for eps in (1.e-5, 1.e-6, 1.e-7):
                diff = (forward(h+eps*g)-forward(h-eps*g)).numpy()/(2*eps)
                errors.append(peak(diff-rate))
            rows.append(dict(s=s, h_slope=float(h[1]-h[0]), ad_fd=errors))
    return rows


def old_rows():
    rows = []
    for textured in (False, True):
        for s in (.75, -.75, .35, -.35):
            def center(name, x, derivative=False):
                if name == "h":
                    if derivative:
                        return .162*np.cos(.9*x+.2)+.008
                    return .185+.18*np.sin(.9*x+.2)+.008*x
                if name == "c":
                    if derivative:
                        return float(textured)*.112*np.cos(1.4*x+.3)
                    return .55+float(textured)*.08*np.sin(1.4*x+.3)
                if derivative:
                    return .0375*np.cos(.5*x)
                return .5+.075*np.sin(.5*x)
            image, gradient, ref = oracle.reference(center, s, EDGES)
            d = ordered.scene(s=s)
            x = d["means3D"][:, 0].detach()
            b = d["speed"]
            h = .37*b+.18*torch.sin(.9*x+.2)+.008*x
            g = b*(1.+.15*torch.sin(.5*x))
            c = .2+.7*b + float(textured)*.08*torch.sin(1.4*x+.3)
            d["colors"] = c[:, None].repeat(1, 3)

            def previous(z):
                moved = dict(d, means3D=torch.stack((x, b-.5, z), dim=1))
                vals = [ordered.render(moved, (col, 32)) for col in range(28, 37)]
                return vals

            def prior(z):
                return torch.stack([o["C"][0] for o in previous(z)])

            def current(z):
                return surface.projected_line(x[:41], z.view(2, 41).mean(0),
                                              c.view(2, 41).mean(0), torch.from_numpy(EDGES), s=s)
            # Back-propagate on individual old pixel colours to avoid a second-order
            # cumprod operation at empty pixels in older PyTorch versions.
            z = h.detach().requires_grad_()
            base = previous(z)
            a = np.array([float(o["C"][0].detach()) for o in base])
            ga = np.array([float((torch.autograd.grad(o["C"][0], z, retain_graph=True)[0]*g).sum()) for o in base])
            with torch.no_grad():
                p, q = (previous(h+eps*g) for eps in (1.e-5, -1.e-5))
                changed = [i for i in range(9) if any(not torch.equal(r[i][key], base[i][key])
                           for r in (p, q) for key in ("ids", "gate", "capped", "active", "present", "allowed"))]
            m, gm = jvp(current, h, g)
            rows.append(dict(s=s, textured=textured, reference=image.tolist(), reference_dI=gradient.tolist(),
                             ordered=a.tolist(), ordered_dI=ga.tolist(), corrected=m.tolist(), corrected_dI=gm.tolist(),
                             events=changed, prior_fd_error=finite_error(prior, h, g, ga),
                             corrected_fd_error=finite_error(current, h, g, gm), **ref))
    stats = {}
    for flag, name in ((False, "plain"), (True, "textured")):
        subset = [row for row in rows if row["textured"] == flag]
        gt, old, new = [np.array([r[k] for r in subset]) for k in ("reference_dI", "ordered_dI", "corrected_dI")]
        stats[name] = dict(truth_peak=peak(gt), prior_rmse=rmse(old-gt), corrected_rmse=rmse(new-gt),
                           prior_sign_errors=int(np.sum(old*gt < 0.)), corrected_sign_errors=int(np.sum(new*gt < 0.)),
                           worse=int(np.sum(abs(new-gt) > abs(old-gt))), corrected_peak=peak(new),
                           prior_peak=peak(old))
    return dict(summary=stats, details=rows)


def alias():
    # Two materials agree exactly at all integer knots, including all 2D grid nodes.
    u = torch.arange(-8., 9., dtype=F64)
    z = torch.zeros_like(u)
    c = torch.full_like(u, .5)
    g = torch.ones_like(u)
    aperture = np.array([-.4, .4])
    s = .75

    def fitted(height):
        return surface.projected_line(u, height, c, torch.from_numpy(aperture), s=s)

    val, grad = jvp(fitted, z, g)
    witnesses = []
    for sign in (1., -1.):
        def analytic(k, x, derivative=False):
            if k == "c":
                if derivative:
                    return sign*.1*np.pi*np.cos(np.pi*x)
                return .5+sign*.1*np.sin(np.pi*x)
            return np.full_like(x, float(k == "g" and not derivative))
        image, derivative, ref = oracle.reference(analytic, s, aperture)
        witnesses.append(dict(sign=sign, value=float(image[0]), rate=float(derivative[0]), **ref))
    # At image centre h=-.6*sin(pi*u) and h=0 have the same integer samples.
    # The folded one has three intersections. The tallest hit comes first.
    a, b = .4, .5
    for _ in range(55):
        root = .5*(a+b)
        if root-.45*math.sin(math.pi*root) > 0.:
            b = root
        else:
            a = root
    rejected = False
    try:
        fitted(-1.7*u)
    except ValueError as exc:
        rejected = str(exc) == "folded or unsorted sheet"
    return dict(aliased_image=float(val[0]), aliased_rate=float(grad[0]), materials=witnesses,
                minimax_lower=abs(witnesses[0]["rate"]-witnesses[1]["rate"])*.5,
                visible_fold_rejected=rejected, hidden_fold_Pprime_center=1.-.45*math.pi,
                hidden_fold_hits=[-root, 0., root], hidden_near_height=root/s)


def weak_flux(u, h, c, g, s, edges):
    """Independently integrate -c' P_z g on each clipped, linear graph edge."""
    f = 30.*(1.+s*s)
    p = f*(u+s*h)/(f+s*u-h)
    u0, u1 = u[:-1], u[1:]
    du = u1-u0
    # Invert the individual linear graph pieces by the equation u+s*h=q*(f+s*u-h)/f.
    dh = np.diff(h)/du
    base = h[:-1]-dh*u0
    cuts = edges[:, None]
    clipped = np.maximum(p[:-1], np.minimum(cuts, p[1:]))
    world = (clipped*(f-base)-f*s*base)/(f*(1.+s*dh)-clipped*(s-dh))
    length = np.diff(world, axis=0)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    out = np.zeros(len(edges)-1)
    for t, wt in zip(nodes, weights, strict=True):
        x = world[:-1]+.5*(1+t)*length
        height = dh*x+base
        direction = g[:-1]+np.diff(g)*(x-u0)/du
        pz = f*(s*f+(1+s*s)*x)/(f+s*x-height)**2
        out -= .5*wt*((np.diff(c)/du)*pz*direction*length).sum(axis=1)
    return out/np.diff(edges)


def transverse():
    records = []
    edges = torch.from_numpy(EDGES)
    for camera in GEOM["views"]:
        s, angle, offset = camera
        theta = math.radians(angle)
        for pitch in GEOM["pitches"]:
            m, h, _, g = sample(pitch, camera)
            a = torch.linspace(-10., 10., h.shape[0], dtype=F64)
            t = math.cos(theta)*a[:, None]-math.sin(theta)*a[None, :]
            c = .45+.2*torch.sin(1.5*t+.4)
            def forward(z):
                return surface.render(m, z, c, edges, s=s)
            image, grad = jvp(forward, h, g)
            fd = finite_error(forward, h, g, grad)
            c = torch.full_like(c, .4)
            uniform, zero = jvp(forward, h, g)
            records.append(dict(camera=camera, pitch=pitch,
                                image_peak_error=peak(image-(.45+.2*np.sin(1.5*offset+.4))),
                                spurious_rate=peak(grad), rates=grad.tolist(), fd_error=fd,
                                uniform_max_error=max(peak(uniform-.4), peak(zero))))
    return records


def decisions(z):
    fail = []
    def test(ok, what):
        if not ok:
            fail.append(what)

    shift = z["smooth"]["summary"][-1]
    for k in ("derivative", "image"):
        test(shift[k]["order_last3"] >= 1.7, k+" convergence")
    test(shift["derivative"]["relative_l2"] < .05, "nonconstant derivative")
    references = z["smooth"]["details"]+z["comparison"]["details"]+z["alias"]["materials"]
    for ref in references:
        test(ref["integration_discrepancy"] < 1.e-9 and ref["reference_fd_error"] < 1.e-7, "oracle")
    for rec in z["smooth"]["details"]:
        for point in rec["tests"]:
            test(point["moment_error"] < 1.e-12, "moment reproduction")
            test(point["ad_fd_max"] < 1.e-7 and point["flux_error"] < 1.e-9, "AD vs physical flux")
            for key in ("image", "derivative"):
                test(point[key+"_error"]["max_abs"] <= point[key+"_bound"]+1.e-9,
                     "smooth estimate "+key)
    cmp = z["comparison"]["summary"]
    test(cmp["plain"]["corrected_peak"] <= 1.e-10, "flat null")
    test(cmp["textured"]["corrected_rmse"] < cmp["textured"]["prior_rmse"], "paired improvement")
    for rec in z["comparison"]["details"]:
        test(not rec["events"] and max(rec["prior_fd_error"], rec["corrected_fd_error"]) <= 1.e-7,
             "paired finite differences")
    for rec in z["cross_texture"]:
        test(rec["fd_error"] <= 1.e-7 and rec["uniform_max_error"] <= 1.e-10, "constant or AD")
    test(all(max(r["ad_fd"]) < 1.e-7 for r in z["knot_tests"]), "edge at knot")
    test(z["alias"]["visible_fold_rejected"] and z["alias"]["minimax_lower"] > .05, "fold or alias")
    return dict(core_failures=fail,
                exact_null_for_oblique_transverse_texture=all(
                    rec["spurious_rate"] <= 1.e-10 for rec in z["cross_texture"]))


def runtime():
    """Separate timing, material and geometry evaluated every call. CPU only."""
    for pitch in GEOM["pitches"]:
        ss = GEOM["views"][1]
        m, h, c, _ = sample(pitch, ss)
        edges = torch.from_numpy(EDGES)
        def run():
            x = h.detach().requires_grad_()
            y = c.detach().requires_grad_()
            before = time.perf_counter_ns()
            image = surface.render(m, x, y, edges, s=ss[0])
            mid = time.perf_counter_ns()
            torch.autograd.grad(image.sum(), (x, y))
            after = time.perf_counter_ns()
            return [(mid-before)*1.e-6, (after-mid)*1.e-6]
        run()
        times = np.array([run() for _ in range(11)])
        print(f"pitch {pitch}, knots {len(m.u)}, median ms forward/backward", np.median(times, axis=0))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--record", action="store_true")
    p.add_argument("--time", action="store_true")
    args = p.parse_args()
    deps = ["plan.json", "stress_plan.json", "surface.py", "oracle.py", "checks.py",
            "../ordered_splats/ordered.py"]
    result = dict(torch=str(torch.__version__), numpy=np.__version__, threads=torch.get_num_threads(),
                  hashes={k: sha256((HERE/k).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for k in deps},
                  smooth=controls(), comparison=old_rows(), alias=alias(),
                  knot_tests=adaptive_test(), cross_texture=transverse())
    result["decision"] = decisions(result)
    out = HERE/"development.json"
    if args.record:
        out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    elif result != json.loads(out.read_bytes()):
        raise RuntimeError("different result or numerical environment")
    print(result["decision"])
    if result["decision"]["core_failures"]:
        raise RuntimeError("predeclared failure")
    if args.time:
        runtime()


if __name__ == "__main__":
    main()
