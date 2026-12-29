"""Deterministic synthetic checks and optional JSON field export, R331."""
import argparse
import json
from math import atan, cos, erf, exp, hypot, pi, sin, sqrt
from pathlib import Path

import numpy as np

from ellipsoid import Reject, fit, initialize, project

HERE = Path(__file__).resolve().parent
F, B = 2073.60649, .30156027
I = np.eye(3)
K = np.diag([F, F, 1.])
LEFT = np.array([-B/2, 0., 0.])
RIGHT = -LEFT
P = np.eye(2)*.3
LIMIT = 1-1e-6


def image_cov(j, s):
    return j@s@np.swapaxes(j, -1, -2)


def rel(x, truth):
    return float(np.linalg.norm(x-truth)/np.linalg.norm(truth))


def describe(values):
    mini, median, high, maxi = np.quantile(values, [0., .5, .95, 1.])
    return dict(min=float(mini), median=float(median), p95=float(high), max=float(maxi))


def around_y(r):
    return np.array([[cos(r), 0., sin(r)], [0., 1., 0.], [-sin(r), 0., cos(r)]])


def observe(p, axes, C, R, intr, blur):
    # Independent forward map: project the three tangent displacement columns.
    xy, screen = [], []
    for c, r, k, psf in zip(C, R, intr, blur, strict=True):
        h = k@(r@(p-c))
        uv = h[:2]/h[2]
        w = k@(r@axes)
        ds = (w[:2]-np.outer(uv, w[2]))/h[2]
        xy.append(uv)
        screen.append(ds@ds.T+psf)
    return np.array(xy), np.array(screen)


def recovered(row):
    a = np.asarray(row["rotation"])*np.asarray(row["sigma_m"])
    assert np.min(row["sigma_m"]) > 0 and abs(np.linalg.det(row["rotation"])-1) < 1e-12
    assert rel(a@a.T, np.asarray(row["covariance_m2"])) < 1e-10
    return a


def random_scene():
    rng = np.random.Generator(np.random.PCG64(331))
    C = np.array([LEFT, RIGHT, [0., B, -.25]])
    R = np.array([around_y(t) for t in (-.035, .02, .01)])
    intr = np.array([[[F, 0., 953.], [0., F, 600.], [0., 0., 1.]],
                     [[2020., 4., 911.], [0., 1980., 608.], [0., 0., 1.]],
                     [[1980., -3., 992.], [0., 2100., 617.], [0., 0., 1.]]])
    psf = np.array([[[.25, .02], [.02, .2]], [[.1, -.02], [-.02, .2]], [[.1, .03], [.03, .3]]])
    fields = {k: [] for k in ("max_det", "lateral_prior", "three")}
    stats, failed, clipped, gate_fail = [], [], 0, []
    for i in range(256):
        p = rng.uniform([-.5, -.5, 2.], [.5, .5, 9.])
        r, t = np.linalg.qr(rng.normal(size=(3, 3)))
        r *= np.sign(np.diag(t))
        r[:, -1] *= np.sign(np.linalg.det(r))
        scales = np.exp(rng.uniform(np.log(.003), np.log(.04), size=3))
        axes = r*scales
        truth = axes@axes.T
        xy, screen = observe(p, axes, C, R, intr, psf)
        try:
            pair = initialize(xy[:2], screen[:2], C[:2], R[:2], intr[:2], psf=psf[:2])
            three = initialize(xy, screen, C, R, intr, psf=psf)
            assert (pair.fit.rank, three.fit.rank) == (5, 6)
            s, h = pair.fit.covariance, pair.fit.delta
            ctr = np.sum((truth-s)*h)/np.sum(h*h)
            _, j = project(pair.mean, C, R, intr)
            back = np.linalg.pinv(j[0])
            prior = np.trace(back@(screen[0]-psf[0])@back.T)/2*I
            a = pair.fit.match_prior(prior, rho_limit=LIMIT)
            clipped += abs(a) == LIMIT
            sp = pair.fit.at(a)
            triple = three.fit.covariance
            rows = [pair.parameters(), pair.parameters(a), three.parameters()]
            for entry in rows:
                entry.update(id=i, opacity=.35+.5*(i % 13)/12, gray=.1+.8*(i % 9)/8)
            # Round trip through JSON and project using only centre/axes.
            read = json.loads(json.dumps(rows, allow_nan=False))
            rot = [recovered(entry) for entry in read]
            backerrors = []
            for n, entry, rr in zip((2, 2, 3), read, rot, strict=True):
                _, pred = observe(np.array(entry["mean_m"]), rr, C, R, intr, psf)
                backerrors.append(rel(pred[:n], screen[:n]))
            row = dict(id=i, centre_m=float(np.linalg.norm(pair.mean-p)),
                       pair_reprojection=backerrors[0], prior_reprojection=backerrors[1],
                       triple_reprojection=backerrors[2], line_distance=rel(s+ctr*h, truth),
                       maxdet_error=rel(s, truth), prior_error=rel(sp, truth),
                       triple_error=rel(triple, truth), condition3=three.fit.condition_observed,
                       maxdet_z_ratio=sqrt(s[2, 2]/truth[2, 2]),
                       prior_z_ratio=sqrt(sp[2, 2]/truth[2, 2]))
            try:
                g, _, _ = pair.fit.extra_view(j[2], screen[2], psf=psf[2], budget_px2=0.)
                row["gate_error"] = rel(pair.fit.at(g), truth)
            except Reject as error:
                gate_fail.append([i, str(error)])
            for key, obj in zip(fields, read, strict=True):
                fields[key].append(obj)
            stats.append(row)
        except (Reject, np.linalg.LinAlgError) as error:
            failed.append([i, str(error)])
    metrics = {k: describe([row[k] for row in stats if k in row])
               for k in sorted(set().union(*(row.keys() for row in stats))-{"id"})}
    criterion = ("pair_reprojection", "line_distance", "triple_error")
    missed = [v["id"] for v in stats if max(v[k] for k in criterion) >= 1e-8]
    report = dict(total=256, fitted=len(stats), failures=failed, criterion_misses=missed,
                  prior_at_limit=int(clipped), zero_gate_failures=gate_fail, metrics=metrics)
    payload = dict(cameras_m=C.tolist(), world_to_cam=R.tolist(), K=intr.tolist(),
                   psf_px2=psf.tolist(), synthetic=True, fields=fields)
    return report, payload


def scales():
    result = []
    for z in range(2, 10):
        c = np.array([LEFT, RIGHT, [0., 0., 0.], [0., B, 0.], [0., 0., -1.]])
        _, j = project([0, 0, z], c, I, K)
        sphere = 1e-4*I
        raw = image_cov(j, sphere)+P
        duo = fit(j[:2], raw[:2], psf=P)
        mid = fit(j[:3], raw[:3], psf=P)
        lateral = fit(j[[0, 1, 3]], raw[[0, 1, 3]], psf=P)
        axial = fit(j[[0, 1, 4]], raw[[0, 1, 4]], psf="shared")
        omitted = fit(j[:3], raw[:3], psf=0.)
        h = B/(2*z)
        std = sqrt(duo.covariance[2, 2]/sphere[2, 2])
        assert abs(std-sqrt((1+h*h)/(2*h*h))) < 1e-8
        tilted = raw[:3].copy()
        tilted[2, 0, 0] += .01
        shift = -.01*(z/F/h)**2
        try:
            biased = fit(j[:3], tilted, psf=P)
            assert abs(biased.covariance[2, 2]-sphere[2, 2]-shift) < 1e-12
            state = "positive"
        except Reject as error:
            assert sphere[2, 2]+shift < 0
            state = str(error)
        try:
            fit(j[:3], raw[:3], psf="shared")
        except Reject as error:
            assert "shared PSF" in str(error)
        else:
            raise AssertionError("confounded PSF")
        assert abs(axial.psf_px2[0, 0, 0]-.3) < 1e-10
        assert rel(axial.covariance, sphere) < 1e-8
        result.append(dict(Z_m=z, condition2_visible=duo.condition_observed,
                           condition3_mid=mid.condition_observed,
                           condition3_lateral=lateral.condition_observed,
                           maxdet_z_ratio=std, added_mid_xx_bias_mm2=shift*1e6,
                           noisy_state=state, shared_psf_mid_rejected=True,
                           shared_separation_axial=axial.shared_separation,
                           ignored_psf_xx_mm2=float(1e6*(omitted.covariance[0, 0]-1e-4))))
    return result


def render(c, p, a, marker, cov):
    xy, j = project(p, c, I, K)
    other, k = project(marker, c, I, K)
    f, g = image_cov(j, a), image_cov(k, cov)
    dy, dx = np.mgrid[-8:9, -80:81]
    uv = np.stack([dx, dy], axis=-1)
    def kernel(x, s):
        delta = uv[None]-x[:, None, None]
        return np.exp(-.5*np.einsum("v...i,vij,v...j->v...", delta, np.linalg.inv(s), delta))
    # B precedes A according to centre Z. Both cameras use black background.
    b_alpha = .7*kernel(other, g)
    return b_alpha*.95+(1-b_alpha)*.6*kernel(xy, f)*.3


def opponent():
    z = 5.
    k = B/(2*z)
    s = 4*z/F
    a = k+s/z
    p = np.array([0., 0., z])
    zb = z-s/(2*k)
    direction = np.array([a, 0., 1.])
    marker = LEFT+direction*zb
    c = np.array([LEFT, RIGHT, [0., 0., 0.]])
    _, j = project(p, c, I, K)
    rows, imgs = [], []
    for q in (.1, .9):
        S = np.diag([s*s*(1-q), (s/2)**2, s*s*q/k**2])
        yy = image_cov(j, S)
        assert np.allclose(yy[:2], np.diag([16., 4.]), atol=1e-12, rtol=0)
        imgs.append(render(c, p, S, marker, I*1e-6))
        precision = np.linalg.inv(S)
        h = 1/sqrt(direction@precision@direction)
        za = (direction@precision@(p-LEFT))*h*h
        x = LEFT+direction*za-p
        density = exp(-.5*x@precision@x)
        tau = (10*hypot(*direction)*density*h*sqrt(pi/2)*
               (erf((zb-za)/(sqrt(2)*h))+erf(za/(sqrt(2)*h))))
        # Direct quadrature on the segment ending at B.
        t = np.linspace(0., zb, 20001)
        v = LEFT+t[:, None]*direction-p
        vals = 10*hypot(*direction)*np.exp(-.5*np.sum((v@precision)*v, axis=1))
        area = (vals[0]/2+vals[-1]/2+vals[1:-1].sum())*zb/(len(vals)-1)
        # Exact perspective horizontal tangencies for a one-sigma surface.
        r = s/(z*k)
        edge = [4*(q*r+sgn*sqrt(1-q*(1-q)*r*r))/(1-q*r*r) for sgn in (-1, 1)]
        for du in edge:
            d = np.array([k+du/F, 0., 1.])
            at = LEFT-p+d*(d@precision@(p-LEFT))/(d@precision@d)
            assert abs(at@precision@at-1.) < 1e-12
        rows.append(dict(q=q, covariance_m2=S.tolist(), det_m6=float(np.linalg.det(S)),
                         screen_xx_px2=yy[:, 0, 0].tolist(), tangencies_px=edge,
                         sigma_z_m=sqrt(S[2, 2]), peak_z_m=float(za),
                         transmittance=exp(-tau), quadrature_difference=abs(exp(-tau)-exp(-area))))
    diff = np.max(abs(imgs[0]-imgs[1]), axis=(1, 2))
    assert max(diff[:2]) < 1e-12 and diff[2] > .01
    assert rows[0]["peak_z_m"] > zb > rows[1]["peak_z_m"]
    assert all(r["quadrature_difference"] < 1e-6 for r in rows)
    return dict(marker_z_m=zb, alternatives=rows, max_abs_render_difference=diff.tolist())


def close_tree(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            close_tree(a[key], b[key])
    elif isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            close_tree(x, y)
    elif isinstance(a, float):
        assert np.isclose(a, b, rtol=1e-7, atol=1e-10), (a, b)
    else:
        assert a == b


def main():
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    field_report, data = random_scene()
    report = dict(random=field_report, sensitivity=scales(), opponent=opponent())
    output = HERE/"results.json"
    if args.create:
        with output.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(report, allow_nan=False, indent=2)+"\n")
    close_tree(report, json.loads(output.read_text(encoding="utf-8")))
    if args.export:
        target = HERE.parents[2]/"local"/"R331"/"field.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(data, allow_nan=False)+"\n")
        data = json.loads(target.read_text(encoding="utf-8"))
        for key, rows in data["fields"].items():
            for row in rows:
                recovered(row)
            print(key, len(rows), "reload OK")
    print("fitted", field_report["fitted"], "of", field_report["total"],
          "misses", len(field_report["criterion_misses"]),
          "zero-budget rejects", len(field_report["zero_gate_failures"]))
    print("verified sensitivity rows", len(report["sensitivity"]), "and two opponent scenes")


if __name__ == "__main__":
    main()
