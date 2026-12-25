"""Registered synthetic renderer tests. No scene, training state or terrain files."""
import argparse
import csv
import io
import json
import math
from source import HERE, BASE, src, camera, torch, F
from scalar import compose, slopes, vertical
from row_splat import RowSplat, before_psf, detector, material, row_camera

H, W, Y, X = 17, 65, 8, 32
EPS = [2.**(-i) for i in (4, 8, 12, 16, 20)]
DT = torch.float64


def peak(a):
    return float(a.detach().abs().max())


def fields(dtype=DT):
    yy, xx = torch.meshgrid(torch.arange(H, dtype=dtype), torch.arange(W, dtype=dtype),
                            indexing="ij")
    d = (yy == Y+1).to(dtype)
    return .1+.8*d, d, .5+.27*torch.sin(.6*(xx-X)), xx, yy


def image(renderer, cam, z, g, psf=True):
    if renderer == "Pull":
        return cam(z[None], g[None], camera=psf)[0][0]
    if renderer == "Layers":
        return src.Layers(cam if psf else before_psf(cam))(z, g)
    if renderer == "fixed":
        return RowSplat(cam, src.Layers)(z, g, psf)
    if renderer == "no_y":
        u = src.Layers(row_camera(cam))(z, g)
        return detector(cam, u) if psf else u
    raise ValueError(renderer)


def finite():
    g, impulse, _, _, _ = fields()
    gl = g[:, 0].tolist()
    cam = camera()
    records = []
    err = dict(analytic_fd=0., analytic_ad=0., exact_change=0.)
    for Z, name, d in [(0., "bright", impulse), (.5, "bright", impulse),
                       (.5, "opposed", 1.4*impulse-.4), (.5, "common", torch.ones_like(g))]:
        dl = d[:, 0].tolist()
        t = torch.tensor(0., dtype=DT, requires_grad=True)
        mid = image("Layers", cam, Z+t*d, g, False)
        steps = [(eps, image("Layers", cam, Z-eps*d, g, False),
                  image("Layers", cam, Z+eps*d, g, False)) for eps in EPS]
        for frame, angle in enumerate((-20., 20.)):
            for x in (X, X+4):
                v = mid[frame, Y, x]
                ad = float(torch.autograd.grad(v, t, retain_graph=True)[0])
                base = float(v.detach())
                ref = slopes(x, Y, W, gl, dl, Z, angle)
                err["analytic_ad"] = max(err["analytic_ad"], abs(ad-ref["autograd"]))
                for eps, m, p in steps:
                    left = (base-float(m[frame, Y, x]))/eps
                    right = (float(p[frame, Y, x])-base)/eps
                    records.append(dict(Z=Z, direction=name, angle=angle, x=x, eps=eps,
                                        fd_left=left, fd_right=right, fd_central=(left+right)/2,
                                        ad=ad, **ref))
                    if eps == EPS[-1]:
                        err["analytic_fd"] = max(err["analytic_fd"], abs(left-ref["left"]),
                                                 abs(right-ref["right"]))
                    if eps == EPS[0]:
                        for sign, observed in ((1, p), (-1, m)):
                            h = [Z+sign*eps*a for a in dl]
                            z = compose(x, Y, W, gl, h, angle)["normal"]
                            err["exact_change"] = max(err["exact_change"],
                                                     abs(float(observed[frame, Y, x])-z))
    return records, err


def minimal():
    # Two sources, one per row, only one detector column. Pull needs >=2 columns.
    cam = camera(2, 1, angle=0.)
    g = torch.tensor([[0.], [1.]], dtype=DT)
    records = []
    for name, heights in [("equal", [0., 0.]), ("bright_up", [0., .25]),
                          ("bright_down", [0., -.25]), ("move_both", [.25, .25]),
                          ("separate", [-.5, .5]), ("swap", [.5, -.5])]:
        z = torch.tensor(heights, dtype=DT)[:, None]
        info = compose(0, 0, 1, [0., 1.], heights, 0.)
        reverse = compose(0, 0, 1, [0., 1.], heights, 0., reverse=True)
        pred = {k: float(image(k, cam, z, g, False)[1, 0, 0])
                for k in ("Layers", "no_y", "fixed")}
        records.append(dict(case=name, z0=heights[0], z1=heights[1], **info,
                            reversed=reverse["normal"], **pred))
    return records


def isolate():
    g, d, _, _, _ = fields()
    records = []
    for angle in (-20., 0., 20.):
        cam = camera(angle=abs(angle))
        view = int(angle >= 0.)
        for gray, name in ((g, "bright"), (g*0+.6, "constant")):
            for x in (X, X+4):
                ref = []
                for t in (0., .25):
                    z = t*d
                    h = z[:, 0].tolist()
                    c = gray[:, 0].tolist()
                    a = compose(x, Y, W, c, h, angle)
                    a["reversed"] = compose(x, Y, W, c, h, angle, reverse=True)["normal"]
                    for k in ("Layers", "no_y", "Pull", "fixed"):
                        a[k] = float(image(k, cam, z, gray, False)[view, Y, x])
                        a[k+"_psf"] = float(image(k, cam, z, gray, True)[view, Y, x])
                    ref.append(a)
                records.append(dict(texture=name, angle=angle, x=x,
                                    **{k: ref[1][k]-ref[0][k] for k in ref[0]}))
    return records


def jumps():
    # Center source at u=cx-0.5. Moving right in height drops its rightmost tap at x=cx+2.
    cam = camera()
    g, d, _, _, _ = fields()
    zstar = .5/math.sin(math.radians(20.))
    records = []
    for eps in EPS+[2.**-24, 2.**-28, 2.**-32]:
        data = {}
        for k in ("Layers", "Pull", "fixed"):
            def get(t):
                a = image(k, cam, zstar+t*d, g, False)
                return float(a[1, Y, X+2])
            diff = get(eps)-get(-eps)
            data[k+"_jump"] = diff
            data[k+"_central"] = diff/(2*eps)
        records.append(dict(z=zstar, eps=eps, **data))
    return records


def controls():
    results = []
    for dtype in (DT, torch.float32):
        cam = camera(dtype=dtype)
        g, d, gx, x, y = fields(dtype)
        # Crop the fixed observation domain, and also report full-frame response.
        mask = cam.inside.expand(2, H, W)
        for texture, gray, field, base in [
                ("vertical", g, d, 0.), ("vertical_knot", g, d, .5),
                ("vertical_2d_height", g, torch.sin(.8*x+.6*y), 0.),
                ("flat_color", g*0+.6, d, 0.), ("horizontal", gx, d*0+1, 0.)]:
            for k in ("Layers", "Pull", "fixed"):
                t = torch.tensor(0., dtype=dtype, requires_grad=True)
                before = image(k, cam, base+field*t, gray)
                after = image(k, cam, base+.25*field, gray)
                ad = torch.autograd.grad(before[1, Y, X], t)[0]
                diff = (after-before).detach()
                a = image(k, cam, base+field*.25, gray, False)
                b = image(k, cam, base+field*0, gray, False)
                report = dict(dtype=str(dtype).split(".")[-1], texture=texture, renderer=k,
                              interior_max=peak(diff[mask]), full_max=peak(diff),
                              rms=float(diff[mask].square().mean().sqrt()),
                              center_ad=float(ad), center_change=float(diff[1, Y, X]),
                              psf_identity_error=peak(detector(cam, a-b)-diff))
                if k == "fixed":
                    report["diff_from_pull_flat"] = peak((before-image("Pull", cam, field*0+base, gray))[mask])
                results.append(report)
    return results


def csv_bytes(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def run():
    diffs, summary = finite()
    two, mix, jumps_table, tests = minimal(), isolate(), jumps(), controls()
    summary.update(source_commit=BASE, torch=str(torch.__version__),
                   threads=[torch.get_num_threads(), torch.get_num_interop_threads()],
                   minimal_error=max(abs(row["normal"]-row["Layers"]) for row in two),
                   normalized_error=max(abs(row["normal"]-row["Layers"]) for row in mix))
    for k in ("Layers", "Pull", "fixed"):
        subset = [r for r in tests if r["dtype"] == "float64" and r["renderer"] == k]
        summary[k] = dict(zeros_interior=max(r["interior_max"] for r in subset if r["texture"] != "horizontal"),
                          horizontal=next(r["interior_max"] for r in subset if r["texture"] == "horizontal"),
                          psf_error=max(r["psf_identity_error"] for r in subset))
    summary["checks"] = dict(
        finite_difference=summary["analytic_fd"] <= 2e-6,
        algebra=max(summary[k] for k in ("analytic_ad", "exact_change", "minimal_error",
                                         "normalized_error")) <= 1e-10,
        null_preserved=all(summary[k]["zeros_interior"] <= 1e-10 for k in ("Pull", "fixed")),
        positive=all(summary[k]["horizontal"] > 1e-5 for k in ("Layers", "Pull", "fixed")))
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return {"summary.json": (json.dumps(summary, sort_keys=True, indent=2, allow_nan=False)+"\n").encode(),
            "finite.csv": csv_bytes(diffs), "minimal.csv": csv_bytes(two),
            "isolation.csv": csv_bytes(mix), "support.csv": csv_bytes(jumps_table),
            "controls.csv": csv_bytes(tests)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    for name, content in run().items():
        if args.write:
            (HERE/name).write_bytes(content)
        if content != (HERE/name).read_bytes():
            raise ValueError("output mismatch "+name)
