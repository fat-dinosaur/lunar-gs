"""Small public E010 development controls. No external data, prediction or estimator."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.special import ndtr

from generator import pair, scene

HERE = Path(__file__).resolve().parent
OUT = HERE / "development.json"
SEED = 1701


def check(condition, why):
    if not condition:
        raise AssertionError(why)


def peak(a):
    return float(np.max(np.abs(a)))


def rms(a):
    return float(np.sqrt(np.mean(a*a)))


def exact_flat(n, pitch, angle, psf, half, skew, row):
    """Independent Fourier solution for plane image + first variation of pit depth.

    Each first-variation mode has a Gaussian envelope of width 6 m. Complete
    the square, convolve with the normalized Gaussian, integrate over a pixel.
    No rays or sampled convolution kernels are used here.
    """
    p = np.random.default_rng(SEED).uniform(0., 2*np.pi, 4)
    modes = [(0., 1/7.3, -.045j), (0., 1/16.4, .027),
             (1/8.1, 1/27., .039), (1/5.8, -1/12.7, -.023j)]
    images, grads = [], []
    x = (np.arange(n)-n//2)*pitch
    az = math.radians(angle)
    c, s = math.cos(az), math.sin(az)
    w = 6.
    width = np.hypot(w, psf*pitch)

    def integral(x, k):
        imag = -1j*k*w*w
        hi = (x+pitch/2+imag)/width
        lo = (x-pitch/2+imag)/width
        return np.sqrt(2*np.pi)*w/pitch*np.exp(-.5*(k*w)**2)*(ndtr(hi)-ndtr(lo))

    for i in range(2):
        y = x-row*i*pitch
        azimuth = az+i*(math.pi+math.radians(skew))
        radius = math.tan(math.radians(half))
        a, b = radius*math.cos(azimuth), radius*math.sin(azimuth)
        base = np.full((n, n), .17)
        grad = np.zeros_like(base)
        for (u, v, amplitude), phase in zip(modes, p, strict=True):
            fx, fy = u*c-v*s, u*s+v*c
            k, l = 2*np.pi*fx, 2*np.pi*fy
            amp = amplitude*np.exp(1j*phase)
            mtf = np.sinc(fx*pitch)*np.sinc(fy*pitch)*np.exp(-.5*(psf*pitch)**2*(k*k+l*l))
            base += (amp*mtf*np.exp(1j*(k*x[None, :]+l*y[:, None]))).real
            env = np.outer(integral(y, l), integral(x, k))
            grad += (1j*(k*a+l*b)*amp*env).real
        images.append(base)
        grads.append(grad)
    return np.stack(images), np.stack(grads)


def plane():
    cfg = dict(seed=SEED, angle=37., n=49, spacing=2., kind="pit", half_angle_deg=16.,
               skew_deg=.35, row_bias_px=.75, relief_m=0., psf_px=.55)
    image, grad = exact_flat(49, 2., 37., .55, 16., .35, .75)
    records = []
    for m in (1, 2, 4, 8):
        got = scene(**cfg, samples=m)
        records.append(dict(samples=m, max_image=peak(got["image"]-image),
                            max_derivative_per_m=peak(got["dimage_drelief"]-grad)))
    check(records[0]["max_image"] > 1e-5 and records[-1]["max_image"] < 1.e-12, "plane radiance")
    check(records[0]["max_derivative_per_m"] > 1e-5 and
          records[-1]["max_derivative_per_m"] < 1.e-12, "plane analytic derivative")
    return dict(settings=cfg, error_vs_analytic=records)


def contrast():
    records = []
    for angle in (0., 37.):
        for half in (4., 16., 20.):
            ctrl = dict(angle=angle, half_angle_deg=half)
            flat, pit = pair(**ctrl)
            check(np.array_equal(pit["image"], flat["image"]), "strict null")
            check(np.array_equal(pit["image"][0], pit["image"][1]), "aligned images")
            check(peak(pit["dimage_drelief"]) == 0., "strict null derivative")
            check(pit["height_m"][28, 28] == -2. and peak(flat["height_m"]) == 0., "true pit")
            check(peak(pit["height_m"]-2.*pit["dheight_drelief"]) == 0., "height derivative")
            record = dict(angle=angle, half_angle_deg=half, null_peak=0.,
                          max_hit_residual_m=pit["max_hit_residual_m"])
            differences = {}
            for label in ("weak", "pit"):
                flat, pit = pair(kind=label, **ctrl)
                delta = pit["image"]-flat["image"]
                differences[label] = delta
                record[label] = dict(peak=peak(delta), rms=rms(delta),
                                     derivative_rms_per_m=rms(pit["dimage_drelief"]))
                check(peak(delta) > 1.e-6, "missing texture response")
            check(peak(differences["weak"]-.02*differences["pit"]) <= 2.e-15, "weak scaling")
            records.append(record)
    return records


def disturbances():
    cfgs = dict(offset_only=dict(row_bias_px=.75), skew_only=dict(skew_deg=.1),
                skew_and_offset=dict(skew_deg=.1, row_bias_px=.75),
                direct=dict(light=.3), stop=dict(light=.3, shadow=True))
    out = {}
    for name, cfg in cfgs.items():
        flat, pit = pair(angle=37., **cfg)
        delta = pit["image"]-flat["image"]
        out[name] = dict(settings=cfg, view_peak_depth_response=[peak(d) for d in delta],
                         rms_depth_response=rms(delta),
                         peak_between_views_plane=peak(flat["image"][1]-flat["image"][0]))
    check(out["offset_only"]["rms_depth_response"] == 0. and
          out["offset_only"]["peak_between_views_plane"] > .01, "line time offset")
    check(out["skew_only"]["view_peak_depth_response"][0] == 0. and
          out["skew_only"]["view_peak_depth_response"][1] > 1.e-6, "relative azimuth")
    check(out["direct"]["rms_depth_response"] > 0. and
          out["stop"]["rms_depth_response"] > 0., "light response")
    return out


def convergence():
    out = {}
    for mode, cfg in [("textured", dict(kind="pit")), ("blocked", dict(light=.3, shadow=True))]:
        common = dict(seed=SEED, angle=37., n=49, spacing=2., half_angle_deg=20., **cfg)
        ref = scene(**common, samples=16)
        errors = []
        for m in (1, 2, 4, 8):
            got = scene(**common, samples=m)
            errors.append(dict(samples=m, max_image=peak(got["image"]-ref["image"]),
                               max_derivative_per_m=peak(got["dimage_drelief"]-ref["dimage_drelief"])))
        for field in ("max_image", "max_derivative_per_m"):
            check(errors[2][field] < errors[0][field]*.01, mode+" refinement")
        out[mode] = dict(settings=common, reference_samples=16, errors=errors)
    return out


def sensitivity():
    """Five-point stencil on final radiance only. Keep all other inputs fixed."""
    out = []
    for cfg in [dict(kind="pit"), dict(kind="weak", row_bias_px=.75),
                dict(skew_deg=.1), dict(light=.3), dict(light=.3, shadow=True)]:
        settings = dict(angle=37., **cfg)
        u = .0005
        g = scene(**settings)["dimage_drelief"]
        images = [scene(**settings, relief_m=2.+i*u, derivative=False)["image"] for i in (-2, -1, 1, 2)]
        fd = (images[0]-8*images[1]+8*images[2]-images[3])/(12*u)
        err = peak(fd-g)
        check(err <= 1.e-9 and err <= 2.e-6*peak(g), "nonlinear depth derivative")
        out.append(dict(settings=settings, step_m=u, max_derivative_per_m=peak(g),
                        max_error_per_m=err))
    return out


def occlusion():
    """Separate analytic example of multiple hits, deliberately outside scene()."""
    # s in metres, H(s) = -4 sin(s), q = s + tan(20 deg) H(s) = 0.
    a = math.tan(math.radians(20.))
    lo, hi = 1., math.pi
    for _ in range(65):
        z = (lo+hi)/2
        if z-4*a*math.sin(z) > 0:
            hi = z
        else:
            lo = z
    s = np.array([-lo, 0., lo])
    h = -4*np.sin(s)
    t = .73
    stripes = np.full_like(h, .17+.045*np.sin(2*np.pi*t/7.3))
    varying = stripes+.02*np.sin(s)
    check(peak(s+a*h) < 1.e-14 and h.argmax() == 0, "near hit")
    check(np.ptp(stripes) == 0. and np.ptp(varying) > .01, "occlusion conditions")
    return dict(s_m=s.tolist(), h_m=h.tolist(), nearest_index=int(h.argmax()),
                cross_only=stripes.tolist(), varying=varying.tolist())


def endpoint():
    """Exercise the smallest spacing and largest frame without adding any hidden cases."""
    for angle in (0., 37., 90.):
        cfg = dict(n=65, spacing=1., angle=angle, half_angle_deg=4., row_bias_px=-.5)
        flat, pit = pair(**cfg)
        check(pit["image"].shape == (2, 65, 65) and pit["height_m"].shape == (65, 65), "shape")
        check(np.array_equal(flat["image"], pit["image"]), "offset null")
        expected = np.tan(np.deg2rad(4.))*np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        check(peak(pit["slope"]-np.array([expected, -expected])) < 1.e-15, "camera direction")
        check(np.array_equal(pit["offset_px"], [[0., 0.], [0., -.5]]), "offset sign")
        check(np.isfinite(pit["image"]).all(), "finite")
    for kwargs in (dict(n=50), dict(relief_m=5.), dict(half_angle_deg=45.), dict(shadow=True)):
        try:
            scene(**kwargs)
        except ValueError:
            continue
        raise AssertionError("invalid scene allowed")


def benchmark():
    """Per plane/pit pair on this host, not part of deterministic checks."""
    for size, label, light, shadow, m in [(49, "null", 0., False, 4), (57, "pit", 0., False, 4),
                                           (65, "pit", 0., False, 4), (65, "null", .3, True, 8)]:
        times = []
        for _ in range(5):
            start = time.perf_counter()
            pair(angle=37., n=size, kind=label, samples=m, light=light, shadow=shadow)
            times.append(1000*(time.perf_counter()-start))
        print(f"n={size} kind={label} shadow={shadow} samples={m}: median {np.median(times):.2f} ms/pair")


def compare(a, b):
    if isinstance(a, dict):
        check(a.keys() == b.keys(), "report fields")
        for key in a:
            compare(a[key], b[key])
    elif isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            compare(x, y)
    elif isinstance(a, float):
        check(math.isclose(a, b, abs_tol=3.e-12, rel_tol=2.e-8), f"report mismatch {a} {b}")
    else:
        check(a == b, "report mismatch")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--time", action="store_true")
    args = parser.parse_args()
    source = (HERE/"generator.py").read_bytes().replace(b"\r\n", b"\n")
    endpoint()
    result = dict(generator_sha256_lf=sha256(source).hexdigest(), seed=SEED,
                  plane=plane(), aligned=contrast(), disturbances_at_37deg=disturbances(),
                  convergence=convergence(), nonlinear=sensitivity(), folded=occlusion())
    if args.record:
        OUT.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    else:
        compare(result, json.loads(OUT.read_bytes()))
    print("OK: analytic, stereo, derivative, refinement and multi-hit controls")
    if args.time:
        benchmark()


if __name__ == "__main__":
    main()
