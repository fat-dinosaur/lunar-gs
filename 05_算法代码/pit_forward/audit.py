"""Only E029 public synthetic development groups 0..3. No inverse evaluation."""
import os
for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
from dataclasses import fields
import json
from pathlib import Path
import sys
from time import perf_counter
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/"04_月球数据"), str(ROOT/"05_算法代码")]
import numpy as np
import pit_forward as pf
from pit_forward import model, geometry as geo
from pit_forward import independent as ic
from pit_forward.independent import check, mmax

OUT = HERE/"audit.json"
LAWS = ("lambert", "ls")
# Fixed public cases, no sample selection.
CASES = (("A", False), ("A", True), ("B", False), ("B", True))
FN = {"A": pf.simulate_a, "B": pf.simulate_b}
WORLDS = ("P", "M", "F")
NOISE = .002


def norm_rms(arr):
    return float(np.sqrt(np.mean(arr*arr)))


def maxima(store, **values):
    for key, val in values.items():
        check(np.isfinite(val), "finite "+key)
        store[key] = max(store.get(key, 0.), float(val))


def angle(a, b):
    return float(np.rad2deg(np.arccos(np.clip(a@b, -1., 1.))))


def geometry():
    table = {}
    q = []
    a1 = None
    for epoch, rotate in CASES:
        pair = FN[epoch](0, "P", rotate=rotate)
        if a1 is None:
            a1 = pair.views[0]
        if epoch == "A" and rotate:
            check(np.array_equal(a1.image, pair.views[0].image), "A1 illumination changed")
        v, w = pair.views
        diff = v.view[:2]/v.view[2]-w.view[:2]/w.view[2]
        q.append(float(np.rad2deg(np.arctan2(diff[1], diff[0]))))
        entry = dict(sun_angle_deg=angle(v.sun, w.sun), view_angle_deg=angle(v.view, w.view),
                     axis_deg=q[-1], crops=[])
        for f in pair.views:
            check(not f.image.flags.writeable and not pair.images.flags.writeable, "mutable")
            check(f.image.dtype == np.float64 and f.image.shape == (96, 96), "native shape")
            u, line, _, ok = f.project(0., 0., 0.)
            check(ok and abs(u-f.sample0-48) < .5 and abs(line-f.line0-48) < .5, "anchor")
            check(not f.local(np.nan, 1., 0.)[-1], "NaN")
            check(not f.local(240., 0., 0.)[-1], "crop margin")
            entry["crops"].append(dict(pid=f.pid, sample0=f.sample0, line0=f.line0,
                                       sun=f.sun.tolist(), view=f.view.tolist()))
        table[epoch+str(int(rotate))] = entry
    check(abs(q[0]-q[1]) < 1.e-11 and abs(q[2]-q[0]+3.120744951) < .001 and
          abs(q[3]-q[2]-42.) < 1.e-10, "azimuth or parallax sign")
    check(abs(table["A0"]["sun_angle_deg"]-2.013961018) < 1.e-6 and
          abs(table["B0"]["sun_angle_deg"]-1.977416794) < 1.e-6, "Sun")
    return table


def interface():
    for args, kw in [((-1, "P"), {}), ((2**32, "F"), {}), ((0, "p"), {}),
                     ((0, "P"), {"noise": -1.}), ((0, "M"), {"law": "unknown"}),
                     ((0, "F"), {"rotate": 1}), ((0, "P"), {"sub": 1})]:
        try:
            pf.simulate_a(*args, **kw)
        except ValueError:
            continue
        raise AssertionError("invalid request accepted")
    first = pf.simulate_a(0, "P")
    lens = first.views[0].camera.f
    first.views[0].camera.f *= 2.
    again = pf.simulate_a(0, "P")
    check(again.views[0].camera.f == lens and np.array_equal(again.images, first.images),
          "cache isolation or repeatability")
    large = pf.simulate_a(0, "P", noise=1.).images
    check(large.min() < 0. and large.max() > 1., "readout clipped")


def scene(group):
    p = pf.truth(group, "P")
    (d, w, cx, cy), lengths, shape, rho = ic.reference(group)
    observed = [p.depth, p.shape.w, p.shape.cx, p.shape.cy]
    np.testing.assert_allclose(observed, [d, w, cx, cy], atol=1.e-14, rtol=0.)
    for world in ("M", "F"):
        flat = pf.truth(group, world)
        check(flat.depth == 0. and flat.shape == p.shape, "flat")
    x, y = np.meshgrid(np.linspace(-32., 32., 129), np.linspace(-32., 32., 129))
    h, zx, zy = pf.profile(x, y, d, p.shape)
    np.testing.assert_allclose([h, zx, zy], shape(x, y), atol=1.e-14, rtol=0.)
    dh = 1.e-4
    for dx, dy, der in ((dh, 0., zx), (0., dh, zy)):
        fd = (shape(x+dx, y+dy)[0]-shape(x-dx, y-dy)[0])/(2.*dh)
        check(mmax(fd-der) < 2.e-10, "gradient")
    check(pf.profile(cx, cy, d, p.shape)[0] == -d, "depth sign")
    waves = model.spectrum(group)
    length = 2*np.pi/np.linalg.norm(waves[:, :2], axis=1)
    check(mmax(length-lengths) < 5.e-14 and length.min() >= 3. and length.max() <= 24.,
          "frequency support")
    check(np.array_equal(np.floor(np.log(length/3.)/np.log(8.)*24.), np.arange(24)),
          "log bins")
    base = rho(x, y)
    check(mmax(base-.4*model.texture(group, x, y)) < 2.e-15, "texture")
    f = geo._frames("A")[0]
    detail = {}
    for law in LAWS:
        ref = f.sun, f.view
        m = model._material(group, "M", x, y, law, ref)
        a = ic.light(zx, zy, *ref, law)
        b = ic.light(zx*0, zy*0, *ref, law)
        same = mmax(base*a-m*b)
        check(same < 2.e-15 and mmax(m-base) > .001, "A1 ground appearance")
        detail[law] = dict(A1_same_xy_max=same, M_min=float(m.min()), M_max=float(m.max()))
    return dict(depth_m=d, w_m=w, cx_m=cx, cy_m=cy, shortest_m=float(length.min()),
                longest_m=float(length.max()), base_sd=float(base.std()), ground=detail)


def stress():
    """Artificial envelope shape outside the four random draws, not a new seed."""
    t = pf.Truth(2.4, pf.Shape(4., 1., -1.))
    top = {}
    for epoch, rotate in CASES:
        for j in range(2):
            theta, _ = geo._angles(epoch, j, rotate)
            h = geo._hit(geo._beam(epoch, j, 3), theta, t)
            maxima(top, residual_m=h.residual, iterations=h.iterations,
                   slope=mmax(np.hypot(h.zx, h.zy)))
    check(top["slope"] <= .6/np.sqrt(np.e)+1.e-14, "slope")
    return top


def inspect(cases, epoch, rotate, group, sub, sun, a1, errors):
    # Flat M and F share the same ray intersections. Both materials are replayed.
    for j, v in enumerate(cases["lambert", "P"].views):
        theta, phi = geo._angles(epoch, j, rotate)
        beam = geo._beam(epoch, j, sub)
        for world in ("P", "F"):
            h = geo._hit(beam, theta, pf.truth(group, world))
            sample = ic.bisect(v, sub, group, world == "P")
            # Dense surface diagnostics for the default subgrid, selected boxes for both.
            if sub == 2:
                err = ic.surface(v, sub, h, sample, sun[j], phi)
                # Upper bound on phase step for any of the base texture waves.
                # Compare equal subpixel offsets in adjacent native pixels.
                longest = max(mmax(np.hypot(np.diff(h.x, axis=k), np.diff(h.y, axis=k)))
                              for k in (0, 1))
                err["adjacent_xy_m"] = longest
                err["base_phase_step_cycles_bound"] = longest/3.
                maxima(errors, **err)
            maxima(errors, iterations=h.iterations, root_m=h.residual)
            for law in LAWS:
                for label in (("P",) if world == "P" else ("M", "F")):
                    value = ic.box_error(cases[law, label], j, group, label, a1, sample)
                    maxima(errors, independent_box=value)


def run():
    costs = {}
    for epoch, f in FN.items():
        start = perf_counter()
        f(0, "P")
        costs[epoch+"_cold_s"] = perf_counter()-start
    table = geometry()
    interface()
    scenes = [scene(group) for group in range(4)]
    solar = {e: ic.raw_sun(e, geo._frames(e), 2) for e in FN}
    errors, box, matched, warm = {}, {}, [], []
    floor = min(geo._beam(e, j, sub).derivative_floor
                for e in FN for j in range(2) for sub in (2, 3))
    for group in range(4):
        a1 = pf.simulate_a(group, "P").views[0]
        for epoch, rotate in CASES:
            fn = FN[epoch]
            imgs = {}
            for sub in (2, 3):
                cases = {}
                for law in LAWS:
                    for world in WORLDS:
                        args = dict(law=law, rotate=rotate, sub=sub)
                        start = perf_counter()
                        pair = fn(group, world, **args)
                        sec = perf_counter()-start
                        if sub == 2:
                            warm.append(sec)
                        cases[law, world] = pair
                        check(set(f.name for f in fields(pair)) ==
                              {"epoch", "shape", "law", "sub", "noise", "views"}, "pair fields")
                        check(pair.shape == pf.truth(group, "P").shape and
                              pair.epoch == epoch, "metadata")
                        if group == 0:
                            noisy = fn(group, world, noise=NOISE, **args)
                            for j in range(2):
                                rand = np.random.default_rng([29, 0, 3+2*int(epoch == "B")+j])
                                raw = rand.standard_normal((96, 96))
                                delta = noisy.views[j].image-pair.views[j].image
                                maxima(errors, paired_noise=mmax(delta-NOISE*raw))
                        if sub == 2:
                            imgs[law, world] = pair.images
                        else:
                            diff = pair.images-imgs[law, world]
                            maxima(box, pixel_max=mmax(diff), image_rms=max(map(norm_rms, diff)))
                inspect(cases, epoch, rotate, group, sub, solar[epoch], a1, errors)
                if epoch == "A" and sub == 2:
                    for law in LAWS:
                        diff = imgs[law, "P"]-imgs[law, "M"]
                        check(mmax(diff[0]) > 1.e-8, "ground match incorrectly became pixel match")
                        matched.append(dict(group=group, law=law, rotate=rotate,
                                            A1_max=mmax(diff[0]), A1_rms=norm_rms(diff[0]),
                                            A2_rms=norm_rms(diff[1])))
    for key, tol in dict(independent_box=1.e-8, paired_noise=1.e-15, forward_px=.002,
                         root_m=3.e-9, bisect_xy_m=1.e-7, shell_xy_m=1.e-7,
                         radial_m=1.e-7, sun_chord=1.e-5, view_chord=.005).items():
        check(errors[key] <= tol, "tolerance "+key+" "+str(errors[key]))
    check(ic.geo.sp.ktotal("ALL") == 0, "leaked SPICE state")
    costs.update(warm_2x2_mean_s=float(np.mean(warm)), warm_2x2_median_s=float(np.median(warm)))
    return dict(schema=1, source="E029 synthetic only", geometry=table, scenes=scenes,
                errors_max=errors, A_PM_sensor=matched, box_2x2_vs_3x3=box,
                derivative_floor=floor, envelope=stress()), costs


def peak():
    if sys.platform != "win32":
        return None
    import ctypes as ct
    from ctypes.wintypes import DWORD, HANDLE
    class Info(ct.Structure):
        _fields_ = [("cb", DWORD), ("faults", DWORD), ("peak", ct.c_size_t),
                    ("rest", ct.c_size_t*7)]
    p = Info()
    p.cb = ct.sizeof(p)
    get = ct.windll.kernel32.GetCurrentProcess
    get.restype = HANDLE
    check(ct.windll.psapi.GetProcessMemoryInfo(HANDLE(get()), ct.byref(p), p.cb), "memory")
    return round(p.peak/2**20, 1)


def verify(x, ref):
    if isinstance(ref, dict):
        check(x.keys() == ref.keys(), "keys")
        for k in x:
            verify(x[k], ref[k])
    elif isinstance(ref, list):
        for a, b in zip(x, ref, strict=True):
            verify(a, b)
    elif type(ref) is float:
        check(abs(x-ref) <= 1.e-8, "numerical replay")
    else:
        check(x == ref, "value")


if __name__ == "__main__":
    check(sys.argv[1:] in (["--check"], ["--record"], ["--trial"]), "mode")
    start = perf_counter()
    result, costs = run()
    print("resources", costs, "wall s", perf_counter()-start, "peak MiB", peak())
    for k in ("errors_max", "derivative_floor", "envelope", "box_2x2_vs_3x3"):
        print(k, result[k])
    if sys.argv[1] == "--record":
        with OUT.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    if sys.argv[1] != "--trial":
        verify(result, json.loads(OUT.read_text(encoding="utf-8")))
        print("verified", OUT.name)
