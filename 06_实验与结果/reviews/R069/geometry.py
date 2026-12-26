"""R069. A purely analytic moving detector, in-memory strips and independent disk integrals."""
import ast
from math import asin, cos, pi, radians, sqrt
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import aperture_pair as new
import eimmart_pair as old
from reiner_orbit import runtime as orbit
from eimmart_blind import nominal as legacy
import observables as image
import sensor

ROOT = Path(__file__).resolve().parents[3]
R = 1_737_400.
PERIOD = 4248361985/10**13
PIDS = ("M1098408548RC", "M1098422839RC")


def need(cond, why):
    if not np.all(cond):
        raise AssertionError(why)


def grid_classes():
    # Load exactly the two pinned classes, omitting the E007 camera import.
    raw = (ROOT/"05_算法代码/wide_stereo/geometry.py").read_bytes()
    tree = ast.parse(raw)
    tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in ("Grid", "Lines")]
    ns = dict(orbit=orbit, np=np)
    exec(compile(tree, "geometry.py", "exec"), ns)
    return ns["Grid"], ns["Lines"]


class Artificial:
    """A linear 1.4 m/line pass. SCLK origin and poses are invented."""
    def __init__(self, point, axes, sign):
        self.center = point+50000*axes[:, 2]
        self.axis = axes[:, 1]*sign*1.4
        self.rotation = axes[:, [1, 0, 2]]*[1., -1., -1.]

    def namfrm(self, name):
        need(name == "LRO_LROCNACR", "head")
        return -85610

    def gdpool(self, key, start, n):
        v = dict(FOCAL_LENGTH=701.57, BORESIGHT_SAMPLE=2496., OD_K=1.83e-5,
                 TRANSY=[0., -.007, 0.], TRANSX=[0., 0., 0.], PIXEL_SAMPLES=5064,
                 BORESIGHT_LINE=0, PIXEL_PITCH=.007, MULTIPLI_LINE_ERROR=.0045,
                 ADDITIVE_LINE_ERROR=0., CONSTANT_TIME_OFFSET=0., ADDITIONAL_PREROLL=1024.)
        out = np.atleast_1d(v[key.removeprefix("INS-85610_")])
        need(start == 0 and len(out) == n, "calibration query")
        return out

    def scs2e(self, spacecraft, count):
        need(spacecraft == -85 and count == "fake", "preroll")
        return 0.

    def spkpos(self, spacecraft, et, frame, correction, center):
        need((spacecraft, frame, correction, center) == ("-85", "MOON_ME_DE421", "NONE", "MOON"),
             "wrong frame or aberration")
        return (self.center+(et/PERIOD-1024.5-20000)*self.axis)/1000, 0.

    def pxform(self, camera, frame, et):
        return self.rotation


def camera():
    Grid, Lines = grid_classes()
    lon, lat = 48.3, 24.5
    grid = Grid(lon, lat)
    max_time, max_world, max_uv = 0., 0., 0.
    need(np.linalg.det(grid.axes) < 0, "ESU handedness")
    for sign, pid in zip((1, -1), PIDS):
        meta = dict(FRAME_ID="RIGHT", PRODUCT_VERSION_ID="v1.9", CROSSTRACK_SUMMING="1",
                    LINE_SAMPLES="5064", LINES="52224", LINE_EXPOSURE_DURATION="0.422933 <ms>")
        meta["LRO:SPACECRAFT_CLOCK_PREROLL_COUNT"] = "fake"
        cam = orbit.model(Artificial(grid.point, grid.axes, sign), {pid: meta}).NAC(pid)
        need(cam.span == (24, 5024) and cam.inside(23.5, 0) and not cam.inside(5023.5, 0), "edges")
        for line in (-.5, 0, .5, 20000., 52223., 52223.5):
            max_time = max(max_time, abs(cam.et(line)-(line+1024.5)*PERIOD))
        view = Lines(grid, cam, half=245)
        for e, s, h in ((0., 0., 0.), (-21., 62.5, 19.), (83.75, -40., -35.)):
            a = radians(lon)+e/(R*cos(radians(lat)))
            b = radians(lat)-s/R
            xyz = (R+h)*np.array([np.cos(b)*np.cos(a), np.cos(b)*np.sin(a), np.sin(b)])
            ray = grid.radial(e, s)
            max_world = max(max_world, float(np.linalg.norm((R+h)*grid.axes@ray-xyz)))
            loc = grid.axes.T@(xyz-grid.point)
            # Inverse the distortion by fixed point iteration, independent of the root formula.
            yu = -701.57*loc[0]/(50000-loc[2])
            yd = yu
            for _ in range(10):
                yd = yu*(1+1.83e-5*yd**2)
            expected = (2495.-yd/.007, 20000.+sign*loc[1]/1.4)
            for got in (cam.project(xyz), view.project(ray, h)):
                max_uv = max(max_uv, float(np.max(abs(np.array(got)-expected))))
    need(max_time < 1e-12 and max_world < 1e-6 and max_uv < 1e-6, "analytic camera mismatch")
    return dict(period_us=PERIOD*1e6, first_center_after_preroll_ms=1024.5*PERIOD*1e3,
                max_et_error_s=max_time, max_world_error_m=max_world, max_pixel_error=max_uv,
                xml_substitution_last_line_shift_px=(1024.5+52223)*(.42293333333333333/.422933-1),
                skip_multiplier_last_line_shift_px=(1024.5+52223)*(1-1/1.0045))


class Pixels:
    shape = (52224, 5064)

    def __getitem__(self, rows):
        need(rows.stop-rows.start == 400, "strip height")
        return (np.arange(400)[:, None]*17+np.arange(5064)[None, :]).astype("<i2")


def strips():
    need(sensor.PIDS == new.PIDS == old.PIDS == PIDS and new.Strip is old.Strip, "pair")
    native = {pid: dict(inside=True, sample=2500.25, line=line)
              for pid, line in zip(PIDS, (200.5, 52023.5))}
    cams = {pid: NS(span=(24, 5024)) for pid in PIDS}
    rt = NS(R=R, PIDS=PIDS, FRAME="MOON_ME_DE421", project=lambda *args: native)
    x = sensor.native(cams, NS(rt=rt, Strip=new.Strip), dict(lon_E=1., lat_N=2.), [Pixels(), Pixels()])
    need(tuple(s.top for s in x) == (0, 51824), "rounding")
    need(sensor.HEIGHT*(sensor.WIDTH*2)+sensor.WIDTH == 528929736, "image byte count")
    scale = 3.05185094759972e-5
    for s in x:
        need(s.data.shape == (400, 5064) and s.data.dtype == np.float32 and s.left == 0, "layout")
        need(np.isfinite(s.data).sum() == 400*5000, "science count")
        for i in (0, 399):
            for j in (24, 5023):
                need(s.data[i, j] == np.float32((i*17+j)*scale), "strip corner")
    dn = np.zeros((1, 5064), "<i2")
    dn[0, 24:28] = [-32768, -32753, -32752, 32767]
    z = sensor.to_if(dn)
    need(np.isnan(z[0, :26]).all() and np.isfinite(z[0, 26:5024]).all()
         and np.isnan(z[0, 5024:]).all(), "DN")
    views = [NS(grid=NS(radial=lambda *a: None),
                project=lambda *a, start=s.top: (2500.25, start+199.25)) for s in x]
    old_core, new_core = [m.solver.Solver(rt, NS(check=lambda cams: None)).core for m in (old, new)]
    for bias in (-2.25, 1.75):
        args = (views, x, 0., bias)
        before = old_core.cropped(*args)
        normal = new_core.cropped(*args)
        wide = new_core.volume.__globals__["cropped"](*args)
        for j, (a, b, d) in enumerate(zip(before, normal, wide)):
            need(a.data.shape == b.data.shape == (329, 385) and d.data.shape == (400, 385), "crop")
            off = a.top-d.top
            need(d.left == b.left == a.left == 2308 and a.top == b.top and off >= 0, "origin")
            need(np.array_equal(a.data, b.data) and np.array_equal(a.data, d.data[off:off+329]), "overlap")
            need(d.data[0, 0] == x[j].data[0, d.left] and d.data[-1, -1] == x[j].data[-1, 2692], "ends")
            sampled = d.sample((np.array([2500.25]), np.array([x[j].top+199.25])), bias*j)
            need(abs(sampled[0]-((199.25+bias*j)*17+2500.25)*scale) < 1e-7, "line bias")
    return dict(image_bytes=528929736, shape=list(x[0].data.shape), science_per_strip=400*5000,
                old_shape=list(a.data.shape), new_shape=list(d.data.shape), boundary_tops=[s.top for s in x],
                exact_last_science_sample_finite=bool(np.isfinite(x[0].sample(
                    (np.array([5023.]), np.array([100.])))[0])))


def folded(u):
    # Uniform disk mean of |u+X| where X is one Cartesian coordinate, radius 2.5 m.
    r = 2.5
    t = abs(u)/r
    if t >= 1:
        return abs(u)
    return r*(4/(3*pi)*(1-t*t)**1.5+2*t/pi*(asin(t)+t*sqrt(1-t*t)))


def disks():
    keys = ("1/9/2", "1/9/5")
    points = ((2., .125), (-27.25, 16.75))
    sample = {}
    for k, (e, s) in zip(keys, points):
        lon = 48.3+np.degrees(e/(R*cos(radians(24.5))))
        lat = 24.5-np.degrees(s/R)
        sample[k] = (9, int(k[-1]), lon, lat, "fake")
    centers, src, edges = {"X": (48.3, 24.5)}, {"X": sample}, {"X": [(*keys, 1, 13)]}
    with patch.object(legacy, "catalog", return_value=(centers, src, edges)):
        layout = legacy.Layout(48.3, 24.5)
    site = dict(key="001", site="X", lon_E=48.3, lat_N=24.5, orbit=1, frames=1,
                point_keys=list(keys), same_edges=1)
    actual = {k: v[:4] for k, v in sample.items()}
    image.layout.cache_clear()
    with patch.object(image, "catalog", return_value=({"X": site}, {"X": actual}, edges)):
        plan = image.layout("X")[0][2]
    image.layout.cache_clear()
    axis = np.arange(-64, 65)*1.5
    east, south = np.meshgrid(axis, axis)
    z = np.stack([2*east-3*south+.7, abs(east-south)/sqrt(2)]*5)
    mask = np.ones((129, 129), bool)
    nominal = image.nominal(plan, z, mask)
    max_err = float(np.max(abs(np.asarray(points)-plan.p)))
    for h, field in enumerate(z[:2]):
        legacy_result = layout.apply(field, mask)
        lv = {r["key"]: r["height_m"] for r in legacy_result["endpoints"]}
        for k, row in zip(keys, nominal):
            max_err = max(max_err, abs(lv[k]-row["disc_m"][h]))
        edge = nominal[1]["disc_m"][h]-nominal[0]["disc_m"][h]
        max_err = max(max_err, abs(legacy_result["edges"][0]["delta_m"]-edge))
    for (e, s), p, row in zip(points, plan.p, nominal):
        _, vals, valid = image.pressure(p, z, mask, row)
        need(valid.all(), "artificial interior")
        max_err = max(max_err, abs(row["point_m"][0]-(2*e-3*s+.7)),
                      abs(row["point_m"][1]-abs(e-s)/sqrt(2)))
        for i in range(17):
            for j in range(17):
                x, y = e+(j-8)*.75, s+(i-8)*.75
                expect = [2*x-3*y+.7, folded((x-y)/sqrt(2))]*5
                max_err = max(max_err, float(np.max(abs(vals[:, i, j]-expect))))
    need(max_err <= 1e-6, "disk integral, edges or ES pressure")
    mask[64, 68] = False  # bad square starts at e=4.5, exactly 2.5 m from e=2.
    bad, good = image.nominal(plan, z, mask)
    need(bad["point_full"] and not bad["disc_full"] and good["disc_full"], "D5 tangency")
    _, values, ok = image.pressure(plan.p[0], z, mask, bad)
    need(not ok[8, 8] and np.isnan(values[:, 8, 8]).all(), "unsupported nominal node")
    # Receipt domains use different masks. The pressure array follows ten-way common only.
    import contract as c
    from copy import deepcopy
    import delivery
    maps = dict(zip(c.METHODS, z), fixed=mask, common6=mask, common=np.zeros_like(mask))
    b = c.binding(site, "c"*64)
    image.layout.cache_clear()
    with patch.object(image, "catalog", return_value=({"X": site}, {"X": actual}, edges)):
        for m in (maps, {}):
            report, table = image.summarize(site, m)
            first = report["spots"][0]
            need(first["fixed"]["point_full"] == bool(m) and not first["fixed"]["disc_full"]
                 and not table["full"].any() and np.isnan(table["disc_m"]).all(), "mask confusion")
            need(report["spots"][1]["common6"]["disc_full"] == bool(m), "common6")
            files = {k: dict(sha256="d"*64, arrays=delivery.array_ids(v))
                     for k, v in (("maps.npz", m), ("pressure.npz", table))}
            receipt = dict(binding=b, signature=c.sha(c.encode(b)), result=dict(status="ok" if m else "failed"),
                           files=files, projected_images_sha256="e"*64 if m else None, **report)
            c.verify_receipt(receipt, b)
            for field in ("reverse", "axis"):
                wrong = deepcopy(receipt)
                if field == "reverse":
                    wrong["spots"].reverse()
                else:
                    wrong["binding"]["axes"].reverse()
                try:
                    c.verify_receipt(wrong, b)
                except ValueError:
                    continue
                raise AssertionError("changed receipt accepted")
    image.layout.cache_clear()
    return dict(max_error_m=max_err, east_south_positions=2, pressure_nodes=578,
                fixed_point_without_disk=True, common6_disk_without_common=True, rejected_keeps_keys=True,
                tangency_fixed_point=bad["point_full"], tangency_disc=bad["disc_full"])


def verify():
    return dict(camera=camera(), strips=strips(), disks=disks(), headers=headers())


def headers():
    """Construct one 5064-byte record. OFFSET is a deliberately unguarded perturbation."""
    from hashlib import sha256
    from contextlib import contextmanager
    import struct

    def header(pid, **changes):
        m = dict(PRODUCT_ID=pid, PRODUCT_VERSION_ID="v1.9", PRODUCT_TYPE="CDR", FRAME_ID="RIGHT",
                 ORBIT_NUMBER=(14225, 14227)[PIDS.index(pid)], LINE_EXPOSURE_DURATION="0.422933 <ms>",
                 CROSSTRACK_SUMMING=1, DATA_QUALITY_ID=0, RECORD_BYTES=5064, LABEL_RECORDS=1,
                 LINES=52224, LINE_SAMPLES=5064, SAMPLE_TYPE="LSB_INTEGER", SAMPLE_BITS=16,
                 NULL=-32768, VALID_MINIMUM=-32752, SCALING_FACTOR="3.05185094759972E-05", OFFSET=0)
        m["^IMAGE"] = 2
        m.update(changes)
        raw = ("".join(f"{k} = {v}\r\n" for k, v in m.items())+"END").encode().ljust(5064)
        sensor._header(pid, raw, sha256(raw).hexdigest())

    def fails(action):
        try:
            action()
        except ValueError:
            return True
        return False

    for pid in PIDS:
        header(pid)
        header(pid, OFFSET=1)
        for args in (dict(SCALING_FACTOR="0.000030518509476"), dict(VALID_MINIMUM=-32753),
                     dict(SAMPLE_TYPE="MSB_INTEGER"), dict(LINE_EXPOSURE_DURATION="0.422933333 <ms>")):
            need(fails(lambda: header(pid, **args)), "unnoticed header variation")
    raw = bytearray(10128)
    struct.pack_into("<hh", raw, 2*24, 513, -253)
    pixels = sensor.to_if(np.frombuffer(raw, "<i2").reshape(1, -1))
    need(np.array_equal(pixels[0, 24:26], (np.array([513, -253])*sensor.SCALE).astype("f")), "LSB")
    need(fails(lambda: sensor.to_if(np.zeros((1, 5064), ">i2"))), "MSB")

    class Pair(dict):
        solution, timing, bus, head, engine = "grail", "pds3", "v02", "v07", "cspice"

    @contextmanager
    def pair():
        yield Pair.fromkeys(PIDS)

    counts = iter([0, 12, 0])
    transitions = []

    def count(kind):
        need(kind == "ALL", "pool count")
        transitions.append(next(counts))
        return transitions[-1]

    with sensor.main_pair(NS(PIDS=PIDS, pair=pair), NS(ktotal=count)):
        pass
    need(transitions == [0, 12, 0], "pool transitions")
    return dict(fake_pool=transitions, wrong_calibration_or_header_rejected=8, nonzero_offset_accepted=True)
