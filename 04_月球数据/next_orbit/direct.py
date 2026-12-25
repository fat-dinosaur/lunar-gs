"""Independent reader restricted to the pinned E014 file types and epochs.

All DAF words are big-endian. No general kernel search, user-supplied kernels,
or automatic switch between this reader and CSPICE. Times are geometric ET.
"""
from datetime import datetime, timedelta
from functools import lru_cache
import math
import re
import struct

import numpy as np
from scipy.interpolate import KroghInterpolator
from scipy.spatial.transform import Rotation

if __package__:
    from .reference import CACHE, FRAME, check
else:
    from reference import CACHE, FRAME, check

J2000 = datetime(2000, 1, 1, 12)
TICKS = 65536.


def blocks(path):
    words = np.memmap(path, dtype=">f8", mode="r")
    with path.open("rb") as f:
        header = f.read(1024)
        nd, ni = struct.unpack_from(">ii", header, 8)
        check(nd == 2 and ni in (5, 6) and b"BIG-IEEE" in header, "unsupported DAF")
        j = struct.unpack_from(">i", header, 76)[0]
        seen = set()
        while j:
            check(j not in seen and j*128 <= len(words), "invalid DAF chain")
            seen.add(j)
            f.seek((j-1)*1024)
            rec = f.read(1024)
            j, _, n = map(int, struct.unpack_from(">3d", rec))
            check(0 <= n <= 25, "summary count")
            for k in range(n):
                a, b, *info = struct.unpack_from(">2d"+str(ni)+"i", rec, 24+40*k)
                lo, hi = info[-2:]
                check(0 < lo <= hi <= len(words), "DAF range")
                yield a, b, tuple(info[:-2]), words[lo-1:hi]


def periodic(et):
    m = 6.239996+1.99096871e-7*et
    return .001657*math.sin(m+.01671*math.sin(m))


def tdb(tt):
    return tt+periodic(tt+periodic(tt))


def cheb(data, t):
    origin, length, width, count = data[-4:]
    width = int(width)
    i = math.floor((t-origin)/length)
    check(0 <= i < count and len(data)-4 == count*width, "bad type 2 record")
    row = data[width*i:width*(i+1)]
    return np.polynomial.chebyshev.chebval((t-row[0])/row[1], row[2:].reshape(3, -1).T)


def passive(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    if axis == 3:
        return np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
    return np.array([[1., 0., 0.], [0., c, s], [0., -s, c]])


def slerp(quat, dt, j):
    a, b = quat[j], quat[j+1]
    d = float(a@b)
    if d < 0:
        b, d = -b, -d
    w = math.acos(min(1., d))
    if w < 1e-7:
        q = (1-dt)*a+dt*b
    else:
        q = (math.sin((1-dt)*w)*a+math.sin(dt*w)*b)/math.sin(w)
    return q/math.sqrt(q@q)


def matrix(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


class Attitude:
    def __init__(self, seg, *, legacy=False):
        a, b, info, d = seg
        count = int(d[-1])
        check(info[2:] == (3, 1) and d[-2] == 1 and len(d) == 8*count+(count-1)//100+3,
              "expected a single CK type 3 interpolation interval")
        self.t = np.array(d[count*7:count*8], float)
        self.q = np.array(d[:count*7].reshape(-1, 7)[:, :4], float)
        norm2 = np.sum(self.q*self.q, axis=1)
        self.norm2_error = float(abs(norm2-1).max())
        check(self.t[0] == d[-3] == a and self.t[-1] == b and (np.diff(self.t) > 0).all()
              and np.isfinite(norm2).all() and (norm2 > 0).all(), "bad CK")
        # The v01 control has non-unit input quaternions. Their length is
        # not an angle. Normalize each one before taking any angular distance.
        self.renormalized = legacy
        if legacy:
            self.q /= np.sqrt(norm2[:, None])
        check(abs(np.sum(self.q*self.q, axis=1)-1).max() < 1.e-10, "CK units")
        self.largest_step_s = float(np.max(np.diff(self.t))/TICKS)

    def rotation(self, ticks, independent=False):
        j = int(self.t.searchsorted(ticks, side="right"))-1
        check(0 <= j < len(self.t)-1, "outside CK")
        t = (ticks-self.t[j])/(self.t[j+1]-self.t[j])
        if independent:
            a, b = Rotation.from_quat(self.q[j:j+2, [1, 2, 3, 0]])
            return (a*Rotation.from_rotvec(t*(a.inv()*b).as_rotvec())).as_matrix()
        return matrix(slerp(self.q, t, j))


class Orbit:
    def __init__(self, seg):
        a, b, info, d = seg
        n = int(d[-1])
        self.order = 1+int(d[-2])
        check(info == (-85, 301, 1, 13) and self.order in (4, 6)
              and len(d) == 7*n+(n-1)//100+2, "unsupported SPK record")
        self.x = np.array(d[:6*n].reshape(n, 6), float)
        self.t = np.array(d[6*n:7*n], float)
        check(self.t[0] <= a and b <= self.t[-1] and (np.diff(self.t) > 0).all(), "invalid SPK support")

    @lru_cache(maxsize=100)
    def polynomial(self, start):
        t = self.t[start:start+self.order]
        x = self.x[start:start+self.order].reshape(-1, 3)
        return KroghInterpolator(np.repeat(t-t[0], 2), x)

    def state(self, et):
        i = self.t.searchsorted(et)
        start = int(np.clip(i-self.order//2, 0, len(self.t)-self.order))
        return self.polynomial(start).derivatives(et-self.t[start], 2).reshape(6)


class Direct:
    """Read the specific approved tables. Checks are restricted to these two epochs."""

    def __init__(self, paths, scenes):
        self.ik = (CACHE/"lro_lroc_v20.ti").read_text(encoding="ascii")
        # Only use fixed conversions after checking the hashed text kernels.
        lsk = (CACHE/"naif0012.tls").read_text(encoding="ascii")
        check(all(s in lsk for s in ("1.657D-3", "1.671D-2", "6.239996D0", "1.99096871D-7",
                                     "32.184", "35,   @2012-JUL-1", "36,   @2015-JUL-1")), "LSK")
        pck = (CACHE/"pck00010.tpc").read_text(encoding="ascii")
        check(re.search(r"^\s*BODY301_RADII\s*=\s*\(\s*(1737\.4\s+){3}\)", pck, re.M), "wrong sphere")
        frames = (CACHE/"lro_frames_2014049_v01.tf").read_text(encoding="ascii")
        for ident, name in ((-85000, "LRO_SC_BUS"), (-85610, "LRO_LROCNACR")):
            for field, val in (("NAME", repr(name)), ("CLASS", 3), ("CLASS_ID", ident), ("CENTER", -85)):
                check(re.search(rf"^\s*FRAME_{ident}_{field}\s*=\s*{val}\s*$", frames, re.M), "LRO FK")
        clock = (CACHE/"lro_clkcor_2026259_v00.tsc").read_text(encoding="ascii")
        self.coeff = np.fromstring(clock.split("SCLK01_COEFFICIENTS_85   = (")[1].split(")")[0],
                                   sep=" ").reshape(-1, 3)
        check("SCLK01_TIME_SYSTEM_85    = ( 2 )" in clock and "4294967296 65536" in clock,
              "wrong clock system")
        fk = (CACHE/"moon_080317.tf").read_text(encoding="ascii")
        check("67.92     78.56     0.30" in fk and "3,        2,        1" in fk
              and "FRAME_MOON_ME_DE421           = 31007" in fk
              and "TKFRAME_31007_RELATIVE        = 'MOON_PA_DE421'" in fk
              and "TKFRAME_31007_UNITS           = 'ARCSECONDS'" in fk, "FK angles")
        self.pa2me = Rotation.from_euler("XYZ", np.deg2rad([.30, 78.56, 67.92])/3600).as_matrix()
        self.body, self.scan, self.coverage = {}, [], {}
        data = {path.name: list(blocks(path)) for path in paths if path.suffix in (".bc", ".bsp", ".bpc")}
        for name in ("moon_pa_de421_1900_2050.bpc", "de421.bsp"):
            for a, b, info, d in data[name]:
                if info[0] in (31006, 3, 301, 399, 10):
                    check(info[-1] == 2 and info[-2] == 1, "body polynomial")
                    self.body[info[0]] = d
        for pid, meta in scenes.items():
            pre = self.scs2e(-85, meta["LRO:SPACECRAFT_CLOCK_PREROLL_COUNT"])
            period = float(meta["LINE_EXPOSURE_DURATION"].split()[0])*.001*1.0045
            lo, hi = pre+1024*period, pre+(1024+52224)*period
            scan, report = {}, {}
            for obj in (-85, -85000, -85610):
                selected = []
                for name, segs in data.items():
                    for seg in segs:
                        a, b, info, _ = seg
                        if info[0] != obj:
                            continue
                        if obj != -85:
                            a, b = self.to_et(a), self.to_et(b)
                        if a <= hi and b >= lo:
                            selected.append((name, seg, a, b))
                check(len(selected) == 1, "ambiguous or split segment "+str(obj))
                name, seg, a, b = selected[0]
                check(a <= lo and hi <= b, "segment gap")
                report[str(obj)] = dict(file=name, margin_s=min(lo-a, b-hi))
                if obj == -85:
                    scan[obj] = Orbit(seg)
                else:
                    check(seg[2][1] == (1 if obj == -85000 else -85000), "CK frame chain")
                    scan[obj] = Attitude(seg, legacy=name == "lrosc_2013011_2013021_v01.bc")
                    report[str(obj)].update(max_ck_step_s=scan[obj].largest_step_s,
                                            raw_max_norm2_error=scan[obj].norm2_error,
                                            renormalized=scan[obj].renormalized)
            self.coverage[pid] = report
            self.scan.append((lo-1.e-6, hi+1.e-6, scan))
        check(len(self.scan) == 2, "need the pair")

    def at(self, et):
        for lo, hi, rec in self.scan:
            if lo <= et <= hi:
                return rec
        raise ValueError("ET outside exposure")

    def gdpool(self, key, start, count):
        check(key.startswith("INS-85610_") and start == 0, "IK variable")
        add = dict(MULTIPLI_LINE_ERROR=.0045, ADDITIVE_LINE_ERROR=0., ADDITIONAL_PREROLL=1024.,
                   CONSTANT_TIME_OFFSET=0.)
        if key[10:] in add:
            return np.array([add[key[10:]]])
        val = re.search(r"^\s*"+key+r"\s*=\s*(.+)$", self.ik, re.M)[1]
        arr = np.fromstring(val.strip().strip("()").replace(",", " "), sep=" ")
        check(len(arr) == count, "IK format")
        return arr

    def to_et(self, ticks):
        i = self.coeff[:, 0].searchsorted(ticks, side="right")-1
        a, b, r = self.coeff[i]
        return tdb(b+(ticks-a)*r/TICKS)

    def scs2e(self, sat, stamp):
        check(sat == -85 and stamp.startswith("1/"), "clock system")
        i, j = map(int, stamp[2:].split(":"))
        return self.to_et(i*TICKS+j)

    def ticks(self, et):
        tt = et-periodic(et)
        i = self.coeff[:, 1].searchsorted(tt, side="right")-1
        a, b, r = self.coeff[i]
        return a+(tt-b)*TICKS/r

    @staticmethod
    def namfrm(frame):
        check(frame == "LRO_LROCNACR", "wrong head")
        return -85610

    @staticmethod
    def str2et(tag):
        check(tag.startswith("2013-01-15"), "LSK scope")
        return tdb((datetime.fromisoformat(tag)-J2000).total_seconds()+67.184)

    @staticmethod
    def et2utc(et, fmt, precision):
        check(fmt == "ISOC" and precision == 6, "UTC format")
        return (J2000+timedelta(seconds=et-periodic(et)-67.184)).isoformat(timespec="microseconds")

    @staticmethod
    def vsep(a, b):
        return math.atan2(np.linalg.norm(np.cross(a, b)), a@b)

    @lru_cache(maxsize=8192)
    def me(self, et):
        phi, theta, psi = cheb(self.body[31006], et)
        return self.pa2me@passive(3, psi)@passive(1, theta)@passive(3, phi)

    def check_fk(self):
        # Published example in the FK, UTC 2008-03-17 20:10:00, delta_AT=33.
        et = tdb((datetime(2008, 3, 17, 20, 10)-J2000).total_seconds()+65.184)
        earth = cheb(self.body[399], et)-cheb(self.body[301], et)
        me = self.me(et)@earth
        pa = self.pa2me.T@me
        error = max(math.dist(me, [379892.825, 33510.118, -12661.5278]),
                    math.dist(pa, [379908.634, 33385.003, -12516.8859]))
        check(error < .001, "ME/PA FK example")
        return error*1000

    def rotation(self, et, independent=False):
        rec, tick = self.at(et), self.ticks(et)
        bus = rec[-85000].rotation(tick, independent)
        head = rec[-85610].rotation(tick, independent)
        return self.me(et)@bus.T@head.T

    def pxform(self, a, b, et):
        if (a, b) == ("J2000", "LRO_SC_BUS"):
            return self.at(et)[-85000].rotation(self.ticks(et))
        check((a, b) == ("LRO_LROCNACR", FRAME), "unsupported frame pair")
        return self.rotation(et)

    def spkgeo(self, target, et, frame, origin):
        check((target, frame, origin) == (-85, "J2000", 301), "state lookup")
        return self.at(et)[-85].state(et), None

    def spkpos(self, target, et, frame, correction, origin):
        check((frame, correction, origin) == (FRAME, "NONE", "MOON"), "position frame")
        if target == "SUN":
            xyz = cheb(self.body[10], et)-cheb(self.body[3], et)-cheb(self.body[301], et)
        else:
            check(target == "-85", "unknown body")
            xyz = self.at(et)[-85].state(et)[:3]
        return self.me(et)@xyz, None
