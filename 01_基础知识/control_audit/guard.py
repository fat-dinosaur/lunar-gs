"""Allowlist and byte-level access to A11-H1 fit data only. No model inputs from legacy results."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
PIDS = ("M150361817RC", "M150368601RC")
FIELD = ("orbit", "record", "spot")
FIT = (23.39, 23.51, .63, .72)
DENY = {7293, 7294, 18569, 18570, 1383, 3469, 5555, 5729, 10942}
R0 = 1737400.


def need(ok, label):
    if not ok:
        raise ValueError(label)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def csv_text(rows):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return s.getvalue()


def emit(name, content, create=False):
    path = HERE / name
    if create:
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(content)
    else:
        need(path.read_text("utf8") == content, "archive mismatch: " + name)


def key(r):
    return tuple(int(r[t]) for t in FIELD)


def tag(k):
    return dict(zip(FIELD, k))


def allowed_area(lon, lat, e, n):
    dy = math.degrees(n/1730000)
    dx = math.degrees(e/1730000)/math.cos(math.radians(1.25))
    w, b, s, t = FIT
    return w+dx <= lon < b-dx and s+dy <= lat < t-dy


class Inputs:
    def __init__(self, root):
        self.data = root/"04_月球数据"
        self.cache = root/"local"
        ind = self.data/"independence"
        paths = [ind/name for name in ["split.json", "protocol.md", "lola_tracks.csv"]]
        paths += [root/"06_实验与结果/protocols/A11_holdout.json", self.cache/"lalt/roles.csv",
                  self.data/"altimetry/manifest.csv", self.data/"imagery/full_stats.csv"]
        paths += [self.data/"orbit"/name for name in ("pushbroom.py", "kernels.csv", "scenes.csv")]
        sums = {name: sig for sig, name in [s.split() for s in (HERE/"inputs.sha256").read_text().splitlines()]}
        need(sums == {p.name: sha(p.read_bytes()) for p in paths}, "protocol or metadata changed")
        spec = json.loads((ind/"split.json").read_text("utf8"))
        need(tuple(spec["fit"]) == FIT and set(spec["locked_orbits"]+spec["excluded_orbits"]) == DENY,
             "split")
        self.manifest = {int(x["orbit"]): x for x in read_csv(self.data/"altimetry/manifest.csv")}
        self.tracks = {int(x["orbit"]): x for x in read_csv(ind/"lola_tracks.csv")}
        rows = read_csv(self.cache/"lalt/roles.csv")
        self.roles = {key(x): (x["role"], x["pair"]) for x in rows}
        need(len(rows) == len(self.roles), "duplicate roles")
        ids = sorted((role, *k, pair) for k, (role, pair) in self.roles.items())
        need(sha(json.dumps(ids, separators=(",", ":")).encode()) ==
             "14e279febcc7e972718858b501a6cdef259f4207fc93684d3c7cedb0a145fbac", "role digest")
        self.fit = sorted(k for k, v in self.roles.items() if v == ("fit", "RR"))
        for k in self.fit:
            self.safe(k)
        self.approved = set()
        self.positions = {}
        self.opened = set()

    def safe(self, k):
        orbit, frame, spot = k
        need(self.roles.get(k) == ("fit", "RR") and orbit not in DENY and orbit % 2 == 0, "not fit RR")
        track = self.tracks[orbit]
        need(track["role"] == "fit" and float(track["min_angle_deg"]) > 2, "ineligible track")
        m = self.manifest[orbit]
        j = frame - int(m["first_record"])
        need(0 <= j < int(m["records"]) and 1 <= spot <= 5, "frame/spot")
        path = self.cache/"altimetry"/Path(m["stem"]).name
        return path.with_suffix(".dat"), j*256

    @staticmethod
    def field(f, offset, fmt):
        f.seek(offset)
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))

    def xy(self, k):
        file, i = self.safe(k)
        m = self.manifest[k[0]]
        need(sha(file.with_suffix(".lbl").read_bytes()) == m["label_sha256"] and
             file.stat().st_size == int(m["records"])*256, "source label or size")
        with file.open("rb", buffering=0) as f:
            p = i + k[2]*40
            lon, lat = self.field(f, p, "<ii")
            (quality,) = self.field(f, p+36, "<I")
            (angle,) = self.field(f, i+240, "<H")
            need(not quality & (255 | 1024) and 2 < math.degrees(angle/20000) and angle < 65535, "quality")
        xy = lon/1e7, lat/1e7
        need(allowed_area(*xy, 0, 0), "role-geometry mismatch")
        self.positions[k] = xy
        return xy

    def reference(self, k, pb):
        file, i = self.safe(k)
        need(k in self.approved and allowed_area(*self.positions[k], 350, 75), "unsealed or buffer")
        with file.open("rb", buffering=0) as f:
            lon, lat, radius = self.field(f, i+24, "<iiI")
            rad, rng = self.field(f, i+k[2]*40+8, "<iI")
        self.opened.add(k)
        x, y = self.positions[k]
        xyz = pb.geocentric(y, x, rad/1000)
        sc = pb.geocentric(lat/1e7, lon/1e7, radius/1000)
        cosine = math.cos(pb.sp.vsep(sc-xyz, xyz))
        need(.75 < cosine <= 1 and 10000 < rng/1000 < 200000, "range/geometry")
        return (rad-1737400000)/1000, rng/1000*.0001/cosine

def verify_seal():
    need(sha((HERE/"sealed.csv").read_bytes()) ==
         "12d2e5733e9d34a16f197452e9ab18402620f454bb7bdfc7bcb510ee9a6940db", "untrusted predictions")
