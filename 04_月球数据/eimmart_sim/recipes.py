"""E020 public development prescription and geometry only. No held seed here."""
import csv
from copy import deepcopy
import io
import json
import math
from pathlib import Path
from types import FunctionType

from next_sim import recipes as prior

HERE = Path(__file__).resolve().parent
CACHE = HERE/"raw"
CENTERS = HERE.parent/"eimmart_region"/"centers.csv"
require, fingerprint, signature = prior.require, prior.fingerprint, prior.signature
PLAN = json.loads((HERE/"plan.json").read_text(encoding="utf8"))
CFG = {name: deepcopy(prior.CFG[name]) for name in
       ("development", "roughness", "truth", "images", "checks", "frame")}
CFG.update(deepcopy(PLAN))
CFG["development"]["site"] = PLAN["development_site"]


def local(fn, **names):
    """Same frozen implementation, separate globals. No mutation of next_sim."""
    require(fn.__module__.startswith("next_sim.") and names.keys() <= fn.__globals__.keys(),
            "unknown legacy function or field")
    return FunctionType(fn.__code__, dict(fn.__globals__, **names), fn.__name__,
                        fn.__defaults__, fn.__closure__)


def candidates():
    data = CENTERS.read_bytes()
    spec = CFG["stations"]
    require(fingerprint(data.replace(b"\r\n", b"\n")) == spec["sha256"], "changed E020 population")
    out = {}
    for row in csv.DictReader(io.StringIO(data.decode("ascii"))):
        site, orbit = row["window"], int(row["orbit"])
        require(site not in out and site.split("-")[0] == str(orbit), "site identity")
        lon, lat = float(row["lon_e"]), float(row["lat_n"])
        edges = spec["latitude_edges_deg"]
        require(0 <= lon < 360 and edges[0] <= lat < edges[-1], "outside plan")
        out[site] = dict(lon=lon, lat=lat, orbit=orbit)
    require(len(out) == spec["n"] and len({p["orbit"] for p in out.values()}) == spec["orbits"],
            "unexpected census")
    lon, lat = PLAN["camera_midpoint_deg"]
    scale = math.cos(math.radians(lat))
    def distance(s):
        row = out[s]
        return ((row["lon"]-lon)*scale)**2+(row["lat"]-lat)**2, s
    require(min(out, key=distance) == CFG["development"]["site"], "development mismatch")
    return out


_eligible = local(prior.eligible, CFG=CFG, candidates=candidates)


def eligible(intervals):
    require(set(intervals) == set(candidates()), "expected all 364 unique E020 windows")
    for segments in intervals.values():
        require(isinstance(segments, list), "window type")
        for segment in segments:
            require(isinstance(segment, (list, tuple)) and len(segment) == 2
                    and all(type(q) in (float, int) and math.isfinite(q) and abs(q) <= 11000
                            for q in segment), "invalid scan interval")
    return _eligible(intervals)


def require_release():
    raise PermissionError("E020 held cases require the independent owner release")


def draw(*_args, **_kwargs):
    require_release()


def load_cases(seed_path=None):
    if seed_path is not None:
        require_release()
    return "dev", [deepcopy(CFG["development"])]
