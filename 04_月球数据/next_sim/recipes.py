"""Frozen artificial station draws. No image- or elevation-dependent choices."""
import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
CACHE = HERE/"raw"
CFG = json.loads((HERE/"plan.json").read_text("utf8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def signature(recipes):
    return fingerprint(json.dumps(recipes, sort_keys=True, separators=(",", ":")).encode())


def candidates():
    """The fixed horizontal population. No telemetry or observation fields."""
    lock = CFG["stations"]
    f = HERE.parent/"next_region/centers.csv"
    require(fingerprint(f.read_bytes().replace(b"\r\n", b"\n")) == lock["sha256"], "changed centers")
    rows = {}
    with f.open(encoding="ascii", newline="") as stream:
        for r in csv.DictReader(stream):
            site = r["window"]
            require(site not in rows and site.split("-")[0] == r["orbit"], "window/orbit")
            rows[site] = dict(lon=float(r["lon_e"]), lat=float(r["lat_n"]), orbit=int(r["orbit"]))
    require(len(rows) == lock["n"] and len({q["orbit"] for q in rows.values()}) == lock["orbits"],
            "population changed")
    return rows


def eligible(intervals):
    """Input maps each window to a list of [lo_m,hi_m] intervals after 64px inset."""
    import math
    pop = candidates()
    require(set(intervals) == set(pop), "expected all 436 unique windows")
    lo, hi = CFG["stations"]["height_interval_m"]
    selected = {}
    for key, ranges in intervals.items():
        require(isinstance(ranges, list), "invalid window list")
        last = -math.inf
        for a, b in ranges:
            require(math.isfinite(a) and math.isfinite(b) and last < a < b, "invalid height windows")
            last = b
        if len(ranges) == 1 and ranges[0][0] < lo and ranges[0][1] > hi:
            selected[key] = pop[key]
    require(CFG["development"]["site"] in selected, "development altitude support")
    return selected


def population(rng, sites, dev):
    edges = CFG["stations"]["latitude_edges_deg"]
    used = {sites[dev["site"]]["orbit"]}
    def choose(j, used):
        if j == 5:
            return []
        band = sorted(k for k,v in sites.items()
                      if edges[j] <= v["lat"] < edges[j+1] and v["orbit"] not in used)
        rng.shuffle(band)
        for key in band:
            rest = choose(j+1, used | {sites[key]["orbit"]})
            if rest is not None:
                return [key] + rest
        return None
    selected = choose(0, used)
    require(selected is not None, "need five feasible bands with different source orbits")
    rng.shuffle(selected)
    return selected


def draw(seed, dev, intervals):
    """Frozen future sampler. Unreachable in the current development-only revision."""
    require_release()
    require(len(seed) == 32 and fingerprint(seed) == CFG["seed_sha256"], "unregistered seed")
    require(dev == CFG["development"], "changed development")
    rng = random.Random(seed)
    selected = population(rng, eligible(intervals), dev)
    heights = [(-3600, -2600), (-2250, -1100), (-650, 350), (790, 1640), (1890, 2675)]
    rng.shuffle(heights)
    offsets = [0., rng.uniform(1., 4.), rng.uniform(-7., -4.), rng.uniform(9., 15.), rng.uniform(-13., -8.)]
    rng.shuffle(offsets)
    recipes = []
    for i, (site, hr, bias) in enumerate(zip(selected, heights, offsets, strict=True)):
        level = i/4
        def u(a, b):
            return round(rng.uniform(a, b), 6)
        pit = None
        if i in (1, 2, 4):
            sigma = u(13, 23)
            pit = [u(-54, 54), u(-46, 46), sigma, round(sigma*u(.105, .19), 6)]
        sun = 1.4+level*3.6
        grade = .016+level*.024
        recipes.append(dict(site=site, seed=rng.randrange(10**8, 2**31),
                            base_m=u(*hr), bias_px=round(bias, 4),
                            grade=[u(-grade, grade), u(-grade, grade)], bowl=pit,
                            waves=u(.25, .47)+.49*level, repeat=int(i == 3),
                            low_texture=round(level*.65, 5), albedo_scale=u(.79, 1.05),
                            sun_deg=[[u(-sun, sun), u(-sun, sun)] for _ in range(2)],
                            gain=[u(.94, 1.06), u(.88-.12*level, 1.12+.1*level)],
                            gamma=[u(.98, 1.02), u(.975-.05*level, 1.025+.05*level)],
                            psf=[[u(.48, .76), u(.56, .81)],
                                 [u(.61, .8+.32*level), u(.67, .94+.2*level)]],
                            halo=u(.015, .05+.03*level), noise_factor=u(.91, 1.15)+.34*level))
    rng.shuffle(recipes)
    return recipes


def require_release():
    raise PermissionError("E014 held generation is not authorized")


def load_cases(seed_path=None):
    if seed_path is not None:
        require_release()
    return "dev", [deepcopy(CFG["development"])]
