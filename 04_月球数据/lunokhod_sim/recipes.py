"""Frozen artificial station draws. No image- or elevation-dependent choices."""
import csv
import hashlib
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1]/"local/lunokhod_sim"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def signature(recipes):
    return fingerprint(json.dumps(recipes, sort_keys=True, separators=(",", ":")).encode())


def candidates():
    f = HERE.parent/"lunokhod_orbit/station_windows.csv"
    require(fingerprint(f.read_bytes().replace(b"\r\n", b"\n")) ==
            "e92e498ae24d9fc5f31fc251d51a13d1c4f1e2b10f3aec2632689cc34809cb7f", "station list changed")
    rows = {}
    with f.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            (low, high), = json.loads(row["windows_64_m"])
            if low < -4300 and high > 3450:
                rows[row["site"]] = dict(lon=float(row["lon_e_deg"]), lat=float(row["lat_n_deg"]),
                                         angle=float(row["angle_deg"]), orbit=int(row["orbit"]))
    return rows


def draw(seed, dev):
    """Materialize only in memory during commitment and after release."""
    require(len(seed) == 32, "seed length")
    rng = random.Random(seed)
    sites = candidates()
    used = {sites[dev["site"]]["orbit"]}
    def choose(j, used):
        if j == 5:
            return []
        band = sorted(k for k, v in sites.items() if 24.5+.43*j <= v["lat"] < 24.5+.43*(j+1)
                      and v["orbit"] not in used)
        rng.shuffle(band)
        for key in band:
            rest = choose(j+1, used | {sites[key]["orbit"]})
            if rest is not None:
                return [key] + rest
        return None
    population = choose(0, used)
    require(population is not None, "five distinct station bands")
    rng.shuffle(population)
    heights = [(-3600, -2600), (-2250, -1100), (-650, 350), (790, 1640), (1890, 2675)]
    rng.shuffle(heights)
    offsets = [0., rng.uniform(1., 4.), rng.uniform(-7., -4.), rng.uniform(9., 15.), rng.uniform(-13., -8.)]
    rng.shuffle(offsets)
    recipes = []
    for i, (site, hr, bias) in enumerate(zip(population, heights, offsets, strict=True)):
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


def load_cases(seed_path=None):
    protocol = json.loads((HERE/"plan.json").read_text(encoding="utf8"))
    if seed_path is None:
        return "dev", [protocol["development"]]
    data = seed_path.read_bytes()
    require(fingerprint(data) == protocol["seed_sha256"], "wrong E008 release")
    cases = draw(data, protocol["development"])
    require(signature(cases) == protocol["sealed_sha256"], "test prescription drift")
    return "test", cases
