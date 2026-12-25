"""Read-only E000 v1 cross-check. No lunargs/SciPy imports or external writes."""

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
from statistics import mean, median

import numpy as np


PROTOCOL = "06_实验与结果/protocols/"
LIB = "05_算法代码/src/lunargs/"
RESULTS = "local/04_训练输出/E000/"
INPUTS = {PROTOCOL + "E000.json", LIB + "oracle.py", LIB + "scene.py"}
EXTRA = [LIB + "records.py", "tools/lunar.py", PROTOCOL + "E000-E001_研究约定.md"]
FIELDS = ("seed", "diameter_m", "half_angle_deg", "measured_depth_m", "separation",
          "optimal_error", "mae_floor_m", "monte_carlo_error", "max_radiance_gap")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read_json(file):
    return json.loads(file.read_text(encoding="utf-8"))


def inputs(root):
    out = root / RESULTS
    manifest = read_json(out / "manifest.json")
    require(manifest["id"] == "E000" and manifest["kind"] == "simulation"
            and manifest["schema"] == 1 and manifest["dirty_inputs"] is False
            and re.fullmatch("[0-9a-f]{40}", manifest["revision"]), "manifest metadata")
    # Whitelist before using any file names in the manifest.
    for base, section, allowed in ((root, "inputs", INPUTS),
                                   (out, "outputs", {"summary.json", "trials.csv"})):
        require(set(manifest[section]) == allowed, f"unexpected {section}")
        for name, expected in manifest[section].items():
            require(digest(base / name) == expected, f"changed {name}")
    cfg = read_json(root / PROTOCOL / "E000.json")
    require(cfg["id"] == "E000" and cfg["version"] == 1
            and cfg["kind"] == "simulation" and cfg["camera"] == "local_orthographic",
            "only E000 v1 supported")
    with (out / "trials.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        require(tuple(reader.fieldnames) == FIELDS, "wrong table schema")
        rows = []
        for row in reader:
            require(None not in row and None not in row.values(), "malformed table row")
            rows.append({k: float(row[k]) for k in FIELDS})
    require(len(rows) == manifest["rows"], "manifest count")
    return cfg, rows, read_json(out / "summary.json"), manifest


def check_design(cfg, rows):
    seeds, seen = [], set()
    for role, sources in cfg["roles"].items():
        for label in sources:
            require(isinstance(label, str) and re.fullmatch(r"texture-(0|[1-9][0-9]*)", label),
                    f"noncanonical ID {label}")
            seed = int(label[8:])
            require(seed not in seen, f"seed reused {seed}")
            seen.add(seed)
            if role == "evaluation":
                seeds.append(seed)
    keys = list(itertools.product(seeds, cfg["diameter_m"], cfg["half_angles_deg"]))
    require(keys and len(keys) == len(set(keys)), "repeated or empty design")
    require(len({(s, round(100*d), round(1000*a)) for s, d, a in keys}) == len(keys),
            "duplicate Monte Carlo streams")
    table = {}
    for r in rows:
        key = tuple(r[k] for k in FIELDS[:3])
        require(all(map(math.isfinite, r.values())), f"nonfinite {key}")
        require(key not in table and 0 < r["optimal_error"] <= 0.5
                and 0 <= r["monte_carlo_error"] <= 1, f"duplicate or invalid {key}")
        table[key] = r
    require(table.keys() == set(keys), "missing or foreign cells")
    return seeds, table


def blur(image, sigma, periodic=False):
    """Explicit sampled, truncated Gaussian and two 1-D sums."""
    radius = int(4 * sigma + 0.5)
    if not radius:
        return image
    t = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (t / sigma)**2)
    kernel /= kernel.sum()
    for _ in range(2):
        padded = np.pad(image, ((0, 0), (radius, radius)),
                        mode="wrap" if periodic else "symmetric")
        image = sum(w * padded[:, j:j+image.shape[1]]
                    for j, w in enumerate(kernel)).T
    return image


def make_texture(cfg, seed):
    # Reuse only the specified PCG64 stream and consumption order.
    rng = np.random.Generator(np.random.PCG64(seed))
    white = rng.standard_normal((3 * cfg["n"],) * 2)
    field = blur(white, 0.8, periodic=True)
    tex = (0.5 + 0.5 * cfg["texture_sd"] * field / field.std()).clip(0.25, 0.67)
    center = rng.uniform(-0.65, 0.65, 2) * cfg["gsd_m"]
    return tex, center


def bilinear(tex, x, y, gsd):
    """Periodic, piecewise bilinear. Coordinates relative to middle of texture."""
    n = len(tex)
    u = x / gsd + (n - 1) * 0.5
    v = y / gsd + (n - 1) * 0.5
    j, i = np.floor(u).astype(int), np.floor(v).astype(int)
    fx, fy = u - j, v - i
    lo = (1 - fx) * tex[i % n, j % n] + fx * tex[i % n, (j + 1) % n]
    hi = (1 - fx) * tex[(i + 1) % n, j % n] + fx * tex[(i + 1) % n, (j + 1) % n]
    return (1 - fy) * lo + fy * hi


def physics(cfg):
    """Lipschitz bound from radial bowl and Gaussian rim, for v1 only."""
    slope = 2 * cfg["depth_ratio"] * (8 / math.sqrt(27) + 0.09 / (0.14 * math.sqrt(math.e)))
    angle = math.radians(max(map(abs, cfg["half_angles_deg"])))
    el = math.radians(cfg["sun_elevation_deg"])
    require(0 < el <= math.pi / 2 and 0 <= angle < math.pi / 2, "angle range")
    u = min(slope, 1 / math.tan(el))
    max_albedo = 0.67 * (1 + u / math.tan(el)) / math.hypot(1, u)
    contraction = slope * math.tan(angle)
    require(contraction < 1 and slope < math.tan(el) and max_albedo <= 1, "v1 regime")
    return dict(max_slope=slope, sun_tangent=math.tan(el), max_mimic=max_albedo,
                min_projection_derivative=math.cos(angle) - slope * math.sin(angle),
                contraction=contraction)


def relief(r, depth):
    annulus = 0.09 * np.exp(-((r - 1) / 0.14)**2 / 2)
    return depth * (annulus - np.clip(1 - r*r, 0, None)**2)


def depth_measure(cfg, center, diameter):
    n, gsd = cfg["n"], cfg["gsd_m"]
    v = (np.arange(n) + 0.5 - n / 2) * gsd
    r = 2 * np.hypot(v - center[0], v[:, None] - center[1]) / diameter
    z = relief(r, diameter * cfg["depth_ratio"])
    ring, floor = z[(0.86 <= r) & (r <= 1.10)], z[r <= 0.25]
    return float(median(ring) - median(floor)), len(ring), len(floor)


def render_pair(cfg, tex, center, diameter, angle, *, k=None, solar=None):
    """Independent fixed-point intersection and radial-normal shading."""
    n, gsd = cfg["n"], cfg["gsd_m"]
    k = k or cfg["subpixels"]
    v = (np.arange(n * k) + 0.5 - n * k / 2) * (gsd / k)
    y = v[:, None]
    a = math.radians(angle)
    x0 = v / math.cos(a)
    radius, depth = diameter / 2, diameter * cfg["depth_ratio"]
    design = math.radians(cfg["sun_elevation_deg"])
    other = design if solar is None else math.radians(solar)
    az = math.radians(-27)
    dy = y - center[1]

    def norm(x):
        return np.hypot(x - center[0], dy) / radius

    def radiance(x, elevation):
        r = norm(x)
        dh = depth / radius * (4 * r * np.maximum(1 - r*r, 0)
                               - 0.09 / 0.14**2 * (r - 1) * np.exp(-0.5*((r - 1)/0.14)**2))
        # At the exact centre choose the symmetric convention for the tiny rim cusp.
        dot = (x - center[0]) * math.cos(az) + dy * math.sin(az)
        cosine = np.divide(dot, radius * r, out=np.zeros_like(dot), where=r > 0)
        dh = np.where(r == 0, 0., dh)
        projected = math.sin(elevation) - dh * cosine * math.cos(elevation)
        require(projected.min() > 0, "alternative illumination outside no-shadow range")
        return bilinear(tex, x, y, gsd) * projected / np.hypot(1, dh)

    def capture(signal):
        # Collect interlaced subpixel positions instead of reshaping 4-D.
        pixels = sum(signal[i::k, j::k] for i in range(k) for j in range(k)) / (k*k)
        return blur(pixels, cfg["detector_sigma_px"])

    x = x0
    if angle:
        for _ in range(40):
            new = x0 + math.tan(a) * relief(norm(x), depth)
            if np.max(np.abs(new - x)) < 1e-13:
                x = new
                break
            x = new
        else:
            raise ArithmeticError("fixed point did not converge")
    # M is a fixed field for the design sun. Do not refit to alternative lighting.
    flat = radiance(x0, design) * (math.sin(other) / math.sin(design))
    return capture(radiance(x, other)), capture(flat)


def error(distance):
    return 0.5 * math.erfc(distance / math.sqrt(8))


def distance(a, b, sigma):
    return math.sqrt(np.sum(((a - b) / sigma)**2))


def close(actual, expected, *, abs_tol=0., rel_tol=2e-7, key=""):
    require(math.isfinite(actual) and math.isclose(actual, expected, rel_tol=rel_tol,
                                                  abs_tol=abs_tol),
            f"{key}: got {actual}, expected {expected}")


def verify_summary(cfg, table, summary):
    rows = list(table.values())
    require(summary["n"] == len(rows), "summary count")
    cells = set(itertools.product(cfg["diameter_m"], cfg["half_angles_deg"]))
    for cell in summary["curve"]:
        tag = (cell["diameter_m"], cell["half_angle_deg"])
        require(tag in cells, f"unknown or repeated summary cell {tag}")
        cells.remove(tag)
        members = [r for k, r in table.items() if k[1:] == tag]
        require(cell["n"] == len(members), f"cell size {tag}")
        for name, column in (("median_error", "optimal_error"),
                             ("median_lower_bound_m", "mae_floor_m")):
            close(cell[name], median(r[column] for r in members), rel_tol=6e-12, key=tag)
    require(not cells, "summary cells missing")
    nadir = max(r["max_radiance_gap"] for k, r in table.items() if k[2] == 0)
    close(summary["nadir_max_abs"], nadir, rel_tol=6e-12)
    require(nadir <= 1e-12, "nadir mismatch")
    gap = max(abs(r["optimal_error"] - r["monte_carlo_error"]) for r in rows)
    close(summary["max_mc_gap"], gap, rel_tol=0, abs_tol=6e-13)


def stress_noise(positive, mimic, sigma):
    """One pair of images. Contrast two explicit kinds of correlation."""
    d = (positive - mimic) / sigma
    result = {"iid": error(distance(positive, mimic, sigma))}
    for name, pairs in (("views", d), ("columns", (d[:, :, ::2], d[:, :, 1::2]))):
        u, v = pairs
        for rho in (-0.5, 0.5):
            squared = ((u + v)**2 / (2*(1+rho)) + (u - v)**2 / (2*(1-rho))).sum()
            result[f"{name}_{rho}"] = error(math.sqrt(squared))
    # New random stream. Draw complete raster noise and compare both squared losses.
    rng = np.random.default_rng(60042)
    failures, samples = 0, 4096
    for _ in range(samples // 64):
        labels = rng.integers(0, 2, (64, 1, 1, 1)).astype(bool)
        obs = np.where(labels, positive, mimic) + rng.normal(0, sigma, (64, *d.shape))
        choose_p = np.sum((obs - positive)**2 - (obs - mimic)**2, axis=(1, 2, 3)) < 0
        failures += np.count_nonzero(choose_p != labels.ravel())
    result.update(full_draws=samples, errors=failures, full_rate=failures/samples)
    require(abs(result["iid"] - result["full_rate"]) < 0.04, "full MC sanity check")
    return result


def audit(root):
    cfg, rows, summary, manifest = inputs(root)
    seeds, table = check_design(cfg, rows)
    verify_summary(cfg, table, summary)
    result = dict(source=manifest, physics=physics(cfg),
                  manifest_hash=digest(root / RESULTS / "manifest.json"),
                  extra_hashes={name: digest(root / name) for name in EXTRA},
                  design=dict(rows=len(rows), seeds=len(seeds), cells=len(summary["curve"])))
    sigma, draws = cfg["noise_sd"], cfg["n_monte_carlo"]
    maxima = dict(depth_m=0., separation=0., log_error=0., log_floor=0., image_gap=0.)
    counts, sensitivity, signal, albedo_lag = {}, [], [], []
    iid_zero = [r["optimal_error"] for r in rows if r["monte_carlo_error"] == 0]

    for seed in seeds:
        tex, center = make_texture(cfg, seed)
        albedo_lag.append(float(np.corrcoef(tex[:, :-1].ravel(), tex[:, 1:].ravel())[0, 1]))
        for diameter in cfg["diameter_m"]:
            depth, nr, nf = depth_measure(cfg, center, diameter)
            counts.setdefault(diameter, []).append((nr, nf, depth))
            for angle in cfg["half_angles_deg"]:
                key = (seed, diameter, angle)
                row = table[key]

                def pair(k):
                    return np.stack([render_pair(cfg, tex, center, diameter, sign*angle, k=k)
                                     for sign in (-1, 1)], axis=1)

                positive, mimic = pair(cfg["subpixels"])
                sep = distance(positive, mimic, sigma)
                gap = float(np.max(np.abs(positive - mimic)))
                prob = error(sep)
                floor = prob * abs(depth)
                close(row["measured_depth_m"], depth, rel_tol=6e-12, key=key)
                close(row["separation"], sep, rel_tol=0., abs_tol=2e-8, key=key)
                close(row["max_radiance_gap"], gap, rel_tol=0., abs_tol=2e-10, key=key)
                close(row["optimal_error"], prob, key=key)
                close(row["mae_floor_m"], floor, key=key)
                discrepancies = dict(depth_m=abs(depth - row["measured_depth_m"]),
                                     separation=abs(sep - row["separation"]),
                                     log_error=abs(math.log(prob / row["optimal_error"])),
                                     log_floor=abs(math.log(floor / row["mae_floor_m"])),
                                     image_gap=abs(gap - row["max_radiance_gap"]))
                for field, value in discrepancies.items():
                    maxima[field] = max(maxima[field], value)
                # Replaying the specified random stream checks transcription only.
                rng = np.random.default_rng([seed, round(100*diameter), round(1000*angle), 1729])
                mc = np.count_nonzero(rng.standard_normal(draws) < -sep/2) / draws
                close(row["monte_carlo_error"], mc, rel_tol=0, abs_tol=1e-12, key=key)

                if angle:
                    delta = positive - mimic
                    signal.append(float(np.corrcoef(delta[:, :, :-1].ravel(),
                                                    delta[:, :, 1:].ravel())[0, 1]))
                if key == (17, 4, 8):
                    result["noise_17_4_8"] = stress_noise(positive, mimic, sigma)
                if seed == 17 and angle == 8:
                    # Change integration only. Synthetic sensitivity, no new scenes.
                    alt = [error(distance(*pair(k), sigma)) for k in (6, 9)]
                    sensitivity.append(dict(diameter=diameter, k3=prob, k6=alt[0], k9=alt[1]))
                if key == (17, 4, 0):
                    p, m = render_pair(cfg, tex, center, diameter, 0, solar=65)
                    result["changed_sun_17_4_0"] = {
                        "elevation": 65, "single_frame_gap": float(np.max(np.abs(p - m))),
                        "single_frame_error": error(distance(p, m, sigma)),
                    }

    result["max_abs_diff"] = maxima
    result["depth_support"] = {
        str(d): dict(rim=[min(x[0] for x in vals), max(x[0] for x in vals)],
                     floor=[min(x[1] for x in vals), max(x[1] for x in vals)],
                     depth_m=[min(x[2] for x in vals), max(x[2] for x in vals)])
        for d, vals in counts.items()
    }
    result["integration_17_8"] = sensitivity
    result["lag1_horizontal"] = dict(median_albedo=median(albedo_lag),
                                     median_nonzero_difference=median(signal))
    result["mc"] = dict(draws=draws, zero_rows=len(iid_zero),
                        largest_prob_at_zero=max(iid_zero, default=None),
                        upper_95_if_zero=-math.expm1(math.log(0.05)/draws),
                        max_gap=summary["max_mc_gap"],
                        union_radius=math.sqrt(math.log(2*len(rows)/0.05)/(2*draws)))
    result["nadir_max_abs"] = summary["nadir_max_abs"]
    result["min_positive_error"] = min(r["optimal_error"] for r in rows)
    result["float32_zero_count"] = sum(1 for r in rows if np.float32(r["optimal_error"]) == 0)
    cell = [r for r in rows if r["diameter_m"] == 4 and r["half_angle_deg"] == 8]
    if cell:
        result["cell_4_8"] = {
            label: dict(mean=mean(r[label] for r in cell), median=median(r[label] for r in cell))
            for label in ("optimal_error", "mae_floor_m")
        }
    curves = [[table[s, d, a]["optimal_error"] for a in sorted(cfg["half_angles_deg"])]
              for s in seeds for d in cfg["diameter_m"]]
    result["strict_decreases"] = sum(all(u > v for u, v in zip(c, c[1:])) for c in curves)
    result["curve_count"] = len(curves)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="read-only lunar-gs root")
    args = parser.parse_args()
    print(json.dumps(audit(args.root.resolve()), indent=2, ensure_ascii=True, allow_nan=False))
