"""CPU-only E001 v1 reconstruction of evaluation inputs, masks and trial scores.

The fitting pass is not run. No imports from lunargs or PyTorch.
"""
import csv
import hashlib
import itertools
import json
from math import cos, sin, radians, tan, isclose
from pathlib import Path
import re
from typing import NamedTuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter


PROTOCOLS = "06_实验与结果/protocols/"
SRC = "05_算法代码/src/lunargs/"
OUTPUT = "local/04_训练输出/E001/"
CONFIG = PROTOCOLS + "E001.json"
DOCS = ("E000-E001_研究约定.md", "E001_实施.md")
CODE = ("splat.py", "scene.py", "series.py", "evaluate.py", "metrics.py", "sweep.py")
GS = ("mean", "median", "mode")
METHODS = GS + ("sweep", "zero")
FIELDS = ("depth_m", "depth_ae_m", "coverage", "mae_m", "rmse_m", "bias_m",
          "slope_mae_deg", "image_rmse", "edge_fraction")
CACHE = {"case", "signature", "fit_seconds", "peak_vram_bytes", "images", "fitted",
         "opacity", "spread_m", "mean_m", "median_m", "mode_m"}


class Key(NamedTuple):
    texture: int
    views: str
    diameter_m: int
    kind: str
    init: int

    @property
    def tag(self):
        return "t{}_{}_d{}_{}_f{}".format(*self)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan(cfg):
    seen = set()
    for role, labels in cfg["roles"].items():
        for label in labels:
            require(re.fullmatch("texture-(0|[1-9][0-9]*)", label) and label not in seen,
                    f"duplicate or noncanonical {role} label {label}")
            seen.add(label)
    keys = []
    for label, view, d, kind in itertools.product(cfg["roles"]["evaluation"], cfg["views"],
                                                  cfg["diameter_m"], cfg["kinds"]):
        repeat = view in cfg["repeats_for"] and d == cfg["repeat_diameter_m"]
        keys.extend(Key(int(label[8:]), view, d, kind, seed)
                    for seed in (cfg["fits"] if repeat else cfg["fits"][:1]))
    require(len(set(keys)) == len(keys) == 336, "expected the original 336 E001 v1 fits")
    return keys


def verify_files(root):
    out = root / OUTPUT
    m = read_json(out / "manifest.json")
    cfg = read_json(root / CONFIG)
    require(cfg["id"] == m["id"] == "E001" and cfg["kind"] == m["kind"] == "simulation"
            and cfg["version"] == 1 and m["dirty_inputs"] is False, "unexpected protocol")
    require((cfg["primary"]["kind"], cfg["primary"]["views"], cfg["fits"][0]) ==
            ("P", "wide", 11), "primary definition changed")
    for base, section, names in ((root, "inputs", {CONFIG, *(SRC + f for f in CODE)}),
                                  (out, "outputs", {"trials.csv", "summary.json"})):
        require(set(m[section]) == names, f"unexpected {section} list")
        for name in names:
            require(sha(base / name) == m[section][name], f"digest mismatch {name}")
    files = {f: m["inputs"][SRC + f] for f in CODE[:3]}
    sig_record = dict(cfg=cfg, files=files, device=m["run"]["device"],
                      torch=m["run"]["torch"], numpy=m["environment"]["numpy"])
    text = json.dumps(sig_record, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    signature = hashlib.sha256(text.encode()).hexdigest()
    require(signature == m["run"]["cache_signature"], "invalid configuration signature")
    keys = plan(cfg)
    cache = out / "cache"
    require({p.stem for p in cache.glob("*.npz")} == {k.tag for k in keys}, "cache set")
    require(m["rows"] == len(keys) * len(METHODS), "manifest row count")
    checks = dict(revision=m["revision"], manifest_sha256=sha(out / "manifest.json"),
                  protocol_sha256={f: sha(root / PROTOCOLS / f) for f in DOCS},
                  source_env=m["environment"], cache_signature=signature)
    return cfg, keys, checks, m


def trial_table(path, keys):
    result = {}
    with path.open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = {*Key._fields, "method", "truth_m", "strict_status", "n_floor", "n_rim",
                   "n_common", "measured", *FIELDS}
        require(len(reader.fieldnames) == len(columns) and set(reader.fieldnames) == columns,
                "trial schema mismatch")
        for r in reader:
            require(None not in r and None not in r.values(), "malformed trial row")
            k = Key(int(r["texture"]), r["views"], int(r["diameter_m"]), r["kind"], int(r["init"]))
            index = (k, r["method"])
            require(index not in result, f"duplicated row {index}")
            result[index] = r
    require(set(result) == set(itertools.product(keys, METHODS)), "trial membership")
    return result


def read_cache(file, key, cfg, signature):
    with np.load(file, allow_pickle=False) as src:
        require(set(src.files) == CACHE, f"unrecognized cache fields {file.name}")
        arrays = {f: src[f] for f in CACHE}
    require(str(arrays["signature"]) == signature and str(arrays["case"]) == key.tag,
            f"wrong key or signature {file.name}")
    for f in (*[k + "_m" for k in GS], "opacity", "spread_m", "images", "fitted"):
        arr = arrays[f]
        extra = (len(cfg["views"][key.views]),) if f in ("images", "fitted") else ()
        require(arr.shape == extra + (cfg["n"],) * 2 and arr.dtype == np.float32
                and np.isfinite(arr).all(), f"bad {key} {f}")
    for f in ("opacity", "images", "fitted"):
        require(arrays[f].min() >= 0 and arrays[f].max() <= 1, f"range {key} {f}")
    require(arrays["spread_m"].min() >= 0 and 0 < arrays["fit_seconds"] < np.inf, str(key))
    return arrays


def terrain(cfg, seed, d):
    """Regenerate the texture and analytic field independently from each case label."""
    n, step = cfg["n"], cfg["gsd_m"]
    rng = np.random.Generator(np.random.PCG64(seed))
    texture = gaussian_filter(rng.standard_normal((3*n, 3*n)), 0.8, mode="wrap")
    albedo = np.clip(0.5 + 0.5 * cfg["texture_sd"] * texture / texture.std(), 0.25, 0.67)
    cx, cy = step * rng.uniform(-0.65, 0.65, 2)
    u = (np.arange(n) - (n-1)/2) * step
    radius = d / 2
    x, y = u - cx, u[:, None] - cy
    r = np.hypot(x, y) / radius
    truth = relief(r, cfg["depth_ratio"] * d)
    floor = r <= cfg["floor_radius_ratio"]
    lo, hi = cfg["rim_band"]
    rim = (r >= lo) & (r <= hi)
    sector = (np.degrees(np.arctan2(y, x)) % 360 // 45).astype(int) % 8
    cut = slice(cfg["margin_px"], -cfg["margin_px"])
    for zone in (floor, rim):
        require(zone.sum() == zone[cut, cut].sum() > 0, "clipped or empty zone")
    return (cx, cy, albedo), tuple(a[cut, cut] for a in (truth, floor, rim, sector))


def relief(r, h):
    return h * (0.09 * np.exp(-0.5 * ((r - 1) / 0.14)**2) - np.maximum(1-r*r, 0)**2)


def clean_frame(cfg, scene, d, angle, kind, *, replay_stop=False):
    """Use fixed-point inverse projection and explicit periodic bilinear sampling."""
    cx, cy, texture = scene
    n, k, step = cfg["n"], cfg["subpixels"], cfg["gsd_m"]
    a, elev, az = radians(angle), radians(cfg["sun_elevation_deg"]), radians(-27)
    u = (np.arange(n*k) - (n*k-1)/2) * step / k
    y, x0 = u[:, None], u / cos(a)
    x = x0
    h = d * cfg["depth_ratio"]
    if kind == "P" and replay_stop:
        # Diagnostic only. Isolate the effect of the original Newton stop on
        # the first rounded pixel disagreement. Never used for trial scoring.
        for _ in range(12):
            r = 2*np.hypot(x-cx, y-cy)/d
            residual = x*cos(a) - relief(r, h)*sin(a) - u
            if np.max(abs(residual)) < 1e-10:
                break
            derivative = (2*h/d) * (4*r*np.maximum(1-r*r, 0)
                                    - 0.09*(r-1)/0.14**2 * np.exp(-0.5*((r-1)/0.14)**2))
            x = x - residual / (cos(a) - sin(a)*derivative*(x-cx)/(r*d/2))
        else:
            raise ArithmeticError("Newton diagnostic did not converge")
    elif kind == "P":
        for _ in range(16):
            new = x0 + tan(a) * relief(2*np.hypot(x-cx, y-cy)/d, h)
            if np.max(abs(new-x)) < 1e-12:
                x = new
                break
            x = new
        else:
            raise ArithmeticError("inverse projection did not converge")

    def axis(coord):
        value = coord / step + (len(texture)-1)/2
        i = np.floor(value).astype(int)
        return i % len(texture), (i+1) % len(texture), value - i

    left, right, tx = axis(x)
    top, bot, ty = axis(y)
    value = ((1-ty) * ((1-tx)*texture[top, left] + tx*texture[top, right])
             + ty * ((1-tx)*texture[bot, left] + tx*texture[bot, right]))
    if kind == "F":
        value *= sin(elev)
    else:
        r = 2*np.hypot(x-cx, y-cy)/d
        dz = (2*h/d) * (4*r*np.maximum(1-r*r, 0)
                        - 0.09*(r-1)/0.14**2 * np.exp(-0.5*((r-1)/0.14)**2))
        dot = ((x-cx)*cos(az) + (y-cy)*sin(az)) / (r*d/2)
        value *= np.maximum(0., sin(elev) - cos(elev)*dz*dot) / np.hypot(1, dz)
    pixels = sum(value[i::k, j::k] for i in range(k) for j in range(k)) / (k*k)
    return gaussian_filter(pixels, cfg["detector_sigma_px"], mode="reflect")


def sweep_crop(cfg, images, angles):
    """Fit clamped cubic splines directly. Evaluate centred variance via integral sums."""
    par = cfg["stereo"]
    m = cfg["margin_px"]
    n, width, step = cfg["n"], par["window"], cfg["gsd_m"]
    start = m - width//2
    extent = par["max_abs_m"]
    z = np.linspace(-extent, extent, 1+round(2*extent/par["increment_m"]))
    cx = (n-1)/2
    cols = np.arange(start, n-start)
    stack = []
    for view, angle in zip(images, angles, strict=True):
        a = radians(angle)
        u = cx + (cols - cx) * cos(a) - z[:, None] * sin(a)/step
        require(u.min() >= 0 and u.max() <= n-1, "sweep sensor boundary")
        cubic = CubicSpline(np.arange(n), view[start:-start], axis=1, bc_type="clamped")
        stack.append(cubic(u).transpose(1, 0, 2))
    cost = np.var(stack, axis=0)
    s = np.pad(cost, ((0, 0), (1, 0), (1, 0))).cumsum(1).cumsum(2)
    score = (s[:, width:, width:] - s[:, :-width, width:]
             - s[:, width:, :-width] + s[:, :-width, :-width]) / width**2
    best, second = np.partition(score, 1, axis=0)[:2]
    return np.where(second - best > 1e-15, z[score.argmin(axis=0)], np.nan)


def gate(zones, valid, fraction):
    floor, rim, sector = zones
    nf, nr = int(valid[floor].sum()), int(valid[rim].sum())
    support = min(nf/int(floor.sum()), nr/int(rim.sum()))
    counts = np.bincount(sector[rim & valid], minlength=8)
    status = ("low_coverage" if support < 0.8 else
              "sparse" if nf < 9 or counts.min() < 3 else "ok")
    return support >= fraction, status, nf, nr


def depth(z, zones, valid):
    floor, rim, _ = zones
    return float(np.median(z[rim & valid]) - np.median(z[floor & valid]))


def slope(z, valid, step):
    cross = (valid[1:-1, 1:-1] & valid[1:-1, 2:] & valid[1:-1, :-2]
             & valid[:-2, 1:-1] & valid[2:, 1:-1])
    dy, dx = np.gradient(np.where(valid, z.astype(float), 0.), step)
    return np.rad2deg(np.arctan(np.hypot(dx, dy)))[1:-1, 1:-1][cross]


def assess(cfg, key, arrays, sweep, geometry):
    m = cfg["margin_px"]
    cut = np.s_[m:-m, m:-m]
    gt, *zones = geometry
    if key.kind != "P":
        gt = np.zeros_like(gt)
    mask_g = arrays["opacity"][cut] >= cfg["opacity_threshold"]
    maps = {f: np.where(mask_g, arrays[f + "_m"][cut], np.nan) for f in GS}
    maps.update(sweep=sweep, zero=np.zeros_like(gt))
    mask = np.isfinite(np.stack(list(maps.values()))).all(axis=0)
    frac = cfg["require_region_fraction"]
    ready, status, nf, nr = gate(zones, mask, frac)
    ref = depth(gt, zones, mask) if ready else None
    all_valid = np.ones_like(mask)
    full_ref = depth(gt, zones, all_valid)
    angle = slope(gt, mask, cfg["gsd_m"])
    imerr = float(np.sqrt(np.mean((arrays["fitted"].astype(float) - arrays["images"])**2)))
    rows, own = {}, {}
    for method, z in maps.items():
        valid = np.isfinite(z)
        est = depth(z, zones, mask) if ready else None
        e = z[mask] - gt[mask]
        dz = slope(z, mask, cfg["gsd_m"]) - angle
        at_edge = abs(z[mask]) >= cfg["stereo"]["max_abs_m"] - 1e-8
        rows[method] = dict(
            truth_m=ref, depth_m=est, depth_ae_m=abs(est-ref) if ready else None,
            measured=int(ready), strict_status=status, n_floor=nf, n_rim=nr,
            n_common=int(mask.sum()), coverage=float(valid.mean()),
            bias_m=float(e.mean()), mae_m=float(abs(e).mean()),
            rmse_m=float(np.sqrt(np.mean(e*e))), slope_mae_deg=float(abs(dz).mean()),
            image_rmse=imerr if method in GS else None,
            edge_fraction=float(at_edge.mean()) if method == "sweep" else None,
        )
        own[method] = (depth(z, zones, valid) if gate(zones, valid, frac)[0] else None)
    floor, rim, _ = zones
    sq = (arrays["fitted"].astype(float) - arrays["images"])**2
    inside = sq[:, m:-m, m:-m]
    return dict(rows=rows, own=own, full_ref=full_ref, mask=mask, gt=gt, maps=maps,
                inner_rmse=float(np.sqrt(inside.mean())),
                outer_col_share=float(sq[:, :, [0, -1]].sum() / sq.sum()),
                zones=zones, floor=int(floor.sum()), rim=int(rim.sum()),
                n_slope=len(angle), opacity_only=np.array_equal(mask_g, mask))


def verify_row(row, actual, key, errors):
    for name, value in row.items():
        text = actual[name]
        if isinstance(value, float):
            same = isclose(value, float(text), abs_tol=2e-11, rel_tol=6e-12) if text else False
            if same:
                errors[name] = max(errors.get(name, 0.), abs(float(text)-value))
        else:
            same = text == ("" if value is None else str(value))
        require(same, f"{key} {name} expected {value}, found {text!r}")


def reconstruct(root: Path):
    cfg, keys, checks, manifest = verify_files(root)
    out = root / OUTPUT
    trials = trial_table(out / "trials.csv", keys)
    audited, errors = {}, {}
    # Reuse scene components only within one texture.
    last = None
    times, peaks = [], []
    image_max, image_changes, different, pixels = 0., 0, 0, 0
    cache_index = hashlib.sha256()
    image_pixels = max_ulp = 0
    first_mismatch = None
    for key in sorted(keys):
        if key.texture != last:
            last = key.texture
            surfaces, frames, seen = {}, {}, {}
        file = out / "cache" / (key.tag + ".npz")
        cache_index.update(f"{file.name} {sha(file)}\n".encode())
        data = read_cache(file, key, cfg, checks["cache_signature"])
        times.append(float(data["fit_seconds"]))
        peaks.append(int(data["peak_vram_bytes"]))
        d = key.diameter_m
        if d not in surfaces:
            surfaces[d] = terrain(cfg, key.texture, d)
        scene, geometry = surfaces[d]
        angles = cfg["views"][key.views]
        images = data["images"]
        label = key[:-1]
        if label not in seen:
            clean = []
            for a in angles:
                frame_id = (d, a, key.kind)
                if frame_id not in frames:
                    frames[frame_id] = clean_frame(cfg, scene, d, a, key.kind)
                clean.append(frames[frame_id])
            stream = [key.texture, d, list(cfg["views"]).index(key.views), 123]
            noise = np.random.default_rng(stream).normal(0, cfg["noise_sd"], images.shape)
            rebuilt = np.clip(np.array(clean) + noise, 0, 1).astype("f4")
            image_max = max(image_max, float(abs(rebuilt-images).max()))
            image_pixels += images.size
            image_changes += np.count_nonzero(rebuilt != images)
            if np.any(rebuilt != images):
                loc = tuple(np.argwhere(rebuilt != images)[0])
                ulp = int(abs(rebuilt.view("i4") - images.view("i4")).max())
                max_ulp = max(ulp, max_ulp)
                if first_mismatch is None:
                    frame, i, j = loc
                    alt = clean_frame(cfg, scene, d, angles[frame], key.kind, replay_stop=True)
                    first_mismatch = dict(
                        case=key.tag, index=list(map(int, loc)), saved=float(images[loc]),
                        audit=float(rebuilt[loc]), before_rounding=float(clean[frame][i, j]+noise[loc]),
                        newton_before_rounding=float(alt[i, j]+noise[loc]),
                        newton_rounded=float(np.float32(alt[i, j]+noise[loc])),
                    )
            require(np.max(abs(rebuilt-images)) <= 6e-8, f"input mismatch {key}")
            seen[label] = images, sweep_crop(cfg, images, angles)
        original, sweep = seen[label]
        require(np.array_equal(original, images), f"repeat changed observations {key}")
        stat = assess(cfg, key, data, sweep, geometry)
        for method, row in stat["rows"].items():
            verify_row(row, trials[key, method], (key, method), errors)
        mask = stat["mask"]
        different += np.count_nonzero(stat["maps"]["median"][mask] != stat["maps"]["mode"][mask])
        pixels += int(mask.sum())
        audited[key] = stat
    require(round(sum(times), 3) == manifest["run"]["sum_fit_seconds"]
            and max(peaks) == manifest["run"]["peak_vram_bytes"], "runtime metadata")
    checks.update(cache_count=len(keys), observations=len({k[:-1] for k in keys}),
                  trial_rows=len(trials), cache_index_sha256=cache_index.hexdigest(),
                  max_abs_discrepancy=errors, input_max_absolute=image_max,
                  input_different_pixels=image_changes, input_pixels=image_pixels,
                  max_ulp=max_ulp, first_mismatch=first_mismatch, fit_seconds_sum=round(sum(times), 3),
                  support_explained_by_opacity=sum(int(v["opacity_only"]) for v in audited.values()),
                  median_mode_different=different, common_pixels=pixels)
    return cfg, audited, checks, read_json(out / "summary.json")
