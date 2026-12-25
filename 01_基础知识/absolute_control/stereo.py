"""Fixed plane sweep at external planimetric locations. No elevation used as a target or prior."""
from collections import Counter
from itertools import product

import numpy as np
from scipy.ndimage import map_coordinates

import controls as ct

H0 = -1930.
LEVELS = np.arange(-1970., -1889.99, .25)
LATTICE = np.arange(-8., 8.01, .5)
CORNERS = np.array(list(product([-8., 8.], [-8., 8.], [-40., -20., 0., 20., 40.])))
PIDS = list(ct.PICKS)


def site_id(r):
    return (r["orbit"], r["record"], r["spot"])


def coverage(pb, cams, imgs, candidates, check_radii=None):
    """Use the fixed sphere in prediction. Measured radii only serve as a later check."""
    keep = {}
    for key, (lat, lon) in candidates.items():
        center = pb.geocentric(lat, lon, pb.R0 + H0 if check_radii is None else check_radii[key])
        for p in PIDS:
            u, v = cams[p].project(center)
            img, start = imgs[p]
            if not (cams[p].inside(u, v) and -.5 <= v-start < len(img)-.5):
                break
        else:
            keep[key] = center
    return keep


def warp(camera, image, center, basis):
    """Local tangent-plane grid -> CDR. Check corners at five levels by pushbroom projection."""
    img, start = image
    origin = np.array(camera.project(center))
    jac = np.column_stack([np.subtract(camera.project(center+d), camera.project(center-d))*.5
                           for d in basis.T])
    # A first-order model exceeds 0.05 px at some corners. Include the z^2 term.
    high_low = np.array([camera.project(center+dz*basis[:, 2]) for dz in (-40., 40.)])
    quadratic = (high_low.mean(axis=0)-origin)/40**2
    vertices = origin + CORNERS @ jac.T + CORNERS[:, 2:3]**2*quadratic
    check = np.array([camera.project(center + basis @ d) for d in CORNERS])
    max_error = np.max(np.linalg.norm(check-vertices, axis=1))
    if max_error > .05:
        raise ValueError("corner check exceeds 0.05 px")
    # Same support for both windows at all heights, with an extra pixel inside the good strip.
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    if (low[0] < camera.span[0]+1 or high[0] > camera.span[1]-2 or
            low[1] < start+1 or high[1] > start+len(img)-2):
        return None, max_error
    local = img[int(low[1])-start:int(high[1])-start+2, int(low[0]):int(high[0])+2]
    if local.min() < -32752:
        raise ValueError("invalid DN in sweep")
    z = LEVELS[:, None, None] - H0
    e, n = np.meshgrid(LATTICE, LATTICE)
    u, v = [b + j[0]*e + j[1]*n + j[2]*z + a*z*z for b, j, a in zip(origin, jac, quadratic)]
    return map_coordinates(img, [v-start, u], order=1, output=float, prefilter=False), max_error


def match(patches, radius):
    i = int((8-radius)/.5)
    size = len(LATTICE)-i
    normalized = []
    for patch in patches:
        x = patch[:, i:size, i:size].reshape(len(LEVELS), -1)
        y = x-x.mean(axis=1, keepdims=True)
        den = np.linalg.norm(y, axis=1, keepdims=True)
        if np.any(den <= 0):
            raise ValueError("flat patch")
        normalized.append(y/den)
    scores = np.sum(normalized[0]*normalized[1], axis=1)
    k = np.argmax(scores)
    h = LEVELS[k]
    margin = scores[k]-scores[np.abs(LEVELS-h) >= 3].max()
    if h-LEVELS[0] <= 1 or LEVELS[-1]-h <= 1:
        status = "edge"
    elif scores[k] < .65:
        status = "weak"
    elif margin < .05:
        status = "ambiguous"
    else:
        status = "ok"
    return dict(h=h, zncc=scores[k], margin=margin, status=status)


def predict(cams, imgs, centers):
    errors, out = [], []
    for key, center in centers.items():
        up = center / np.linalg.norm(center)
        east = np.cross([0., 0., 1.], up)
        east /= np.linalg.norm(east)
        frame = np.column_stack((east, np.cross(up, east), up))
        pair = [warp(cams[p], imgs[p], center, frame) for p in PIDS]
        patches, errs = zip(*pair)
        errors.extend(errs)
        if any(p is None for p in patches):
            continue
        for radius in (8, 4):
            out.append(dict(orbit=key[0], record=key[1], spot=key[2], radius=radius,
                            **match(patches, radius)))
    return out, max(errors)


def compare(rows, stats):
    selected = [r for r in rows if r["status"] == "ok"]
    joint = [r for r in selected if r["a"] is not None]
    orbits = {}
    for orbit in sorted({r["orbit"] for r in selected}, key=int):
        z = [r for r in selected if r["orbit"] == orbit]
        common = [r for r in z if r["a"] is not None]
        orbits[orbit] = dict(n=len(z), frames=len(set(r["record"] for r in z)),
                             median_m=np.median([r["h"]-r["lola"] for r in z]),
                             common_n=len(common),
                             common_sweep_minus_a_m=np.median([r["h"]-r["a"] for r in common]),
                             common_a_minus_lola_m=np.median([r["a"]-r["lola"] for r in common]))
    return dict(counts=dict(Counter(r["status"] for r in rows)),
                all_peak_minus_lola_m=stats([r["h"]-r["lola"] for r in rows]),
                sweep_minus_lola_m=stats([r["h"]-r["lola"] for r in selected]),
                leave_one_track_out_m={o: np.median([r["h"]-r["lola"] for r in selected if r["orbit"] != o])
                                       for o in orbits},
                track_equal_m=stats([r["median_m"] for r in orbits.values()]),
                orbits=orbits, common=dict(
                    sweep_minus_lola_m=stats([r["h"]-r["lola"] for r in joint]),
                    sweep_minus_a_m=stats([r["h"]-r["a"] for r in joint]),
                    a_minus_lola_m=stats([r["a"]-r["lola"] for r in joint])))


def sweep(pb, cams, imgs, points, terrain, stats):
    excluded = {"7293", "7294", "18569", "18570"}
    pool = {site_id(r): r for r in points if .64 <= float(r["lat_n"]) <= .71 and r["orbit"] not in excluded}
    candidates = {k: (float(r["lat_n"]), float(r["lon_e"])) for k, r in pool.items()}
    centers = coverage(pb, cams, imgs, candidates)
    rows, err = predict(cams, imgs, centers)
    radii = {d: {site_id(r): r["h"] for r in rows if r["radius"] == d and r["status"] == "ok"}
             for d in (4, 8)}
    overlap = radii[4].keys() & radii[8].keys()
    dh = [radii[4][k]-radii[8][k] for k in sorted(overlap)]
    # Reference elevations first enter here, after both windows and acceptance have been frozen.
    for r in rows:
        key = site_id(r)
        r["lola"] = (int(pool[key]["radius_mm"])-1737400000)/1000
        r["a"] = terrain.height(*candidates[key])
    old = coverage(pb, cams, imgs, candidates, {k: r["radius_mm"]/1000 for k, r in pool.items()})
    report = dict(n_candidates=len(pool), n_centers=len(centers), n_full_support=len(rows)//2,
                  smaller_minus_larger_m=stats(dh),
                  n_different_center_ids=len(old.keys() ^ centers.keys()), max_corner_px=err,
                  windows={str(d): compare([r for r in rows if r["radius"] == d], stats) for d in (8, 4)})
    return report, rows, [pool[k] for k in old]
