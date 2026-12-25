"""R001. Independent SPICE ray construction and closed-form intersection on fixed observations."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from surface import DATA, R, LM, check, eqc, rdr, read, report, rows, terrain, verify

ORB = DATA/"orbit"
IMG = DATA/"imagery"
ME = "MOON_ME_DE421"
RIGHT = ["M150361817RC", "M150368601RC", "M1129340193RC", "M1129347305RC"]


def in_lm(longitude, latitude):
    x, y = eqc(longitude, latitude)
    c = (x+4748754)/4-LM[1]
    r = (37496-y)/4-LM[0]
    return (c >= 0) & (c < 256) & (r >= 0) & (r < 256)


def inputs(folder):
    """Use real strip and label bytes. Fall back to standalone .raw/.lbl if full IMG absent."""
    scenes = {s["PRODUCT_ID"]: s for s in rows(ORB/"scenes.csv")}
    labels, strips, images = {}, {}, {}
    for row in rows(IMG/"strips.csv"):
        pid = row["product"]
        start, stop = int(row["first_line"]), int(row["stop_line"])
        scene = scenes[pid]
        src = folder/(pid+".IMG")
        if src.exists():
            with src.open("rb") as f:
                head = f.read(int(scene["label_bytes"]))
                f.seek(5064 + start*10128)
                raw = f.read((stop-start)*10128)
        else:
            head = (folder/(pid+".lbl")).read_bytes()
            raw = (folder/f"{pid}.{start}.512.raw").read_bytes()
        check(hashlib.sha256(head).hexdigest() == scene["label_sha256"], pid+" label")
        check(hashlib.sha256(raw).hexdigest() == row["sha256"], pid+" strip")
        fields = {}
        for line in head.decode("ascii").splitlines():
            key, sep, val = line.partition("=")
            if sep:
                fields[key.strip()] = val.strip().strip('"')
        for key in ("PRODUCT_ID", "ORBIT_NUMBER", "LRO:SPACECRAFT_CLOCK_PREROLL_COUNT",
                    "LINE_EXPOSURE_DURATION", "FRAME_ID"):
            check(fields[key] == scene[key], pid+" "+key)
        dn = np.frombuffer(raw, dtype="<i2").reshape(-1, 5064)
        valid = dn >= int(fields["VALID_MINIMUM"])
        col = np.where(valid.all(axis=0))[0]
        check(np.array_equal(col, np.arange(int(row["first_valid_sample"]), int(row["last_valid_sample"])+1))
              and valid.sum() == len(col)*len(dn) == int(row["valid"]), "strip mask")
        check(abs(np.median(dn[valid])*float(fields["SCALING_FACTOR"])-float(row["p50_iof"])) < 1e-8, pid)
        strips[pid] = np.array([col[0]-.5, col[-1]+.5, start-.5, stop-.5])
        labels[pid] = fields
        if pid in RIGHT[:2]:
            frame = dn.astype(np.float32)
            frame[~valid] = np.nan
            frame *= float(fields["SCALING_FACTOR"])
            images[pid] = frame
    return labels, strips, images


class Camera:
    def __init__(self, pid, fields):
        left = pid.endswith("LC")
        self.frame = "LRO_LROCNACL" if left else "LRO_LROCNACR"
        self.f, self.k, self.ds, self.s0 = ((699.62, 1.81e-5, 0.007, 2547) if left
                                           else (701.57, 1.83e-5, -0.007, 2495))
        clk = fields["LRO:SPACECRAFT_CLOCK_PREROLL_COUNT"]
        self.t0 = sp.sct2e(-85, sp.scencd(-85, clk))
        self.dt = float(fields["LINE_EXPOSURE_DURATION"].split()[0])*0.0010045

    def pose(self, line):
        et = self.t0 + 1024.5*self.dt + line*self.dt
        center = sp.spkgeo(-85, et, ME, 301)[0][:3]*1000
        return center, sp.pxform(ME, self.frame, et)

    def ray(self, s, l):
        c, w = self.pose(l)
        y = (s-self.s0)*self.ds
        v = w.T @ [0, y/(1+self.k*y*y), self.f]
        return c, v/np.linalg.norm(v)

    def project(self, xyz, guess):
        # Local secant iteration on along-track focal plane, initialized at strip center.
        def plane(line):
            c, w = self.pose(line)
            return w @ (xyz-c)
        l0, line = guess-100, guess
        prev = plane(l0)[0]
        for _ in range(10):
            x, y, z = plane(line)
            if abs(x) < 0.00025:
                break
            l0, line = line, line - x*(line-l0)/(x-prev)
            prev = x
        check(0 <= line < 52224 and z > 0 and abs(x) < 0.00025, "projection")
        yu = self.f*y/z
        yd = yu
        for _ in range(10):
            yd = yu*(1+self.k*yd*yd)
        check(abs(yd/(1+self.k*yd*yd)-yu) < 1e-7, "distortion")
        return np.array([self.s0+yd/self.ds, line])


def meet(first, second):
    a, u = first
    b, v = second
    h = u @ v
    i, j = (b-a) @ u, (b-a) @ v
    ta, tb = (i-h*j)/(1-h*h), (h*i-j)/(1-h*h)
    check(ta > 0 and tb > 0 and h < 0.99999, "ray geometry")
    xyz = (a+b+ta*u+tb*v)/2
    gap = abs((b-a) @ np.cross(u, v))/math.sqrt(1-h*h)
    return xyz, gap, math.degrees(math.acos(h))


def solve(cameras, table, sample, perturb=0):
    pairs = []
    for r in table:
        a, b = cameras[r["view1"]], cameras[r["view2"]]
        s, l, u, v = [float(r[k]) for k in ("sample1", "line1", "sample2", "line2")]
        xyz, gap, angle = meet(a.ray(s, l), b.ray(u+perturb, v))
        x, y, z = xyz
        lon = math.degrees(math.atan2(y, x))
        lat = math.degrees(math.atan2(z, math.hypot(x, y)))
        pairs.append([lon, lat, np.linalg.norm(xyz)-R, gap, angle])
    result = np.array(pairs)
    dz = result[:, 2] - sample(*eqc(*result[:, :2].T))[0]
    return np.column_stack([result, dz])


def compare(cameras, sample, solution):
    ties = rows(IMG/"tie_points.csv")
    z = solve(cameras, ties, sample)
    ref = read(ORB/"results/geometry.json")[solution]["pairs"]
    out = {}
    for group in ref:
        name = group["views"][0][:-2]+"_"+"".join(v[-2] for v in group["views"])
        selector = [group["views"] == [t["view1"], t["view2"]] for t in ties]
        subset = z[selector]
        check(len(subset) == group["n"] and np.isfinite(subset[:, 5]).sum() == group["n_dtm"], name)
        for k, col in enumerate(["height_m", "gap_m", "angle_deg", "minus_dtm_m"], 2):
            np.testing.assert_allclose(np.nanpercentile(subset[:, k], [10, 50, 90]), group[col],
                                       atol=1e-6, rtol=0)
        out[name] = dict(n=len(subset), n_dtm=group["n_dtm"], median_gap_angle_dz=np.nanmedian(subset[:, 3:], axis=0).tolist())
    if solution == "grail":
        pts = rows(ORB/"results/grail_points.csv")
        ref = np.array([[float(p[k] or "nan") for k in ("lon_e_deg", "lat_deg", "height_m",
                         "gap_m", "angle_deg", "minus_dtm_m")] for p in pts])
        np.testing.assert_allclose(z, ref, atol=2e-7, rtol=0, equal_nan=True)
    rr = [t for t in ties if [t["view1"], t["view2"]] == RIGHT[:2]]
    return out, z, rr


def transfer(cams, strips):
    tracks = rows(IMG/"joint_tracks.csv")
    missing = [int(t["track_id"]) for t in tracks if "01" not in t["pairs"].split("|")]
    check(len(set(t["track_id"] for t in tracks)) == len(tracks), "duplicate track")
    errors = []
    for t in tracks:
        uv = [np.array([float(t[p+"_sample"]), float(t[p+"_line"])]) for p in RIGHT]
        xyz = meet(*(cams[p].ray(*pt) for p, pt in zip(RIGHT[:2], uv[:2])))[0]
        errors.append([pt - cams[p].project(xyz, np.mean(strips[p][2:]))
                       for p, pt in zip(RIGHT[2:], uv[2:])])
    delta = np.array(errors)
    ref = np.array([[float(r["obs_minus_pred_s_px"]), float(r["obs_minus_pred_l_px"])]
                    for r in rows(ORB/"results/grail_cross_year.csv")]).reshape(delta.shape)
    max_err = np.max(np.abs(delta-ref))
    check(max_err < 0.001, "transfer error")
    norm = np.linalg.norm(delta, axis=-1)
    subset = [int(t["track_id"]) not in missing for t in tracks]
    # Replay only the four-view WE median translation, under the published train IDs.
    # Track 18 is the duplicate-proximity exclusion, not a decision based on errors.
    s = np.array([float(t[RIGHT[0]+"_sample"]) for t in tracks])
    ids = np.array([int(t["track_id"]) for t in tracks])
    train = (s >= 2112) & (s < 3264) & (ids != 18)
    test = (s < 2048) | (s >= 3328)
    check(train.sum() == 12 and test.sum() == 10, "WE split")
    shift = np.median(delta[train], axis=0)
    after = np.linalg.norm(delta[test]-shift, axis=-1)
    return dict(n=len(tracks), no_pair_01=missing, max_coordinate_diff_px=max_err,
                WE_train=ids[train].tolist(), WE_test=ids[test].tolist(), shift_px=shift.tolist(),
                WE_median_px=np.median(after, axis=0).tolist(), WE_le_1px=(after <= 1).sum(axis=0).tolist(),
                median_px=np.median(norm, axis=0).tolist(),
                median_with_pair_01_px=np.median(norm[subset], axis=0).tolist(),
                median_all_edges_px=np.median(norm[[t["edges"] == "6" for t in tracks]], axis=0).tolist())


def coverage(cams, strips, points, ok, rr):
    orbit, rec, spot, lon, lat, rad, off = points.T
    exclude = {7293, 7294, 18569, 18570}
    valid = (lat >= .64) & (lat <= .71) & ~np.isin(orbit, list(exclude))
    east, north = np.radians(lon[valid]), np.radians(lat[valid])
    xyz = rad[valid, None]*np.column_stack([np.cos(north)*np.cos(east),
                                          np.cos(north)*np.sin(east), np.sin(north)])
    uv = np.array([[cams[p].project(x, np.mean(strips[p][2:])) for p in RIGHT] for x in xyz])
    bounds = np.stack([strips[p] for p in RIGHT])
    margin = np.minimum(uv-bounds[:, [0, 2]], bounds[:, [1, 3]]-uv).min(axis=2)
    lm = in_lm(lon[valid], lat[valid])
    expected = read(ORB/"results/lola_strips.json")
    check(len(xyz) == expected["candidate_points"], "candidates")
    image_points = np.array([[float(r[k]) for k in ("sample1", "line1")] for r in rr])
    hull = Delaunay(image_points)
    inside = hull.find_simplex(uv[:, 0]) >= 0
    dist = cKDTree(image_points).query(uv[:, 0])[0]
    counts = dict(candidate_points=len(xyz))
    for which, ix in (("both_2011", [0, 1]), ("both_2013", [2, 3]), ("all_four", [0, 1, 2, 3])):
        m = margin[:, ix].min(axis=1)
        mask = m >= 0
        chosen = points[valid][mask]
        orbit_n = {str(int(o)): int((chosen[:, 0] == o).sum()) for o in np.unique(chosen[:, 0])}
        target = expected[which]
        check(len(chosen) == target["n"] and orbit_n == target["orbits"] and
              ok[valid][mask].sum() == target["dtm_conf_pass"], which)
        low = mask & (off[valid] <= 2)
        local = mask & lm
        counts[which] = dict(n=mask.sum(), frames=len(np.unique(chosen[:, :2], axis=0)),
                             lm_orbits=np.unique(orbit[valid][local]).astype(int).tolist(),
                             lm_ok=(local & ok[valid]).sum(),
                             lm_frames=len(np.unique(points[valid][local, :2], axis=0)),
                             lm_keys=np.unique(points[valid][local, :2], axis=0).astype(int).tolist(),
                             n_orbits=len(orbit_n), dtm_ok=ok[valid][mask].sum(),
                             lm=(mask & lm).sum(), inset12px=(m >= 12).sum(), low=low.sum(),
                             low_n_frames=len(np.unique(points[valid][low, :2], axis=0)),
                             low_orbits=np.unique(orbit[valid][low]).astype(int).tolist(),
                             low_in_lm=(low & lm).sum())
        if which != "both_2013":
            dx = eqc(lon[valid][low], lat[valid][low])[0] - (-4748754+4*(LM[1]+256))
            counts[which].update(in_2011_hull=(inside & mask).sum(), low_in_hull=(inside & low).sum(),
                                 lm_in_hull=(inside & local).sum(), lm_off_deg=[off[valid][local].min(), off[valid][local].max()],
                                 low_east_of_lm_m=[dx.min(), dx.max()],
                                 low_keys=np.unique(points[valid][low, :2], axis=0).astype(int).tolist(),
                                 low_nearest_tie_px_range=[dist[low].min(), dist[low].max()])
    return counts


def rematch(images, strips, cameras, sample, rr):
    """Replay RR 2011 from the CDR bytes to inspect selection, not to find better settings."""
    import cv2 as cv
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    cv.setRNGSeed(9301)
    keypoints, descriptors = [], []
    for pid, scale in zip(RIGHT, (.75, 1.)):
        img = images[pid]
        ok = np.isfinite(img)
        lo, hi = np.percentile(img[ok], [1, 99])
        values = np.where(ok, img, np.nanmedian(img))
        byte = np.clip((values-lo)*(255/(hi-lo)), 0, 255).astype(np.uint8)
        h, w = img.shape
        width = round(w*scale)
        data = cv.resize(byte, (width, h), interpolation=cv.INTER_AREA)
        mask = cv.resize(ok.astype(np.uint8), (width, h), interpolation=cv.INTER_NEAREST)
        mask = cv.erode(mask, np.ones((33, 33), np.uint8), borderType=cv.BORDER_CONSTANT, borderValue=0)
        kp, desc = cv.SIFT_create(contrastThreshold=.05).detectAndCompute(data, mask)
        pts = np.array([k.pt for k in kp])
        pts[:, 0] = (pts[:, 0]+.5)*w/width-.5
        pts[:, 1] += strips[pid][2]+.5
        keypoints.append(pts)
        descriptors.append(desc)

    def match(a, b):
        kd = cv.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
        return {m.queryIdx: (m.trainIdx, m.distance/n.distance) for m, n in kd.knnMatch(a, b, k=2)
                if m.distance < .75*n.distance}

    left, right = match(*descriptors), match(*descriptors[::-1])
    candidates = sorted((max(score, right[j][1]), i, j) for i, (j, score) in left.items()
                        if right.get(j, (-1,))[0] == i)
    used, data = set(), []
    for _, i, j in candidates:
        p, q = keypoints[0][i], keypoints[1][j]
        pixels = {(0, *np.rint(p)), (1, *np.rint(q))}
        if not (pixels & used):
            used |= pixels
            data.append([*p, *q])
    data = np.array(data)
    mat, mask = cv.estimateAffine2D(data[:, :2].copy(), data[:, 2:].copy(), ransacReprojThreshold=5,
                                   maxIters=5000, confidence=.999)
    residual = np.linalg.norm(data[:, :2] @ mat[:, :2].T + mat[:, 2] - data[:, 2:], axis=1)
    keep = (mask.ravel() == 1) & (residual <= 5)
    chosen = np.unique(data[keep, :2]//[128, 64], axis=0, return_index=True)[1]
    original = np.array([[float(r[k]) for k in ("sample1", "line1", "sample2", "line2")] for r in rr])
    np.testing.assert_allclose(data[keep][chosen], original, atol=5.1e-6, rtol=0)
    ties = [dict(view1=RIGHT[0], view2=RIGHT[1], sample1=s, line1=l, sample2=u, line2=v)
            for s, l, u, v in data]
    points = solve(cameras, ties, sample)
    def stats(z):
        return dict(n=len(z), gap_p50_m=np.median(z[:, 3]), gap_p90_m=np.percentile(z[:, 3], 90),
                    n_gap_le_half_m=(z[:, 3] <= .5).sum(),
                    n_dtm=np.isfinite(z[:, 5]).sum(), dz_p50_m=np.nanmedian(z[:, 5]),
                    height_p10_p90_m=np.percentile(z[:, 2], [10, 90]).tolist())
    return dict(opencv=cv.__version__, mutual=stats(points), affine=stats(points[keep]),
                rejected=stats(points[~keep]), gridded=stats(points[keep][chosen]),
                first_sample_affine_range=[data[keep, 0].min(), data[keep, 0].max()])


def spk_check(folder):
    """Compare spacecraft positions only. This does not measure the elevation of any spot."""
    comparison = {}
    for item in rows(DATA/"altimetry/manifest.csv"):
        if item["orbit"] not in {"7293", "7294"}:
            continue
        dat = (folder/Path(item["stem"]).name).with_suffix(".dat")
        words = np.fromfile(dat, dtype="<u4").reshape(-1, 64)
        times = words[:, 2]+words[:, 3]/2**32
        lon, lat = np.radians(words[:, 6:8].view("<i4").T/1e7)
        sc = words[:, 8, None]/1000*np.column_stack([np.cos(lat)*np.cos(lon),
                                                    np.cos(lat)*np.sin(lon), np.sin(lat)])
        positions = np.array([sp.spkgeo(-85, sp.unitim(float(t), "TDT", "TDB"), ME, 301)[0][:3]
                              for t in times])*1000
        err = np.linalg.norm(positions-sc, axis=1)
        comparison[item["orbit"]] = dict(n=len(err), p50_m=np.median(err), p95_m=np.percentile(err, 95))
    return comparison


def audit(args):
    tags, strips, images = inputs(args.img)
    info = read(ORB/"results/geometry.json")
    for k, path in (("kernels", ORB/"kernels.csv"), ("labels", ORB/"scenes.csv"),
                    ("tie", IMG/"tie_points.csv"), ("track", IMG/"joint_tracks.csv")):
        verify(path, info[k+"_sha256"])
    kernels = rows(ORB/"kernels.csv")
    for item in kernels:
        verify(args.kernels/item["filename"], item["sha256"])
    sample = terrain(args.a11)
    _, points, ok = rdr(args.rdr, sample)
    summaries = dict(spiceypy=sp.__version__, cspice=sp.tkvrsn("TOOLKIT"), strips=len(strips),
                     kernels=len(kernels))
    tables = {}
    for model in ("regular", "grail"):
        try:
            for item in kernels:
                if item["solution"] in ("both", model):
                    sp.furnsh(os.path.relpath(args.kernels/item["filename"]))
            summaries[model+"_vs_RDR_sc"] = spk_check(args.rdr)
            cameras = {pid: Camera(pid, fields) for pid, fields in tags.items()}
            summaries[model], tables[model], rr = compare(cameras, sample, model)
            if model == "grail":
                if args.rematch:
                    summaries["RR2011_rematch"] = rematch(images, strips, cameras, sample, rr)
                summaries["cross_year"] = transfer(cameras, strips)
                summaries["lola"] = coverage(cameras, strips, points, ok, rr)
                base, shifted = [solve(cameras, rr, sample, dx) for dx in (0, 1)]
                summaries["RR2011_shift_second_col_plus_1_px"] = dict(
                    median_abs_height_change_m=np.median(abs(shifted[:, 2]-base[:, 2])),
                    median_abs_gap_change_m=np.median(abs(shifted[:, 3]-base[:, 3])),
                    original_gap_m=np.median(base[:, 3]), perturbed_gap_m=np.median(shifted[:, 3]))
        finally:
            sp.kclear()
    selected = [[r["view1"], r["view2"]] == RIGHT[:2] for r in rows(IMG/"tie_points.csv")]
    a, b = (tables[k][selected] for k in ("regular", "grail"))
    shared = np.isfinite(a[:, 5]+b[:, 5])
    dx, dy = np.subtract(eqc(*a[:, :2].T), eqc(*b[:, :2].T))
    summaries["RR2011_shared_ids"] = dict(n=shared.sum(), lm_grail=in_lm(*b[:, :2].T).sum(),
                 median_horizontal_shift_m=np.median(np.hypot(dx, dy)),
                 median_abs_dz_m=[np.median(abs(t[shared, 5])) for t in (a, b)])
    return summaries


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("a11", "rdr", "img", "kernels"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--rematch", action="store_true", help="also replay the 2011 right-right selector")
    p.add_argument("--spice-path", type=Path, help="Optional existing package directory")
    args = p.parse_args()
    if args.spice_path:
        sys.path.insert(0, str(args.spice_path))
    import spiceypy as sp
    report(audit(args))
