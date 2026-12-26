"""Generate complete RR tiles without loading heights. Independent of the historical audit."""
import argparse
import contextlib
from pathlib import Path
import sys
from collections import Counter

import cv2
import numpy as np

import guard as g

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
HEIGHT = np.linspace(-2100., -1700., 801)
LEVEL = HEIGHT[::50]
EDGE = np.array([(i, j) for i in (-31., 31.) for j in (-31., 31.)])
NODATA = -32768
E, N = np.meshgrid(np.arange(-21., 22.), np.arange(-21., 22.))


def geometry(cam, pb, center, basis):
    """Calibrated EN mapping at 17 anchors. Check at 16 intermediate heights."""
    def at(h):
        return center + (h+1900)*basis[:, 2]

    def local(c):
        return np.array([cam.project(c)] + [
            np.subtract(cam.project(c+d), cam.project(c-d))*.5 for d in basis.T[:2]])

    nodes = np.array([local(at(h)) for h in LEVEL])
    moved = np.column_stack((np.ones(4), EDGE)) @ nodes
    err = []
    for i, h in enumerate(LEVEL[:-1]+12.5):
        true = [cam.project(at(h) + basis[:, :2] @ v) for v in EDGE]
        err.extend(np.linalg.norm(true - .5*(moved[i]+moved[i+1]), axis=1))
    # Enclose extrema of the actual interpolant plus 1 px approximation safety and 4 px halo.
    x0, y0 = np.floor(moved.min(axis=(0, 1))).astype(int)-5
    x1, y1 = np.ceil(moved.max(axis=(0, 1))).astype(int)+5
    box = (x0, y0, x1, y1)
    if max(err) > .1:
        return nodes, box, max(err), "projection"
    if not (cam.inside(x0, y0) and cam.inside(x1, y1)):
        return nodes, box, max(err), "image_edge"
    for u in (x0, (x0+x1)/2, x1):
        for v in (y0, (y0+y1)/2, y1):
            ray = cam.ray(u, v)
            for z in (-2100, -1900, -1700):
                lat, lon, _ = pb.geographic(ray.intercept(g.R0+z))
                if not g.allowed_area(lon, lat, 10, 10):
                    return nodes, box, max(err), "ground_edge"
    return nodes, box, max(err), "ok"


def crop(file, box):
    x0, y0, x1, y1 = box
    chunks = []
    for row in range(y0, y1+1):
        file.seek(5064 + (row*5064+x0)*2)
        chunks.append(file.read((x1-x0+1)*2))
    raw = b"".join(chunks)
    return np.frombuffer(raw, dtype="<i2").reshape(y1-y0+1, x1-x0+1), g.sha(raw)


def map_patch(geom, image, start, stop):
    nodes, box, _, _ = geom
    coords = []
    for i, low in enumerate(box[:2]):
        b, de, dn = [np.interp(HEIGHT[start:stop], LEVEL, nodes[:, j, i])[:, None, None]
                     for j in range(3)]
        coords.append((b-low + de*E + dn*N).reshape(-1, 43).astype(np.float32))
    return cv2.remap(image, *coords, cv2.INTER_LINEAR, borderValue=NODATA)


def average(a):
    # The 6-pixel crop excludes every filter crossing the boundary of a stacked plane.
    return cv2.boxFilter(a, cv2.CV_64F, (13, 13)).reshape(-1, 43, 43)[:, 6:-6, 6:-6]


def correlate(geoms, crops):
    scores = np.empty((len(HEIGHT), 31, 31))
    for i in range(0, len(HEIGHT), 64):
        j = min(len(HEIGHT), i+64)
        a, b = [map_patch(m, p, i, j) for m, p in zip(geoms, crops)]
        ma, mb = average(a), average(b)
        va, vb = average(a*a)-ma*ma, average(b*b)-mb*mb
        with np.errstate(invalid="ignore", divide="ignore"):
            scores[i:j] = (average(a*b)-ma*mb)/np.sqrt(np.maximum(va, 0)*np.maximum(vb, 0))
    valid = np.isfinite(scores).all(axis=0)
    best = np.argmax(scores, axis=0)
    peak = scores.max(axis=0)
    competing = np.abs(np.arange(len(HEIGHT))[:, None, None]-best) >= 8
    other = np.max(scores, where=competing, initial=-np.inf, axis=0)
    valid &= (best > 2) & (best < len(HEIGHT)-3) & (peak >= .60) & (peak-other >= .04)
    return np.where(valid, 2*HEIGHT[best], NODATA).astype("<i2")


def columns(cams, center, pb):
    # Radial derivative at a fixed sphere. Order follows PIDS.
    uv = np.array([c.project(center) for c in cams])
    def height(points):
        xyz, _, _ = pb.triangulate(*(c.ray(*p) for c, p in zip(cams, points)))
        return np.linalg.norm(xyz)-g.R0
    out = []
    for i in (0, 1):
        shift = np.zeros_like(uv)
        shift[i, 0] = .1
        out.append((height(uv+shift)-height(uv-shift))/.2)
    return out


def tiles(inputs, pb):
    scenes = {r["product"]: r for r in g.read_csv(inputs.data/"imagery/full_stats.csv")}
    catalog, surfaces = [], {}
    with pb.camera_set(inputs.cache/"orbit", solution="grail") as all_cams, contextlib.ExitStack() as stack:
        cams = [all_cams[p] for p in g.PIDS]
        images = []
        for cam in cams:
            p = inputs.cache/"imagery"/(cam.pid+".IMG")
            f = stack.enter_context(p.open("rb", buffering=0))
            meta = pb.SCENES[cam.pid]
            g.need(g.sha(f.read(int(meta["label_bytes"]))) == meta["label_sha256"] and
                   p.stat().st_size == 5064+2*5064*cam.nl and
                   int(scenes[cam.pid]["interior_missing"]) == 0, "image header")
            images.append(f)
        for k in inputs.fit:
            x, y = inputs.xy(k)
            row = dict(**g.tag(k), status="shrink", max_px="", box1="", box2="", crop1="", crop2="",
                       valid_nodes="", g1="", g2="", surface_sha256="")
            catalog.append(row)
            if not g.allowed_area(x, y, 350, 75):
                continue
            center = pb.geocentric(y, x, g.R0-1900)
            up = center/np.linalg.norm(center)
            east = np.cross([0, 0, 1], up)
            east /= np.linalg.norm(east)
            basis = np.column_stack((east, np.cross(up, east), up))
            geo = [geometry(cam, pb, center, basis) for cam in cams]
            row.update(max_px=round(float(max(j[2] for j in geo)), 7),
                       status=next((j[3] for j in geo if j[3] != "ok"), "ok"))
            if row["status"] != "ok":
                continue
            patches = []
            for i, (file, (_, box, _, _)) in enumerate(zip(images, geo), start=1):
                z, row["crop"+str(i)] = crop(file, box)
                row["box"+str(i)] = "/".join(map(str, box))
                if z.min() < -32752:
                    row["status"] = "invalid_dn"
                    break
                patches.append(z.astype(np.float64))
            if row["status"] != "ok":
                continue
            surface = correlate(geo, patches)
            surfaces[k] = surface
            g1, g2 = columns(cams, center, pb)
            row.update(valid_nodes=int((surface != NODATA).sum()), g1=round(float(g1), 8),
                       g2=round(float(g2), 8), surface_sha256=g.sha(surface.tobytes()))
            if len(surfaces) % 100 == 0:
                print("Predicted tiles:", len(surfaces), flush=True)
    return catalog, surfaces


def run(root, create=False):
    inputs = g.Inputs(root)
    sys.path.insert(0, str(inputs.data/"orbit"))
    import pushbroom as pb
    from fetch_spice import inventory
    g.need(pb.R0 == g.R0 and pb.FRAME == "MOON_ME_DE421", "frame")
    inventory(inputs.cache/"orbit")
    catalog, surfaces = tiles(inputs, pb)
    g.need(not inputs.opened and not inputs.approved, "premature height read")
    g.emit("sealed.csv", g.csv_text(catalog), create)
    print("All tiles sealed, zero reference reads:", Counter((r["orbit"], r["status"]) for r in catalog))
    return inputs, pb, catalog, surfaces


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--create", action="store_true")
    args = cli.parse_args()
    run(args.root.resolve(), args.create)
