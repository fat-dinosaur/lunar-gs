"""Read only the LRRR native samples. Intersect each bilinear cell analytically."""
from collections import Counter
import csv
import itertools
import xml.etree.ElementTree as ET
from io import StringIO

import numpy as np

from projection import check, guard, header, sha


def metadata(file, size):
    data = file.read((8444 if size == 4 else 6333))
    meta = header(data)
    check(meta["MAP_PROJECTION_TYPE"] == "EQUIRECTANGULAR" and
          meta["POSITIVE_LONGITUDE_DIRECTION"] == "EAST" and
          meta["PROJECTION_LATITUDE_TYPE"] == "PLANETOCENTRIC" and
          int(meta["SAMPLE_BITS"]) == 8*size and int(meta["LINE_SAMPLES"]) == 2111 and
          (int(meta["^IMAGE"])-1)*int(meta["RECORD_BYTES"]) == len(data) and
          int(meta["RECORD_BYTES"]) == size*2111 and
          meta["SAMPLE_TYPE"] == ("PC_REAL" if size == 4 else "MSB_UNSIGNED_INTEGER") and
          float(meta.get("OFFSET", 0)) == 0 and float(meta.get("SCALING_FACTOR", 1)) == 1,
          "unsupported A product")
    fields = ("MAP_SCALE", "A_AXIS_RADIUS", "B_AXIS_RADIUS", "C_AXIS_RADIUS",
              "CENTER_LATITUDE", "CENTER_LONGITUDE", "LINE_PROJECTION_OFFSET",
              "SAMPLE_PROJECTION_OFFSET", "MAP_PROJECTION_ROTATION")
    return data, [float(meta[k].split()[0]) for k in fields]


def reference(folder, pair, cfg):
    """PDS3, first centre at one-based (1,1). Here all addresses are zero-based."""
    with (folder/"NAC_DTM_APOLLO11_E008N0234.IMG").open("rb") as dem, \
            (folder/"NAC_DTM_APOLLO11_CONF.IMG").open("rb") as conf:
        hd, params = metadata(dem, 4)
        hq, other = metadata(conf, 1)
        check(params == other == [2.0000000000006, 1737.4, 1737.4, 1737.4, 1, 180,
                                  18747.5, 2374376.5, 0] and pair.R == 1737400, "PDS grid")
        g, R, _, _, parallel, central, line, sample, _ = params
        dp = g/(1000*R)
        dl = dp/np.cos(np.radians(parallel))
        l0 = np.radians(central)
        # Independent check using the bounding longitudes/latitudes, not PDS4 geotransform.
        corner = np.array([-(sample+.5)*g, (line+.5)*g])
        edges = np.degrees([l0+corner[0]/g*dl, l0+(corner[0]/g+2111)*dl,
                            corner[1]/g*dp, (corner[1]/g-13978)*dp])
        expected = [float(header(hd)[k].split()[0]) for k in
                    ("WESTERNMOST_LONGITUDE", "EASTERNMOST_LONGITUDE",
                     "MAXIMUM_LATITUDE", "MINIMUM_LATITUDE")]
        xml_xy = []
        for pid in ("E008N0234", "CONF"):
            root = ET.parse(folder/f"NAC_DTM_APOLLO11_{pid}.xml")
            xml_xy.append([float(root.findtext(".//{*}upperleft_corner_"+k)) for k in ("x", "y")])
        center = np.rint([line-np.radians(pair.lat)/dp,
                          sample+(np.radians(pair.lon)-l0)/dl]).astype(int)
        rows, cols = np.indices((45, 45)).reshape(2, -1)-22+center[:, None]
        lon, lat = l0+(cols-sample)*dl, (line-rows)*dp
        guard(np.degrees(lon), np.degrees(lat))
        dirs = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
        u = dirs.T @ pair.T
        rate = u[:, :2]/u[:, 2:] @ np.stack((pair.e, pair.f)).T/pair.g
        uv = pair.mid+pair.r*rate
        inside = (np.abs(uv-pair.mid) <= 19.5).all(axis=1)
        footprint = (np.abs(uv-pair.mid) < 20).all(axis=1)
        keys = list(zip(rows[inside].tolist(), cols[inside].tolist()))
        check(len(keys) == 132 and keys[0] == (8532, 1522) and keys[-1] == (8542, 1533),
              "unexpected ray locations")
        blocks = []
        for file, label, size in [(dem, hd, 4), (conf, hq, 1)]:
            samples = []
            for row, col in keys:
                file.seek(len(label)+(row*2111+col)*size)
                samples.append(file.read(size))
            blocks.append(b"".join(samples))
    q = np.frombuffer(blocks[1], "u1")
    numeric = np.frombuffer(blocks[0], "<f4").astype(float)
    good = np.isin(q, cfg["quality"]) & np.isfinite(numeric) & (numeric > -1.e20)
    ref = np.where(good, numeric, np.nan)
    half = np.degrees([dl, -dl, -dp, dp])/2
    info = dict(pds3_outer_ul_m=corner, xml_ul_m=xml_xy, pds3_edge_deltas_deg=edges-expected,
                center_minus_label_bounds_m=(edges+half-expected)/half*[1, -1, -1, 1]*g/2,
                address_range=[keys[0], keys[-1]], center=center, quality=Counter(q.tolist()),
                target=len(keys), footprint_only_count=int((footprint & ~inside).sum()),
                pds_header_sha256=[sha(hd), sha(hq)], pds_samples_sha256=list(map(sha, blocks)),
                bounds_deg=[[np.degrees(t[inside]).min(), np.degrees(t[inside]).max()] for t in (lon, lat)])
    return keys, q, ref, uv[inside], rate[inside], u[inside, 2], info


def intersect(h, p, d):
    """Solve z=h(p+d*z) separately in every possibly traversed grid cell."""
    a, b = np.floor(p-12*abs(d)).astype(int), np.floor(p+12*abs(d)).astype(int)
    roots = []
    for i, j in itertools.product(range(a[0], b[0]+1), range(a[1], b[1]+1)):
        v, w, t, u = h[j:j+2, i:i+2].astype(float).ravel()
        if not np.isfinite([v, w, t, u]).all():
            continue
        x, y = p-[i, j]
        dx, dy = d
        m, n, k = w-v, t-v, u-w-t+v
        poly = [k*dx*dy, dx*m+dy*n+k*(x*dy+y*dx)-1, v+x*m+y*n+k*x*y]
        for z in np.roots(poly):
            if not np.isreal(z) or abs(z) > 12+1e-10:
                continue
            new = p+d*z.real
            if (np.all((new >= 12) & (new <= 51)) and
                    np.all(np.floor(new) == [i, j])):
                roots.append(z.real)
    check(len(roots) <= 1, "ambiguous ray")
    return roots[0] if roots else np.nan


def compare_predictions(pair, surfaces, uv, rate, radial):
    def solve(h, d):
        z = np.array([intersect(h, p, v) for p, v in zip(uv, d)])
        return (pair.r+z)/radial-pair.R
    velocity = rate+[0, pair.shear/pair.g]
    pred = {k: solve(h, velocity) for k, h in surfaces.items()}
    np.testing.assert_allclose(pred["zero"], pair.r/radial-pair.R, atol=1e-9, rtol=0)
    alt = solve(surfaces["mean"], rate)
    return pred, dict(no_shear_max_change_m=np.nanmax(abs(alt-pred["mean"])),
                      no_shear_valid_flips=np.sum(np.isfinite(alt) != np.isfinite(pred["mean"])),
                      zero_plane_curvature_max_m=max(abs(pred["zero"]-(pair.r-pair.R))))


def edge_lists(keys, mask):
    lookup = {k: i for i, k in enumerate(keys) if mask[i]}
    edges = {}
    for axis, (dr, dc) in zip(("east", "south"), [(0, 1), (1, 0)]):
        edges[axis] = np.array([(i, lookup[r+dr, c+dc]) for (r, c), i in lookup.items()
                                if (r+dr, c+dc) in lookup], dtype=int).reshape(-1, 2)
    return edges


def stats(h, ref, mask, edges):
    err = h[mask]-ref[mask]
    d = {}
    for name, endpoints in edges.items():
        i, j = endpoints.T
        d[name] = abs((h[j]-h[i])-(ref[j]-ref[i]))
    return dict(n=len(err), bias_m=err.mean(), mae_m=abs(err).mean(),
                rmse_m=np.sqrt(np.mean(err**2)), spread_m=err.std(),
                min_max_m=[err.min(), err.max()],
                increment_mae_m=np.concatenate(list(d.values())).mean(),
                by_direction_m={k: a.mean() for k, a in d.items()})


def audit(pair, cfg, folder, surfaces, table, record, photo_plane):
    keys, q, ref, uv, rate, radial, info = reference(folder, pair, cfg)
    pred, sensitivity = compare_predictions(pair, surfaces, uv, rate, radial)
    parsed = list(csv.DictReader(StringIO(table.decode("utf-8-sig"))))
    check([(int(t["row"]), int(t["col"])) for t in parsed] == keys and
          all(t["case"] == f"r{r}c{c}" for t, (r, c) in zip(parsed, keys)), "CSV addresses")
    np.testing.assert_array_equal(q, [int(t["quality"]) for t in parsed])
    ok = np.isfinite(ref)
    common = ok & np.all(np.isfinite(list(pred.values())), axis=0)
    np.testing.assert_array_equal(common, [int(t["common"]) for t in parsed])
    edges = edge_lists(keys, common)
    counts = {k: len(v) for k, v in edges.items()}
    check([len(keys), ok.sum(), common.sum(), sum(counts.values())] ==
          [record[k] for k in ("n_target", "n_reference", "n_common", "n_edges")], "counts")
    check(common.sum() >= cfg["min_cells"] and sum(counts.values()) >= cfg["min_edges"]
          and record["status"] == "ok", "report gate")
    csv_diff, own, shared, missed = {}, {}, {}, {}
    for k, h in dict(product_a=ref, **pred).items():
        saved = np.array([float(t[k+"_m"] or "nan") for t in parsed])
        np.testing.assert_allclose(h, saved, atol=1e-7, rtol=0, equal_nan=True, err_msg=k)
        csv_diff[k] = np.nanmax(abs(h-saved))
        if k == "product_a":
            continue
        valid = ok & np.isfinite(h)
        own[k] = dict(n_predicted=np.isfinite(h).sum(), n_valid=valid.sum(),
                      n_edges=sum(map(len, edge_lists(keys, valid).values())),
                      mae_m=abs(h[valid]-ref[valid]).mean())
        shared[k] = stats(h, ref, common, edges)
        if np.any(valid & ~common):
            missed[k] = abs(h-ref)[valid & ~common].mean()
        for field, value in record["methods"][k].items():
            computed = own[k][field] if field == "n_valid" else shared[k][field]
            np.testing.assert_allclose(computed, value, atol=1e-7, rtol=0, err_msg=k+" "+field)
    # This control uses all 1600 image sites and no A values to choose its height.
    flat = (pair.r+photo_plane)/radial-pair.R
    control = stats(flat, ref, common, edges)
    control["offset_m"] = photo_plane
    mean_err, zero_err = pred["mean"]-ref, pred["zero"]-ref
    wins = np.sum(abs(mean_err[common]) < abs(zero_err[common]))
    i, j = np.concatenate(list(edges.values())).T
    wins_d = np.sum(abs(mean_err[j]-mean_err[i]) < abs(zero_err[j]-zero_err[i]))
    return dict(grid=info, sensitivity=sensitivity, n_reference=ok.sum(), n_common=common.sum(),
                photo_only_plane=control, mean_beats_zero_cells=wins, mean_beats_zero_edges=wins_d,
                common_quality=Counter(q[common].tolist()), edges=counts,
                A_range_m=[ref[common].min(), ref[common].max()], A_std_m=ref[common].std(),
                csv_max_abs_diff_m=csv_diff, own=own, common=shared, excluded_mae_m=missed)
