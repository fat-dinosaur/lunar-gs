"""Only generated toy geometry, charts and archives held in memory."""
from collections import Counter
from itertools import combinations
import math
import io

from identity import AXIS, DOMAINS, GSD, METHODS, MID, N, PACKAGES, PINS, SCHEMA, VIEWS, encode, np, sha
from horizontal import reconstruct


def pack(arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    ledger = dict(sha256=sha(buf.getvalue()), arrays={
        k: sha(encode([a.dtype.str, list(a.shape)])+a.tobytes()) for k, a in arrays.items()})
    return buf.getvalue(), ledger


def job():
    # Public digest strings only. No filenames in the job are opened.
    return dict(schema=SCHEMA, freeze_sha256="1"*64, prediction=dict(PINS["files"]),
                gate=dict(summary_sha256="2"*64, prediction_sha256="3"*64),
                assets=dict(PINS["inputs"]),
                environment=dict(device="cpu", threads_per_process=1, spiceypy="8.4.0",
                                 system="toy", machine="toy", python="toy",
                                 packages=dict.fromkeys(PACKAGES, "toy")))


def toy_geometry(n=3):
    # Independent five-beam template. One orbit per window, two different frames.
    centers, spots, edges = [], [], []
    deg = math.degrees(1./1737400)
    for orbit in range(1, n+1):
        site = f"{orbit}-1-2"
        lon, lat = 30.+orbit, 0.
        here = []
        for seq, group in enumerate((((-31., 5.), (13., -4.), (38., 16.)),
                                     ((-27., -35.), (15., -45.))), 1):
            for slot, (e, s) in enumerate(group, 1):
                row = dict(local_id=f"{orbit}/{seq}/{slot}", window=site,
                           clock_key=f"{orbit}/{orbit*100}/{(seq-1)*154618823}/{slot}",
                           utc=f"2030-01-{orbit:02}T00:00:00.{(seq-1)*3600000:08}",
                           lon_e=lon+deg*e, lat_n=lat-deg*s)
                here.append(row)
                spots.append(row)
        pairs = []
        for a, b in combinations(here, 2):
            da, db = map(math.radians, (a["lat_n"], b["lat_n"]))
            dx = math.radians(b["lon_e"]-a["lon_e"])
            f = math.sin(.5*(db-da))**2+math.cos(da)*math.cos(db)*math.sin(.5*dx)**2
            length = 2*1737400*math.asin(math.sqrt(f))
            angle = math.degrees(math.atan2(math.sin(dx), math.cos(da)*math.tan(db)-
                                            math.sin(da)*math.cos(dx))) % 180.
            if 20 <= length <= 100:
                g = a["local_id"].split("/")[1], b["local_id"].split("/")[1]
                typ = "same" if g[0] == g[1] else "cross"
                pairs.append((g, dict(window=site, kind=typ, a=a["local_id"], b=b["local_id"],
                                      distance_m=length, azimuth_mod180=angle, bin15=int(angle/15))))
        sectors = Counter((g, e["bin15"]) for g, e in pairs)
        bins = Counter(g for g, _ in sectors)
        totals = Counter(e["kind"] for _, e in pairs)
        for g, edge in pairs:
            factor = 2 if edge["kind"] == "same" else 1
            edge["weight_denominator"] = n*factor*bins[g]*sectors[g, edge["bin15"]]
            edges.append(edge)
        centers.append(dict(window=site, orbit=orbit, first_seq=1, frames=2, lon_e=lon, lat_n=lat,
                            same=totals["same"], cross=totals["cross"]))
    return centers, spots, edges


def peak(h, score, line=0.):
    return dict(height_m=float(h), score=score, bias_px=float(line))


def decisions(status):
    small = dict(status="no_overlap", n_evaluated=0, n_heights=0, coarse=[], refined=[])
    p, q = peak(0, .88), peak(320, .42)
    good = dict(status="ok", first_m=-320., last_m=320., n_evaluated=1025, n_heights=41,
                coarse=[p, q], refined=[p, q], gap=p["score"]-q["score"], edge_m=320.)
    sparse = dict(status="few_spatial_matches", height_m=None, bias_px=None, row_bias_px=None,
                  support=0, comparison="unavailable", diagnostics={})
    if status == "no_overlap":
        return dict(status=status, chosen=None, modes=dict(balanced=small, intensity=small), sparse=sparse)
    return dict(status=status, chosen=p, modes=dict(balanced=good, intensity=good), sparse=sparse,
                competitor_gap=good["gap"], raw_challengers=[q], refined_challengers=[q],
                distinct_challengers=[q])


def slopes():
    s = np.zeros((2, N, N, 2))
    s[0, ..., 0] = -.24
    s[1, ..., 0] = .25
    s[0, ..., 1] = -.02
    return s


def charts():
    row, col = np.indices((N, N))
    extent = np.minimum(np.minimum(row, col), np.minimum(N-1-row, N-1-col))
    have = extent >= 1  # clipped 5x5 with at least 16 pixels
    active = extent >= 4
    plane = np.zeros_like(col, float)
    a = dict(raw=plane.copy(), peak=plane+.9, gap=plane+.3, plane=plane,
             plane_offset_es=np.zeros(3), slopes=slopes(), stereo=np.where(have, 0., np.nan),
             residual_init_m=np.where(have, 0., np.nan), fixed=active, common=active.copy(), common6=active.copy())
    counts = dict(fixed=int(active.sum()), common=int(active.sum()), stereo=int(have.sum()))
    for i, k in enumerate(METHODS[1:], 1):
        a[k+"_inside"] = have.copy()
        if i < 6:
            counts[k+"_inside"] = int(have.sum())
        if i >= 2:
            a[k] = np.where(active, surface(i, (col-MID)*GSD, (row-MID)*GSD), a["stereo"])
            if i >= 6:
                continue
            a[k+"_valid"] = active.copy()
            a[k+"_usable"] = active.copy()
            a[k+"_coverage"] = have.astype(np.float32)
            counts[k] = int(active.sum())
    return a, counts


def surface(i, e, s):
    # All synthetic beam coordinates are well within the affine region of the fake chart.
    return 0.*e if i < 2 else .20*i+.0004*i*e-.0007*s


def station_data(station, ok):
    p = station["position"]
    labels = p["point_keys"]
    values = np.full((len(labels), 10, 17, 17), np.nan)
    full = np.full((len(labels), 17, 17), ok)
    center = [surface(i, 0., 0.) if ok else None for i in range(10)]
    size = 121**2 if ok else 0
    summary = {}
    for d, width in zip(DOMAINS, (10, 10, 6)):
        summary[d] = dict(n=size, fraction=size/N**2, point_m=center[:width], disc_m=center[:width])
    spots = []
    for i, label in enumerate(labels):
        data = station["beams"][label]
        e, s = data["es_m"]
        clearance = 90.-max(abs(e), abs(s)) if ok else None
        v = [surface(t, e, s) if ok else None for t in range(10)]
        info = dict(point_m=v, disc_m=v, point_full=ok, disc_full=ok,
                    clearance_m=clearance, reason="" if ok else "empty")
        if ok:
            for t in range(10):
                values[i, t] = surface(t, e+np.array(AXIS)[None], s+np.array(AXIS)[:, None])
        pressure = {}
        for r, sl in ((3, [4, 13]), (6, [0, 17])):
            numerical = None
            if ok:
                x = np.ceil((e+r+2.5+2.121320344e-9)/1.5)*1.5
                y = np.floor((s-r-2.5-2.121320344e-9)/1.5)*1.5
                numerical = [float((1+surface(t, x, y))*1e-9) for t in range(10)]
            pressure[str(r)] = dict(slice=sl, box_full=ok, circle_full=ok,
                                    circle_margin_m=clearance-2.5-r if ok else None,
                                    nodes_full=(sl[1]-sl[0])**2 if ok else 0,
                                    interpolation_m=[0.]*10 if ok else None, numerical_m=numerical)
        old = dict(info, point_m=v[:6], disc_m=v[:6])
        spots.append(dict(**data, common=info, common6=old, fixed=info, pressure=pressure))
    return (dict(spots=spots, center=summary, same_edges=station["edges"]),
            dict(key=np.array(labels), axis_m=np.array(AXIS), full=full, disc_m=values))


def bind(p, identity):
    return dict(schema=SCHEMA, role="evaluation", job_sha256=identity, position=p, pids=VIEWS,
                axes=["south", "east"], step_m=1.5, shape=[129, 129], height_unit="m",
                methods=METHODS, masks=DOMAINS, diameter_m=5., reference_radius_m=1737400,
                frame="MOON_ME_DE421", pressure_axis_m=AXIS, pressure_radii_m=[3, 6],
                kernel="P1-uniform-disc")


class Fixture:
    """Shared flat initial surface, distinct slopes along the two pressure axes."""
    def __init__(self, statuses):
        self.mirror = None
        self.stations = reconstruct(*toy_geometry(len(statuses)))
        declaration = job()
        self.job = sha(encode(declaration))
        records, self.local_data, self.public_data = [], {}, {}
        a, counts = charts()
        maps = {True: pack(a), False: pack({})}
        for st, status in zip(self.stations, statuses, strict=True):
            p = st["position"]
            key = p["key"]
            ok = status == "ok"
            st["h0"] = [(500., 250.), (400., 251.)]
            top = [50, 51]
            info = dict(line0=top, actual_line0=top, finite=[2000000]*2,
                        strip_sha256=[sha(f"toy-{i}-{v}".encode()) for i, v in enumerate(top)],
                        zero_height={pid: dict(sample=x, line=y, reason="ok", inside=True)
                                     for pid, (x, y) in zip(VIEWS, st["h0"])})
            b = bind(p, self.job)
            result = decisions(status)
            if ok:
                result["counts"] = counts
            summary, table = station_data(st, ok)
            mraw, m = maps[ok]
            traw, t = pack(table)
            art = {"maps.npz": m, "pressure.npz": t}
            r = dict(binding=b, signature=sha(encode(b)), result=result, sensor=info, files=art,
                     projected_images_sha256="3"*64 if ok else None, **summary)
            receipt = encode(r)
            self.public_data[key+".json"] = receipt
            self.local_data[key] = {"receipt.json": receipt, "maps.npz": mraw, "pressure.npz": traw}
            records.append(dict(key=key, site=p["site"], receipt_sha256=sha(receipt), status=status))
        self.public_data["prediction.json"] = encode(dict(schema=SCHEMA, job=declaration,
                                                          job_sha256=self.job, records=records))
        self.expected = sha(self.public_data["prediction.json"])

    def public(self, name):
        return self.public_data[name]

    def local(self, key, name):
        return self.local_data[key][name]
