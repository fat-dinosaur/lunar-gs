"""Ephemeral fixtures only. No real results, image readers or output paths."""
import io
from identity import (AXIS, DOMAINS, GSD, HERE, METHODS, MID, N, NOTES, PINS, PROTOCOL, SCHEMA,
                      VIEWS, encode, np, roster, sha)


def pack(arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    ledger = dict(sha256=sha(buf.getvalue()), arrays={
        k: sha(encode([a.dtype.str, list(a.shape)])+a.tobytes()) for k, a in arrays.items()})
    return buf.getvalue(), ledger


def job():
    a = "1"*64
    return dict(schema=SCHEMA, freeze_sha256=a,
                gate=dict(prediction_sha256=a, summary_sha256="2"*64),
                prediction={**PINS["sources"], PROTOCOL: a, NOTES: a},
                assets={**PINS["spice"], **PINS["orbit"],
                        **{"local/lunokhod_images/"+pid+".IMG": sha(pid.encode()) for pid in VIEWS}},
                environment=dict(device="cpu", threads_per_process=1, spiceypy="8.4.0", machine="test",
                                 system="fabricated", python="test", packages=dict.fromkeys(
                                     ["numpy", "scipy", "torch", "opencv-python", "opencv-python-headless",
                                      "opencv-contrib-python", "threadpoolctl"], "test")))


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
             residual_init_m=np.where(have, 0., np.nan), fixed=active, common=active.copy())
    counts = dict(fixed=int(active.sum()), common=int(active.sum()), stereo=int(have.sum()))
    for i, k in enumerate(METHODS[1:], 1):
        a[k+"_inside"] = have.copy()
        counts[k+"_inside"] = int(have.sum())
        if i >= 2:
            a[k] = np.where(active, surface(i, (col-MID)*GSD, (row-MID)*GSD), a["stereo"])
            a[k+"_valid"] = active.copy()
            a[k+"_usable"] = active.copy()
            a[k+"_coverage"] = have.astype(np.float32)
            counts[k] = int(active.sum())
    return a, counts


def surface(i, e, s):
    # All real beam coordinates are well within the affine region of the fake chart.
    return 0.*e if i < 2 else .24*i+.0004*i*e-.0007*s


def station_data(station, ok):
    p = station["position"]
    labels = p["point_keys"]
    values = np.full((len(labels), 6, 17, 17), np.nan)
    full = np.full((len(labels), 17, 17), ok)
    center = [surface(i, 0., 0.) if ok else None for i in range(6)]
    size = 121**2 if ok else 0
    summary = {d: dict(n=size, fraction=size/N**2, point_m=center, disc_m=center) for d in DOMAINS}
    spots = []
    for i, label in enumerate(labels):
        data = station["beams"][label]
        e, s = data["es_m"]
        clearance = 90.-max(abs(e), abs(s)) if ok else None
        v = [surface(t, e, s) if ok else None for t in range(6)]
        info = dict(point_m=v, disc_m=v, point_full=ok, disc_full=ok,
                    clearance_m=clearance, reason="" if ok else "empty")
        if ok:
            for t in range(6):
                values[i, t] = surface(t, e+np.array(AXIS)[None], s+np.array(AXIS)[:, None])
        pressure = {}
        for r, sl in ((3, [4, 13]), (6, [0, 17])):
            numerical = None
            if ok:
                x = np.ceil((e+r+2.5+2.121320344e-9)/1.5)*1.5
                y = np.floor((s-r-2.5-2.121320344e-9)/1.5)*1.5
                numerical = [float((1+surface(t, x, y))*1e-9) for t in range(6)]
            pressure[str(r)] = dict(slice=sl, box_full=ok, circle_full=ok,
                                    circle_margin_m=clearance-2.5-r if ok else None,
                                    nodes_full=(sl[1]-sl[0])**2 if ok else 0,
                                    interpolation_m=[0.]*6 if ok else None, numerical_m=numerical)
        spots.append(dict(**data, common=info, fixed=info, pressure=pressure))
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
        self.revision = PINS["revision"]
        self.stations, self.hashes = roster(HERE, self.revision)
        declaration = job()
        self.job = sha(encode(declaration))
        records, self.local_data, self.public_data = [], {}, {}
        a, counts = charts()
        maps = {True: pack(a), False: pack({})}
        for st, status in zip(self.stations, statuses, strict=True):
            p = st["position"]
            key = p["key"]
            ok = status == "ok"
            top = [round(y)-200 for x, y in st["h0"]]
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

    def index(self):
        return self.stations, self.hashes

    def public(self, name):
        return self.public_data[name]

    def local(self, key, name):
        return self.local_data[key][name]
