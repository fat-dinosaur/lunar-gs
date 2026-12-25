"""Ordered space-feasibility audit. No image or target arrays can enter this module."""
import argparse
from collections import Counter
import json
from metadata import CACHE, HERE, PRIOR, Archive, np, save
from inputs import R, R_MIN, cap, norm, unit
from reserve import Reserve


def polygon_floor(a, b):
    points = np.asarray(a["polygon_m"])
    edges = np.roll(points, -1, axis=0)-points
    axes = unit(np.column_stack((edges[:, 1], -edges[:, 0])))
    return float(((np.asarray(b["polygon_m"])@axes.T).min(axis=0) -
                  (points*axes).sum(axis=1)).max())


def lower(a, b):
    """Sufficient separation certificate on the inner sphere, in metres."""
    if not a or not b:
        return 0.
    angle = np.arccos(np.clip(np.dot(a["axis"], b["axis"]), -1., 1.))
    sphere = (angle-a["angle_rad"]-b["angle_rad"])*R_MIN
    poly = max(polygon_floor(a, b), polygon_floor(b, a))-1.
    return float(max(0., sphere, poly*min(a["eta"], b["eta"])**2*R_MIN/R))


def witness(a, pool, radius):
    """A valid shared ray hit for one analytic sphere rules out universal separation."""
    if norm(a.C) <= radius:
        return None
    u, v = np.meshgrid(np.linspace(1, 510, 9), np.linspace(1, 510, 9))
    uv = np.column_stack((u.ravel(), v.ravel()))
    d = unit(a.rays(uv))
    k = -d@a.C
    det = radius**2 - a.C@a.C + k*k
    hit = (k > 0) & (det > 0)
    points = a.C+(k[hit]-np.sqrt(det[hit]))[:, None]*d[hit]
    for label, b in pool:
        if norm(b.C) <= radius:
            continue
        # Require geometric visibility and an interior hit, away from grazing tangencies.
        visible = (unit(points)*(b.C-points)).sum(axis=1) > 1.
        xy, z = b.project(points)
        ok = visible & (z > 1.) & (xy > 0.).all(axis=1) & (xy < 511.).all(axis=1)
        if ok.any():
            j = np.flatnonzero(ok)[0]
            return dict(other=label, source=uv[hit][j], target=xy[j], radius_m=radius)
    return None


def load_exposure():
    from inputs import archives, camera
    data = json.loads((PRIOR / "exposed.json").read_text(encoding="utf-8"))["exposed"]
    cameras = []
    for name, ids, z in archives():
        for i in ids:
            label = f"{name}/{i:05d}"
            for j in (0, 1):
                a = camera(z, name, i+j)
                if a.identity() != data[label]["poses"][j]:
                    raise ValueError("previous exposure registry mismatch")
                cameras.append((label+":"+"LR"[j], a))
    if len(cameras) != 110:
        raise ValueError("missing exposed pose")
    return data, cameras


def cluster(label):
    name, i = label.split("/")
    return name, int(i)//600


class Screen:
    def __init__(self, data, cameras):
        self.original = Reserve(data.values())
        self.clusters = set(map(cluster, data))
        self.exposed = cameras
        self.fixed = [(key, cap(a)) for key, a in cameras]
        self.temp = []
        self.rows = []

    def evaluate(self, row, read, census=False):
        ids = [i+j for i in row["even_ids"] for j in (0, 1)]
        label = row["label"]
        result = dict(label=label, rank=row["rank"], strict=False, reason="pending",
                      block_overlap=cluster(label) in self.clusters)
        cams, bounds = [], []
        for j, i in enumerate(ids):
            a = read(i)
            cams.append(a)
            if j == 0:
                alt = float(norm(a.C)-R)
                result.update(alt_m=alt, band="low" if alt < 10000 else "mid" if alt < 20000 else "high",
                              witness_min=witness(a, self.exposed, R_MIN),
                              witness_nominal=witness(a, self.exposed, R))
            if j < 2:
                envelope = cap(a)
                frozen, origin = min((lower(envelope, e), name) for name, e in self.fixed)
                near, other = min([(frozen, origin)]+[(lower(envelope, e), name) for name, e in self.temp])
                bounds.append(dict(min_m=near, exposed_m=frozen, nearest=other))
                if result["reason"] == "pending":
                    if a.identity() in self.original.seen:
                        result["reason"] = "reused_pose"
                    elif frozen <= 2000.:
                        result["reason"] = "exposed_overlap_possible"
                    elif near <= 2000.:
                        result["reason"] = "reserved_overlap_possible"
                    if result["reason"] != "pending" and not census:
                        break
        result.update(checked=len(cams), bounds=bounds, pose_ids=[a.identity() for a in cams])
        if len(cams) == 6:
            repeat_ok = all(all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("K", "Q", "C"))
                            for a, b in zip(cams, cams[2:]))
            result["repeat_ok"] = repeat_ok
            if not repeat_ok:
                result["reason"] = "changed_replicates"
            if result["reason"] == "pending":
                result["reason"] = self.original.consider(label, cams)
                if result["reason"] == "accepted_camera_only":
                    self.temp.extend((label+":"+"LR"[j], cap(a)) for j, a in enumerate(cams[:2]))
                    if min(b["min_m"] for b in bounds) > 4000. and not result["block_overlap"]:
                        result["strict"] = True
                        self.clusters.add(cluster(label))
        if result["reason"] == "pending":
            raise ValueError("incomplete screening")
        self.rows.append(result)
        print(label, result["reason"], len(cams), flush=True)

    def summary(self):
        rows = self.rows
        return dict(total=len(rows), outcomes=dict(Counter(v["reason"] for v in rows)),
                    original=self.original.accepted,
                    strict=[v["label"] for v in rows if v["strict"]],
                    camera_counts=dict(Counter(str(v["checked"]) for v in rows)),
                    min_witnesses=sum(v["witness_min"] is not None for v in rows),
                    nominal_witnesses=sum(v["witness_nominal"] is not None for v in rows),
                    exposure_pass=sum(len(v["bounds"]) == 2 and
                                      min(b["exposed_m"] for b in v["bounds"]) > 2000. for v in rows),
                    same_block=sum(v["block_overlap"] for v in rows),
                    ranges_km=[min(v["alt_m"] for v in rows)/1000., max(v["alt_m"] for v in rows)/1000.],
                    bands=dict(Counter(v["band"] for v in rows)))


def run(fetch, verify):
    source = Archive(fetch)
    exposures, known = load_exposure()
    report = {}
    continuous = source.get("nadir", range(600))
    for key in ("census", "prefix"):
        screen = Screen(exposures, known)
        for row in source.design[key]:
            scene = row["label"].split("/")[0]
            if key == "census":
                screen.evaluate(row, continuous.__getitem__, True)
            else:
                screen.evaluate(row, lambda i: source.get(scene, [i])[0])
            save(CACHE / (key+".json"), screen.rows)
            save(CACHE / "intervals.json", source.used)
        report[key] = screen.summary()
    report.update(blocks=len(source.used), bytes=sum((CACHE/p).stat().st_size for p in source.used))
    save(CACHE / "summary.json", report)
    if verify:
        for f in ("prefix.json", "census.json", "summary.json", "intervals.json"):
            if (HERE / f).read_text(encoding="utf-8") != (CACHE / f).read_text(encoding="utf-8"):
                raise ValueError("changed evidence "+f)
    print(report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    run(args.fetch, args.verify)
