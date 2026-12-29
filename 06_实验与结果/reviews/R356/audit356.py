"""Frozen E071 hard/full diagnosis. Only aggregate output. Never imports a trainer."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

REV = Path(__file__).resolve().parents[1]
REC = REV.parent / "records/E071"
MANIFEST = "5f85fb1d059b9a9c1a3329e756aea1af6b562f1447b79ef00e14116f8342c900"
ARMS = ("hard", "full")
STAGES = ("init", "mid", "final")


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path, digest):
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest, path.name
    return json.loads(data)


manifest = load(REC/"manifest.json", MANIFEST)
pins = manifest["inputs"]


def pin(path):
    return pins[path.relative_to(REV.parents[1]).as_posix()]


for src in ("score333.py", "geometry333.py"):
    path = REV/"R333"/src
    assert sha(path) == pin(path)
sys.path.insert(0, str(REV/"R333"))
import score333 as r
import geometry333 as g


def verify(run, seeds):
    lock = load(REC/"predictions.json", pin(REC/"predictions.json"))
    assert sha(run/"predictions.json") == pin(REC/"predictions.json")
    assert lock["starts"] == pin(REC/"starts.json")
    starts = load(REC/"starts.json", lock["starts"])
    b = REV/"R352/results.json"
    birth = load(b, pin(b))
    assert lock["config"]["code"] == starts["code"]
    assert starts["code"][b.relative_to(REV.parents[1]).as_posix()] == pin(b)
    assert starts["source"] == r.INPUT == birth["input_sha256"]
    assert len(lock["files"]) == 140
    for rel, digest in lock["files"].items():
        assert sha(run/rel) == digest, rel
    for arm in ARMS:
        inner = load(run/arm/"predictions.json", lock["cases"][arm])
        cfg = inner["config"]
        assert cfg["method"] == ["adaptive"] and cfg["inputs"] == r.INPUT
        assert cfg["camera"] == dict(width=g.SHAPE[1], height=g.SHAPE[0], base=g.B, fx=g.F,
            fy=g.F, cx=g.K_FULL[0, 2]-g.X0, cy=g.K_FULL[1, 2]-g.Y0)
        assert (sha(seeds/f"R352_{arm}.npz") == starts["files"][arm]
                == birth[arm]["sha256"] == cfg["initial"])
        assert inner["files"] == {s[len(arm)+1:]: v for s, v in lock["files"].items()
                                  if s.startswith(arm+"/") and s != arm+"/predictions.json"}
    assert sha(REC/"trials.csv") == manifest["outputs"]["trials.csv"]
    return lock["files"], starts["files"]


def n(x):
    return int(np.count_nonzero(x))


def ratio(a, b):
    return float(a/b) if b else None


def read(run, seeds, hashes, seedhash):
    fields, views = {}, {}
    versions = {}
    for arm, size in zip(ARMS, (3842, 25253)):
        keys = ("xyz", "alpha", "scale", "gray", "quat")
        s = fields[arm] = r.fields(seeds/f"R352_{arm}.npz", seedhash[arm], keys)
        assert all(a.dtype == np.float32 and len(a) == size and np.isfinite(a).all()
                   for a in s.values())
        rel = arm+"/adaptive/init.npz"
        f = r.fields(run/rel, hashes[rel], ("id", "parent", "born", "xyz"))
        assert (np.array_equal(f["id"], np.arange(size)) and (f["parent"] == -1).all()
                and (f["born"] == 0).all())
        versions[arm] = f["xyz"].astype(float)
        for stage in STAGES:
            rel = arm+"/adaptive/"+stage+"_view.npz"
            h = r.fields(run/rel, hashes[rel], ("z", "alpha"))
            z, a = [h[k].astype(float) for k in ("z", "alpha")]
            assert z.shape == a.shape == g.SHAPE
            good = np.isfinite(z) & (z > 0) & np.isfinite(a) & (a > 0) & (a <= 1)
            assert np.array_equal(good, g.validity(z, a)[1]["positive"])
            views[arm+"_"+stage] = z, good
    seed = fields["full"]
    strong = seed["alpha"].reshape(-1) >= .25
    assert np.all(seed["alpha"][~strong] == np.float32(.18))
    assert all(np.array_equal(v[strong], fields["hard"][k]) for k, v in seed.items())
    assert np.array_equal(versions["full"][strong], versions["hard"])
    return views, seed["xyz"].astype(float), strong, versions["full"]


def reference(polar):
    prior = r.fields(polar/"run/predictions/A_30.npz", r.START, ("disparity_px",))
    q = r.fields(polar/"eval/A.npz", r.REFERENCE, ("q", "depth_m", "disparity_px"))
    s, z, d = [v[g.CROP].astype(float) for v in
               (prior["disparity_px"], q["depth_m"], q["disparity_px"])]
    ok = q["q"][g.CROP]
    assert np.allclose(d[ok], g.disparity(z)[ok], rtol=0., atol=1e-9)
    bands = g.bands()
    main = bands["pooled"] & ok & r.terrain()[g.CROP] & (s > 0) & np.isfinite(s)
    fine = main & (abs(s-d) <= 1.) & (abs(g.disparity(s)-z) <= 1.)
    assert (n(main), n(fine)) == (75660, 50703)
    return {"main": main, "fine": fine}, z, d


def loss(z, ok, truth, mask):
    use = mask & ok
    v = z[use]-truth[use]
    ae = abs(v)
    cnt, missing = n(mask), n(mask)-len(v)
    big = n(ae > 1)
    cap = np.minimum(1., ae).sum()+missing
    return dict(n=cnt, answered=len(v), missing=missing, over_m=big, fail=big+missing,
                bias_mm=ratio(v.sum()*1000, len(v)), mae_mm=ratio(ae.sum()*1000, len(v)),
                capped_mm=ratio(cap*1000, cnt), cap_sum_m=float(cap),
                within_sum_m=float(ae[ae <= 1].sum()))


def check_table(views, domains, truth):
    with (REC/"trials.csv").open(encoding="utf-8", newline="") as source:
        rows = [x for x in csv.DictReader(source)
                if x["method"] in views and x["support"] == "positive"]
    bands = g.bands()
    used = set()
    base = {}
    for row in rows:
        key = row["method"]
        band = row["band"].removeprefix("row")
        used.add((key, band))
        for dom, mask in domains.items():
            item = loss(*views[key], truth, mask & bands[band])
            for target, k in (("n", "n"), ("answered", "answered"), ("missing", "missing"),
                              ("fail", "fail"), ("capped_mm", "capped_mm"), ("conditional_mae_mm", "mae_mm")):
                assert abs(float(row[dom+"_"+target])-item[k]) < 1e-8, (key, band, dom, k)
            if band == "pooled":
                base.setdefault(key, {})[dom] = item
    assert len(used) == len(rows) == 18
    return base


def layers(views, truth, mask):
    z0, start = views["hard_init"]
    z1, end = views["hard_final"]
    fixed = mask & start & end
    shift = abs(z1[fixed]-truth[fixed])-abs(z0[fixed]-truth[fixed])
    out = dict(paired=dict(n=len(shift), worse=n(shift > 0.), better=n(shift < 0.),
                           tie=n(shift == 0.), delta_mae_mm=ratio(shift.sum()*1000, len(shift))))
    for tag, pick in (("answered", start), ("holes", ~start)):
        out[tag] = {step: loss(*views["hard_"+step], truth, mask & pick) for step in STAGES}
    a, b = (out[k]["final"] for k in ("answered", "holes"))
    out["hole_share"] = {k: ratio(b[k], a[k]+b[k]) for k in ("n", "fail", "cap_sum_m")}
    out["within_share"] = ratio(a["within_sum_m"]+b["within_sum_m"], a["cap_sum_m"]+b["cap_sum_m"])
    return out


def labels(dd):
    return np.searchsorted([1., 4.], np.abs(dd), side="left")


def bins(dd, dz):
    k = labels(dd)
    large = abs(dz) > 1.
    counts = np.bincount(k, minlength=3)
    assert len(dd) == counts.sum()
    return dict(n=len(k), bins=counts.tolist(), fractions=[ratio(a,len(k)) for a in counts],
                near=n(dz < -1.), far=n(dz > 1.), over=n(large), rate=ratio(n(large), len(k)),
                over_by_bin=np.bincount(k[large], minlength=3).tolist())


def project(xyz):
    uv = xyz[:, :2]*g.F/xyz[:, 2:]+[g.K_FULL[0, 2]-g.X0, g.K_FULL[1, 2]-g.Y0]
    xy = np.rint(uv).astype(int)
    d = g.FB/xyz[:, 2]
    assert np.max(abs(xy-uv)) < .001 and np.max(abs(np.rint(d)-d)) < .001
    assert ((xy >= [0, 0]) & (xy < g.SHAPE[::-1])).all()
    assert ((xy-[5, 4]) % 3 == 0).all() and 64 <= d.round().min() <= d.round().max() <= 367
    assert len(np.unique(xy, axis=0)) == len(xy)
    return xy, uv, d


def nearest(xy, uv, fine, full_ok, hard_ok):
    points = np.column_stack(np.nonzero(fine)[::-1])
    dist = cKDTree(xy).query(points, workers=1)[0]
    raw = cKDTree(uv).query(points, workers=1)[0]
    canvas = np.ones(g.SHAPE, bool)
    canvas[xy[:, 1], xy[:, 0]] = False
    assert np.array_equal(distance_transform_edt(canvas)[fine], dist)
    assert np.max(abs(dist-raw)) < .002
    return dict(n=len(points), anchors=len(xy), px_p50_p90=np.quantile(dist, [.5, .9]).tolist(),
                unrounded_px_p50_p90=np.quantile(raw, [.5, .9]).tolist(),
                at_anchor=n(dist == 0), full_holes=n(~full_ok[fine]), hard_holes=n(~hard_ok[fine]))


def centers(views, domains, z, d, xyz, strong, after):
    xy, uv, disp = project(xyz)
    xy1, _, d1 = project(after)
    assert np.array_equal(xy, xy1)
    x, y = xy.T
    anchor = np.zeros(g.SHAPE, bool)
    anchor[y[strong], x[strong]] = True
    rows = dict(max_xy_round=float(abs(xy-uv).max()), max_disp_round=float(abs(disp-disp.round()).max()),
                max_reload_diff_m=float(abs(after[:, 2]-xyz[:, 2]).max()))
    for tier, take in (("tier1", strong), ("tier2", ~strong)):
        stats = rows[tier] = dict(total=n(take))
        for band, m in g.bands().items():
            pick = take & (domains["main"] & m)[y, x]
            idx = y[pick], x[pick]
            ref, dr = z[idx], d[idx]
            diff = disp[pick]-dr
            err = xyz[pick, 2]-ref
            rec = stats[band] = bins(diff, err)
            rec.update(label_changes=n(labels(diff) != labels(disp[pick].round()-dr)),
                       reload_changes=n(labels(diff) != labels(d1[pick]-dr)),
                       reload_over_changes=n((abs(err) > 1.) != (abs(after[pick, 2]-ref) > 1.)))
            bad = {}
            for arm in ARMS:
                zz, ok = views[arm+"_final"]
                bad[arm] = ~ok[idx] | (abs(zz[idx]-ref) > 1.)
            for name, which in (("over", abs(err) > 1.), ("within", abs(err) <= 1.),
                                ("accurate", (abs(err) <= 1.) & (abs(diff) <= 1.))):
                a, b = bad["hard"], bad["full"]
                table = dict(n=n(which), both=n(which & a & b), neither=n(which & ~a & ~b),
                             hard_only=n(which & a & ~b), full_only=n(which & ~a & b))
                assert table["n"]*2 == sum(table.values())
                rec[name+"_fail"] = table
    rows["distance"] = nearest(xy[strong], uv[strong], domains["fine"],
                               views["full_init"][1], views["hard_init"][1])
    rows["hard_center"] = {name: layers(views, z, m & anchor) for name, m in domains.items()}
    return rows


def audit(run, seeds, polar):
    h, seed = verify(run, seeds)
    views, xyz, strong, after = read(run, seeds, h, seed)
    domains, z, d = reference(polar)
    published = check_table(views, domains, z)
    groups = {k: {band: layers(views, z, region & mask) for band, region in g.bands().items()}
              for k, mask in domains.items()}
    for dom in domains:
        for stage in STAGES:
            for k in ("n", "answered", "fail", "missing", "cap_sum_m"):
                val = sum(groups[dom]["pooled"][tag][stage][k] for tag in ("holes", "answered"))
                assert abs(val-published["hard_"+stage][dom][k]) < 1e-8
    out = centers(views, domains, z, d, xyz, strong, after)
    assert published["full_init"]["fine"]["missing"] == out["distance"]["full_holes"]
    assert (h, seed) == verify(run, seeds)
    return dict(manifest=MANIFEST, locked_files=len(h), roots={k:seed[k] for k in ARMS},
                reference=r.REFERENCE, prior=r.START, labels=r.LABELS,
                pooled=published, hard_split=groups, centers=out)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    parser = argparse.ArgumentParser()
    for key in ("run", "seeds", "polar", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run, args.seeds, args.polar)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")
