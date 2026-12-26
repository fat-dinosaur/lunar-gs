"""Frozen public horizontal geometry only. Local coordinates are east, north in metres."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS", "OMP_THREAD_LIMIT"):
    os.environ[key] = "1"

from collections import defaultdict
import csv
from fractions import Fraction
from functools import lru_cache
import hashlib
import io
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree, distance

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REV = "1632542676c190055984c0da0dd8bfd121532f69"
PLAN = "21b4e334b3fdf85f47c35c2e1c4de7bd13c6dc53e81a49f47b451b3c2050db6c"
KERNEL = "909f4120cd066d0a1312b33035ad9cfbeefed3e8828db07e787af7bb243f789e"
SPECS = {"E008": ("lunokhod_sites", "points.csv", (8, 219, 612, 1266, 696)),
         "E014": ("next_region", "spots.csv", (16, 436, 1015, 3148, 4202))}
R = 1737400.
N, STEP, D5 = 129, 1.5, 5.
axis = np.arange(-64, 65)*STEP
lattice = np.stack(np.meshgrid(axis, -axis), axis=2).reshape(-1, 2)
ALLOWED = {"laser_support/laser_kernels.py"} | {
    folder+"/"+file for folder, pt, _ in SPECS.values() for file in (pt, "edges.csv", "centers.csv")}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


@lru_cache(None)
def public(name):
    check(name in ALLOWED, "non-public input")
    return subprocess.check_output(["git", "--no-replace-objects", "--no-lazy-fetch", "show",
                                    REV+":04_月球数据/"+name], cwd=ROOT)


@lru_cache(None)
def stencil():
    raw = public("laser_support/laser_kernels.py")
    check(sha(raw) == KERNEL, "kernel hash")
    ns = {}
    exec(compile(raw, "laser_support/laser_kernels.py", "exec"), ns)
    return ns["stencil"]


def footprints(xy):
    xys = np.array(xy)*[1., -1.]/STEP+64.
    indices, mass, ptr = [], [], [0]
    for x, y in xys:
        u, v = math.floor(x), math.floor(y)
        ri, ci, w, _ = stencil()(2.5/STEP, x-u, y-v, False)
        check(min((ri+v).min(), (ci+u).min()) >= 0 and max((ri+v).max(), (ci+u).max()) < N,
              "disk outside the finite grid")
        indices.extend((ri+v)*N+ci+u)
        mass.extend(w)
        ptr.append(len(indices))
    a = csr_matrix((mass, indices, ptr), shape=(len(xys), N*N))
    check(a.data.min() >= 0., "nonnegative disk weights")
    check(np.max(abs(a@np.ones(N*N)-1)) < 1e-10 and np.max(abs(a@lattice-xy)) < 1e-8, "P1 affine test")
    return a


def local(center, point):
    e = math.radians((point[0]-center[0]+180) % 360-180)*R*math.cos(math.radians(center[1]))
    return e, math.radians(point[1]-center[1])*R


def groups(labels):
    uniq, num = np.unique(labels, return_inverse=True)
    num = num.reshape(-1)
    order = np.argsort(num, kind="stable")
    splits = np.r_[0, np.cumsum(np.bincount(num))[:-1]]
    return dict(zip(uniq, np.split(order, splits[1:]), strict=True))


def load(study):
    folder, pfile, counts = SPECS[study]
    new = study == "E014"

    def rows(name):
        return list(csv.DictReader(io.StringIO(public(folder+"/"+name).decode("utf-8-sig"))))

    def ll(row):
        return [float(row[k]) for k in (("lon_e", "lat_n") if new else ("lon_e_deg", "lat_n_deg"))]

    site_key = "window" if new else "site"
    centers = rows("centers.csv")
    ids = [r[site_key] for r in centers]
    loc = np.array([ll(r) for r in centers])
    orbits = np.array([int(r["orbit"]) for r in centers])
    lookup = {name: i for i, name in enumerate(ids)}
    check(len(lookup) == len(ids), "site identity")
    xy, sky, labels, byname, memberships, shifts = [], [], [], {}, [], []
    for row in rows(pfile):
        s = lookup[row[site_key]]
        name = row["local_id" if new else "key"]
        o, frame, spot = map(int, name.split("/"))
        check(name not in byname and o == orbits[s] and 1 <= spot <= 5, "point identity")
        byname[name] = len(sky)
        sky.append(ll(row))
        delta = np.array(local(loc[s], sky[-1]))
        xy.append(delta if new else np.array([float(row["east_m"]), float(row["north_m"])]))
        shifts.append(np.linalg.norm(xy[-1]-delta))
        labels.append((o, frame, spot))
        memberships.append(s)
    pair, paths, tree, den, seen = [], [], defaultdict(set), [], set()
    for row in rows("edges.csv"):
        if row["kind"] != "same":
            continue
        s = lookup[row[site_key]]
        i, j = (byname[row[k]] for k in (("a", "b") if new else ("key_a", "key_b")))
        left, right = labels[i], labels[j]
        check(memberships[i] == memberships[j] == s and left[:2] == right[:2] and left[2] < right[2]
              and (i, j) not in seen, "invalid oriented edge")
        seen.add((i, j))
        path = (left[0], s, left[:2], int(row["bin15"]), (i, j))
        for t in range(5):
            tree[path[:t]].add(path[t])
        paths.append(path)
        pair.append((i, j))
        den.append(int(row["weight_denominator" if new else "inv_weight"]))
        if not new:
            check(abs(float(row["weight"])-1./den[-1]) < 1e-14, "weight mismatch")
    for path, n in zip(paths, den, strict=True):
        check(n == math.prod(len(tree[path[:t]]) for t in range(5)), "weight tree")
    check(sum(Fraction(1, n) for n in den) == 1, "original mass")
    xy = np.array(xy)
    a, b = np.array(pair).T
    used = np.unique(pair)  # A selected spot may have no accepted edge within its own frame.
    site = np.array(memberships)[a]
    frame = np.array([f"{labels[k][0]}/{labels[k][1]}" for k in a])
    track = orbits[site]
    w = 1./np.array(den)
    spot = np.array(labels)[:, 2]
    channel = np.eye(5)[spot[b]-1]-np.eye(5)[spot[a]-1]
    cat = np.array([f"{spot[i]}-{spot[j]}" for i, j in pair])
    gs, gf, gt = groups(site), groups(frame), groups(track)
    check((len(gt), len(gs), len(gf), len(xy), len(a)) == counts, "denominator")
    for s, ix in gs.items():
        check(len(ix) == int(centers[s]["same" if new else "same_edges"])
              and len(set(frame[ix])) == int(centers[s]["frames"]), "site denominator")
    check(all(abs(w[ix].sum()-1./counts[0]) < 1e-12 for ix in gt.values()), "orbit mass")
    return SimpleNamespace(name=study, ids=ids, centers=loc, orbits=orbits, sky=np.array(sky),
                           point_orbit=np.array(labels)[:, 0], point_site=np.array(memberships),
                           used=used, xy=xy, a=a, b=b, d=xy[b]-xy[a], w=w,
                           site=site, frame=frame, track=track, channel=channel, cat=cat,
                           gs=gs, gf=gf, gt=gt, max_reprojection_m=max(shifts), counts=counts)


def rank_graph(a, b):
    parents = {}
    def find(x):
        while parents.setdefault(x, x) != x:
            x = parents[x]
        return x
    for x, y in zip(a, b, strict=True):
        parents[find(x)] = find(y)
    return len(parents)-len({find(x) for x in parents})


def orth(a):
    q, s, _ = np.linalg.svd(a, full_matrices=False)
    return q[:, s > s[0]*1e-10]


def principal(a):
    _, s, vh = np.linalg.svd(a, full_matrices=len(a) == 1)
    ratio = s[1]/s[0] if len(s) > 1 and s[0] > 1.e-10 else 0.
    return int(s[0] > 1.e-10)+int(ratio > 1.e-10), s[0], ratio, np.degrees(np.arctan2(*vh[-1])) % 180.


def diagnostic(g, ix, kind, key):
    w, d = g.w[ix], g.d[ix]
    mass = w.sum()
    sw = np.sqrt(w[:, None]/mass)
    r, high, ratio, az = principal(d*sw)
    _, _, unit_ratio, _ = principal(sw*d/np.linalg.norm(d, axis=1)[:, None])
    mat = d*sw
    q = orth(g.channel[ix]*sw)
    reduced = mat-q@(q.T@mat)
    rr, h, rat, _ = principal(reduced)
    graph = rank_graph(g.a[ix], g.b[ix])
    return dict(study=g.name, level=kind, key=key, edges=len(ix), frames=len(set(g.frame[ix])),
                tracks=len(set(g.track[ix])), mass=mass, rank=r, s1_m=high, s2_m=high*ratio, ratio=ratio,
                weak_deg=az, unit_axis_ratio=unit_ratio, contrast_rank=graph, channel_rank=q.shape[1],
                independent_after_channel=graph-q.shape[1], rank_after_channel=rr,
                s1_after_m=h, s2_after_m=h*rat, ratio_after=rat,
                s2_zero_filled_m=math.sqrt(mass)*high*ratio)


def direction(g):
    records = [diagnostic(g, np.arange(len(g.w)), "all", "all")]
    for level, groups_ in (("orbit", g.gt), ("site", g.gs), ("frame", g.gf), ("channel", groups(g.cat))):
        for k, ix in groups_.items():
            records.append(diagnostic(g, ix, level, g.ids[k] if level == "site" else str(k)))
    other = np.flatnonzero(g.cat != "3-4")
    if len(other):
        records.append(diagnostic(g, other, "subset", "except_3-4"))
    return records


def xyz(ll):
    lon, lat = np.radians(ll).T
    return R*np.column_stack((np.cos(lon)*np.cos(lat), np.sin(lon)*np.cos(lat), np.sin(lat)))


def sphere(ll1, ll2):
    return 2*R*np.arcsin(np.clip(distance.cdist(xyz(ll1), xyz(ll2))/(2*R), 0, 1))


def nearest(ll, track, tag):
    vec = xyz(ll)
    tree = cKDTree(vec)
    nearest_dist = np.full(len(track), np.inf)
    for t, ix in groups(track).items():
        nearest_dist[ix] = cKDTree(vec[track != t]).query(vec[ix], workers=1)[0]
    d = 2*R*np.arcsin(nearest_dist/(2*R))
    i, j = tree.query_pairs(2*R*np.sin(192/(2*R)), output_type="ndarray").T
    lengths = np.linalg.norm(vec[i]-vec[j], axis=1)
    pairs = 2*R*np.arcsin(lengths[track[i] != track[j]]/(2*R))
    return dict(entity=tag, n=len(d), min_m=min(d), median_m=np.median(d), max_m=max(d),
                **{f"pairs_{r}m": int((pairs <= r).sum()) for r in (5, 10, 20, 50, 100, 192)})


def colocation(g):
    dt = sphere(g.centers, g.sky)
    r = np.maximum(dt[:, g.a], dt[:, g.b])+D5/2
    d = sphere(g.centers, g.centers)
    site_mass = np.bincount(g.site, weights=g.w)
    other = g.orbits[:, None] != g.orbits
    lon, lat = np.radians(g.centers).T
    vertical = R*abs(lat[:, None]-lat)
    horizontal = R*abs(lon[:, None]-lon)*np.cos(.5*(lat[:, None]+lat))
    overlap = (horizontal <= 192) & (vertical <= 192) & other
    rows = []
    for radius in (12, 24, 48, 96):
        good = r <= radius
        tracks = np.stack([good[:, ix].any(1) for ix in g.gt.values()]).sum(0)
        ranks = np.zeros(len(tracks), int)
        for s in np.where(tracks > 0)[0]:
            ix = good[s]
            ranks[s] = principal(g.d[ix]*np.sqrt(g.w[ix, None]))[0]
        rows.append(dict(study=g.name, radius_m=radius, nonempty=int((tracks > 0).sum()),
                         rank2=int((ranks == 2).sum()), multitrack=int((tracks > 1).sum()),
                         max_tracks=int(max(tracks)), multitrack_rank2=int(((ranks == 2) & (tracks > 1)).sum()),
                         multitrack_mass=site_mass[tracks > 1].sum(),
                         original_edge_mass_in_union=g.w[good.any(0)].sum()))
    return dict(centers=nearest(g.centers, g.orbits, "centers"), spots=nearest(g.sky, g.point_orbit, "spots"),
                same_spots=nearest(g.sky[g.used], g.point_orbit[g.used], "same_endpoints"),
                cross_orbit_192m_square_pairs=int(overlap.sum()//2),
                min_any_center_m=float(d[np.triu_indices(len(d), 1)].min())), rows
