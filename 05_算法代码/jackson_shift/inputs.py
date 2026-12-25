"""Read only the four public pressure arrays referenced by pre-verified receipts."""
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

METHODS = ("plane", "stereo", "prior", "gs", "inverse", "joint",
           "traditional", "p_direct", "p_gs", "p_inverse")
ORBITS = (876, 1216, 1911, 2432, 2954, 3475, 3997, 4518,
          5388, 5561, 6431, 7474, 8169, 10079, 10254, 10949)
AXIS = np.arange(-8, 9)*.75
RADII = (3, 6)
MID = 144


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _encode(v):
    return (json.dumps(v, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def _identity(a):
    return sha256(_encode([a.dtype.str, list(a.shape)])+a.tobytes(order="C")).hexdigest()


def _plain(path):
    require(not path.is_symlink() and not path.is_junction(), "linked pressure path")
    return path


def pressure_root(package):
    base = Path(package).absolute()
    require(".." not in base.parts, "path traversal")
    for part in (*reversed(base.parents), base):
        _plain(part)
    # Standard prediction root. Explicit pressure-only directories are also valid.
    out = _plain(base/"out")
    return out if out.is_dir() else base


def _read(root, key, record, keys):
    folder = _plain(root/key)
    path = _plain(folder/"pressure.npz")
    require(path.is_file() and path.stat().st_nlink == 1 and path.stat().st_size < 2_000_000,
            "missing, linked or oversized table")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == record["sha256"], "pressure hash")
    names = ("key", "axis_m", "disc_m", "full")
    with ZipFile(BytesIO(raw)) as f:
        files = f.infolist()
        require(len(files) == 4 and {i.filename for i in files} == {k+".npy" for k in names}
                and sum(i.file_size for i in files) < 2_000_000, "pressure inventory")
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        data = {k: f[k] for k in names}
    require({k: _identity(v) for k, v in data.items()} == record["arrays"], "array hash")
    z, valid = data["disc_m"], data["full"]
    n = len(keys)
    require(data["key"].dtype.kind == "U" and data["key"].tolist() == keys
            and data["axis_m"].dtype == np.float64 and np.array_equal(data["axis_m"], AXIS)
            and z.shape == (n, 10, 17, 17) and z.dtype == np.float64
            and valid.shape == (n, 17, 17) and valid.dtype == np.bool_
            and np.where(valid[:, None], np.isfinite(z), np.isnan(z)).all(), "table dimensions or support")
    return z.reshape(n, 10, -1), valid.reshape(n, -1)


def _vector(v):
    require(isinstance(v, list) and len(v) == 10 and all(type(x) in (int, float) for x in v),
            "ten numbers required")
    a = np.asarray(v, float)
    require(np.isfinite(a).all(), "nonfinite vector")
    return a


def _spot(s, z, valid):
    nominal = s["common"]
    require(nominal["disc_full"] is bool(valid[MID]) and type(s["common6"]["disc_full"]) is bool
            and nominal["disc_full"] <= s["common6"]["disc_full"], "wrong nominal support")
    if valid[MID]:
        center = _vector(nominal["disc_m"])
        require(abs(z[:, MID]-center).max() <= 1.e-6, "wrong zero node")
    else:
        require(nominal["disc_m"] == [None]*10, "substitution for missing disk")
        center = np.full(10, np.nan)
    bounds = []
    for r in RADII:
        p = s["pressure"][str(r)]
        u, v = (4, 13) if r == 3 else (0, 17)
        mask = valid.reshape(17, 17)[u:v, u:v]
        circle, box = p["circle_full"], p["box_full"]
        require(type(circle) is bool and type(box) is bool and box <= circle <= nominal["disc_full"]
                and p["slice"] == [u, v] and p["nodes_full"] == int(mask.sum()), "wrong pressure support")
        if circle:
            t = AXIS[u:v]**2
            require(mask[t[:, None]+t <= r*r].all(), "circle is not supported")
        x, y = p["interpolation_m"], p["numerical_m"]
        if box:
            x, y = _vector(x), _vector(y)
            require(mask.all() and x.min() >= 0 and y.min() >= 0, "invalid allowance")
        else:
            require(x is None and y is None, "unproved allowance")
            x = y = np.full(10, np.nan)
        bounds.append((circle, box, x, y))
    require(all(bounds[1][i] <= bounds[0][i] for i in (0, 1)), "non-nested pressure")
    return center, bounds


def prepare(rows, refs):
    """Shape and weight guards. Signature authority and horizontal key audit stay upstream."""
    require(type(rows) is list and len(rows) == 436 and type(refs) is dict
            and all(x is None or type(x) is int for x in refs.values()), "receipt/reference batch")
    tracks, sites, seen, frames = defaultdict(list), set(), set(), set()
    totals = defaultdict(Fraction)
    job = rows[0]["binding"]["job_sha256"]
    n = 0
    for i, row in enumerate(rows, 1):
        b = row["binding"]
        p = b["position"]
        k, o, site, keys = p["key"], p["orbit"], p["site"], p["point_keys"]
        require(k == f"{i:03d}" and site not in sites and o in ORBITS and type(o) is int
                and b["job_sha256"] == job and b["schema"] == "E014.image-only.1"
                and b["role"] == "evaluation" and b["methods"] == list(METHODS)
                and b["axes"] == ["south", "east"] and b["kernel"] == "P1-uniform-disc"
                and b["height_unit"] == "m" and b["diameter_m"] == 5
                and b["pressure_radii_m"] == list(RADII) and b["pressure_axis_m"] == AXIS.tolist()
                and sha256(_encode(b)).hexdigest() == row["signature"], "wrong job, order or axes")
        sites.add(site)
        require([s["key"] for s in row["spots"]] == keys and 1 <= len(keys) <= 15
                and len(set(keys)) == len(keys) and seen.isdisjoint(keys), "spot inventory")
        seen.update(keys)
        by_key = {s["key"]: s for s in row["spots"]}
        local = set()
        for s in by_key.values():
            require(s["key"] == f'{o}/{s["record"]}/{s["spot"]}' and 1 <= s["spot"] <= 5,
                    "local identity")
            local.add((o, s["record"]))
        require(len(local) == p["frames"] and frames.isdisjoint(local), "frame reuse")
        frames.update(local)
        pairs, used = set(), set()
        for e in row["same_edges"]:
            a, c, den = e["key_a"], e["key_b"], e["inv_weight"]
            require(a in by_key and c in by_key and a < c and (a, c) not in pairs
                    and by_key[a]["record"] == by_key[c]["record"] and type(den) is int and den > 0,
                    "invalid same-frame edge")
            used.add((o, by_key[a]["record"]))
            pairs.add((a, c))
            totals[o] += Fraction(1, den)
        require(len(pairs) == p["same_edges"] and used == local, "missing edge or frame")
        n += len(pairs)
        tracks[o].append(row)
    require(seen == refs.keys() and len(seen) == 3148 and len(frames) == 1015 and n == 4202
            and set(tracks) == set(ORBITS) and set(totals.values()) == {Fraction(1, 16)}, "E014 inventory")
    return tracks


def track(root, rows, refs):
    zs, masks, six, nominal, bounds, edge, den, y, empty = [], [], [], [], [], [], [], [], []
    for row in rows:
        p = row["binding"]["position"]
        keys = p["point_keys"]
        z, valid = _read(root, p["key"], row["files"]["pressure.npz"], keys)
        zs.append(z)
        masks.append(valid)
        indices = {}
        blank = row["center"]["common"]["n"] == 0
        require(not blank or not valid.any(), "nonempty pressure on empty domain")
        for s, h, good in zip(row["spots"], z, valid, strict=True):
            indices[s["key"]] = len(six)
            six.append(s["common6"]["disc_full"])
            v, u = _spot(s, h, good)
            nominal.append(v)
            bounds.append(u)
        for e in row["same_edges"]:
            a, b = e["key_a"], e["key_b"]
            edge.append((indices[a], indices[b]))
            den.append(e["inv_weight"])
            empty.append(blank)
            x, v = refs[a], refs[b]
            y.append(np.nan if x is None or v is None else (v-x)/1000.)
    a, b = np.array(edge).T
    data = SimpleNamespace(z=np.concatenate(zs), valid=np.concatenate(masks), center=np.array(nominal),
                           six=np.asarray(six), a=a, b=b, w=1./np.array(den, float), den=den,
                           y=np.array(y), blank=np.array(empty), pressure={})
    for j, r in enumerate(RADII):
        data.pressure[r] = tuple(np.array(col) for col in zip(*(u[j] for u in bounds), strict=True))
    return data
