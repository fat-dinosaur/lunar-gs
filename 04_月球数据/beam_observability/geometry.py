"""Read only two immutable, public E008 position/weight blobs via Git."""
import csv
from dataclasses import dataclass, fields
from io import StringIO
from pathlib import Path
import subprocess

import numpy as np


COMMIT = "2a6b8a70897eb0a936d862468db4f8da07d730d0"
BLOBS = {"points.csv": "681399370fe614f68e8846bb4754f36363ebacbb",
         "edges.csv": "000e504b939cf8d57c9eba1f2f5401dd0690112c"}
COLUMNS = {"points.csv": "site key orbit record spot east_m north_m",
           "edges.csv": "site orbit kind key_a key_b bin15 inv_weight weight"}


def _read(name):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=Path(__file__).resolve().parent)

    blob = BLOBS[name]
    if git("rev-parse", COMMIT+":04_月球数据/lunokhod_sites/"+name).decode().strip() != blob:
        raise ValueError("unrecognized geometry blob")
    rows = csv.reader(StringIO(git("cat-file", "blob", blob).decode("utf-8-sig")))
    header = next(rows)
    keep = COLUMNS[name].split()
    index = [header.index(k) for k in keep]
    for row in rows:
        yield {k: row[i] for k, i in zip(keep, index)}


@dataclass(frozen=True)
class Layout:
    a: np.ndarray                 # local (east, north) in m
    b: np.ndarray
    spots: np.ndarray             # two directed channels
    weights: np.ndarray           # original, not rescaled
    tracks: np.ndarray
    sites: np.ndarray
    frames: np.ndarray
    keys: np.ndarray

    def take(self, select):
        return Layout(*(getattr(self, f.name)[select] for f in fields(self)))

    @property
    def pair(self):
        return np.array([f"{min(a,b)}-{max(a,b)}" for a, b in self.spots])

    @property
    def w(self):
        return self.weights/self.weights.sum()

    def groups(self):
        pair = self.pair
        yield "all", self
        for k in sorted(set(pair)):
            yield k, self.take(pair == k)
        if (pair != "3-4").any():
            yield "others", self.take(pair != "3-4")
        for t in sorted(set(self.tracks)):
            yield "orbit_"+t, self.take(self.tracks == t)

    def incidence_rank(self):
        parent = {}

        def root(u):
            parent.setdefault(u, u)
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        rank = 0
        for i, j in self.keys:
            x, y = root(i), root(j)
            if x != y:
                parent[x] = y
                rank += 1
        return rank

    def incidence(self):
        _, codes = np.unique(self.spots, return_inverse=True)
        channels = codes.reshape(-1, 2)
        eye = np.eye(channels.max()+1)
        return eye[channels[:, 1]]-eye[channels[:, 0]]


def load_layout():
    point = {}
    for row in _read("points.csv"):
        k = row["site"], row["key"]
        if k in point:
            raise ValueError("duplicate point in site")
        point[k] = row
    data, tree = [], {}
    for row in _read("edges.csv"):
        if row["kind"] != "same":
            continue
        site, track = row["site"], row["orbit"]
        a, b = [point[site, row[k]] for k in ("key_a", "key_b")]
        if not (a["orbit"] == b["orbit"] == track and a["record"] == b["record"]
                and int(a["spot"]) < int(b["spot"])):
            raise ValueError("invalid same-frame geometry")
        frame = track+"/"+a["record"]
        keys = a["key"], b["key"]
        path = (track, site, frame, row["bin15"], keys)
        for j in range(len(path)):
            tree.setdefault(path[:j], set()).add(path[j])
        data.append((path, row, a, b))
    records = []
    for path, row, a, b in data:
        inv = np.prod([len(tree[path[:j]]) for j in range(len(path))])
        if int(row["inv_weight"]) != inv or abs(float(row["weight"])-1./inv) > 1.e-14:
            raise ValueError("frozen hierarchy mismatch")
        track, site, frame, _, keys = path
        xy = [[float(p[k]) for k in ("east_m", "north_m")] for p in (a, b)]
        records.append((*xy, [int(a["spot"]), int(b["spot"])], float(row["weight"]),
                        track, site, frame, keys))
    g = Layout(*(np.array(c) for c in zip(*records)))
    if (len(g.weights) != 696 or len(set(g.sites)) != 219 or len(set(g.tracks)) != 8
            or len(set(g.frames)) != 612 or len(set(g.keys.ravel())) != 1266
            or abs(g.weights.sum()-1.) > 1.e-12 or len(set(map(tuple, g.keys))) != len(records)
            or not np.isfinite(g.a+g.b).all()):
        raise ValueError("wrong frozen support")
    return g
