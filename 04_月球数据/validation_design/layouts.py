"""Rigid, synthetic revisit offers tied to two E008 template classes."""
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beam_observability import Design, Layout, load_layout

BASE = 18.71
GRID_RADIUS = 96.
GUARD = 6.  # radius 4 plus horizontal translation 2
PRIMARY = "six"
SWAP = "swap"
PREMIUM = "seven"


def axes(g):
    v = g.b-g.a
    angles = np.arctan2(v[:, 0], v[:, 1])
    z = g.w@np.exp(2j*angles)
    return float((np.degrees(.5*np.angle(z))) % 180.), float(abs(z))


def directions(g):
    v = g.b-g.a
    length = np.linalg.norm(v, axis=1)
    u = v/length[:, None]
    vals = np.linalg.eigvalsh((u.T*g.w)@u)
    angle, ratio = axes(g)
    return dict(edges=len(v), mass=float(g.weights.sum()), sites=len(set(g.sites)),
                axis_deg=angle, axial_strength=ratio, weak_eigenvalue=float(vals[0]),
                effective_dimension=float(1./(vals@vals)),
                mean_length_m=float(g.w@length), min_length_m=float(length.min()),
                max_length_m=float(length.max()))


def diagnose(g):
    records = []
    tracks = sorted(set(g.tracks))
    for label, sample in (("all", g), ("3-4", g.take(g.pair == "3-4"))):
        parts = {t: sample.take(sample.tracks == t) for t in tracks}
        for size in range(1, len(tracks)+1):
            options = []
            for subset in combinations(tracks, size):
                # Re-normalize original mass within a descriptive subset only.
                group = parts[subset[0]] if size == 1 else sample.take(np.isin(sample.tracks, subset))
                rec = directions(group)
                options.append((rec["weak_eigenvalue"], subset, rec))
            options.sort(key=lambda a: (-a[0], a[1]))
            best, subset, row = options[0]
            records.append(dict(sample=label, tracks=size, subsets=len(options),
                                best_axes=" ".join(subset), min_weak=options[-1][0],
                                median_weak=float(np.median([a[0] for a in options])),
                                max_weak=best, best_dim=row["effective_dimension"]))
    return records


@dataclass(frozen=True)
class Template:
    name: str
    extra: int
    a: np.ndarray
    b: np.ndarray
    spots: np.ndarray
    frame: np.ndarray
    source: str
    count: int
    length: float

    def offer(self, axis_deg, layout=PRIMARY):
        """Rotate an entire relative pattern in (east,north), never individual beams."""
        primary = (self.spots[:, 0] == 3) & (self.spots[:, 1] == 4)
        v = (self.b-self.a)[primary].mean(axis=0)
        phi = np.radians(axis_deg)-np.arctan2(*v)
        rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
        if layout == PRIMARY:
            keep = primary
        elif layout == PREMIUM:
            keep = np.ones(len(self.a), bool)
        elif layout == SWAP:
            new = (self.spots[:, 0] == self.extra) & (self.spots[:, 1] == 3)
            keep = new | (primary & (self.frame != self.frame[new][0]))
        else:
            raise ValueError("unknown layout")
        return Offer(self.name, float(axis_deg), layout, self.a[keep]@rot, self.b[keep]@rot,
                     self.spots[keep], self.frame[keep])


@dataclass(frozen=True)
class Offer:
    name: str
    angle_deg: float
    layout: str
    a: np.ndarray
    b: np.ndarray
    spots: np.ndarray
    frame: np.ndarray

    @property
    def returns(self):
        return len({(int(f), int(s)) for f, pair in zip(self.frame, self.spots) for s in pair})

    @property
    def code(self):
        return f"{self.name}@{self.angle_deg:.9f}:{self.layout}"

    @property
    def w(self):
        _, inv, counts = np.unique(self.frame, return_counts=True, return_inverse=True)
        return 1./(len(counts)*counts[inv])

    def matrix(self):
        return assemble([self])


def assemble(offers):
    """Joint layout for one artificial site. One distinct track per round."""
    if not offers:
        raise ValueError("at least one pass required")
    def cat(field):
        return np.concatenate([getattr(a, field) for a in offers])
    tracks = np.repeat(np.arange(len(offers)), [len(a.frame) for a in offers])
    frames = 3*tracks+cat("frame")
    spots = cat("spots")
    return Layout(cat("a"), cat("b"), spots, cat("w")/len(offers), tracks,
                  np.zeros_like(tracks), frames, 10*frames[:, None]+spots)


def templates(g):
    pool = {1: [], 2: []}
    for site in sorted(set(g.sites)):
        s = g.take(g.sites == site)
        frames, inv = np.unique(s.frames, return_inverse=True)
        primary = s.pair == "3-4"
        if len(frames) != 3 or primary.sum() != 3 or len(s.a) != 5:
            continue
        unique = set(s.spots.ravel())-{3, 4}
        if len(unique) != 1 or next(iter(unique)) not in pool:
            continue
        extra = next(iter(unique))
        center = .5*(s.a+s.b)[primary].mean(axis=0)
        a, b = s.a-center, s.b-center
        if np.linalg.norm(np.vstack((a,b)), axis=1).max()+GUARD >= GRID_RADIUS:
            continue
        length = np.linalg.norm((b-a)[primary], axis=1).mean()
        pool[extra].append((float(length), str(site), a, b, s.spots, inv))
    result = {}
    for extra, label in [(1, "A"), (2, "B")]:
        rows = sorted(pool[extra], key=lambda r: r[:2])
        if not rows:
            raise ValueError(f"no eligible template in class {label}")
        length, site, a, b, spots, frame = rows[(len(rows)-1)//2]
        result[label] = Template(label, int(extra), a, b, spots, frame, site, len(rows), length)
    return result


def catalog(g, shapes, limited=False, layout=PRIMARY):
    if limited:
        headings = [axes(g.take((g.tracks == t) & (g.pair == "3-4")))[0]
                    for t in sorted(set(g.tracks))]
    else:
        headings = BASE+np.arange(0., 180., 15.)
    return [shapes[name].offer(angle, layout) for name in ("A", "B") for angle in headings]


def controls(shapes, n_extra, layout=PRIMARY):
    """Apply fixed comparison rules to the added passes only."""
    root = shapes["A"].offer(BASE)
    plans = {}
    for strategy in ("copy", "same_axis", "even"):
        row = [root]
        for j in range(1, n_extra+1):
            pattern = "A" if strategy == "copy" or j%2 == 0 else "B"
            delta = 15.*np.floor(12.*j/(n_extra+1)+.5) if strategy == "even" else 0.
            row.append(shapes[pattern].offer(BASE+delta, layout))
        plans[strategy] = row
    return plans
