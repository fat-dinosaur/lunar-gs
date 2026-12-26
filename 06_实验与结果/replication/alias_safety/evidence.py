"""Immutable evidence and veto-only masks for finite, sealed peak lists."""
from dataclasses import dataclass
from itertools import combinations
from math import isfinite

NAMES = ("I", "Ijoint", "B", "Bjoint", "I4")
BANDS = ((0, 1), (2, 3), (4,))
LIMIT = (8., 1.25)
HALF = (4., 0.625)
FULL = (-1024., 1024., -40., 40.)
MASK = (1 << 25)-1


def freeze(record):
    """Keep every pre-filter peak. Never reconstruct this from survivors."""
    streams = tuple(tuple(tuple(map(float, p)) for p in record["methods"][m]["peaks"])
                    for m in NAMES)
    for peaks in streams:
        if (len(peaks) > 5 or any(len(p) != 3 or not all(map(isfinite, p)) for p in peaks)
                or any(not (abs(h) <= 1024 and abs(b) <= 40 and abs(s) <= 1.0001)
                       for h, b, s in peaks)
                or any(x[2] < y[2] for x, y in zip(peaks, peaks[1:]))):
            raise ValueError("invalid source peak archive")
    return streams


def near(p, q, radius=HALF):
    return all(abs(p[j]-q[j]) <= radius[j] for j in (0, 1))


def admissible(p):
    return abs(p[0]) <= 960. and abs(p[1]) < 35. and p[2] >= 0.60


def box(p):
    h, b = p[:2]
    return (max(FULL[0], h-HALF[0]), min(FULL[1], h+HALF[0]),
            max(FULL[2], b-HALF[1]), min(FULL[3], b+HALF[1]))


def possible(peaks, absolute, relative):
    # Scores are uncalibrated. A small gap to a capped last rank leaves
    # the support of censored alternatives unknown, not impossible.
    if len(peaks) < 2 or peaks[0][2] < 0.60:
        return (FULL,)
    top = peaks[0][2]
    width = absolute+relative*max(0., 1.-top)
    if len(peaks) == 5 and top-peaks[-1][2] <= width:
        return (FULL,)
    return tuple(box(p) for p in peaks if top-p[2] <= width)


def region(streams, quorum=2, absolute=0.005, relative=0.10):
    if (quorum not in (1, 2) or not isfinite(absolute) or not isfinite(relative)
            or min(absolute, relative) < 0.):
        raise ValueError("invalid evidence policy")
    families = []
    for group in BANDS:
        f = {r for i in group for r in possible(streams[i], absolute, relative)}
        families.append({FULL} if FULL in f else f)
    if quorum == 1:
        return tuple(sorted(set.union(*families)))
    pieces = set()
    for left, right in combinations(families, 2):
        for a in left:
            for b in right:
                x1, x2 = max(a[0], b[0]), min(a[1], b[1])
                y1, y2 = max(a[2], b[2]), min(a[3], b[3])
                if x1 <= x2 and y1 <= y2:
                    pieces.add((x1, x2, y1, y2))
    return tuple(sorted(pieces))


def contains(rectangles, point):
    return any(l <= point[0] <= r and t <= point[1] <= b for l, r, t, b in rectangles)


def span(rectangles, center):
    return tuple(max(abs(v-center[i]) for r in rectangles for v in r[2*i:2*i+2])
                 for i in (0, 1))


def flag(view, rank=0):
    return 1 << (5*view+rank)


def line_mask(streams, nominal, shift):
    if shift is None:
        return 0
    return sum(flag(i, j) for i, group in enumerate(streams) for j, p in enumerate(group)
               if abs(p[1]-nominal-shift) <= 1.5)


@dataclass(frozen=True)
class Certificate:
    reason: str
    anchor: tuple | None
    witnesses: int
    boxes: tuple

    def decide(self, retained=MASK):
        """A veto can only reject. Never replace the original winner."""
        if not isinstance(retained, int) or retained < 0 or retained > MASK:
            raise ValueError("invalid survivor mask")
        if (self.reason != "bounded" or not (retained & flag(4))
                or not (retained & self.witnesses)):
            return None
        return self.anchor


def certify(streams, quorum=2, absolute=0.005, relative=0.10):
    """The geometry bound is conditional on quorum coverage of the truth."""
    boxes = region(streams, quorum, absolute, relative)
    if any(len(group) < 2 for group in streams):
        return Certificate("incomplete", None, 0, boxes)
    p = streams[4][0]
    witnesses = sum(flag(i) for i in (2, 3)
                    if admissible(streams[i][0]) and near(p, streams[i][0]))
    if not admissible(p):
        reason = "quality"
    elif not witnesses:
        reason = "disagreement"
    elif not boxes:
        reason = "empty"
    elif any(w > t for w, t in zip(span(boxes, p), LIMIT)):
        reason = "ambiguous"
    else:
        reason = "bounded"
    return Certificate(reason, p, witnesses, boxes)
