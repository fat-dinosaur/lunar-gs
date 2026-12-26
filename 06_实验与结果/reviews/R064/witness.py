"""R064 exact counterexamples. No seed, fitted image or file input."""
from pathlib import Path
from math import isqrt
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import (C, U, Fraction as F, d4, dif, infer, require, support, ticks, json, np)
from paired_relief import _field, _tone
from paired_relief.sensor import N, PIECES, X, observe
from shape_continuum import estimate

x, y = np.meshgrid(X, np.arange(N))
z = x-2*y+16
crop = np.s_[:, 8:41]
d = np.maximum(abs(x-16), abs(y-16))
noise = np.zeros((2, N, N), np.int64)
rows = np.arange(N)


def hill(c=16, satellite=16, k=2):
    r = np.maximum(abs(x-16), abs(y-c))
    r2 = (x-16)**2+(y-satellite)**2
    small = np.fromiter(map(isqrt, r2.flat), np.int64).reshape(x.shape)
    return 12*np.clip(13-r, 0, 13-k)+2*np.maximum(0, 6-small)


def member(h, c, satellite, k, rec):
    """Assert a registered hypothesis, including its survival after screening."""
    param = (1, 13, k, 12, 0, satellite-c, 6)
    j = support.PARAMS.index(param)
    require(h == hill(c, satellite, k), "reference shape")
    require(support.templates()[0][18-c:51-c, 2:35, j] == h[crop], "wrong template")
    require(rec.support.mask[1, C.index((16, c)), j], "compatible template dropped")


class Draw:
    """Prescribed values inside each allowed draw range, not draws of a particular PRNG."""
    def __init__(self, enabled, pace, phase, kind):
        self.offsets = iter((phase if kind == "fine" else 0, 0))
        self.kind, self.enabled, self.pace = kind, enabled, pace

    def integers(self, low, high=None, size=None, dtype=None):
        if size is None:
            t = next(self.offsets)
            require(0 <= t < low, "field phase")
            return t
        if self.kind == "fine":
            v = np.full(size, -1, dtype)
            v[self.enabled] = 2*((np.arange(size[1])//self.pace) % 2)-1
        else:
            v = np.full(size, 16 if self.kind == "tone" else 0, dtype)
        require((low <= v) & (v < high), "field nodes")
        return v


def woven(enabled, pace, phase):
    def draw(kind):
        return Draw(enabled, pace, phase, kind)
    light = _field(draw("coarse"), 3)+3*_field(draw("fine"), 1) >= 0
    tex = _tone(draw("tone"), light)
    require(tex.shape == (N, PIECES), "material shape")
    require(np.ptp(tex, axis=1) == 3968*np.isin(rows, enabled), "material contrast")
    return tex


def prior(h, cy):
    # y=-1 is an exterior zero for cy=12. No padding enters the camera or disk.
    a = np.pad(h, ((1, 0), (0, 0)))[cy-12:cy+15, 11:38]
    r = np.maximum.reduce(abs(np.indices(a.shape)-13))
    require(a.shape == (27, 27) and h.min() >= 0, "height layout")
    require(h[np.maximum(abs(x-16), abs(y-cy)) >= 13] == 0, "support")
    steps = [np.diff(w, axis=1) for v in (a, a.T) for w in (v[:, 13:], v[:, 13::-1])]
    require(max(abs(s).max() for s in steps) <= 14, "slope")
    rise = int(max(s.max() for s in steps))
    span = np.maximum.reduce([v-a for v in d4(a)])
    excess = int((span-np.clip(36-4*r, 8, 24)).max())
    return dict(outward=rise, d4=int(span.max()), excess=max(0, excess), center_in=14 <= cy <= 18,
                trend_local=bool(rise <= 4 and span.max() <= 24), soft_local=rise <= 4 and excess <= 0)


def number(n):
    return str(F(int(n), U))


def loss(v, h, cy):
    disk = ((x-16)**2+(y-cy)**2 <= 4)[crop]
    t = h[crop]*U
    bad = abs(v-t)-abs(t)
    i, j = map(int, np.unravel_index(bad.argmax(), bad.shape))
    delta = abs(dif(v-t))-abs(dif(t))
    return dict(overshoot=number((v-t).max()), damage=number(bad.max()), n_bad=int((bad > 0).sum()),
                delta_damage=number(delta.max()), n_bad_diff=int((delta > 0).sum()),
                worst_xy=[j, i], true=number(t[i, j]), action=number(v[i, j]),
                disk_ratio=str(F(int(v[disk].sum()), int(t[disk].sum()))))


def pair(src, alt, enabled, first=(16, 16, 2), cy=16, other=None, pace=3, phase=0):
    require(src[enabled] == alt[enabled], "textured rows differ")
    tex = woven(enabled, pace, phase)
    codes, boxes = observe(z+src, tex, (-5, 3), noise)
    c2, b2 = observe(z+alt, tex, (-5, 3), noise)
    require(codes == c2, "different codes")
    require(boxes == b2, "different raw integrals")
    require(np.ptp(codes) > 2000, "weak observation")
    initial = z[crop]/64
    l, u, records = infer(codes, initial)
    for h in (src, alt):
        require((l <= (z+h)[crop]/64) & ((z+h)[crop]/64 <= u), "outside common hull")
    reg = records["registered"]
    member(src, *first, reg)
    if other is not None:
        member(alt, cy, *other, reg)
    check = prior(alt, cy)
    out = dict(prior=check, candidates=reg.candidates, identical_integrals=int(b2.size),
               identical_codes=int(c2.size), code_span=int(np.ptp(codes)))
    for method, rec in records.items():
        v = ticks(rec.height_m-initial)
        for a, t in ((v, src[crop]*U), (dif(v), dif(src[crop]*U))):
            require((np.minimum(0, t) <= a) & (a <= np.maximum(0, t)), "unsafe reference action")
        result = loss(v, alt, cy)
        if method == "direct1" or other is not None or (
                method in ("soft", "trend") and check["center_in"] and check[method+"_local"]):
            require(result["n_bad"] == result["n_bad_diff"] == 0, "unsafe in-model action")
            if method != "direct1":
                require(rec.guaranteed_fraction <= F(result["disk_ratio"]), "in-model guarantee")
        out[method] = dict(result, moved=int(np.count_nonzero(v)), signs=list(rec.signs),
                           centers=len(rec.centers_xy or ()), guarantee=str(rec.guaranteed_fraction))
    return out


def box():
    """Only the outward constraint is wrong at the declared center. No sensor assertion."""
    inside = d < 13
    lower = 3*inside
    upper = np.where(d == 0, 3, 100)*inside
    h = (3+10*np.minimum(np.minimum(abs(x-16)+abs(y-16), 2), 12-d))*inside
    require((lower <= h) & (h <= upper), "not covered")
    require(prior(h, 16)["outward"] == 10 and prior(h, 16)["d4"] == 0, "wrong box control")
    rec = estimate(z[crop]/64, (z+lower)[crop]/64, (z+upper)[crop]/64, family="soft")
    require(rec.centers_xy == ((16, 16),) and rec.signs == (1,), "hidden ambiguity")
    v = ticks(rec.height_m-z[crop]/64)
    require(v == lower[crop]*U, "unexpected action")
    r = loss(v, h, 16)
    require(rec.guaranteed_fraction == F(39, 119) and r["disk_ratio"] == "39/239", "wrong ratios")
    return dict(r, guarantee=str(rec.guaranteed_fraction))


def report():
    ref = hill()
    step = np.maximum(0, ref[18]-14*np.maximum(0, y-18))
    step[y <= 18] = ref[y <= 18]
    near = np.maximum(step, ref-24)
    low = np.minimum(ref, 1+4*d)
    examples = dict(
        outward=pair(ref, np.minimum(ref, 1+14*d), rows[abs(rows-16) >= 6]),
        soft_pair=pair(ref, low, rows[abs(rows-16) >= 10]),
        symmetry=pair(ref, near, rows[rows <= 18]),
        ambiguous=pair(hill(14, 14), hill(18, 18), [16], (14, 14, 2), 18, (18, 2)),
        outside12=pair(hill(18, 18), hill(12, 12), [15], (18, 18, 2), 12),
        outside13=pair(hill(18, 16, 3), hill(13, 16, 3), [16], (18, 16, 3), 13, phase=12),
        periodic=pair(ref, ref, rows, pace=2))
    for key in ("outward", "symmetry", "outside12"):
        require(F(examples[key]["soft"]["damage"]) > 0, "missing counterexample")
    require(examples["outward"]["prior"]["excess"] == 0 and
            examples["symmetry"]["prior"]["trend_local"] and
            examples["symmetry"]["prior"]["excess"] > 0, "wrong control")
    for name in ("outside12", "outside13"):
        require(examples[name]["prior"]["soft_local"], "multiple changes")
    a = examples["outside13"]["soft"]
    require(F(a["disk_ratio"]) < F(1, 4) < F(a["guarantee"]), "outside-center control")
    require(F(examples["ambiguous"]["soft"]["guarantee"]) >= F(1, 4), "center ambiguity")
    require(examples["soft_pair"]["prior"]["soft_local"] and
            F(examples["soft_pair"]["registered"]["damage"]) > 0, "unexpected template behavior")
    disk = (x-16)**2+(y-16)**2 <= 4
    require((low[disk].sum(), ref[disk].sum()) == (77, 1840), "same-code bound")
    require(all(examples["periodic"][m]["moved"] == 0 for m in
                ("direct1", "trend", "soft", "registered")), "texture control")
    return dict(analytic_box=box(), sensor=examples, uniform_upper="77/1840")


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))
