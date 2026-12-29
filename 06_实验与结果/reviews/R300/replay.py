"""R300. Rebuild frozen data and estimators, independently audit their path tables."""
import csv
from hashlib import sha256
import os
from pathlib import Path
import sys

for thread in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    if os.getenv(thread) != "1":
        raise RuntimeError(f"set {thread}=1")
if not __debug__:
    raise RuntimeError("assertions required")

import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / "local" / "R300"
sys.path.insert(0, str(HERE.parent))

from R273 import upstream
from R273.scene import generator as solid
from R285 import stereo
from R286 import solver
from R286.challenge import generator as sheet

D = 2 + .5 * np.arange(25)
CROP = np.s_[4:52, 18:86]
ARMS = upstream.ARMS + stereo.ARMS + solver.ARMS[3:]
SUITES = dict(R273=6, R286=8)


def records(name):
    with (HERE.parent / "R290" / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(*items):
    h = sha256()
    for item in items:
        h.update(item.encode("ascii") if isinstance(item, str)
                 else np.asarray(item, dtype="<f8").tobytes())
    return h.hexdigest()


def peak():
    import psutil
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):
        print(f"peak working set {info.peak_wset / 2**20:.1f} MiB")
        assert info.peak_wset < 10**9


def unary(ref, target, sign):
    """A horizontal half-pixel grid followed by padded 3-by-3 filtering."""
    h, w = ref.shape
    strip = np.empty((h, 2*w-1))
    strip[:, ::2] = target
    strip[:, 1::2] = .5 * (target[:, 1:] + target[:, :-1])
    x = 2*np.arange(w)[:, None] + sign * np.arange(4, 29)
    ok = (x >= 0) & (x <= 2*w-2)
    clip = x.clip(0, 2*w-2)
    delta = abs(strip[:, clip] - ref[..., None]).clip(max=.16)
    top, bot = np.zeros_like(delta), np.zeros_like(delta)
    guide = np.pad(ref, 1, mode="edge")
    loss = np.pad(delta, ((1, 1), (1, 1), (0, 0)), mode="edge")
    valid = np.pad(ok, ((1, 1), (0, 0)), mode="edge")
    for i in range(3):
        for j in range(3):
            p = np.s_[i:i+h, j:j+w]
            diff = (guide[p]-ref)/.055
            weight = np.exp(-.5 * ((i-1)**2 + (j-1)**2 + diff**2))
            wgt = weight[..., None] * valid[j:j+w]
            top += loss[p] * wgt
            bot += wgt
    return np.where(ok, top / bot.clip(min=1.e-10), .06)


def paths(u, guide):
    """Full 25-by-25 transition, no optimized 3-neighbor update."""
    dist = abs(np.subtract.outer(D, D))
    base = np.select([dist == 0, dist == .5], [0., .008], default=np.inf)
    total = np.zeros_like(u)
    for axis in (0, 1):
        for sign in (1, -1):
            g, x, out = [a.swapaxes(0, axis)[::sign] for a in (guide, u, total)]
            caps = .012 + .043*np.exp(-abs(np.diff(g, axis=0))/.05)
            prev = x[0]
            out[0] += prev
            for k, cap in enumerate(caps, 1):
                penalty = np.minimum(base, cap[:, None, None])
                rel = prev - prev.min(1, keepdims=True)
                prev = x[k] + (rel[:, :, None] + penalty).min(1)
                out[k] += prev
    return total/4


def reverse_table(images, raw):
    """Reproduce R285 independently, retaining its final cost before argmin."""
    agree, hide = [], []
    for j, sign in enumerate((1, -1)):
        other = images[1+j]
        side = paths(unary(other, images[0], -sign), other)
        diff = (side - side.min(2, keepdims=True)).clip(max=.08)
        near = np.stack([diff[..., max(0, k-1):k+2].min(2) for k in range(25)], -1)
        front = np.stack([diff[..., k+2:].min(2, initial=.08) for k in range(25)], -1)
        x = 2*np.arange(images.shape[2])[:, None] + sign * np.arange(4, 29)
        ok = (x >= 0) & (x <= 206)

        def read(a, default):
            k = np.arange(25)
            lo = a[:, (x//2).clip(0, 103), k]
            hi = a[:, ((x+1)//2).clip(0, 103), k]
            return np.where(ok, (lo+hi)*.5, default)

        v, f = read(near, 0.), read(front, .08)
        agree.append(raw[j] + .5*v)
        hide.append(.018 + f + (.02 + f - v).clip(0., .02))
    cost = np.minimum.reduce([agree[0]+agree[1], agree[0]+hide[1], hide[0]+agree[1]])
    return paths(cost*.5, images[0])


def visibility(raw, side, sign):
    """Analytic projection of the two modes. U is an upper bound before any hit test."""
    ids = np.arange(25)
    best = side.argmin(-1)
    alt = np.where(abs(ids-best[..., None]) >= 3, side, np.inf).argmin(-1)
    modes = np.stack([best, alt], -1)
    take = lambda a, k: np.take_along_axis(a, k, axis=-1)
    value = take(side, modes)
    weight = np.exp((value[..., :1]-value)/.010)
    weight /= weight.sum(-1, keepdims=True)
    weight *= np.exp(-take(raw, modes)/.060)
    w = np.zeros_like(weight)
    for step in (-1, 1):
        k = modes+step
        other = take(side, k.clip(0, 24))
        w += np.where((k >= 0) & (k < 25), np.exp((value-other)/.010), 0.)
    variance = .25/12 + .25*w/(1+w)
    upper = np.zeros_like(best, dtype=float)
    cover = np.zeros_like(side)
    for shift in range(1, 14):
        dst = np.arange(shift, 104) if sign == 1 else np.arange(104-shift)
        src = dst-sign*shift
        upper[:, dst] = np.maximum(upper[:, dst], weight[:, src].sum(-1))
        intensity = np.zeros((len(best), len(dst), 25))
        for k in (0, 1):
            d = D[modes[:, src, k, None]]
            var = variance[:, src, k, None]
            dx = D + shift - d
            t = var + .44**2
            z = d-D-.75+dx*var/t
            taper = np.exp(-dx**2/(2*t)) * ndtr(z*np.sqrt(t/(.44**2 * var)))
            intensity += weight[:, src, k, None]*taper
        cover[:, dst] = np.maximum(cover[:, dst], intensity)
    assert (cover >= 0).all() and (cover <= upper[..., None]+1e-15).all() and upper.max() <= 1
    return upper, cover


def audit(images, camera, answers):
    ref = images[0]
    raw = np.stack([unary(ref, images[j], s) for j, s in ((1, 1), (2, -1))])
    np.testing.assert_array_equal(raw, upstream.image_costs(images))
    joint = paths((raw[0] + raw[1]) / 2, ref)
    side = np.stack([paths(a, ref) for a in raw])
    for u, obj in zip([*raw, raw.mean(0)], [*side, joint], strict=True):
        np.testing.assert_array_equal(obj, upstream.paths(u, ref))
    rev = reverse_table(images, raw)
    h = joint.argmin(-1)
    q = joint.min(-1)
    for key, obj in zip(("left", "right", "none", "reverse"), (*side, joint, rev), strict=True):
        np.testing.assert_array_equal(D[obj.argmin(-1)], answers[key])

    caps, covers = [], []
    for j, s in enumerate((1, -1)):
        upper, cov = visibility(raw[j], side[j], s)
        modes = solver.old.modes_from(side[j], 2)
        frozen = solver.field(modes, raw[j], camera, ref, s, "gauss")
        np.testing.assert_allclose(cov, frozen, atol=2.e-13, rtol=0.)
        caps.append(upper)
        covers.append(frozen)
    support = np.stack(covers[::-1]) * (1-np.stack(covers))
    assert (support >= 0).all() and (support <= 1).all()
    penalty = .003-.004*np.log(support.clip(min=1e-30))
    price = np.where(support > 0, side+penalty, np.inf)
    floor = .003 - .004*np.log(np.stack(caps[::-1]).clip(min=1e-30))
    cap_price = side + floor[..., None]
    assert (price >= cap_price-1.e-15).all()
    assert (cap_price >= side+.003).all()
    p = np.concatenate(price, axis=2)
    eye, j = np.divmod(p.argmin(-1), 25)
    win = p.min(-1) < q
    free = np.where(win, j, h)
    np.testing.assert_array_equal(D[free], answers["free"])
    np.testing.assert_array_equal(D[np.minimum(free, h)], answers["witness"])
    np.testing.assert_array_equal(np.where(free < h, 1-2*eye, 0), answers["eye"])

    result = dict(joint=joint, side=side.min(0), cap=cap_price.min(0), price=price.min(0),
                  rev=rev, pick=D[j], max_support=support.max((0, 3)),
                  upper=np.maximum(*caps))
    result.update({a: answers[a] for a in ARMS})
    return result


def run():
    assert len(ARMS) == len(set(ARMS)) == 16
    assert (upstream.D == D).all()
    CACHE.mkdir(parents=True, exist_ok=True)
    seals = {r["input_sha"]: r for r in records("seals.csv")}
    inputs = {(r["suite"], int(r["scene"])): r for r in records("inputs.csv")}
    assert len(inputs) == len(seals) == 14
    for suite, n in SUITES.items():
        for i in range(n):
            row = inputs.pop((suite, i))
            if suite == "R273":
                images, truth = solid.render(i)
                camera = solver.Camera()
            else:
                images, calib, truth = sheet.render(i)
                camera = solver.Camera(**calib)
            f, b, cx, cy = camera.f, camera.b, camera.cx, camera.cy
            assert digest(images) == row["image_sha"]
            assert digest(images, [f, b, cx, cy]) == row["input_sha"]
            y, vis = truth["disparity"], truth["visible"]
            assert digest(y, vis, truth["edge"]) == row["truth_sha"]
            seal = seals.pop(row["input_sha"])
            images.setflags(write=False)
            ans = {}
            for name in ARMS:
                if name in stereo.ARMS:
                    d = stereo.predict(images, name)
                elif name in upstream.ARMS:
                    d = upstream.reconstruct(images, upstream.Camera(f, b, cx, cy), name)["disparity"]
                else:
                    item = solver.solve(images, camera, name)
                    if name == "witness":
                        ans.update(eye=item.support_eye, xyz=item.cloud.xyz, cov=item.cloud.cov)
                    d = item.disparity
                assert np.isin(d, D).all()
                ans[name] = d
            for name in ("reverse", "witness"):
                assert digest(ans[name]) == seal[name+"_sha"]
            assert digest(*(x for k in sorted(ans) for x in (k, ans[k]))) == seal["output_sha"]
            data = audit(images, camera, ans)
            data.update(y=y, views=vis.sum(0))
            saved = {k: a[CROP].reshape((-1, 25) if a.ndim == 3 else -1) for k, a in data.items()}
            np.savez(CACHE / f"{suite}-{i}.npz", **saved)
            print(suite, i, "matched", flush=True)
    assert not seals and not inputs
    peak()


if __name__ == "__main__":
    run()
