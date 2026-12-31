"""R404 blind lock then scoring. Use --seal, --score (each once), then --check."""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]/"05_算法代码"/"ellipsoid_gs"),
                str(HERE.parent/"R398"/"opponent"), str(HERE/"independent")]
from classical import estimate
from scenes import make
import repair84 as ak
import repair84_arc as rival

gs = ak.gs
PUBLIC = ("left", "right", "old", "f", "B", "cx", "cy")


def digest(arrays):
    sha = hashlib.sha256()
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        sha.update(repr((a.shape, a.dtype.str)).encode("ascii"))
        sha.update(a.tobytes())
    return sha.hexdigest()


def packet(scene):
    """Only these fields cross from scene to estimator."""
    return gs.Pair(*(np.asarray(scene[k], dtype=float).copy() if k in PUBLIC[:3]
                     else float(scene[k]) for k in PUBLIC))


def predict(p):
    p.validate()
    for a in (p.left, p.right, p.old):
        a.flags.writeable = False
    t0 = perf_counter()
    versions, fixed = ak.decide(p, estimate)
    t1 = perf_counter()
    versions["continuous"] = ak.continuous(p, versions["main"])
    t2 = perf_counter()
    versions.update(rival.arc(p))
    t3 = perf_counter()
    lock = {}
    for label, pick in versions.items():
        if (pick.take & ~p.known).any():
            raise AssertionError("attempted new anchor")
        state = ak.materialize(p, pick)
        expected = np.where(pick.take, pick.proposal, p.old)[p.known]
        assert np.allclose(state["xyz"][:, 2], p.k/expected, rtol=0., atol=1.e-11)
        assert np.all(state["scale"] > 0)
        lock[label] = digest((pick.take, np.round(expected, 9),
                              np.round(state["gray"], 9), np.round(state["scale"], 9),
                              np.round(gs.field.covariance(state["quat"], state["scale"]), 10)))
    entry = dict(observations=digest((p.left, p.right, p.old, p.f, p.B, p.cx, p.cy)),
                 context=digest((np.round(fixed, 9),)), choices=lock)
    return entry, versions, fixed, [t1-t0, t2-t1, t3-t2]


def render(p, pick, ctx):
    candidate = ak.materialize(p, pick, ctx)
    after = gs.reload_field(gs.dump(candidate))
    assert all(np.array_equal(candidate[k], after[k]) for k in candidate)
    assert np.allclose(np.linalg.norm(after["quat"], axis=1), 1., rtol=0., atol=2.e-12)
    colors, counts = [], []
    for eye, measured in enumerate((p.left, p.right)):
        image, alpha, z = gs.render(p, after, eye)
        colors.append(float(np.sum(abs(image-measured))))
        counts.append(int(np.isfinite(z).sum()))
        if eye == 0:
            z_left = 1000.*z
    return z_left, colors, counts


def count(mask):
    return int(np.count_nonzero(mask))


def costs(delta, mask):
    return round(float(np.where(np.isfinite(delta), abs(delta), 1000.)[mask].sum()), 6)


def relief(target, z, original):
    metrics = {}
    for axis, k, side in ((1, 4, "x"), (0, 1, "y")):
        start = (slice(None), slice(None, -k))[::1 if axis else -1]
        end = (slice(None), slice(k, None))[::1 if axis else -1]
        ok = original[start] & original[end]
        exact, predicted = target[end]-target[start], z[end]-z[start]
        big = ok & (abs(exact) >= 100.)
        bad = ((~np.isfinite(predicted)) | (abs(predicted) < .5*abs(exact)) |
               (predicted*exact <= 0.))
        metrics.update({side+"N": count(ok), side+"Err": costs(predicted-exact, ok),
                        side+"Big": count(big), side+"Lost": count(big & bad)})
    return metrics


def score(i, p, scene, same, versions, context):
    truth, tags, vis = np.asarray(scene["d"], float), scene["tag"], scene["visible"]
    assert np.isfinite(truth).all() and truth.min() >= 2 and truth.max() <= 18
    assert vis.dtype == bool
    target = 1000.*p.k/truth
    original = p.known
    oldz = 1000.*p.k/p.old
    good = original & (abs(oldz-target) <= 10.)
    wrong = original & ~good
    bright = vis & ((tags & (4 | 8 | 16)) == 0)
    patch = (tags & 1) > 0
    lone = (tags & 2) > 0
    groups = dict(chunk=patch, isolated=lone, clear_chunk=patch & bright,
                  clear_isolated=lone & bright, periodic=(tags & 4) > 0,
                  weak=(tags & 8) > 0, rim=(tags & 16) > 0, hidden=~vis,
                  twins=np.full_like(vis, bool(same)), distinct=np.zeros_like(vis))
    for twin in same:
        groups["distinct"] |= (abs(twin["d"]-truth) > 1.e-8)
    rows, strata = [], []
    for wide, ctx in ((False, None), (True, context)):
        base, _, _ = render(p, versions["keep"], ctx)
        base_good = abs(base-target) <= 10.
        for name, pick in versions.items():
            z, colors, counts = render(p, pick, ctx)
            accepted = pick.take
            moved = original & (abs(np.where(accepted, pick.proposal, p.old)-p.old) > 1.e-8)
            if not wide:
                expected = 1000.*p.k/np.where(accepted, pick.proposal, p.old)
                assert np.allclose(z, expected, equal_nan=True, rtol=0., atol=1.e-7)
            passed = abs(z-target) <= 10.
            fixed = wrong & passed
            lost = good & ~passed
            blank = ~np.isfinite(z)
            collateral = ~moved & base_good & ~passed
            changed = abs(z-base) > 1.e-6
            halo = ~original & np.isfinite(z) & np.isfinite(base)
            rows.append(dict(scene=i, mode="wide" if wide else "sparse", arm=name,
                             O=count(original), H=count(~original), G=count(good), W=count(wrong),
                             take=count(accepted), takeW=count(accepted & wrong), fallback=count(original & ~accepted),
                             move=count(moved), readmove=count(changed & original),
                             F=count(fixed), D=count(lost), uncorrected=count(wrong & ~passed),
                             passed=count(original & passed), Oempty=count(original & blank),
                             Hempty=count(~original & blank), Err=costs(z-target, original),
                             Oside=count(original & collateral), Hside=count(~original & collateral),
                             Hgain=count(~original & ~base_good & passed),
                             Hmove=count(halo & changed),
                             Hmax=round(float(np.max(abs(z-base)[halo], initial=0.)), 6),
                             L=round(colors[0], 7), R=round(colors[1], 7),
                             Lread=counts[0], Rread=counts[1], **relief(target, z, original)))
            if not wide:
                for group, domain in groups.items():
                    strata.append(dict(scene=i, arm=name, group=group, G=count(domain & good),
                                       W=count(domain & wrong), F=count(domain & fixed),
                                       D=count(domain & lost), take=count(domain & accepted)))
    return rows, strata


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def save(name, data):
    with (HERE/name).open("x", encoding="utf8", newline="") as target:
        target.write(data)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for mode in ("seal", "score", "check"):
        group.add_argument("--"+mode, action="store_true")
    args = parser.parse_args()
    scenes = list(make().values())
    sealed, outputs, seconds = [], [], []
    for scene in scenes:
        p = packet(scene)
        entry, versions, context, duration = predict(p)
        sealed.append(entry)
        outputs.append((p, versions, context))
        seconds.append(duration)
    text = json.dumps(sealed, ensure_ascii=False, indent=1)+"\n"
    if args.seal:
        save("sealed.json", text)
        print("Sealed input and prediction digests. No label comparison.")
        return
    assert (HERE/"sealed.json").read_text(encoding="utf8") == text, "prediction drift"
    all_rows, groups = [], []
    start = perf_counter()
    for i, (p, versions, context) in enumerate(outputs):
        matches = [j for j, t in enumerate(sealed) if j != i and
                   t["observations"] == sealed[i]["observations"]]
        assert all(sealed[j] == sealed[i] for j in matches)
        rows, strata = score(i+1, p, scenes[i], [scenes[j] for j in matches], versions, context)
        all_rows.extend(rows)
        groups.extend(strata)
    elapsed = perf_counter()-start
    for name, data in (("score.csv", all_rows), ("groups.csv", groups)):
        if args.score:
            save(name, table(data))
        else:
            assert (HERE/name).read_text(encoding="utf8") == table(data), name
    print("Verified predictions, all scenes and table rows", len(scenes), len(all_rows), len(groups))
    print("Seconds for base, continuous and all ARC arms", np.sum(seconds, axis=0))
    print("Seconds for lifting, both renders and scoring", elapsed)


if __name__ == "__main__":
    main()
