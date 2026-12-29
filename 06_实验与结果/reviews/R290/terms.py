"""Post-score replay of frozen R286 costs without importing the renderer or scorer."""
import numpy as np

from predict import anonymous, frozen, stereo
from storage import CACHE, HERE, digest, peak, read
from R286 import solver


def alternative(unary, center):
    """Check the recurrence with both axes traversed explicitly and clamped neighbors."""
    total = np.zeros_like(unary)
    d = np.arange(unary.shape[2])
    prev, nxt = np.maximum(d-1, 0), np.minimum(d+1, len(d)-1)
    for axis in range(2):
        for step in (-1, 1):
            line = None
            for i in range(unary.shape[axis])[::step]:
                index = (i, slice(None)) if axis == 0 else (slice(None), i)
                if line is None:
                    line = unary[index]
                else:
                    jump = np.abs(center[index]-last)
                    cap = .012 + .043*np.exp(-20*jump)
                    minimum = line.min(axis=1)
                    same = np.minimum(line, (minimum+cap)[:, None])
                    nearby = np.minimum(line[:, prev], line[:, nxt])+.008
                    line = unary[index]+(np.minimum(same, nearby)-minimum[:, None])
                last = center[index]
                total[index] += line
    return total/4


def terms(frames, p):
    old = solver.old
    cam = solver.Camera(*map(float, p))
    center = frames[0]
    c = old.image_costs(frames)
    joint = old.paths(c.mean(0), center)
    side = np.stack([old.paths(a, center) for a in c])
    separate = [stereo.pair_cost(center, frames[i], s) for i, s in ((1, 1), (2, -1))]
    for u, ref in zip(separate+[(separate[0]+separate[1])/2], [*side, joint], strict=True):
        np.testing.assert_allclose(alternative(u, center), ref, rtol=0, atol=1.e-13)
    cover = []
    for i, s in enumerate((1, -1)):
        modes = old.modes_from(side[i], 2)
        cover.append(solver.field(modes, c[i], cam, center, s, "gauss"))
    assert np.min(cover) >= 0 and np.max(cover) <= 1
    support = np.stack((cover[1]*(1-cover[0]), cover[0]*(1-cover[1])))
    penalty = .003 - .004*np.log(support.clip(min=1.e-30))
    price = np.where(support == 0, np.inf, side+penalty)
    assert (price >= side+.003).all()
    return joint, side, price


def replay(joint, side, price, path):
    d = np.linspace(2, 14, 25)
    y, x = np.indices(joint.shape[:2])
    # Eye-major flattening uses the frozen tie order (left, then smaller label).
    q = joint.min(-1)
    proposals = np.concatenate(price, axis=-1)
    eye, k = np.divmod(proposals.argmin(-1), len(d))
    competitive = proposals.min(-1) < q
    seed = d[joint.argmin(-1)]
    free = np.where(competitive, d[k], seed)
    witness = np.minimum(free, seed)
    expected_eye = np.where(witness < seed, 1-2*eye, 0)
    with np.load(CACHE / "out" / path.name, allow_pickle=False) as results:
        for name, value in (("witness", witness), ("free", free), ("none", seed), ("eye", expected_eye),
                            ("left", d[side[0].argmin(-1)]), ("right", d[side[1].argmin(-1)])):
            np.testing.assert_array_equal(value, results[name])
    return q, d[k], price[eye, y, x, k]


def run():
    frozen()
    folder = CACHE / "terms"
    folder.mkdir(exist_ok=True)
    keys = {r["input_sha"] for r in read(HERE / "seals.csv")}
    for path in sorted((CACHE / "in").glob("*.npz"), reverse=True):
        anonymous()
        with np.load(path, allow_pickle=False) as pack:
            assert sorted(pack.files) == ["calibration", "images"]
            a, p = pack["images"], pack["calibration"]
        assert digest(a, p) == path.stem
        keys.remove(path.stem)
        joint, side, price = terms(a, p)
        anonymous()
        q, winner, best = replay(joint, side, price, path)
        np.savez(folder / path.name, q=q, side=side.min(axis=0), price=price.min(axis=0),
                 winner=winner, best=best)
    assert not keys
    print("all frozen seed, left, right, free, witness, and support eyes identical")
    peak()


if __name__ == "__main__":
    run()
