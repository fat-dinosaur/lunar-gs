"""Interior ambiguous image pair. Both search directions are fully supported."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trial as t


def image(eye, world, tex):
    x = np.arange(128)
    front = x+18*eye
    base = x+6*eye
    if world == 0:
        mid = x+9*eye
        use_mid = (64 <= mid) & (mid < 73)
        address = np.where(use_mid, mid-6, base)
        disparity = np.where(use_mid, 9, 6)
    else:
        hole = (61 <= base) & (base < 70)
        address = np.where(hole, x+3*eye, base)
        disparity = np.where(hole, 3, 6)
    cover = (64 <= front) & (front < 73)
    return tex[:, np.where(cover, front, address)], np.where(cover, 18, disparity)


def witness():
    tex = np.random.Generator(np.random.PCG64(404)).uniform(.05, .95, (24, 146))
    i = (12, 62)
    predictions, observations = [], []
    for world in (0, 1):
        left, d = image(0, world, tex)
        right, r = image(1, world, tex)
        assert d[62] == (6, 3)[world] and r[59] == (9, 3)[world]
        assert r[56] == (9, 3)[world]
        assert np.array_equal(left[12, 58:67], right[12, 55:64])
        assert np.flatnonzero(right[12] == left[i]).tolist() == [59]
        assert np.flatnonzero(left[12] == right[12, 59]).tolist() == [62]
        old = np.full_like(left, np.nan)
        old[i] = 6.
        observations.append(t.digest((left, right, old)))
        p = t.gs.Pair(left, right, old, 128., .08, 63.5, 11.5)
        actions, _ = t.ak.decide(p, t.estimate)
        competitors, measured = t.rival.arc(p, probes=True, evidence_at=i)
        actions.update(competitors)
        predictions.append({k: float(a.proposal[i] if a.take[i] else old[i])
                            for k, a in actions.items()})
    assert observations[0] == observations[1]
    assert predictions[0] == predictions[1]
    print("Internal witness", predictions[0])
    print("Matching", {k: v.item() for k, v in measured.items()})


if __name__ == "__main__":
    witness()
