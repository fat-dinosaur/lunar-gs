"""R334 追加人工拒绝试验。无图像和模型文件。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e062_audit import change, motion


def example(ids, parents, born):
    return dict(id=np.array(ids), parent=np.array(parents), born=np.array(born))


def test():
    src = example([4, 2, 6, 11], [-1]*4, [0]*4)
    dst = example([17, 19, 2, 13, 12], [4, 11, -1, 4, 11], [40, 40, 0, 40, 40])
    event = dict(gone=np.array([6]), parent=np.array([11, 4, 4, 11]), children=np.array([12, 13, 17, 19]))
    past = np.array([2, 4, 6, 11, 9])
    valid = change(src, dst, event, 40, past)
    assert (valid["pruned"], valid["split"], valid["kept"], valid["born"]) == (1, 2, 1, 4)
    damaged = [
        (dst, event, np.append(past, 17)),
        (dst, {**event, "gone": np.array([4])}, past),
        (dst, {**event, "gone": np.array([6, 6])}, past),
        (dst, {**event, "children": np.array([12, 13, 17, 17])}, past),
        (dst, {**event, "parent": np.array([4, 4, 11, 11])}, past),
        (dst, {**event, "parent": np.array([11, 4, 11, 11])}, past),
        ({**dst, "parent": np.array([4, 11, 4, 4, 11])}, event, past),
        ({**dst, "born": np.array([40, 40, 40, 40, 40])}, event, past),
        ({**dst, "born": np.array([40, 80, 0, 40, 40])}, event, past),
    ]
    for n, args in enumerate(damaged):
        try:
            change(src, *args[:2], 40, args[2])
        except AssertionError:
            continue
        raise AssertionError(n)
    # Reversing row order and quaternion sign must not induce motion. An isotropic
    # point has no distinguished short axis. The second point permutes its axes.
    x = dict(id=np.array([9, 3]), scale=np.array([[1., 1., 1.], [1., 2., 3.]]),
             quat=np.tile([1., 0., 0., 0.], (2, 1)), xyz=np.array([[1., 0., 7.], [0., 1., 9.]]),
             gray=np.array([.3, .6]), alpha=np.array([.9, .8]))
    y = {k: v[::-1].copy() for k, v in x.items()}
    y["quat"] *= -1.
    assert motion(x, y)["rotation_deg"]["max"] == 0.
    y["quat"][0] = np.array([1., 0., 0., 1.])/np.sqrt(2.)
    y["scale"][0] = [2., 1., 3.]
    r = motion(x, y)
    assert r["motion_mm"]["max"] == 0. and r["shortest_axis_deg"]["n"] == 1
    assert abs(r["rotation_deg"]["max"]-90.) < 1e-10
    assert r["shortest_axis_deg"]["max"] < 1e-5 and r["cov_relative_fro"]["max"] < 1e-12
    print("event: 1 accepted, 9 rejected. ID order, q sign, degeneracy, axis permutation OK")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    test()
