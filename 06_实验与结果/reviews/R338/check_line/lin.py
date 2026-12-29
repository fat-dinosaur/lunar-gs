"""E062 全裁区独立谱系复算。仅用预测清单及 16 个场或事件文件。"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json

import numpy as np


HERE = Path(__file__).resolve().parent
LOCK = HERE.parents[2] / "records/E062/predictions.json"
LOCK_SUM = "4f6e3f68e89a042b814905e0b8abb7e2e82e590f409ff316545496d4ff1ab791"
ARMS = ("fixed", "photo", "axis", "adaptive")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def ints(d, name):
    v = d[name]
    require(v.ndim == 1 and v.dtype == np.int64, name)
    return v


def count(mask):
    return int(np.count_nonzero(mask))


def topology(initial, events, final):
    """正向删添活节点，反向按出生时间找根。返回汇总与末叶对应初代行号。"""
    ids = ints(initial, "id")
    nr = len(ids)
    require(np.array_equal(np.sort(ids), np.arange(nr)), "root ids")
    require(np.all(ints(initial, "born") == 0) and np.all(ints(initial, "parent") == -1),
            "initial records")
    cap = nr + sum(len(e["children"]) for e in events)
    up = np.full(cap, -2, dtype=np.int64)
    up[ids] = -1
    live = np.zeros(cap, bool)
    live[ids] = True
    born = np.zeros(cap, dtype=np.int64)
    cuts = []
    forks = []
    steps = []
    for t, event in zip((40, 80), events, strict=True):
        gone = ints(event, "gone")
        pa = ints(event, "parent")
        kids = ints(event, "children")
        for v in (gone, pa, kids):
            require(np.all((v >= 0) & (v < cap)), "id range")
        splits, mult = np.unique(pa, return_counts=True)
        require(np.all(mult == 2) and pa.shape == kids.shape, "binary split")
        require(np.unique(kids).size == kids.size and np.all(up[kids] == -2), "new children")
        removed = np.r_[gone, splits]
        require(np.unique(removed).size == removed.size and np.all(live[removed]), "bad removal")
        live[removed] = False
        live[kids] = True
        up[kids] = pa
        born[kids] = t
        cuts.append(gone)
        forks.append(splits)
        steps.append(dict(step=t, split=splits.size, pruned=gone.size, alive=count(live),
                          split_nonroot=count(up[splits] >= 0), pruned_nonroot=count(up[gone] >= 0)))
    leaves = ints(final, "id")
    require(np.array_equal(np.flatnonzero(live), np.sort(leaves)), "terminal ids")
    require(np.array_equal(born[leaves], ints(final, "born")), "ages")
    require(np.array_equal(up[leaves], ints(final, "parent")), "terminal parents")
    # 由倒序追根，不假定子编号相邻，也不假定父编号小于子编号。
    lookup = np.argsort(ids)

    def trace(nodes):
        a = nodes.copy()
        gen = np.zeros(a.size, dtype=np.int64)
        for _ in range(2):
            m = up[a] >= 0
            a[m] = up[a[m]]
            gen[m] += 1
        require(np.all(up[a] == -1), "not rooted")
        return lookup[a], gen

    def group(nodes):
        return np.bincount(trace(nodes)[0], minlength=nr)

    split = group(np.concatenate(forks))
    cut = group(np.concatenate(cuts))
    n = group(leaves)
    require(np.array_equal(n, 1 + split - cut), "rootwise mass balance")
    root, gen = trace(leaves)
    cross = Counter(zip(split.tolist(), cut.tolist(), n.tolist()))
    stats = dict(roots=nr, events=steps, split_roots=count(split), pruned_roots=count(cut),
                 extinct=count(n == 0), extinct_split=count((n == 0) & (split > 0)),
                 partial=count((cut > 0) & (n > 0)), split_again=count(split >= 2),
                 split_both_children=count(split == 3),
                 leaves=leaves.size, leaf_gen012=np.bincount(gen, minlength=3).tolist(),
                 root_cross_split_cut_leaf_N=[[*k, v] for k, v in sorted(cross.items())])
    return stats, root, gen


def qnorm(q):
    x = np.asarray(q, dtype=float)
    norm = np.linalg.norm(x, axis=1)
    require(x.shape[1] == 4 and np.all(np.abs(norm - 1) < 1e-5), "unit quaternions")
    return x / norm[:, None]


def angles(q0, q1):
    """主角与两种约定下的局部半周翻转商角。归一化后求值。"""
    a, b = qnorm(q0), qnorm(q1)
    dot = np.abs((a * b).sum(axis=1))
    u, v = a[:, 1:], b[:, 1:]
    z = a[:, :1] * v - b[:, :1] * u
    cross = np.cross(u, v)

    def deg(x):
        return np.degrees(2 * np.arccos(np.clip(x, 0, 1)))

    def quotient(im):
        return deg(np.maximum(dot, np.max(np.abs(im), axis=1)))

    return deg(dot), quotient(z - cross), quotient(z + cross)


def summary(x):
    if not x.size:
        return None
    q = np.quantile(x, [0.5, 0.9, 0.99, 1])
    return [x.size, *[round(float(z), 7) for z in [x.mean(), *q]]]


def rotation(initial, final, root, gen):
    angle, local, other = angles(initial["quat"][root], final["quat"])
    n = np.bincount(root)
    eq_root = np.bincount(root, weights=angle)[n > 0] / n[n > 0]

    def tied(field):
        s = field["scale"]
        require(np.all(np.isfinite(s) & (s > 0)), "bad scale")
        return count(np.any(np.diff(np.sort(s, axis=1), axis=1) == 0, axis=1))

    return dict(SO3=summary(angle), SO3_leaf_generation=[summary(angle[gen == j]) for j in range(3)],
                SO3_surviving_root_mean=summary(eq_root), D2_minus=summary(local),
                D2_plus=summary(other), SO3_above90=count(angle > 90.0),
                D2_reduced_minus_plus=[count(local < angle), count(other < angle)],
                exact_tied_axes_init_final=[tied(initial), tied(final)])


def review(run):
    raw = LOCK.read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == LOCK_SUM, "different E062 lock")
    hashes = json.loads(raw)["files"]
    require(len({hashes[a + "/init.npz"] for a in ARMS}) == 1, "different initial state")
    result = {}
    for arm in ARMS:
        def load(name, keys):
            rel = f"{arm}/{name}.npz"
            fn = run / rel
            require(sha256(fn.read_bytes()).hexdigest() == hashes[rel], rel)
            with np.load(fn, allow_pickle=False) as d:
                return {key: d[key] for key in keys}

        labels = ("id", "parent", "born", "quat", "scale")
        a = load("init", labels)
        b = load("final", labels)
        events = [load("change" + str(t), ("gone", "parent", "children")) for t in (40, 80)]
        stats, root, gen = topology(a, events, b)
        stats["degrees_N_mean_p50_p90_p99_max"] = rotation(a, b, root, gen)
        result[arm] = stats
    return result


def selftest():
    def record(**kwargs):
        return {k: np.array(v, dtype=np.int64) for k, v in kwargs.items()}

    # 初代乱序。0 的一子剪掉，另一子再裂。1 先裂后两子全灭。2 未改。
    init = record(id=[1, 2, 0], parent=[-1] * 3, born=[0] * 3)
    t40 = record(gone=[], parent=[0, 1, 0, 1], children=[4, 3, 5, 6])
    t80 = record(gone=[5, 3, 6], parent=[4, 4], children=[8, 7])
    final = record(id=[7, 2, 8], parent=[4, -1, 4], born=[80, 0, 80])
    s, r, g = topology(init, [t40, t80], final)
    require((r.tolist(), g.tolist()) == ([2, 1, 2], [2, 0, 2]), "bad test ancestry")
    require((s["partial"], s["extinct_split"]) == (1, 1), "bad test prunes")
    try:
        topology(init, [t40, t80], {**final, **record(parent=[4, -1, 5])})
    except ValueError as exc:
        require(str(exc) == "terminal parents", "wrong failure")
    else:
        raise AssertionError("forged ancestry accepted")
    x = np.sqrt(0.5)
    a, l, r = angles([[1, 0, 0, 0]] * 3,
                     [[-1, 0, 0, 0], [0, 1, 0, 0], [x, x, 0, 0]])
    np.testing.assert_allclose(a, [0, 180, 90])
    np.testing.assert_allclose([l, r], [[0, 0, 90]] * 2)
    c, s = np.cos(np.pi / 8), np.sin(np.pi / 8)
    a, l, r = angles([[c, 0, 0, s]], [[0, c, s, 0]])
    np.testing.assert_allclose([a, l, r], [[180], [0], [90]], atol=2e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, nargs="?")
    parser.add_argument("--save", action="store_true", help="写入本目录下的 totals.json")
    args = parser.parse_args()
    selftest()
    if args.run is not None:
        report = json.dumps(review(args.run), indent=1, allow_nan=False) + "\n"
        if args.save:
            (HERE / "totals.json").write_text(report, encoding="utf-8", newline="\n")
        else:
            require(json.loads(report) == json.loads((HERE / "totals.json").read_bytes()),
                    "aggregates differ")
    print("OK")
