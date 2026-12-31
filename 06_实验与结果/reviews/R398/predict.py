"""Exposure and scoring are deliberately separate. Do not load reference fields here."""
from pathlib import Path
import runpy
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]/"05_算法代码"/"ellipsoid_gs"))
import gap82 as gs

classic = runpy.run_path(str(HERE/"opponent"/"classical.py"))["estimate"]
INPUTS = ("left", "right", "old", "f", "B", "cx", "cy")


def inputs(record):
    def copy(k):
        if k in INPUTS[:3]:
            v = np.array(record[k], copy=True, dtype=np.float64)
            v.setflags(write=False)
            return v
        return float(record[k])
    return gs.Pair(*map(copy, INPUTS))


def readback(pair, state):
    data = gs.dump(state)
    saved = gs.reload_field(data)
    if saved is None:
        return (*[gs.render(pair, None, i) for i in range(2)], 0., 0., 0, 0)
    assert all(np.array_equal(saved[k], state[k]) for k in gs.field.KEYS)
    assert np.min(saved["scale"]) > 0 and np.isfinite(saved["scale"]).all()
    cov = gs.field.covariance(saved["quat"], saved["scale"])
    smallest = float(np.linalg.eigvalsh(cov).min())
    assert smallest > 0.
    views = [gs.render(pair, saved, i) for i in range(2)]
    gap = 0.
    for eye, result in enumerate(views):
        original = gs.render(pair, state, eye)
        for a, b in zip(original, result):
            assert np.array_equal(a, b, equal_nan=True)
        p = np.isfinite(original[2])
        if p.any():
            gap = max(gap, float(np.max(abs(pair.k/original[2][p]-pair.k/result[2][p]))))
    return (*views, gap, smallest, int(len(state["id"])), len(data))


def run(pair):
    start = perf_counter()
    matches = []

    def timed(*args):
        t0 = perf_counter()
        output = classic(*args)
        matches.append(perf_counter()-t0)
        return output
    table = gs.candidates(pair, timed)
    border = perf_counter()
    assert len(matches) == 2
    assert np.array_equal(table["classic"]["d"][pair.known], pair.old[pair.known])
    assert np.isfinite(table["classic"]["d"]).all()
    assert np.isfinite(table["classic"]["quality"]).all()
    group = table["group"]
    rows = {}
    for arm, entry in table.items():
        left, right, gap, eig, n, size = readback(pair, entry["state"])
        d = entry["d"].copy()
        assert n == np.isfinite(d).sum()
        if arm in ("pin", "group", "group_open", "group_plane", "group_local", "group_sparse"):
            assert np.array_equal(d[pair.known], pair.old[pair.known])
            if pair.known.any():
                assert np.max(abs(left[2][pair.known]-pair.k/pair.old[pair.known])) < 1e-10
        rows[arm] = dict(arm=arm, raw=d, state=left[2], image=left[0], alpha=left[1],
                         right=right[0], ra=right[1], gap=gap, eig=eig, kernels=n,
                         stored=size, audit=entry.get("audit"), quality=entry.get("quality"),
                         support=entry.get("measured"), source=entry.get("source"))
    assert np.array_equal(group["d"], table["pin"]["d"])
    for arm in ("v2wide", "v2small"):
        assert np.array_equal(table["v2"]["d"], table[arm]["d"], equal_nan=True)
    print("cpu seconds classic twice / all proposals / read + replay",
          *(round(t, 4) for t in (*matches, border-start, perf_counter()-border)), flush=True)
    return rows


def seal(records):
    return {key: run(inputs(v)) for key, v in records.items()}
