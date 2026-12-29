"""R268: independent POLAR T11 E056 audit. No linkage to the original matcher."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

for lib in ("BLIS", "OMP", "MKL", "NUMEXPR", "OPENBLAS"):
    os.environ[lib + "_NUM_THREADS"] = "1"

import numpy as np
from scipy import ndimage as ndi


HERE = Path(__file__).resolve().parent
E56 = HERE.parents[1] / "records/E056"
MODES = ("C", "Z", "T", "X", "XZ")
PEAKS = {"15": [0], "31": [2], "two": [0, 1]}
DISP = np.arange(64, 368)
DR, DC = np.mgrid[-15:16, -15:16].reshape(2, -1)
RAD = np.maximum(abs(DR), abs(DC))
MID = 480
INF = 10**8


def require(ok, *context):
    if not ok:
        raise ValueError(context)


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text("utf-8"))


def load_block(paths, row, locked, digests):
    pair = row["pair"]
    y0 = int(row["first_row"])
    top = y0 - 16
    tag = pair + "_" + str(top)
    name = pair + ".npz"
    cam = paths.polar / "run/inputs" / name
    reference = paths.polar / "eval" / (pair[0] + ".npz")
    raw = paths.e49 / (pair + "_sgbm_" + str(top)) / "init.npz"
    dense = paths.e56 / (tag + ".npz")
    digest = dict(tag=tag, cam=sha(cam), reference=sha(reference), init=sha(raw), e56=sha(dense))
    require(digest["e56"] == locked[tag]["output"], tag, "E056 lock")
    digests.append(digest)
    with np.load(cam, allow_pickle=False) as f:
        fb = float(f["K"][0, 0]) * float(f["baseline_m"])
        images = [np.sqrt(f[key].astype(np.float32)/4095.).astype(float)
                  for key in ("left", "right")]
        valid = [f["valid_" + key].astype(bool) for key in ("left", "right")]
    with np.load(reference, allow_pickle=False) as f:
        q = f["q"].astype(bool)
        z = f["depth_m"].astype(float)
        d = f["disparity_px"].astype(float)
    require(np.allclose((z*d)[q], fb, rtol=1e-12, atol=0), tag, "fb")
    with np.load(raw, allow_pickle=False) as f:
        avail = f["mask"].astype(bool)
        old = np.full(avail.shape, np.nan)
        old[avail] = f["raw"]
    # Label only the 64 scored rows. The band boundary is not a scene boundary.
    err = np.zeros_like(z)
    err[top:top+96] = old - z[top:top+96]
    gross = np.zeros_like(q)
    sl = np.s_[y0:y0+64, 400:1904]
    gross[sl] = q[sl] & (abs(err[sl]) > 1)
    labels, _ = ndi.label(gross)
    label, = [i for i, b in enumerate(ndi.find_objects(labels), 1)
              if b[1].stop-b[1].start > 100]
    block = labels == label
    yy, xx = np.where(block)
    require([len(yy), xx.min(), xx.max(), yy.min(), yy.max()] ==
            [int(row[k]) for k in ["n", "xmin", "xmax", "ymin", "ymax"]], tag, "R261")
    radii = ndi.distance_transform_cdt(block, metric="chessboard") - 1
    with np.load(dense, allow_pickle=False) as f:
        ids = f["ids"]
        expected = avail.copy()
        expected[:16] = expected[80:] = False
        require(np.array_equal(ids, np.flatnonzero(expected)), tag, "address")
        ix = np.searchsorted(ids, (yy-top)*avail.shape[1]+xx)
        peaks = {m: f[m][ix] for m in MODES}
    return tag, yy, xx, radii, images, valid, peaks, (d[yy, xx], z[yy, xx], fb)


def features(p, valid, y, x):
    # y,x form rectangular broadcast grids. 24 bits fit in 3 bytes.
    window = np.stack([p[y+i, x+j] - p[y, x] for i in range(-2, 3)
                       for j in range(-2, 3) if (i, j) != (0, 0)], axis=-1)
    ok = np.lib.stride_tricks.sliding_window_view(valid, (5, 5))[y-2, x-2].all((-1, -2))
    threshold = np.median(abs(window), axis=-1, keepdims=True)/4
    dx = (p[y, x+1]-p[y, x-1])/2
    dy = (p[y+1, x]-p[y-1, x])/2
    norm = np.sqrt(dx*dx + dy*dy + 1/255**2)
    bits = [np.packbits(b, axis=-1) for b in
            (window > 0, window > threshold, window < -threshold)]
    return ok, dx/norm, dy/norm, bits


def volumes(images, valid, yy, xx):
    y = np.arange(yy.min()-15, yy.max()+16)[:, None]
    x = np.arange(xx.min()-15, xx.max()+16)[None, :]
    require(x.min() - 369 >= 2, "window crosses image")
    ok, dx, dy, lb = features(images[0], valid[0], y, x)
    lut = np.array([i.bit_count() for i in range(256)], dtype=np.uint16)
    # Cached per-pixel costs at all integer disparities 62..369.
    shape = (*ok.shape, 308)
    vols = {m: np.empty(shape, dtype=np.uint16) for m in ("C", "Z", "XZ")}
    for shift, mode in [(0, "Z"), (24, "XZ")]:
        rx = np.arange(x.min()-369, x.max()-61)[None, :]
        active, gx, gy, rb = features(images[1], valid[1], y+shift, rx)
        col = x.ravel()[:, None] - np.arange(62, 370) - rx.min()
        for r in range(len(y)):
            has = ok[r, :, None] & active[r, col]

            def hamming(i):
                return sum(lut[lb[i][r, :, None, b] ^ rb[i][r, col, b]] for b in range(3))

            if shift == 0:
                vols["C"][r] = np.where(has, (hamming(0)*1024+12)//24, 2048)
            dot = dx[r, :, None]*gx[r, col] + dy[r, :, None]*gy[r, col]
            v = 16*(hamming(1)+hamming(2)) + 128*(1-dot)
            vols[mode][r] = np.where(has, np.clip(v+.5, 0, 1024), 2048)
    return vols, y.min(), x.min()


def choose(table, omit=None):
    # table[model, disparity], ordered exactly by (cost, disparity, model)
    cost = table.min(axis=0)
    if omit is not None and omit[0] >= 0:
        cost[abs(DISP-omit[0]) < 3] = INF
    i = cost.argmin()
    if cost[i] == INF:
        return [-1, -1, -1, 0, 0]
    return [DISP[i], table[:, i].argmin(), cost[i], (cost == cost[i]).sum(),
            (cost < INF).sum()]


def solve(vol, y, x, masks):
    vols, ymin, xmin = vol
    qx = (x+DC+4)//8 - (x+4)//8
    qy = (y+DR+4)//8 - (y+4)//8
    slopes = (np.zeros_like(DC), qx, -qx, qy, -qy)
    result = {key: {} for key in masks}
    for mode in vols:
        cells = vols[mode][y+DR-ymin, x+DC-xmin]
        tables = {k: [] for k in masks}
        for offset in slopes[:1 if mode == "C" else 5]:
            vals = np.take_along_axis(cells, DISP[None, :]-62+offset[:, None], axis=1)
            bad = vals == 2048
            vals[bad] = 1024
            for key, keep in masks.items():
                costs = []
                for side in (7, 15):
                    idx = np.where(keep & (RAD <= side))[0]
                    c = vals[idx].sum(0, dtype=np.int32)
                    c[bad[MID] | (4*bad[idx].sum(0) > len(idx))] = INF
                    costs.append(c)
                tables[key].append(costs)
        for key, values in tables.items():
            for m, a in [(mode, values[:1]), ({"Z": "T", "XZ": "X"}.get(mode), values)]:
                if m:
                    small, large = np.array(a).transpose(1, 0, 2)
                    first = choose(small)
                    result[key][m] = np.array([first, choose(large, first), choose(large),
                                               choose(small, first)])
    return result

def count(a):
    return int(np.count_nonzero(a))


def tally(out, tag, group, arm, pred, ref, idx):
    d, z, fb = ref
    hits = {}
    for peak, cols in PEAKS.items():
        for m in MODES:
            vals = pred[m][idx][:, cols, 0]
            found = vals > 0
            hits[m] = {"px": (found & (abs(vals - d[idx, None]) <= 1)).any(1),
                       "m": (found & (abs(fb/vals - z[idx, None]) <= 1)).any(1)}
        for m in MODES:
            neg = {"T": "X", "Z": "XZ"}.get(m)
            values = pred[m][idx][:, cols, 0]
            row = dict(block=tag, subset=group, support=arm, peak=peak, mode=m,
                       n=len(idx), complete=count((values > 0).all(1)))
            for unit, yes in hits[m].items():
                row[unit] = count(yes)
                row[unit+"_own"] = count(yes & ~hits[neg][unit]) if neg else ""
                row[unit+"_wrong"] = count(~yes & hits[neg][unit]) if neg else ""
            out.append(row)


def verify(paths):
    manifest = read_json(E56 / "manifest.json")
    require(sha(E56 / "predictions.json") ==
            manifest["inputs"]["06_实验与结果/records/E056/predictions.json"], "lock")
    require(sha(E56 / "trials.csv") == manifest["outputs"]["trials.csv"], "trials")
    locked = read_json(E56 / "predictions.json")["blocks"]
    trials = {(a["pair"], a["layer"], a["mode"]): a for a in read_csv(E56 / "trials.csv")}
    data, audit, all_rows, digests = [], [], [], []
    for row in read_csv(HERE.parent / "R261/blocks.csv"):
        tag, yy, xx, radii, images, valid, peaks, ref = load_block(paths, row, locked, digests)
        r = radii[yy, xx]
        grid = (yy % 8 == 0) & (xx % 8 == 0)
        ids = np.where(grid | (r >= 17))[0]
        domains = dict(all=r >= 0, r0_1=r < 2, r2_8=(r >= 2) & (r < 9),
                       r9_16=(r >= 9) & (r < 17), r17up=r >= 17, grid=grid)
        for name, cond in domains.items():
            group = []
            tally(group, tag, name, "full", peaks, ref, np.where(cond)[0])
            all_rows.extend(group)
            if name == "all":
                for a in group:
                    if a["peak"] != "two" and a["mode"] != "T":
                        continue
                    m = a["mode"] + (a["peak"] if a["peak"] != "two" else "")
                    token = f"blob_{row['first_row']}_{row['xmin']}"
                    prior = trials[row["pair"], token, m]
                    require((a["n"], a["px"], a["m"], a["complete"]) ==
                            tuple(int(prior[k]) for k in ("n", "one", "meter", "complete")),
                            tag, "locked count", a, prior)
        volume = volumes(images, valid, yy, xx)
        for i in ids:
            p = solve(volume, yy[i], xx[i], {"full": RAD <= 15})["full"]
            for m in MODES:
                require(np.array_equal(p[m], peaks[m][i]), tag, yy[i], xx[i], m,
                        p[m], peaks[m][i])
        audit.append(dict(block=tag, n=len(r), grid=count(grid), inner=count(r >= 17),
                          checked=len(ids), matched_fields=len(ids)*len(MODES)*4*5,
                          surgery=count(grid & (r >= 2))))
        data.append((tag, volume, yy, xx, radii, peaks, ref, np.where(grid & (r >= 2))[0]))
        print("verified", audit[-1], flush=True)
    require(sum(a["n"] for a in audit) == 34650 and sum(a["inner"] for a in audit) == 109,
            "scope")
    if (HERE / "hashes.csv").exists():
        require(read_csv(HERE / "hashes.csv") == digests, "changed files")
    write_csv("hashes.csv", digests)
    write_csv("audit.csv", audit)
    write_csv("locked.csv", all_rows)
    return data


def arguments():
    parser = argparse.ArgumentParser()
    for name in ("polar", "e49", "e56"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--masked", action="store_true")
    return parser.parse_args()


def surgery(data):
    rows, support, pairs = [], [], []
    rng = np.random.default_rng(268)
    for tag, volume, yy, xx, radii, peaks, ref, ids in data:
        stacks = {"inside": [], "random": []}
        size = {7: [], 15: []}
        for i in ids:
            y, x = yy[i], xx[i]
            inside = radii[y+DR, x+DC] >= 2
            random = np.zeros_like(inside)
            for radius in range(16):
                ring = np.where(RAD == radius)[0]
                random[rng.permutation(ring)[:count(inside[ring])]] = True
            require(inside[MID] and random[MID], tag, "center")
            for r in size:
                within = RAD <= r
                require(count(inside & within) == count(random & within), tag, r)
                size[r].append((count(inside & within), count(random & within & ~inside)))
            results = solve(volume, y, x, {"inside": inside, "random": random})
            for key in stacks:
                stacks[key].append(results[key])
        for r, values in size.items():
            kept, moved = np.array(values).T
            support.append(dict(block=tag, n=len(ids), width=2*r+1, min=kept.min(),
                                median=np.median(kept), max=kept.max(), total=kept.sum(),
                                changed=moved.sum(), identical=count(moved == 0)))
        methods = {"full": {m: peaks[m][ids] for m in MODES}}
        methods.update({arm: {m: np.stack([x[m] for x in stack]) for m in MODES}
                        for arm, stack in stacks.items()})
        d, z, fb = ref
        for arm, preds in methods.items():
            tally(rows, tag, "grid_r2up", arm, preds, (d[ids], z[ids], fb), np.arange(len(ids)))
        for peak, cols in PEAKS.items():
            for m in MODES:
                good = {}
                for arm, preds in methods.items():
                    v = preds[m][:, cols, 0]
                    good[arm] = {"px": ((v > 0) & (abs(v-d[ids, None]) <= 1)).any(1),
                                 "m": ((v > 0) & (abs(fb/v-z[ids, None]) <= 1)).any(1)}
                for a, b in [("inside", "full"), ("random", "full"), ("inside", "random")]:
                    item = dict(block=tag, n=len(ids), peak=peak, mode=m, a=a, b=b)
                    for unit in ("px", "m"):
                        left, right = good[a][unit], good[b][unit]
                        item.update({unit+"_a_only": count(left & ~right),
                                     unit+"_b_only": count(right & ~left),
                                     unit+"_both": count(left & right)})
                    pairs.append(item)
        print("masked", tag, len(ids), flush=True)
    write_csv("masked.csv", rows)
    write_csv("support.csv", support)
    write_csv("paired.csv", pairs)


if __name__ == "__main__":
    args = arguments()
    verified = verify(args)
    if args.masked:
        surgery(verified)
