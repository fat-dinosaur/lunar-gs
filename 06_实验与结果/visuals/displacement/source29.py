"""E029 P: audit the archived tables, then replay the three plotted proposals."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from math import fsum
import os
from pathlib import Path
import runpy
from statistics import fmean
import sys

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
          "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CODE = ROOT / "05_算法代码"
sys.path[:0] = [str(CODE), str(ROOT / "04_月球数据")]
import numpy as np
from pit_inverse import compare as cmp
from pit_inverse.collect import as_csv, need, RECORD

FILES = {"A.csv": cmp.A_SHA,
         "B.csv": "ebfa4d23231b0bf9af840fc6dcb829eacbf79671beff7ae06f46228aab17aec0",
         "B_contrasts.csv": "fe22a11a4c18c4b0f6b8056f7e394ee6abb4676b38515b7a2dafcbccacceacb5"}
METHODS = ("zero", "transport", "shift")
FIELDS = ("inside", "outside", "mse")
TOL = cmp.TOL_M
SCALE = 1.e6


def gain(r):
    return {f: SCALE * (float(r["zero"][f]) - float(r["shift"][f])) for f in FIELDS}


def aggregate(pairs):
    values = [gain(r) for r in pairs]
    by_group = [{f: fmean(t[f] for t, r in zip(values, pairs) if r["group"] == g)
                 for f in FIELDS} for g in range(8)]
    need(all(sum(r["group"] == g for r in pairs) * 8 == len(pairs) for g in range(8)), "weights")
    return dict(n_conditions=len(pairs), groups=by_group,
                mean={f: fmean(g[f] for g in by_group) for f in FIELDS},
                positive_groups={f: sum(t[f] > SCALE*TOL for t in by_group) for f in FIELDS},
                positive_conditions={f: sum(t[f] > SCALE*TOL for t in values) for f in FIELDS},
                inner_loss_and_full_gain=sum(t["inside"] < -SCALE*TOL and t["mse"] > SCALE*TOL
                                             for t in values))


def tables():
    for name, sig in FILES.items():
        need(sha256((RECORD/name).read_bytes()).hexdigest() == sig, name)
    # The archive reader checks all A/B identities, group hashes and score partitions.
    raw = cmp.read_b()
    contrasts = cmp.summarise(raw)
    need(as_csv(contrasts) == (RECORD/"B_contrasts.csv").read_bytes(), "contrast archive")
    book = {}
    for line, r in enumerate(raw, start=2):
        if r["world"] != "P" or r["method"] not in METHODS:
            continue
        key = (*cmp.identity(r), r["b_turn"])
        row = book.setdefault(key, {"group": int(key[0]), "lines": {}})
        row[r["method"]] = r
        row["lines"][r["method"]] = line
    need(len(book) == 128, "P denominator")
    for r in book.values():
        z, t, s = (r[m] for m in METHODS)
        need(z["b_img_sha"] == t["b_img_sha"] == s["b_img_sha"]
             and t["depth"] == s["depth"] and float(z["depth"]) == 0, "unpaired")
        d = gain(r)
        need(abs(226*d["inside"] + 656*d["outside"] - 882*d["mse"]) < 1e-8, "weights")
    full = aggregate(list(book.values()))
    for r in contrasts:
        if (r["world"], r["ref"], r["method"], r["b_turn"]) == ("P", "zero", "shift", "both"):
            field = r["region"]
            for g, block in enumerate(full["groups"]):
                need(abs(block[field] - SCALE*float(r[f"g{g}"])) < 1e-10, "group contrast")
            need(abs(full["mean"][field] - SCALE*float(r["mse_improvement"])) < 1e-10, "overall")
    nominal = {k: v for k, v in book.items() if k[2] == k[5] == "0"}
    # Post hoc mechanism example: smallest positive full-disk gain with opposite regional signs.
    cases = sorted((k for k, v in nominal.items() if gain(v)["inside"] < -SCALE*TOL
                    and min(gain(v)["outside"], gain(v)["mse"]) > SCALE*TOL),
                   key=lambda k: (gain(book[k])["mse"], int(k[0]), k[1], float(k[3])))
    need(len(nominal) == 32 and len(cases) == 2, "nominal cases")
    need(len({r["shift"]["b_img_sha"] for r in book.values()}) == 64, "reused inputs")
    summary = dict(table_sha256=FILES, gain_scale=SCALE, all_conditions=full,
                   nominal=aggregate(list(nominal.values())),
                   shift_beats_aligned=sum(float(r["shift"]["mse"])+TOL < float(r["transport"]["mse"])
                                           for r in book.values()),
                   nominal_reversals=[dict(key=k, gain=gain(book[k]), lines=book[k]["lines"])
                                       for k in cases])
    return book, cases[0], summary


def project(view, true, shifted, depth):
    # Project each 3D minimum, including its own radial coordinate, onto this particular sensor.
    def local(shape, d):
        col, row, ok = view.local(shape.cx, shape.cy, -d)
        need(bool(ok) and (col-48)**2+(row-48)**2 < 144, "minimum off disk")
        return [float(col), float(row)]
    return dict(pid=view.pid, truth_col_row=local(true.shape, true.depth),
                shifted_col_row=local(shifted, depth))


def replay(book, selected):
    """Single process. Refit only on A. The archived A depths stay frozen."""
    from pit_inverse import holdout as h
    need(Path.cwd().resolve() == ROOT, "run from repository root")
    checked = 0
    pixels, projections = [], []
    for g in range(8):
        records = h.block(g)
        for ident, rows in records.items():
            if ident[-1] != "P":
                continue
            a = h.simulate(g, ident, "A")
            need({r["image_sha"] for r in rows.values()} == {h.digest(a.images)}, "A images")
            frames = tuple(h.Frame(v) for v in a.views)
            fits = {}
            for m in METHODS:
                candidate, d = h.settings(a, m, rows)
                coef, active, meta = h.refit(frames, candidate, d)
                fits[m] = candidate.shape, d, coef, active, meta
            for turn in (0, 1):
                key = (str(g), *ident, str(turn))
                b = h.simulate(g, ident, "B", bool(turn))
                frames_b = tuple(h.Frame(v, True) for v in b.views)
                whole, inner, ring = h.masks(frames_b)
                y = h.pixels(frames_b, b)
                pred = {}
                for m, (shape, d, coef, active, meta) in fits.items():
                    # Keep the prediction vector to check each region without averaging the views first.
                    q = replace(b, shape=shape)
                    op = h.maps(h.design(frames_b, q, d, simple=True), q, "height", q.law)
                    yhat = op @ coef
                    pred[m] = yhat[whole]
                    err = (y-yhat)**2
                    unseen = (op @ (~active).astype(float)) / op.sum(axis=1).A1
                    actual = dict(group=g, **dict(zip(h.ID, ident)), method=m, depth=d, corr_crop="",
                                  **meta, b_turn=turn, b_img_sha=h.digest(b.images),
                                  mse=err[whole].mean(), inside=err[inner].mean(), outside=err[ring].mean(),
                                  unsupported=int(sum(unseen[whole] > 0)), max_share=unseen[whole].max(),
                                  b_pred_sha=h.digest(pred[m]))
                    archived = book[key][m]
                    need({k: str(v) for k, v in actual.items()} == archived,
                         (key, m, [k for k, v in actual.items() if str(v) != archived[k]]))
                    checked += 1
                if key != selected:
                    continue
                true = runpy.run_path(str(CODE/"pit_forward/model.py"))["truth"](g, "P")
                projections = [project(v, true, *fits["shift"][:2]) for v in b.views]
                cols = np.concatenate([f.col for f in frames_b])[whole]
                lines = np.concatenate([f.row for f in frames_b])[whole]
                for j, obs in enumerate(y[whole]):
                    diff = (obs-pred["zero"][j])**2 - (obs-pred["shift"][j])**2
                    pixels.append(dict(view=1+j//441, col=int(cols[j]), row=int(lines[j]),
                                       zone="inside" if inner[whole][j] else "outside",
                                       simulated=obs, **{m: pred[m][j] for m in METHODS}, gain_e6=SCALE*diff))
        print("P group", g, "cumulative matched rows", checked, flush=True)
    need(checked == 384 and len(pixels) == 882 and len(projections) == 2, "replay incomplete")
    return as_csv(pixels), projections


def audit_pixels(raw, book, selected, report, projections):
    rows = cmp.decode(raw)
    lattice = [(v, x, y, "inside" if r2 <= 36 else "outside")
               for v in (1, 2) for y in range(36, 61) for x in range(36, 61)
               if (r2 := (y-48)**2 + (x-48)**2) <= 144]
    need(lattice == [(int(s["view"]), int(s["col"]), int(s["row"]), s["zone"]) for s in rows],
         "native pixel order")
    a = {k: np.array([float(s[k]) for s in rows]) for k in ("simulated", *METHODS, "gain_e6")}
    delta = SCALE*((a["simulated"] - a["zero"])**2 - (a["simulated"] - a["shift"])**2)
    need(np.max(abs(delta-a["gain_e6"])) < 1.e-10, "pixel differences")
    masks = {f: np.array([f == "mse" or s["zone"] == f for s in rows]) for f in FIELDS}
    r = book[selected]
    for m in METHODS:
        need(sha256(a[m].astype("<f8").tobytes()).hexdigest() == r[m]["b_pred_sha"], m+" digest")
        for f, mask in masks.items():
            mse = fmean((a["simulated"][mask]-a[m][mask])**2)
            need(abs(mse - float(r[m][f])) < 1.e-17, m+" "+f)
    diffs = gain(r)
    for f, mask in masks.items():
        need(abs(fmean(delta[mask])-diffs[f]) < 1.e-10, "region "+f)
    truth = runpy.run_path(str(CODE/"pit_forward/model.py"))["truth"](int(selected[0]), "P")
    a_line, = [line for line, p in enumerate(cmp.read_a(), start=2)
               if cmp.identity(p) == selected[:-1] and p["method"] == "transport" and p["variant"] == "base"]
    report["example"] = dict(condition=dict(zip((*cmp.AXES, "b_turn"), selected)), A_line=a_line,
                             B_lines=r["lines"], truth_m=asdict(truth), proposed_depth_m=float(r["shift"]["depth"]),
                             projections=projections, pixels_sha256=sha256(raw).hexdigest(),
                             scores_e6={m: {f: SCALE*float(r[m][f]) for f in FIELDS} for m in METHODS},
                             gains_e6=diffs, contributions_e6={f: fsum(delta[masks[f]])/882 for f in FIELDS[:2]},
                             by_view_e6=[{f: fmean(d[mask.reshape(2, -1)[i]]) for f, mask in masks.items()}
                                         for i, d in enumerate(delta.reshape(2, -1))])
    return (json.dumps(report, allow_nan=False, indent=2)+"\n").encode(), rows


def save(name, raw, check):
    if check:
        old = (HERE/name).read_bytes()
        need(raw == (old.replace(b"\r\n", b"\n") if name.endswith(".svg") else old), "differs "+name)
    else:
        (HERE/name).write_bytes(raw)
    print("checked" if check else "wrote", name, len(raw))


def read():
    """Offline redraw: recheck tables and all 882 pixels. Projection check needs replay."""
    book, selected, report = tables()
    pr = json.loads((HERE/"source.json").read_bytes())["example"]["projections"]
    raw, pixels = audit_pixels((HERE/"pixels.csv").read_bytes(), book, selected, report, pr)
    save("source.json", raw, True)
    return report, pixels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare only")
    args = parser.parse_args()
    data, key, info = tables()
    buf, points = replay(data, key)
    content, _ = audit_pixels(buf, data, key, info, points)
    save("pixels.csv", buf, args.check)
    save("source.json", content, args.check)
