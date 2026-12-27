"""Restricted E039 producer. Run from project root only, after test_core.py."""
from argparse import ArgumentParser
from contextlib import chdir
import json
from pathlib import Path
import sys
import time
from scipy.ndimage import maximum_filter

from core import FACES, graph, bits, moments, require, KS, np
from replay import HERE, ROOT, PUB, references, validate, bundle, old_masks

sys.path.insert(0, str(PUB/"reviews/R189"))
from support import (NEW, OLD, FAMILY, D, boxes, cameras, clearance, corners, height_sets,
                     reachable, position, project, panel, span, stem, ticks, trials)
from readings import (KEYS, PIDS, frozen, lookup, original, rectangle, verify_files)
from history import book


def bands(cams, refs):
    # Use the published hold_tau. Check envelope endpoints, never optimize offsets.
    rows = {(int(r["k"]), int(r["width_m"])):r for r in trials(34) if r["method"] == "I"}
    out = {}
    for (k, w), row in rows.items():
        doc = panel(34, k, w)
        ref = refs["audit"][k, w]["fold"]
        require(doc["k"] == k and doc["width"] == w and np.max(abs(doc["direction"]-D)) < 1e-15
                and ref["t"] == int(row["hold_tau"]) and ref["train"] == int(row["train"])
                and [z["t"] for z in doc["rows"]] == list(range(-48, 49)), "fold", k, w)
        ends = height_sets(k)[0][[0, -1]]/8
        lines = []
        for i, cam in enumerate(cams):
            offsets = range(-48, 49) if i else [0]
            xy = np.array([position(k, w, t) for t in offsets]).transpose(1, 0, 2)
            _, line = project(cam, xy[0, :, None], xy[1, :, None], ends[None, :, None],
                              boxes(k)[i]["bounds"])
            expected = [z["lines"] for z in doc["rows"]] if i else [doc["lines"]]
            require([span(a) for a in line] == expected, "E034 projected rows", k, w, i)
            lines.append(span(line))
        require(lines == ref["lines"], "fold lines")
        out[stem(k, w)] = ref
    for (k, w), row in rows.items():
        b = out[stem(k, w)]
        require(clearance(out, k, w, b["lines"]) == b["gap"] ==
                [int(row["gap_rows_a1"]), int(row["gap_rows_a2"])], "training gap", k, w)
    require(len(out) == 30, "fold count")
    return out


def fields(k, w, t, doc, base, grid):
    # Read exactly eight frozen indices. No scanning of profile scores.
    vals = [dict(), dict()]
    for name in FACES:
        m, phase = name
        r = frozen()[k, w, m]
        j = int(r[phase+"_index"])
        h = float(r[phase+"_label"])
        p = doc["profiles"][j]["peak"][0][1+(phase == "b")]
        coeff = FAMILY[j]
        require(0 <= j < len(FAMILY) and int(r["tau"]) == t and h*8 in base and h == p[0] and
                abs(float(r[phase+"_score"])-p[2]) <= 1e-9 and
                ((p[3] is None and r[phase+"_transfer"] == "NA") or
                 (p[3] is not None and abs(float(r[phase+"_transfer"])-p[3]) <= 1e-9)) and
                (r[phase+"_kind"], *(int(r[phase+"_"+a]) for a in "xyd")) == coeff,
                "E036 frozen index", k, w, name)
        for dest, xy in zip(vals, (OLD, NEW)):
            z = h+ticks(*coeff, xy)/8.
            require(z.min()*8 >= grid[0] and z.max()*8 <= grid[-1], "quantized domain")
            dest[name] = z
    return vals


def history(k, w, cams, folds, refs):
    t = folds[stem(k, w)]["t"]
    ref = refs["audit"][k, w]
    doc = panel(36, k, w)
    grid, base = height_sets(k)
    require((k, w, t, len(grid), len(base)) ==
            (doc["k"], doc["width"], doc["tau"], doc["nfine"], doc["n"])
            and [base[0]/8, base[-1]/8] == doc["range_m"], "E036 domain")
    allowed = reachable(k)
    masks, lines = [], []
    for i, c in enumerate(cams):
        info, packed, check = book(k, w, i, t if i else 0, c, grid, allowed)
        require(info == doc["cameras"][i] and check["hashes"] == ref["cameras"][i]["hashes"],
                "85-point histories", k, w, i)
        y, b, x, r = boxes(k)[i]["bounds"]
        a = np.unpackbits(packed, axis=1, count=(b-y)*(r-x), bitorder="little")
        masks.append(a.view(bool).reshape(3, b-y, r-x))
        lines.append(info["lines"])
    gap = clearance(folds, k, w, lines)
    require(gap == doc["unqueried_rows"] == ref["history_gap"], "history spacing")
    old, dense = fields(k, w, t, doc, base, grid)
    return dict(t=t, old=old, dense=dense, masks=masks, hist_gap=gap)


def isolated(mask, addresses):
    return ~np.logical_or.reduce([mask[ij] for ij in addresses]).any(axis=0)


def exclusions(own, other):
    joined = own | other
    def dilate(a):
        return maximum_filter(a, size=3, mode="constant", cval=False)
    return dict(C=own, H=dilate(own), J=joined, K=dilate(joined))


def geometry(k, w, cams, folds, hist, refs):
    record = hist[w]
    t = record["t"]
    flags = {s:np.ones(4096, bool) for s in "CHJK"}
    lines, queries = [], []
    for i, cam in enumerate(cams):
        box = boxes(k)[i]["bounds"]
        e, n = position(k, w, t if i else 0, NEW)
        x, y = project(cam, e, n, np.stack(list(record["dense"].values())), box)
        if w == 128:
            queries.append((x, y))
        lines.append(span(y))
        addr = corners(x, y, box)
        own, other = (h["masks"][i][:2].any(axis=0) for h in (record, hist[192-w]))
        for s, mask in exclusions(own, other).items():
            flags[s] &= isolated(mask, addr)
    gaps = clearance(folds, k, w, lines)
    doc = panel(38, k, w)
    require((k, w, t) == (doc["k"], doc["width"], doc["tau"]) and
            gaps == doc["spacing"] and lines == doc["lines"], "E038 lines", k, w)
    masks = {s:bits(f) for s, f in flags.items()}
    old_masks(k, w, masks, refs)
    receipt = dict(tau=t, history_gap=record["hist_gap"], dense_gap=gaps, lines=lines,
                   joint=int(flags["J"].sum()))
    return receipt, masks, queries


def window(k, cams, folds, refs, cache_root):
    hist = {w:history(k, w, cams, folds, refs) for w in (64, 128)}
    small, _, _ = geometry(k, 64, cams, folds, hist, refs)
    large, masks, queries = geometry(k, 128, cams, folds, hist, refs)
    edges, _ = graph(masks)
    # The R189 reader resolves only two registered products under cwd/local/observations/E032.
    # No cache is created. Read the paired partitions inside the exact published rectangles.
    with chdir(cache_root):
        raw = [rectangle(i, k) for i in range(2)]
    rec = hist[128]
    _, _, count, err = original(k, 128, rec["t"], cams, raw, rec["old"], rec["masks"])
    signals = np.array([lookup(raw[i], boxes(k)[i]["bounds"], *xy) for i, xy in enumerate(queries)])
    data = dict(k=k, w64=small, w128=large, anchor_n=count, anchor_error=err,
                masks=masks, moments=moments(signals, edges))
    scores, checks = validate(data, refs)
    print(k, [scores[s+"I"]["n"] for s in "CHJK"], "max discrepancy", checks, flush=True)
    return data


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("scope", choices=("smoke", "all"))
    p.add_argument("--record", action="store_true", help="create new public aggregates only")
    args = p.parse_args()
    require(args.scope == "all" or not args.record, "smoke never writes")
    require(Path.cwd() == ROOT and KEYS == FACES and PIDS == ("M188670665RC", "M188684964RC"),
            "run from designated worktree root")
    root = ROOT.parents[2] if ROOT.parent.name == "worktrees" and ROOT.parent.parent.name == "local" else ROOT
    require(root.resolve() == root, "cache root")
    start = time.monotonic()
    refs = references()
    require({str(k):v for k, v in verify_files().items()} == refs["published"], "source panels")
    cams = cameras()
    folds = bands(cams, refs)
    print("E034 geometry checked", flush=True)
    records = {}
    for k in ([-3] if args.scope == "smoke" else [-3]+[j for j in KS if j != -3]):
        records[k] = window(k, cams, folds, refs, root)
        print("elapsed sec", round(time.monotonic()-start, 1), flush=True)
    if args.scope == "all":
        outputs = bundle(records, refs)
        for path, content in outputs.items():
            if args.record and not path.exists():
                path.parent.mkdir(exist_ok=True, parents=True)
                with path.open("xb") as f:
                    f.write(content)
            require(path.read_bytes() == content, "published bytes", path.name)
        print("A only: complete", flush=True)


if __name__ == "__main__":
    main()
