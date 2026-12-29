"""Recompute R278 from public polygons. --inputs additionally checks the six plates."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

import terrain278 as t
from photos import digest_array, load_pair, LIGHTS

HERE = Path(__file__).resolve().parent
LABELS = ("reader1.json", "reader2.json")
DOMAINS = ("full", "valid30", "valid270", "joint")
FREEZE = {
    "reader1.json": "03fba7d2d838d6875d1c2bc374da8f566bfc86e54928a30e25c2560e440c6977",
    "reader2.json": "7984850f4b1775dffaf58c885d572ffd6777a3add49ff8d399352d8afbee463c",
}


def check(test, why):
    if not test:
        raise ValueError(why)


def text_hash(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def matrix(a, b, domain=None):
    code = 4*a+b
    if domain is not None:
        code = code[domain]
    return np.bincount(code.ravel(), minlength=16).reshape(4, 4).astype(np.int64)


def fraction(x, y):
    return format(x/y, ".9f") if y else ""


def area_row(station, name, tab):
    n = int(tab.sum())
    k = 3 if station == "ABC" else 1
    row = dict(station=station, view=name, n=n, excluded=t.H*t.W*k-n)
    counts = tab.sum(axis=1), tab.sum(axis=0)
    for i, marginal in enumerate(counts, 1):
        for tag, v in zip(t.CODES, marginal):
            row[f"r{i}_{tag}"] = int(v)
    total = int(tab.trace())
    lower = int(tab[t.T, t.T])
    lower_union = int(counts[0][t.T]+counts[1][t.T]-lower)
    other = int(tab[t.X, t.X])
    x_union = int(counts[0][t.X]+counts[1][t.X]-other)
    possible_common = int(tab[1:3, 1:3].sum())
    upper = int(counts[0][1:3].sum()+counts[1][1:3].sum()-possible_common)
    opposed = int(tab[t.T, t.X]+tab[t.X, t.T])
    row.update(lower=lower, upper=upper, band=upper-lower, other=other,
               unresolved=n-upper-other, not_excluded=n-other,
               disagree=n-total, opposed=opposed,
               lower_frac=fraction(lower, n), upper_frac=fraction(upper, n),
               agreement=fraction(total, n), iou_T=fraction(lower, lower_union),
               iou_TP=fraction(possible_common, upper), iou_X=fraction(other, x_union))
    return row


def probe_rows(s, a, b, regions):
    probes = json.loads((HERE / "probes.json").read_text("utf-8"))
    rows = []
    for target, note, x0, y0, x1, y1 in probes[s]:
        check(0 <= x0 < x1 <= t.W and 0 <= y0 < y1 <= t.H, "probe edges")
        sl = np.s_[y0:y1, x0:x1]
        row = dict(station=s, expected=target, note=note, x0=x0, y0=y0,
                   x1=x1, y1=y1, n=(x1-x0)*(y1-y0))
        for i, layer in enumerate([a, b], 1):
            for j, code in enumerate(t.CODES):
                row[f"r{i}_{code}"] = int(np.count_nonzero(layer[sl] == j))
        for key in ("lower", "upper", "other", "unresolved", "disagree", "opposed"):
            row[key] = int(regions[key][sl].sum())
        row["flag"] = ("X_in_upper" if target == "X" and row["upper"] else
                       "T_has_X" if target == "T" and row["r1_X"]+row["r2_X"] else
                       "inspect" if target == "?" else "")
        rows.append(row)
    return rows


def generate(root):
    names = DOMAINS if root is not None else DOMAINS[:1]
    totals = {key: np.zeros((4, 4), dtype=np.int64) for key in names}
    area, probes, photos, stats = [], [], {}, {}
    for s in t.STATIONS:
        a, b = t.labels(s)
        masks = t.combine(a, b)
        probes.extend(probe_rows(s, a, b, masks))
        info = {"labels": [digest_array(a), digest_array(b)], "views": {}}
        stats[s] = info
        check(set(masks) == {"lower", "upper", "other", "domain", "opposed",
                             "band", "disagree", "unresolved", "not_excluded"}, "keys")
        windows = {"full": None}
        if root is not None:
            for light in LIGHTS:
                plate, valid = load_pair(root, s, light)
                windows[f"valid{light}"] = valid
                photos[f"{s}_{light}"] = dict(left=digest_array(plate),
                                              valid_left=digest_array(valid))
                del plate
            windows["joint"] = windows["valid30"] & windows["valid270"]
        yy, xx = np.where(masks["opposed"])
        info["opposed_bbox_half_open"] = ([int(xx.min()), int(yy.min()),
                                          int(xx.max())+1, int(yy.max())+1] if xx.size else None)
        for name, valid in windows.items():
            tab = matrix(a, b, valid)
            totals[name] += tab
            row = area_row(s, name, tab)
            area.append(row)
            regions = masks if valid is None else t.combine(a, b, valid)
            for key, mask in regions.items():
                check(int(mask.sum()) == row["n" if key == "domain" else key],
                      (s, name, key))
            info["views"][name] = {
                "tab": tab.tolist(),
                "sha256": {k: digest_array(v) for k, v in regions.items()},
            }
    for name in names:
        area.append(area_row("ABC", name, totals[name]))
    return area, probes, photos, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--create", action="store_true")
    args = p.parse_args()
    if args.create and args.inputs is None:
        p.error("--create requires the authorized inputs")
    output = [HERE / x for x in ("areas.csv", "checks.csv", "signatures.json")]
    if args.create:
        check(not any(x.exists() for x in output), "refusing overwrite")
    files = {fn: text_hash(HERE/fn) for fn in (*LABELS, "probes.json", "PLAN.md", "PROBES.md",
                                             "terrain278.py", "photos.py", "audit.py")}
    check(all(files[k] == v for k, v in FREEZE.items()), "frozen vertex bytes differ")
    areas, probes, photos, stats = generate(args.inputs)
    summary = dict(shape=[t.H, t.W], row_reader=1, column_reader=2, order=t.CODES,
                   files=files, images=photos, stations=stats)
    if args.create:
        for path, rows in zip(output[:2], (areas, probes)):
            with path.open("x", encoding="utf-8", newline="") as f:
                f.write(csv_text(rows))
        summary["tables"] = {p.name: text_hash(p) for p in output[:2]}
        with output[2].open("x", encoding="utf-8", newline="") as f:
            f.write(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)+"\n")

    saved = json.loads(output[2].read_text("utf-8"))
    summary["tables"] = {p.name: text_hash(p) for p in output[:2]}
    check(saved["tables"] == summary["tables"], "table digests")
    check(output[1].read_text("utf-8") == csv_text(probes), "photo probe counts")
    raw = output[0].read_text("utf-8")
    if args.inputs is None:
        # Remove all claims requiring a valid_left mask from the offline comparison.
        raw = csv_text([r for r in csv.DictReader(io.StringIO(raw)) if r["view"] == "full"])
        saved["images"] = {}
        for info in saved["stations"].values():
            info["views"] = {"full": info["views"]["full"]}
    check(raw == csv_text(areas), "area counts")
    check(saved == summary, "source, input, label or mask signature")
    print("PASS", len(areas), "area rows,", len(probes), "probes,", len(photos), "source pairs")
    if args.inputs is None:
        print("Offline check: photo and validity inputs not verified.")


if __name__ == "__main__":
    main()
