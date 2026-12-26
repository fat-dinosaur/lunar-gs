"""Exploratory after disclosure. Does dropping one hull change a single endpoint?"""
from collections import defaultdict
import csv
import io
import json
import sys

from disclosed import assemble
from public_check import HERE
from review import BOXES, TEST_AGAINST, U, lift, require


def leave_one_out(rows):
    def meet(row, names):
        return max(row[k+"_lo"] for k in names), min(row[k+"_hi"] for k in names)

    result = {}
    for omitted in BOXES[:3]:
        rest = [k for k in BOXES[:3] if k != omitted]
        widths, drops = [], []
        changes, directions, max_key = 0, 0, None
        for row in rows:
            lo, hi = meet(row, rest)
            left, right = meet(row, BOXES[:3])
            require((left, right) == (row["joint_lo"], row["joint_hi"])
                    and lo <= left <= row["d"] <= right <= hi, "order")
            widths.append(hi-lo)
            delta = hi-lo-(right-left)
            drops.append(delta)
            if delta > 0:
                changes += 1
                if max_key is None or max_key[0] < delta:
                    max_key = (delta, row["key"])
            directions += int(lo <= 0 <= hi and not left <= 0 <= right)
        result[omitted] = dict(n=len(rows), wider=changes, directions_lost=directions,
                               alternative_mean_width=sum(widths)/(len(rows)*U),
                               mean_increase=sum(drops)/(len(rows)*U), max_increase=max(drops)/U,
                               max_increase_key=None if max_key is None else max_key[1])
    return result


def subtests(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    require(set(groups) == set(range(64)) and all(len(batch) == 24 for batch in groups.values()), "layout")
    out = {}
    for name in (*BOXES[:3], *TEST_AGAINST):
        def diff(x):
            if name in BOXES:
                return (x[name+"_hi"]-x[name+"_lo"])-(x["joint_hi"]-x["joint_lo"])
            return abs(x[name]-x["d"])-abs(x["gs_fit_p"]-x["d"])
        values = [sum(diff(r) for r in groups[g]) for g in range(64)]
        fails = [g for g, n in enumerate(values) if 1000*n < 24*U]
        out[name] = dict(groups_positive=sum(v > 0 for v in values), over_or_at_margin=64-len(fails),
                         max_gain=max(values)/(24*U), min_gain=min(values)/(24*U),
                         missed_groups=fails if len(fails) <= 10 else None)
    return out


def compute():
    files, _ = assemble()
    fields = ["d", "gs_fit_p", *TEST_AGAINST, *(k+s for k in BOXES for s in ("_lo", "_hi"))]
    rows, primary = [], []
    for row in csv.DictReader(io.StringIO(files["requests"].decode("ascii")), strict=True):
        x = {k: lift(row[k]) for k in fields}
        x.update(key=row["key"], group=int(row["group"]))
        rows.append(x)
        if row["m"] == "8" and row["level"] in ("step", "mixed", "segments", "crater") and lift(row["eps"]) == U >> 10:
            primary.append(x)
    require(len(primary) == 1536 and len(rows) == 9216, "test counts")
    return dict(scope="post-disclosure diagnostic only", all=leave_one_out(rows),
                primary=leave_one_out(primary), primary_group_components=subtests(primary))


if __name__ == "__main__":
    report = HERE/"contribution.json"
    text = json.dumps(compute(), sort_keys=True, allow_nan=False, indent=1)+"\n"
    if sys.argv[1:] == ["--record"]:
        with report.open("x", encoding="utf-8", newline="\n") as out:
            out.write(text)
    else:
        require(not sys.argv[1:] and report.read_text(encoding="utf-8") == text, "diagnostic replay")
    print(text)
