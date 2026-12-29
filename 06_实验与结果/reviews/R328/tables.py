"""R328 分母、区间和跨块验收。"""
import csv
from collections import Counter
import io
import json
import math
from pathlib import Path

import numpy as np

from block import TRIALS, align, folds, need

HERE = Path(__file__).resolve().parent


def quant(v, index):
    # 整数秩时不受右侧无穷干扰，非整数秩保留无穷上界。
    if not len(v):
        return None
    j, delta = divmod((len(v)-1)*index, 100)
    v = sorted(v)
    if not delta or v[j] == math.inf:
        return v[j]
    return v[j] + (v[j+1]-v[j])*(delta/100)


def xy(row, group):
    if group == "integer":
        return (row["ix"], row["iy"]) if row["ix"] is not None else None
    if row["dx"] is None or (group == "R" and not row["repeat"]) or (group == "X" and not row["passed"]):
        return None
    return row["dx"], row["dy"]


def describe(rows, group):
    pairs = [p for row in rows if (p := xy(row, group)) is not None]
    x, y = [p[0] for p in pairs], [p[1] for p in pairs]
    m = [math.hypot(*p) for p in pairs]
    n, missing = len(m), len(rows)-len(m)
    count = sum(v > 1 for v in m)
    return dict(total=len(rows), n=n, dx50=quant(x, 50), dx95=quant(x, 95),
                dy50=quant(y, 50), dy95=quant(y, 95), r50=quant(m, 50), r95=quant(m, 95),
                ax95=quant(list(map(abs, x)), 95), ay95=quant(list(map(abs, y)), 95),
                over1=count, lo50=quant(m+[0]*missing, 50), hi50=quant(m+[math.inf]*missing, 50),
                lo95=quant(m+[0]*missing, 95), hi95=quant(m+[math.inf]*missing, 95),
                over1_min=count/len(rows) if rows else None,
                over1_max=(count+missing)/len(rows) if rows else None)


def interventions(rows):
    out = {}
    for tag in TRIALS:
        good = [r for r in rows if r["repeat"] and r["r_"+tag]]
        errors = [r["e_"+tag] for r in good]
        out[tag] = dict(paired_R=len(good), pass20=sum(x <= .20 for x in errors),
                        error50=quant(errors, 50), error95=quant(errors, 95))
    return out


def packet(rows):
    return dict(total=len(rows), reasons=dict(Counter(r["reason"] for r in rows)),
                trials=interventions(rows), X=sum(r["passed"] for r in rows))


def performance(vals, eligible):
    sub = vals[eligible]
    finite = sub[np.all(np.isfinite(sub), axis=1)]
    if not len(finite):
        return dict(total=len(sub), n=0, delta=None, vs_reverse=None, wins=0, losses=0)
    return dict(total=len(sub), n=len(finite), delta=float(finite[:, 1].mean()),
                vs_reverse=float(finite[:, 2].mean()), wins=int((finite[:, 1] > 0).sum()),
                losses=int((finite[:, 1] < 0).sum()))


def gate(vals, fold):
    """只允许完整留出，空频谱观察已经按零改进计入。"""
    for mode in ("cross", "other"):
        v = vals[mode][:, 0]
        if not np.isfinite(v).all() or v[:, 1].mean() < .001 or v[:, 2].mean() <= 0:
            return False
        if (v[:, 1] > 0).mean() <= .5:
            return False
        if mode == "cross" and min(v[fold == i, 1].mean() for i in (0, 1)) <= 0:
            return False
    return True


def validate(rows, other, product, group):
    val, models = align(rows, other, product, group)
    f = folds(rows)
    subsets = {"all": np.ones(len(rows), bool), "even": f == 0, "odd": f == 1,
               "X": np.array([bool(r["passed"]) for r in rows])}
    for level in ("low", "mid", "strong"):
        subsets[level] = np.array([r["level"] == level for r in rows])
    tbl = []
    for mode, arr in val.items():
        for key, take in subsets.items():
            for j, tag in enumerate(("magnitude", "signed")):
                item = performance(arr[:, j], take)
                tbl.append(dict(group=group, mode=mode, feature=tag, target=key, **item))
    return models, tbl, gate(val, f), val


def format_cell(x):
    if x is None:
        return ""
    if isinstance(x, (float, np.floating)):
        need(not math.isnan(x), "NaN in release")
        return format(x, ".13g")
    return x


def emit_csv(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: format_cell(v) for k, v in r.items()})
    return buf.getvalue()


def clean(data):
    if isinstance(data, dict):
        return {k: clean(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [clean(x) for x in data]
    if isinstance(data, (np.floating, float)):
        return float(format(data, ".13g")) if math.isfinite(data) else "inf"
    if isinstance(data, np.integer):
        return int(data)
    return data


def archive(name, data, write):
    path = HERE / name
    text = emit_csv(data) if name.endswith(".csv") else (
        json.dumps(clean(data), ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)+"\n")
    if write:
        path.write_text(text, encoding="utf-8", newline="\n")
    else:
        need(text == path.read_text(encoding="utf-8"), f"replay differs: {name}")
