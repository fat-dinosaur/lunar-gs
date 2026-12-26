"""Predict the author's publication byte hashes from the independent ticks and ballots.

Only field order, bins, float presentation and serialization target score21.py.
This adapter neither imports it nor reads official scores.
"""
from collections import defaultdict
import csv
from io import StringIO
from math import fsum

from formal_input import BASES, NAMES, TOTAL, encode, need, sha


def csv_pin(entries, count):
    output = StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    names = list(entries[0])
    writer.writerow(names)
    need(len(entries) == count and all(list(d) == names for d in entries), "CSV population")
    writer.writerows(d.values() for d in entries)
    return sha(output.getvalue().encode("ascii"))


def request(key, p, binding, scale):
    group, b, arm, m = key
    d, _, steps, props, _, (a, z), units, g, bias = p
    ident, out, cols, certificate, reading = binding
    level, _, eps = BASES[b]
    row = dict(id=ident, group=group, case=b*3+arm, base=b, arm=arm, level=level, m=m, eps=eps,
               d=d/scale, gain=g/1024, bias=bias/1024, overscale=out, gain_l=a, gain_h=z,
               columns=cols, certificate=certificate, input=reading)
    for name, step, (l, r) in zip(NAMES, steps, units, strict=True):
        row[name+"_l"] = l/scale
        row[name+"_h"] = r/scale
        row[name+"_dir"] = (step > 0)-(step < 0)
        row[name+"_step"] = step/scale
    row.update(zip(("raw", "safe1", "safe2"), props, strict=True))
    return row


def group_lines(groups, arms, scale):
    records = []
    for i, block in enumerate(groups):
        line = dict(group=i)
        for name, row in zip(arms, block, strict=True):
            prefix = name+"_"
            div = scale*row["n"]
            need(row["zero_sum"]*64 == 11*div, "fixed zero baseline")
            line[prefix+"directions"] = row["joint_sign"]
            line[prefix+"mean_width"] = row["joint_width_sum"]/div
            line[prefix+"near_mae"] = row["joint_ae_sum"]/div
            a = row["a_shared_width_sum"]
            line[prefix+"shared_gain"] = (row["a_pair_width_sum"]-a)/div
            line[prefix+"intersection_gain"] = (min(a, row["b_main_width_sum"])-row["joint_width_sum"])/div
            line[prefix+"dir_net_shared"] = row["a_shared_sign"]-row["a_pair_sign"]
            for k in ("h1", "h2", "h3"):
                line[prefix+k.upper()] = row[k]
        for k in ("h1", "h2", "h3"):
            line[k.upper()] = block[1][k]*block[2][k]
        records.append(line)
    return records


def aggregates(keys, table, meta, t):
    data = [table[k] for k in keys]
    n = len(data)
    intervals, moves = {}, {}
    for i, name in enumerate(NAMES):
        intervals[name] = dict(directions=sum(p[2][i] != 0 for p in data),
                               whole=sum(p[1][i] == t for p in data),
                               width=sum(p[1][i] for p in data)/(n*t),
                               endpoint_mae=sum(abs(p[2][i]-p[0]) for p in data)/(n*t))
    for i, name in enumerate(("raw", "safe1", "safe2")):
        # Replicate presentation rounding after subtraction. Strict worse uses exact order.
        moves[name] = dict(mae=fsum(abs(p[3][i]-p[0]/t) for p in data)/n,
                           wrong=sum(p[3][i]*p[0] < 0 for p in data),
                           still=sum(p[3][i] == 0 for p in data),
                           worse=sum(not min(0, 2*p[0]) <= t*p[3][i] <= max(0, 2*p[0]) for p in data))
    return dict(n=n, intervals=intervals, proposal=moves, zero_mae=sum(abs(p[0]) for p in data)/(n*t),
                gain_width=fsum(p[5][1]-p[5][0] for p in data)/n,
                overscale=sum(meta[k][1] for k in keys), columns=sum(meta[k][2] for k in keys),
                b_tightens=sum(p[1][5] < p[1][2] for p in data),
                b_adds=sum(p[2][5] != 0 and p[2][2] == 0 for p in data))


def expected(table, meta, groups, result, arms, main, pins):
    t = result["ticks"]
    arm_cells = {k: defaultdict(list) for k in arms}
    order = sorted(table)
    request_rows = []
    for k in order:
        g, base, arm, m = k
        request_rows.append(request(k, table[k], meta[k], t))
        level, d, eps = BASES[base]
        prefix = f"{m}-{10 if eps == 2**-10 else 28}-"
        labels = ["all", prefix+level]
        if base < 48:
            labels.append(prefix+"strong")
        if (base, m) in main:
            labels.extend(("primary", "primary-"+{1: "1_64", 8: "1_8", 24: "3_8"}[int(abs(d)*64)]))
        for label in labels:
            arm_cells[arms[arm]][label].append(k)
    strata = {"all": aggregates(order, table, meta, t)}
    linked, singles = {}, {}
    gates = result["gates"]
    for arm, cells in arm_cells.items():
        need(len(cells) == 33, "arm cells")
        strata[arm] = {k: aggregates(keys, table, meta, t) for k, keys in cells.items()}
        singles[arm] = {k.upper(): v[arm] for k, v in gates.items()}
        if arm != "control":
            for method in NAMES:
                d = result["control_pairs"]["main_"+arm][method]
                gained, lost = d["sign_gained"], d["sign_lost"]
                linked[arm+"_"+method] = dict(gained=gained, lost=lost, same=768-gained-lost,
                                              mean_width_change=d["mean_width_delta"])
    summary = dict(id="E021", dev=False, n=TOTAL, groups=32, by_arm=singles, hard_gate=True,
                   votes={k.upper(): v["both"] for k, v in gates.items()},
                   passed={k.upper(): v["threshold_met"] for k, v in gates.items()},
                   paired_vs_control=linked, strata=strata)
    files = {"requests.csv": csv_pin(request_rows, TOTAL),
             "groups.csv": csv_pin(group_lines(groups, arms, t), 32), "summary.json": sha(encode(summary))}
    receipt = dict(input=pins["input"], prediction=pins["prediction"], files=files)
    return dict(files=files, receipt_sha256=sha(encode(receipt)), summary_strata=100)
