"""E022 双臂评分。全部独立复核完成前不访问标签路径。"""
from argparse import ArgumentParser
import csv
from io import StringIO
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aperture_blind import seals as s
from aperture_blind.gate import decision, tally
from eimmart_blind import score as original
from eimmart_blind.nominal import FULL, MID
import numpy as np

s.require(Path(original.__file__).resolve() == s.base.HERE/"score.py" and original.s is s.base,
          "wrong E020 scoring module")
TABLES = ("cases", "methods", "sectors", "bearings", "edges")


def write_table(folder, name, records):
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return s.write_new(folder/(name+".csv"), buf.getvalue().encode("utf-8"))


def arm_report(split, arm, bundle, refs, root):
    """Preserve E020's five full tables for each arm/group. No group votes by itself."""
    folder = root/arm
    folder.mkdir()
    summaries, cases = {}, {}
    for group in s.GROUPS[split]:
        target = folder/group
        target.mkdir()
        tables = {k: [] for k in TABLES}
        for key in s.keys(split):
            case = group, key
            records = original.evaluate(*bundle.cases[case], refs[case])
            for tag, rows in records.items():
                tables[tag].extend(rows)
            cases[case], = records["cases"]
        artifacts = {name: write_table(target, name, rows) for name, rows in tables.items()}
        group_data = dict(schema=s.SCHEMA, split=split, arm=arm, group=group,
                          engine=s.ARMS[arm], prediction_sha256=bundle.groups[group],
                          artifacts=artifacts, **tally(tables["cases"]))
        digest = s.write_new(target/"summary.json", s.encode(group_data))
        summaries[group] = dict(summary_sha256=digest, prediction_sha256=bundle.groups[group],
                                **tally(tables["cases"]))
    arm_data = dict(schema=s.SCHEMA, split=split, arm=arm, engine=s.ARMS[arm],
                    prediction_sha256=bundle.digest, groups=summaries, **tally(cases.values()))
    digest = s.write_new(folder/"summary.json", s.encode(arm_data))
    return dict(summary_sha256=digest, **arm_data), cases


def matched_errors(maps, layout, truth, mask, domain, tag):
    """Same grid and same D5 support in both arms, with no filling of missing edges."""
    rows = []
    reference = layout.apply(truth, FULL)
    for name in s.base.DOMAINS[domain]:
        row = dict(**tag, domain=domain, method=name, count=int(mask.sum()))
        for arm, values in maps.items():
            z = values[name] if values else None
            pred = layout.apply(z, mask) if z is not None and mask.any() else None
            errors = original.edges_for({}, reference, pred)[1]
            row[arm+"_mae_m"] = (float(np.mean(np.abs(z[mask].astype(float)-truth[mask])))
                                 if mask.any() else None)
            row[arm+"_edges_full"] = errors["edges_full"]
            row[arm+"_edge_mae_m"] = errors["edge_mae_weighted_m"]
            row[arm+"_center_full"] = bool(pred and pred["center_disc_m"] is not None)
        row["edges_total"] = len(reference["edges"])
        for field in ("mae_m", "edge_mae_m"):
            a, b = row["old_"+field], row["new_"+field]
            row["new_minus_old_"+field] = None if a is None or b is None else b-a
        rows.append(row)
    return rows


def evidence(case, arms, scores, ref):
    group, key = case
    tag = dict(group=group, key=key, window=arms["old"].cases[case][2].window)
    row = dict(**tag)
    maps, results, matched = {}, {}, []
    for arm, bundle in arms.items():
        r, maps[arm], layout = bundle.cases[case]
        result = results[arm] = r["result"]
        item = scores[arm][case]
        s.require(item["window"] == tag["window"] and item["truth_sha256"] == ref[2] and
                  item["image_sha256"] == arms["old"].cases[case][0]["binding"]["image_sha256"],
                  "reference or prediction mismatch")
        row.update(truth_sha256=item["truth_sha256"], image_sha256=item["image_sha256"])
        for field in ("status", "qualified", "qualified10", "dangerous", "common6", "common",
                      "support6", "support10", "error_m", "error_px"):
            row[arm+"_"+field] = item[field]
        chosen = result["chosen"]
        row[arm+"_chosen_sha256"] = s.sha(s.encode(chosen))
        for field in ("height_m", "bias_px", "score"):
            row[arm+"_"+field] = chosen[field] if chosen is not None else None
    a, b = results["old"], results["new"]
    row.update(both_chosen=a["chosen"] is not None and b["chosen"] is not None,
               chosen_equal=s.encode(a["chosen"]) == s.encode(b["chosen"]),
               status_equal=a["status"] == b["status"],
               sparse_equal=s.encode(a["sparse"]) == s.encode(b["sparse"]))
    for domain in ("common6", "common"):
        old, new = (maps[k][domain] if maps[k] else ~FULL for k in ("old", "new"))
        overlap = old & new
        gain, loss = int((new & ~old).sum()), int((old & ~new).sum())
        count = int(overlap.sum())
        s.require(count+gain == row["new_"+domain] and count+loss == row["old_"+domain],
                  "area accounting mismatch")
        row[domain+"_gained"] = gain
        row[domain+"_lost"] = loss
        row[domain+"_overlap"] = count
        row[domain+"_delta"] = gain-loss
        matched.extend(matched_errors(maps, arms["old"].cases[case][2], ref[0], overlap, domain, tag))
    return row, matched


def score(split, package, commitment, truth, out):
    digest, arms = s.verify(package, split, commitment)
    root, truth = s.regular(out), s.regular(truth)
    s.separate(root, truth, s.regular(package), s.regular(commitment))
    s.require(not root.exists(), "report exists")
    paths = s.role_paths(truth, split, "truth.npz")
    refs, seen = {}, set()
    for group, key in s.order(split):
        case = group, key
        meta = arms["old"].cases[case][0]["binding"]
        refs[case] = original.label(paths[group][key], meta, seen)
    root.mkdir(parents=True)
    summaries, scores = {}, {}
    for arm in s.ARMS:
        summaries[arm], scores[arm] = arm_report(split, arm, arms[arm], refs, root)
    pairs, matched = [], []
    for case, ref in refs.items():
        row, same = evidence(case, arms, scores, ref)
        pairs.append(row)
        matched.extend(same)
    summary = decision(split, pairs)
    summary.update(prediction_sha256=digest, arms=summaries,
                   artifacts=dict(pairs=write_table(root, "pairs", pairs),
                                  matched=write_table(root, "matched", matched)))
    return s.write_new(root/"summary.json", s.encode(summary))


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("split", choices=s.GROUPS)
    for arg in ("package", "commitment", "truth", "out"):
        ap.add_argument("--"+arg, required=True, type=Path)
    print(score(**vars(ap.parse_args())))
