"""Check saved one-pass records without re-running any image fit."""
from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src" / "lunargs"
NAMES = ("initial", "stereo", "unit1", "unit2", "unit3", "area1", "area2", "area3")


def check_sources(record):
    for name, expected in record["sha256_lf"].items():
        path = HERE / name if (HERE / name).exists() else SRC / name
        source = path.read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(source).hexdigest() == expected, name


def same(x, y):
    assert math.isclose(x, y, abs_tol=1.e-11, rel_tol=0.), (x, y)


def check_group(cases, metrics):
    assert set(cases) == set("PMF")
    assert sum(row["failed"] for row in cases.values()) == metrics["failed"]
    assert sum(row["iterations"] == 60 for row in cases.values()) == metrics["capped"]
    if metrics["failed"] or "L" not in metrics:
        return
    e = {}
    for kind, item in cases.items():
        assert 0 <= item["saturated"] <= item["valid_cells"] <= 64**2
        assert 48**2 <= item["common_cells"] <= item["valid_cells"]
        assert 0 <= item["bad_pixel_frac"] <= 1 and item["folds"] == 0
        assert 0 <= item["low_conf"] <= item["high_conf"] <= 1
        assert 0 <= item["iterations"] <= 60
        assert item["evaluations"] >= item["iterations"]
        e[kind] = item["depth_m"]-item["truth_depth_m"]
        same(e[kind], item["error_m"])
    assert metrics["bad_depth"] == sum(abs(value) > 0.25 for value in e.values())
    contrasts = []
    for key in ("PM", "PF", "MF"):
        pair = e[key[0]]-e[key[1]]
        same(pair, metrics["pair_m"][key])
        same(abs(pair), metrics["pair_abs_m"][key])
        contrasts.append(abs(pair))
    same(metrics["A"], mean(row["mae_m"] for row in cases.values()))
    same(metrics["B"], mean(map(abs, e.values())))
    same(metrics["C"], mean(contrasts))
    same(metrics["L"], mean(metrics[k] for k in "ABC"))


def inspect(record):
    check_sources(record)
    groups = record["groups"]
    assert set(groups) == {"16", "4"}
    print(record["stage"], "seconds", record["seconds"], "decision", record["decision"])
    print("model A B C L | eP eM eF PM PF MF | bad_depth failed capped")
    for angle, group in groups.items():
        print(angle, "degrees")
        for name in NAMES:
            cases = group["cases"][name]
            row = group["metrics"][name]
            check_group(cases, row)
            if "L" not in row:
                print(name, "failed/unsupported", row)
                continue
            values = [row[key] for key in "ABCL"]
            values += [cases[key]["error_m"] for key in "PMF"]
            values += list(row["pair_m"].values())
            print(name, *(f"{v:.5f}" for v in values),
                  row["bad_depth"], row["failed"], row["capped"])
        for kind in "PMF":
            assert len({group["cases"][name][kind]["common_cells"] for name in NAMES}) == 1
            for tag, turns in group["stability"][kind].items():
                left, end = tag.split("_")
                a, b = (group["cases"][name][kind] for name in (left, left[:-1]+end))
                if "depth_m" in a and "depth_m" in b:
                    same(abs(a["depth_m"]-b["depth_m"]), turns["depth_abs_m"])
    print("name A B C L | mean seconds calls observations valid common center bad_fraction"
          " low high native warp | total failures depth_errors capped saturated")
    pooled = {}
    for name in NAMES:
        rows = [group["cases"][name][k] for group in groups.values() for k in "PMF"]
        entries = [group["metrics"][name] for group in groups.values()]
        if not all("L" in record for record in entries):
            continue
        metrics = {k: mean(item[k] for item in entries) for k in "ABCL"}
        pooled[name] = metrics
        for key in "ABCL":
            same(record["pooled"][name][key], metrics[key])
        cols = ("seconds", "evaluations", "observations", "valid_cells", "common_cells",
                "center_mae_m", "bad_pixel_frac", "low_mae_m", "high_mae_m",
                "native_rmse", "warped_rmse")
        averages = [mean(row.get(k, 0.) for row in rows) for k in cols]
        print(name, *(f"{v:.7f}" for v in metrics.values()), *(f"{v:.6f}" for v in averages),
              *(sum(item[k] for item in entries) for k in ("failed", "bad_depth", "capped")),
              sum(row["saturated"] for row in rows))
    for tag in ("unit1_2", "unit2_3", "area1_2", "area2_3"):
        vals = [case[tag] for group in groups.values()
                for case in group["stability"].values() if tag in case]
        if len(vals) == 6:
            print(tag, "mean map and depth changes",
                  *(mean(v[key] for v in vals) for key in ("mae_m", "depth_abs_m")))
    return pooled


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "check"))
    stage = parser.parse_args().stage
    selected = json.loads((HERE / "select.json").read_text(encoding="utf-8"))
    assert selected["seed"] == 3
    if stage == "select":
        result = inspect(selected)
        use_two = ("area2" in result and ("area3" not in result or
                   result["area2"]["L"] <= 1.10*result["area3"]["L"]))
        assert selected["decision"] == (2 if use_two else 3)
    else:
        record = json.loads((HERE / "check.json").read_text(encoding="utf-8"))
        assert record["seed"] == 9
        scores = inspect(record)
        k = selected["decision"]
        passed = len(scores) == len(NAMES) and all(
            scores[f"area{k}"][metric] < min(scores[f"unit{k}"][metric], scores["stereo"][metric])
            for metric in "ABC")
        assert passed == record["decision"]
    print("verified", stage)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O to check all assertions")
    main()
