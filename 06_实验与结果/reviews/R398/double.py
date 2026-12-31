"""Retrospective interaction diagnostic, with both independent inputs removed."""
import csv
from pathlib import Path
import runpy
import sys
from time import perf_counter
import numpy as np

HERE = Path(__file__).resolve().parent
score = runpy.run_path(str(HERE/"evaluate.py"))
lab = score["prediction"]
gs = lab["gs"]


def solve(pair):
    start = perf_counter()

    def run(old):
        return lab["classic"](pair.left, pair.right, old, pair.f, pair.B, pair.cx, pair.cy)

    absent = np.full_like(pair.old, np.nan)
    first = run(pair.old)[0]
    raw, _, weight = run(absent)
    group = gs.group(pair, first, raw, weight, {"d": absent}, None, use_group=False)
    elapsed = perf_counter()-start
    check = gs.group(pair, first, raw, weight, {"d": np.full_like(absent, 18.)}, None,
                     use_group=False)
    assert all(np.array_equal(group["state"][k], check["state"][k]) for k in gs.field.KEYS)
    assert np.array_equal(group["source"], check["source"])
    baseline = gs._pack(pair, first)
    pin = gs._pack(pair, group["d"], group["slope"], group["widths"])
    payload, chosen = gs.reconstruct_local(
        *(getattr(pair, key) for key in lab["INPUTS"]), lab["classic"])
    saved = gs.reload_field(payload)
    assert all(np.array_equal(saved[k], pin["state"][k]) for k in gs.field.KEYS)
    assert np.array_equal(chosen, group["source"])
    result = {}
    for method, entry in (("classic", baseline), ("none", group), ("none_pin", pin)):
        left, right, gap, _, _, _ = lab["readback"](pair, entry["state"])
        assert gap == 0.
        result[method] = (left, right)
    print("classic twice plus local seconds", round(elapsed, 4), flush=True)
    return result


def check_sources():
    with (HERE/"points.csv").open(encoding="utf-8", newline="") as f:
        data = {(r["case"], r["arm"]): int(r["mm10"]) for r in csv.DictReader(f)
                if r["case"] != "TOTAL" and r["stage"] == "field" and r["region"] == "H"}
    with (HERE/"attribution.csv").open(encoding="utf-8", newline="") as f:
        data.update({(r["case"], r["arm"]): int(r["mm10"]) for r in csv.DictReader(f)})
    return data


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--freeze"]):
        raise SystemExit("enable assertions, optional --freeze")
    records = {}
    for root, prefix in (("independent", "S"), ("holdout", "T")):
        cases = runpy.run_path(str(HERE/root/"scenes.py"))["make"]()
        records.update({prefix+str(i): data for i, data in enumerate(cases.values(), 1)})
    sealed = {name: solve(lab["inputs"](r)) for name, r in records.items()}
    source = check_sources()
    rows = []
    for name, output in sealed.items():
        pair = lab["inputs"](records[name])
        truth = pair.k/records[name]["d"]
        H = ~pair.known
        good = abs(pair.k/pair.old-truth) <= .010
        for method, (left, right) in output.items():
            z = left[2]
            item = score["point"](dict(case=name, arm=method), H, z, truth, pair.k)
            if method == "classic":
                assert item["mm10"] == source[name, "classic"]
            item["prior_lost"] = np.sum(good & ~(abs(z-truth) <= .010))
            for eye, obs, projected, base in (("l", pair.left, left, output["classic"][0]),
                                              ("r", pair.right, right, output["classic"][1])):
                mask = (projected[1] >= .5) & (base[1] >= .5)
                item[eye+"_n"] = mask.sum()
                item[eye+"_sum"] = abs(projected[0]-obs)[mask].sum()
                item[eye+"_base_sum"] = abs(base[0]-obs)[mask].sum()
            for lab1, a, b in (("x4", np.s_[:, :-4], np.s_[:, 4:]),
                               ("y1", np.s_[:-1, :], np.s_[1:, :])):
                metric = score["edge"]({}, H[a] & H[b], 1000*(truth[b]-truth[a]),
                                       1000*(z[b]-z[a]))
                item[lab1+"_n"] = metric["n"]
                item[lab1+"_sum"] = metric["capped_mm"]
                item[lab1+"_flip"] = metric["flat_flip"]
            rows.append(item)
    score["compare"](HERE/"double.csv", rows, bool(sys.argv[1:]))
    print("classic +both -foreground -grid neither interaction")
    for row in rows:
        if row["arm"] == "none":
            name = row["case"]
            c, g, o, l = (source[name, a] for a in
                          ("classic", "group", "group_open", "group_local"))
            print(name, c, g, o, l, row["mm10"], g-o-l+row["mm10"])


if __name__ == "__main__":
    main()
