"""Post hoc mechanism check on the independent extra inputs. No refitting knobs."""
import csv
from pathlib import Path
import runpy
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
stats = runpy.run_path(str(HERE/"evaluate.py"))
lab = stats["prediction"]


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--freeze"]):
        raise SystemExit("enable assertions, optional --freeze")
    data = runpy.run_path(str(HERE/"holdout"/"scenes.py"))["make"]()
    sealed = lab["seal"](data)
    with (HERE/"extra.csv").open(encoding="utf-8", newline="") as stream:
        initial = {(r["case"], r["arm"]): int(r["mm10"])
                   for r in csv.DictReader(stream) if r["region"] == "H"}
    tally, parts, optics = [], [], []
    for count, (name, table) in enumerate(sealed.items(), 1):
        case = f"T{count}"
        obs = data[name]
        pair = lab["inputs"](obs)
        truth = pair.k/obs["d"]
        correct = abs(pair.k/pair.old-truth) <= .010
        main_ok = abs(table["group"]["state"]-truth) <= .010
        base_ok = abs(table["classic"]["state"]-truth) <= .010
        H = ~pair.known
        optics.extend(stats["optics"](pair, table, case))
        for arm, pred in table.items():
            z = pred["state"]
            raw = pred["raw"]
            passes = abs(z-truth) <= .010
            row = stats["point"](dict(case=case, arm=arm), H, z, truth, pair.k)
            if (case, arm) in initial:
                assert row["mm10"] == initial[case, arm]
            change = abs(table["group"]["raw"]-raw)
            row.update(missed_prior=np.sum(correct & ~passes),
                       wins=np.sum(passes & ~base_ok & H), losses=np.sum(base_ok & ~passes & H),
                       groupwins=np.sum(main_ok & ~passes & H), grouplost=np.sum(passes & ~main_ok & H),
                       centers=np.sum(H & (change > 1e-6)),
                       all_cap=np.minimum(np.where(np.isfinite(z), abs(z-truth)*1000, 100.), 100.).sum())
            for end, label in ((H, "hh"), (correct, "good")):
                for u, v, suffix in ((4, 0, "4"), (0, 1, "1")):
                    i = (slice(None, -v or None), slice(None, -u or None))
                    j = (slice(v, None), slice(u, None))
                    mask = end[i] & end[j]
                    e = stats["edge"]({}, mask, (truth[j]-truth[i])*1000., (z[j]-z[i])*1000.)
                    row[label+suffix+"_n"] = e["n"]
                    row[label+suffix+"_cap"] = e["capped_mm"]
                    row[label+suffix+"_flip"] = e["flat_flip"]
            tally.append(row)
        for k in range(6):
            pick = H & (table["group"]["source"] == k)
            z = pair.k/table["group"]["raw"]
            win = abs(z-truth) <= .010
            parts.append(dict(case=case, source=k, n=pick.sum(), good=(pick & win).sum(),
                              won=(pick & win & ~base_ok).sum(), lost=(pick & ~win & base_ok).sum()))
    # Reuse the same paired-table float tolerances, including derived sums.
    for t in tally:
        for k in ("all_cap", "hh4_cap", "hh1_cap", "good4_cap", "good1_cap"):
            t[k+"_sum"] = t.pop(k)
    for key, rows in (("attribution", tally), ("origin", parts), ("ablation_photo", optics)):
        stats["compare"](HERE/(key+".csv"), rows, bool(sys.argv[1:]))
    print("shared scores verified")
    for arm in ("classic", "classic_free", "group", "pin", "group_local", "group_open",
                "group_plane", "group_screen"):
        block = [t for t in tally if t["arm"] == arm]
        print(arm, *(int(t["mm10"]) for t in block), "group gains/losses, centers changed",
              *(sum(t[k] for t in block) for k in ("groupwins", "grouplost", "centers")))
    for k in range(6):
        print(k, *(sum(t[j] for t in parts if t["source"] == k) for j in ("n", "won", "lost")))


if __name__ == "__main__":
    main()
