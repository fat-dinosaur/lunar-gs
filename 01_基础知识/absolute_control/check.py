"""Check the small tracked outputs with the standard library. No cache or network."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent


def same(x, y):
    if not math.isclose(x, y, rel_tol=0, abs_tol=2e-7):
        raise ValueError((x, y))


def summaries(group, field, var1, var2):
    diffs = [float(x[var1])-float(x[var2]) for x in group]
    same(len(diffs), field["n"])
    same(mean(diffs), field["mean"])
    same(median(diffs), field["median"])
    same(math.sqrt(mean(d*d for d in diffs)), field["rms"])


def check():
    result = json.loads((HERE/"results.json").read_text(encoding="utf8"))
    with (HERE/"spot_checks.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    sweep = result["sweep"]
    by_window = {}
    for radius, view in sweep["windows"].items():
        data = [r for r in rows if r["radius"] == radius]
        keys = {(r["orbit"], r["record"], r["spot"]) for r in data}
        same(len(keys), len(data))
        same(len(keys), sweep["n_full_support"])
        by_window[radius] = keys
        for r in data:
            h = float(r["h"])
            same(h*4, round(h*4))
            ok = -1969 < h < -1891 and float(r["zncc"]) >= .65 and float(r["margin"]) >= .05
            if ok != (r["status"] == "ok"):
                raise ValueError("inconsistent match selection")
        keep = [r for r in data if r["status"] == "ok"]
        summaries(keep, view["sweep_minus_lola_m"], "h", "lola")
        tracks = []
        for orbit, meta in view["orbits"].items():
            z = [r for r in keep if r["orbit"] == orbit]
            same(len(z), meta["n"])
            same(len({r["record"] for r in z}), meta["frames"])
            tracks.append(median(float(r["h"])-float(r["lola"]) for r in z))
            same(tracks[-1], meta["median_m"])
        same(median(tracks), view["track_equal_m"]["median"])
        joint = [r for r in keep if r["a"]]
        for name, x, y in [("sweep_minus_lola_m", "h", "lola"), ("sweep_minus_a_m", "h", "a"),
                           ("a_minus_lola_m", "a", "lola")]:
            summaries(joint, view["common"][name], x, y)
    if by_window["8"] != by_window["4"]:
        raise ValueError("inconsistent support")
    t = result["target"]
    r0 = math.hypot(*t["table4_xyz_m"])
    peak = t["peak"]
    same(peak["radius_m"]-r0, peak["minus_table4_m"])
    same(peak["radius_m"]-1737400, peak["height_m"])
    tide = [mean(v["total_enu_m"][i] for v in t["views"].values()) for i in range(3)]
    for which, (east, north, up) in [("instant", tide), ("static", t["table5_enu_m"])]:
        same(peak["radius_m"]-math.hypot(east, north, r0+up), peak["minus_"+which+"_m"])
    if peak["dtm_m"] is not None or result["grid_control"]["peak"]["conf"] != [[3, 3], [3, 3]]:
        raise ValueError("unusable DTM at array")
    print("PASS: archived spot statistics, masks, frame counts and radius conventions")


if __name__ == "__main__":
    check()
