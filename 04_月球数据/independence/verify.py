"""A11-H1 离线检查。仅依赖标准库。可选逐项核查原始 PDS 产品日期及来源。"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_dates(folder):
    manifest = json.loads((BASE / "apollo11/manifest.json").read_text("utf-8"))
    hashes = {Path(r["path"]).name: r["sha256"] for r in manifest["files"]}

    def text(name):
        p = folder / name
        check(sha(p) == hashes[name], name)
        with p.open("rb") as f:
            return f.read(16384).decode("latin-1")

    for prefix, dem, mask, date, mask_date, images in [
        ("NAC_DTM_APOLLO11", "_E008N0234.IMG", "_CONF.IMG", "2012-09-14T23:02:09",
         "2020-10-10T19:14:13", ["M150361817", "M150368601"]),
        ("NAC_IFPASP_00775N023427_1", "_DEM.LBL", "_GOODPIXEL.LBL", "2022-10-24T17:26:32",
         "2026-05-28T23:24:09", ["M150361817", "M150368601"]),
        ("NAC_IFPASP_00674N023417_1", "_DEM.LBL", "_GOODPIXEL.LBL", "2022-10-24T12:27:52",
         "2026-05-28T23:11:34", ["M1129340193", "M1129347305"]),
    ]:
        info = text(prefix + "_README.TXT")
        check(re.findall(r"(M\d+) L/R", info) == images, "NAC source image pair")
        if "_DTM_" in prefix:
            check("September 17, 2012" in info and "7.0 different LOLA orbit tracks" in info, "A")
        else:
            check("October 17, 2023" in info and "118 m/pixel" in info and "LRO LOLA" in info, "B/C")
        for label, expected in [(dem, date), (mask, mask_date)]:
            t = text(prefix + label)
            check(re.search(r"PRODUCT_CREATION_TIME\s*=\s*(\S+)", t).group(1) == expected, label)
            xml = text(prefix + label[:-4] + ".xml")
            check("<creation_date_time>" + expected + "</creation_date_time>" in xml, label)
        print(prefix, date, mask_date, *images)


def verify():
    spec = json.loads((HERE / "split.json").read_text("utf-8"))
    cov = json.loads((HERE / "coverage.json").read_text("utf-8"))
    check(sha(HERE / "split.json") == cov["spec_sha256"], "protocol changed")
    names = ["west_lalt", "fit", "debug", "south_lola"]
    for i, name in enumerate(names):
        w, e, s, n = spec[name]
        for other in names[:i]:
            a, b, c, d = spec[other]
            check(e <= a or b <= w or n <= c or d <= s, f"overlap {name} {other}")
    check(spec["west_lalt"][1] == spec["quarantine_longitude"][0] and
          min(spec[k][0] for k in names[1:]) >= spec["quarantine_longitude"][1], "buffer")
    scenes = read(BASE / "orbit/scenes.csv")
    check({int(r["ORBIT_NUMBER"]) for r in scenes} == set(spec["excluded_orbits"]), "NAC orbits")
    left = ["M150361817LC", "M150368601LC", "M1129340193LC", "M1129347305LC"]
    lalt, crops = read(HERE / "lalt.csv"), read(HERE / "crops.csv")
    first, last = spec["lalt_table_rows_inclusive"]
    check([int(r["table_row"]) for r in lalt] == list(range(first, last+1)), "LALT keys")
    check(len({r["utc"] for r in lalt}) == len(lalt), "LALT duplicate time")
    check(len(crops) == len(lalt) * 4, "crop count")
    check(len({(r["product"], r["table_row"]) for r in crops}) == len(crops), "duplicate crop")
    for r in crops:
        check(40 <= int(r["first_sample"]) < int(r["stop_sample"]) <= 5040, "NAC-L sample")
        check(0 <= int(r["first_line"]) < int(r["stop_line"]) <= 52224, "line")
    for r in lalt:
        group = {c["product"]: c["support"] for c in crops if c["table_row"] == r["table_row"]}
        check(set(group) == set(left), "crop scene missing")
        check(r["primary_LC_bits"] == "".join(str(int(group[k] == "ok")) for k in left), "crop flags")
        for k in ("disc", "gauss", "primary", "stress100", "fwhm50"):
            flags = r[k + "_LC_bits"]
            check(len(flags) == 4 and set(flags) <= {"0", "1"}, "bad LC bits")
            for year, pair in (("11", flags[:2]), ("13", flags[2:])):
                check(int(r[k+"_ok"+year]) == int(r[k+"_geo"] == "1" and pair == "11"), "LALT mask")
        for year in ("11", "13"):
            vals = [int(r[k+"_ok"+year]) for k in ("disc", "gauss", "primary", "fwhm50", "stress100")]
            check(vals == sorted(vals, reverse=True), "non-monotone coverage")
    for k, count in cov["lalt_coverage"].items():
        check(sum(int(r[k]) for r in lalt) == count, k)
    check(cov["west_support_gate"] == (cov["lalt_coverage"]["primary_ok11"] >= spec["min_west_spots"]),
          "west gate")
    windows = {int(r["orbit"]): int(r["valid"]) for r in read(BASE / "altimetry/windows.csv") if int(r["valid"])}
    tracks = read(HERE / "lola_tracks.csv")
    check(len(tracks) == len(windows) and {int(r["orbit"]): int(r["raw_spots"]) for r in tracks} == windows,
          "RDR roster/spot count")
    check(sum(windows.values()) == cov["lola_total"], "total")
    for r in tracks:
        orbit, role = int(r["orbit"]), r["role"]
        if orbit in spec["excluded_orbits"]:
            check(role == "nac_excluded" and int(r["geo"]) == 0, "NAC leakage")
        elif orbit in spec["locked_orbits"]:
            check(role == "south_lola", "locked orbit reused")
        else:
            check(role in ("fit", "debug") and orbit % 2 == spec[role + "_parity"] and
                  float(r["min_angle_deg"]) > spec["offnadir_limit_deg"], "LOLA split")
        if not int(r["passed"]):
            continue
        w, e, s, n = spec[role]
        check(w <= float(r["min_lon_e"]) <= float(r["max_lon_e"]) < e, "longitude")
        check(s <= float(r["min_lat_n"]) <= float(r["max_lat_n"]) < n, "latitude")
        check(0 < int(r["frames"]) <= int(r["passed"]) <= int(r["geo"]) <= int(r["raw_spots"]), "counts")
        check(r["first_utc"] <= r["first_pass_utc"] <= r["last_pass_utc"] <= r["last_utc"], "timing")
    for role, values in cov["lola_roles"].items():
        group = [r for r in tracks if r["role"] == role]
        check(values["orbits"] == [int(r["orbit"]) for r in group if int(r["passed"])], "orbit role")
        for k in ("geo", "ll", "rr", "passed", "frames"):
            check(values[k] == sum(int(r[k]) for r in group), k)
    enough = sum(r["role"] == "south_lola" and int(r["frames"]) >= spec["min_frames_per_south_orbit"]
                 for r in tracks)
    check(cov["south_support_gate"] == (enough >= spec["min_south_orbits"]), "south gate")
    print("A11-H1: spatial roles, input roster, support masks, times and coverage totals OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", type=Path, help="可选，与 apollo11/manifest.json 匹配的产品目录")
    args = parser.parse_args()
    verify()
    if args.products:
        verify_dates(args.products)
