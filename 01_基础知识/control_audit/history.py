"""Legacy field projection. Never decode withheld elevations. No prediction or fitting here."""
import argparse
from collections import Counter, defaultdict
import json
from mmap import mmap, ACCESS_READ
from pathlib import Path
from statistics import median

import guard as g


def columns(path, names):
    """Unquoted numeric project CSVs only. Scan delimiters, copy only whitelisted slices."""
    with path.open("rb") as f, mmap(f.fileno(), 0, access=ACCESS_READ) as data:
        header = data.readline().rstrip().decode("utf8").split(",")
        mask = {header.index(c): c for c in names}
        a = data.tell()
        while a < len(data):
            b = data.find(b"\n", a)
            g.need(b > a, "expected LF")
            start = a
            row = {}
            for i in range(max(mask)+1):
                end = data.find(b",", start, b)
                if end < 0:
                    end = b
                if i in mask:
                    row[mask[i]] = data[start:end].rstrip().decode("ascii")
                start = end+1
            yield row
            a = b+1


def range_table(inp, raw, pool):
    masks = defaultdict(lambda: [0, 0, 0])
    for o, f, s in sorted(raw):
        a = masks[o, f]
        for j, ok in enumerate((True, (o, f, s) in pool, (o, f, s) in inp.roles)):
            if ok:
                a[j] |= 1 << (s-1)
    rows = []
    for (o, f), (all_spots, selected, table) in masks.items():
        vals = dict(decoded=all_spots, coverage=selected, role_keys=table)
        if rows and rows[-1]["orbit"] == o and rows[-1]["last"]+1 == f and all(
                rows[-1][k] == v for k, v in vals.items()):
            rows[-1]["last"] = f
        else:
            rows.append(dict(product=Path(inp.manifest[o]["stem"]).name, orbit=o, first=f, last=f, **vals))
    return rows


def old_fit(inp, path, approved):
    """Only parse two numeric fields on admitted legacy rows, never parse A or excluded heights."""
    out = defaultdict(list)
    with path.open("rb") as f, mmap(f.fileno(), 0, access=ACCESS_READ) as data:
        g.need(data.readline().strip() == b"orbit,record,spot,radius,h,zncc,margin,status,lola,a", "schema")
        a = data.tell()
        while a < len(data):
            b = data.find(b"\n", a)
            g.need(b > a, "format")
            pos = [a]
            for _ in range(4):
                pos.append(data.find(b",", pos[-1], b)+1)
            o, frame, spot, radius = map(int, data[a:pos[4]-1].split(b","))
            k = o, frame, spot
            if k in approved and radius == 8:
                x, y = inp.xy(k)
                g.need(g.allowed_area(x, y, 350, 75), "not interior")
                for _ in range(5):
                    pos.append(data.find(b",", pos[-1], b)+1)
                out[o].append(float(data[pos[4]:pos[5]-1])-float(data[pos[8]:pos[9]-1]))
            a = b+1
    g.need(sum(map(len, out.values())) == len(approved), "admitted count")
    return {str(o): dict(n=len(v), median_m=round(median(v), 6))
            for o, v in list(out.items()) + [("all", sum(out.values(), []))]}


def run(root, create):
    g.verify_seal()
    inp = g.Inputs(root)
    raw, pool = set(), set()
    for row in columns(inp.cache/"altimetry/results/points.csv", g.FIELD+("lat_n",)):
        k = g.key(row)
        g.need(k not in raw and 1 <= k[2] <= 5, "duplicate or invalid key")
        raw.add(k)
        if .64 <= float(row["lat_n"]) <= .71 and k[0] not in {7293, 7294, 18569, 18570}:
            pool.add(k)
    g.need(Counter(k[0] for k in raw) == {o: int(r["raw_spots"]) for o, r in inp.tracks.items()},
           "raw inventory")
    old = inp.cache/"orbit/results/lola_in_strips.csv"
    visible = {g.key(r): r["status"] for r in columns(old, g.FIELD+("both_2011", "status"))
               if r["both_2011"] == "1"}
    good = {k for k, v in visible.items() if v == "ok"}
    source = g.HERE.parent/"absolute_control/spot_checks.csv"
    keys = {4: {}, 8: {}}
    for row in columns(source, g.FIELD+("radius", "status")):
        group = keys[int(row["radius"])]
        g.need(g.key(row) not in group, "duplicate historical row")
        group[g.key(row)] = row["status"]
    swept = set(keys[8])
    g.need(set(inp.roles) <= raw and swept == set(keys[4]) and swept <= visible.keys() <= pool,
           "key mismatch")
    g.need([len(v) for v in [raw, pool, visible, good, swept, good & swept]] ==
           [38825, 2574, 135, 109, 120, 97], "legacy stage counts")
    sealed = {g.key(r): r["status"] for r in g.read_csv(g.HERE/"sealed.csv")}
    g.need(set(sealed) == set(inp.fit), "sealed roster")
    strict = {k for k in swept if sealed.get(k) == "ok"}
    ledger = []
    for k in sorted(visible):
        orbit = k[0]
        role, pair = inp.roles.get(k, ("outside", ""))
        ledger.append(dict(product=Path(inp.manifest[orbit]["stem"]).name, **g.tag(k),
                           track_role=inp.tracks[orbit]["role"], point_role=role, pair=pair,
                           old_a=int(k in good), old8=keys[8].get(k, ""), old4=keys[4].get(k, ""),
                           new_support=sealed.get(k, ""), historical_fit_checked=int(k in strict)))
    counts = []
    for o, tr in inp.tracks.items():
        own = {k for k in raw if k[0] == o}
        role = own & inp.roles.keys()
        f = {k[1] for k in role}
        root_set = own & swept
        counts.append(dict(orbit=o, track=tr["role"], decoded=len(own), role_keys=len(role),
                           exposure_in_role=len(role & pool), coverage=len(own & pool),
                           centers=len(own & visible.keys()), a_compare=len(own & good),
                           legacy120=len(root_set), legacy_frames=len({k[1] for k in root_set}),
                           same_role_key=len(root_set & role),
                           same_role_frame=len({k[1] for k in root_set} & f),
                           strict_history=len(root_set & strict)))
    g.emit("exposure_ranges.csv", g.csv_text(range_table(inp, raw, pool)), create)
    g.emit("crosswalk.csv", g.csv_text(ledger), create)
    g.emit("stages.csv", g.csv_text(counts), create)
    result = old_fit(inp, source, strict)
    g.emit("legacy_fit.json", json.dumps(result, indent=2)+"\n", create)
    print("Historical keys only outside strict fit:", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    run(args.root.resolve(), args.create)
