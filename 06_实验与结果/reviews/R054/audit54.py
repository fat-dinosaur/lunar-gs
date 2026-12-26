"""Verify public E014 structure and play only synthetic reference rehearsals."""
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from fractions import Fraction
import io
from pathlib import Path
import re
import sys

from commitments import A, D, EX, P, ROOT, S, canonical, check, encode, need, objects, sha

GEOMETRY = "4d0dadbdf5dc45fcfbf87e7713f20e7bcdaffc65"
INDEX = "411c75d4ea2e1b737aa1ab6463e9c1b9cf85374a"
REGION = D+"next_region/"
CUSTODY = D+"next_rdr/"
DOMAINS = ("common6", "common", "fixed")


def rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("ascii"))))


def inventory(b):
    # Git CSVs contain only identities, quality tags and byte ranges.
    pins = {}
    for prefix, rev, names in [(REGION, GEOMETRY, ("spots.csv", "edges.csv")),
                               (CUSTODY, INDEX, ("matches.csv", "archive.csv"))]:
        pinned = objects([prefix+n for n in names], rev)
        for name, raw in pinned.items():
            digest = sha(raw)
            code = b[D+"next_delivery/registry.py"]
            need(digest.encode() in code and rev.encode() in code, name)
            if name in b:
                need(b[name] == raw, name)
            pins[name] = digest
            b[name] = raw
    need(pins[CUSTODY+"archive.csv"].encode() in b[P+"delivery14.py"], "custody anchor")
    centers, spots, edges = [rows(b[REGION+n+".csv"]) for n in ("centers", "spots", "edges")]
    archive, matches = [rows(b[CUSTODY+n+".csv"]) for n in ("archive", "matches")]
    need(len(archive) == len(centers) == len({x["sha256"] for x in archive}) == 436, "windows")
    files, sizes, frames = {}, Counter(), set()
    for a, c in zip(archive, centers, strict=True):
        name = a["window"]
        orbit, seq, count = map(int, name.split("-"))
        first, last, length = [int(a[k]) for k in ("first_record", "last_record", "nbytes")]
        need(name == c["window"] and name not in files and a["file"] == name+".bin" and
             re.fullmatch("[0-9a-f]{64}", a["sha256"]) and orbit == int(a["orbit"]) == int(c["orbit"])
             and seq == int(c["first_seq"]) and 1 <= count == last-first+1 == int(c["frames"]) <= 3
             and length == count*256 and int(a["byte_start"]) == (first-1)*256
             and int(a["byte_end"]) == last*256-1, name)
        sizes[length] += 1
        frames.update((orbit, r) for r in range(first, last+1))
        files[name] = (first, length)
    total = sum(k*v for k, v in sizes.items())
    need(total == 259840 and len(frames) == 1015, "totals")
    positions, clocks, sequence = {}, {}, defaultdict(list)
    for x, y in zip(spots, matches, strict=True):
        w, k = x["window"], x["local_id"]
        first, length = files[w]
        orbit, seq, slot = map(int, k.split("/"))
        o, met, tick, spot = map(int, x["clock_key"].split("/"))
        index = int(y["record_in_window_0"])
        record = first+index
        need(orbit == o == int(y["orbit"]) == int(w.split("-")[0])
             and seq == int(w.split("-")[1])+index and 1 <= slot == spot == int(y["spot"]) <= 5
             and y["key"] == f"{o}/{record}/{slot}" and record == int(y["record"])
             and y["clock_key"] == x["clock_key"] and y["local_id"] == k and y["window"] == w
             and k not in positions, "identity "+k)
        flag, angle = int(y["flag_u32"]), int(y["off_u16"])
        need(0 <= met < 2**31 and 0 <= tick < 2**32 and 0 <= flag < 2**32 and
             not flag & 0x4ff and 0 <= angle <= 698 and
             clocks.setdefault((o, record), (met, tick, angle)) == (met, tick, angle), "metadata")
        lon, lat = [Decimal(x[f])*10**7 for f in ("lon_e", "lat_n")]
        need(lon == int(lon) and lat == int(lat) and 0 <= lon < 3600000000 and
             abs(lat) <= 900000000 and any(-2**31 < a < 2**31 for a in (lon, lon-3600000000)),
             "angle precision")
        base, offset = 256*index, 40*slot
        need(0 <= base and base+256 <= length and 8 <= offset < offset+12 <= offset+36
             and offset+40 <= 240 < 242 <= 256, "bounds")
        positions[k] = (w, index, slot)
        sequence[w].append(k)
    need(len(positions) == 3148 and clocks.keys() == frames, "frame coverage")
    mass, counts, used = Counter(), Counter(), set()
    for e in edges:
        a, z = positions[e["a"]], positions[e["b"]]
        kind = "same" if a[1] == z[1] else "cross"
        need(a[0] == z[0] == e["window"] and a < z and e["kind"] == kind
             and (a, z) not in used and int(e["weight_denominator"]) > 0, "edge")
        used.add((a, z))
        counts[kind] += 1
        mass[kind, a[0].split("-")[0]] += Fraction(1, int(e["weight_denominator"]))
    need(counts == {"same": 4202, "cross": 6547} and len(mass) == 32 and
         set(mass.values()) == {Fraction(1, 16)}, "weights")
    # Deliberately overlong fictitious field combinations bound JSON length, no radii.
    dummy = [dict(window=w, local_id=k, reason="radius_nonpositive", relative_mm=-4294967295)
             for k, (w, _, _) in positions.items()]
    size = len(encode(dict(id="E014", signed_at="a"*40, approval_sha256="b"*64,
                           claim_sha256="c"*64, n=3148, references=dummy,
                           reasons={r: 3148 for r in ("prediction_missing", "radius_nonpositive",
                                                      "radius_missing", "valid")})))
    need(size < 2_000_000, "consumer byte limit")
    report = dict(csv_sha256=pins, bytes_histogram=dict(sizes), expected_bytes=total,
                  windows=len(files), frames=len(clocks), spots=len(positions), edges=counts,
                  receipt_size_bound_bytes=size)
    return report, sequence, edges


def support(b, sealed, sequence, edges):
    spots, same = {}, set()
    for w, r in zip(sequence, sealed, strict=True):
        pos = r["binding"]["position"]
        need(w == pos["site"] and sequence[w] == pos["point_keys"] == [x["key"] for x in r["spots"]],
             "sealed order")
        for e in r["same_edges"]:
            same.add((w, e["key_a"], e["key_b"], e["inv_weight"]))
        for x in r["spots"]:
            spots[x["key"]] = x
            for readout in ("point_full", "disc_full"):
                core, all_ten, fixed = [x[d][readout] for d in DOMAINS]
                need(all(type(v) is bool for v in (core, all_ten, fixed)) and
                     all_ten <= core <= fixed <= (r["result"]["status"] == "ok"), "nesting")
            need(all(x[d]["disc_full"] <= x[d]["point_full"] for d in DOMAINS), "disc")
    need(len(spots) == 3148 and same == {(e["window"], e["a"], e["b"], int(e["weight_denominator"]))
                                       for e in edges if e["kind"] == "same"}, "nomination")
    mask = {k: v["fixed"]["point_full"] for k, v in spots.items()}
    spans = Counter(sum(mask[k] for k in ks) for ks in sequence.values())
    trial, exact = canonical(b[P+"rehearsal.json"]), canonical(b[P+"rehearsal_exact.json"])
    independent = {}
    for mode in ("empty", "all"):
        matrix = independent[mode] = {}
        for kind in ("same", "cross"):
            for readout in ("disc", "point"):
                row = matrix[kind+"_"+readout] = {}
                for d in DOMAINS:
                    eligible = {k for k, x in spots.items() if mode == "all" and mask[k]
                                and x[d][readout+"_full"]}
                    valid = [e for e in edges if e["kind"] == kind
                             and e["a"] in eligible and e["b"] in eligible]
                    mass = sum((Fraction(1, int(e["weight_denominator"])) for e in valid), Fraction())
                    row[d] = dict(n=len(valid), coverage=float(mass))
                    if kind == "same" and readout == "disc" and d != "fixed":
                        data = exact["artificial_empty" if mode == "empty" else "artificial_all_eligible"][d]
                        need(data == dict(available=len(valid), available_mass=float(mass), original=4202,
                                          predicted=2163, prediction_mass=float(Fraction(3645, 7168))),
                             "R046")
    need(independent == trial, "24 cases")
    return dict(fixed_point_true=sum(mask.values()), fixed_point_false=len(mask)-sum(mask.values()),
                windows_by_true_spots=dict(spans), support_checks=24, exact_checks=4,
                same_disc_common6_max="3645/7168", masks_sha256=sha(encode(mask)))


def practice(b, sealed):
    # Only pure public rehearsal code, using invented reference data. No controller.
    for k in [A+"jackson_image/contract.py", S+"__init__.py", S+"population.py",
              S+"score.py", S+"test_score.py", EX+"protocols/E014.json",
              *(REGION+n+".csv" for n in ("centers", "spots", "edges"))]:
        need((ROOT/k).read_bytes() == b[k], k)
    sys.path.insert(0, str(ROOT/A))
    from jackson_score.test_score import fixture, rehearse as old
    code = b[P+"rehearsal14.py"]
    need(sha(code) == "cea8fb130a6cc5a02f00d627e5f1a476a79a3cebf571d8f28fe00be41ad553aa", "practice pin")
    scope = {"__name__": "public_rehearsal"}
    exec(compile(code, P+"rehearsal14.py", "exec"), scope)
    corrected = scope["rehearse"]
    errors = []
    for full in (False, True):
        sample, _ = fixture(full)
        try:
            old(sample)
        except KeyError as err:
            errors.append(err.args[0])
        for mode, table in corrected(sample).items():
            for key, row in table.items():
                total = 4202 if key.startswith("same") else 6547
                n = total if mode == "all" and full else 0
                need(all(v == {"n": n, "coverage": n/total} for v in row.values()), "synthetic")
    need(errors == ["876-19-1"]*2, "old failure")
    trial = encode(corrected(sealed))
    need(trial == b[P+"rehearsal.json"], "byte replay")
    need("next_delivery" not in sys.modules and "jackson_score.one_delivery" not in sys.modules,
         "unexpected module")
    return dict(old_error_keys=errors, corrected_full_and_empty=True,
                public_rehearsal_sha256=sha(trial))


def main():
    result, blobs, sealed = check()
    result["index"], sequence, edges = inventory(blobs)
    result["support"] = support(blobs, sealed, sequence, edges)
    result["synthetic"] = practice(blobs, sealed)
    raw = encode(result)
    target = Path(__file__).with_name("verification.json")
    if not target.exists():
        with target.open("xb") as f:
            f.write(raw)
    need(target.read_bytes() == raw, "review drift")
    print("verification.json", sha(raw))
    print(encode({k: result[k] for k in ("index", "support", "synthetic")}).decode())


if __name__ == "__main__":
    main()
