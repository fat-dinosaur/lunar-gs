"""Validate the scoring fields of already sealed E022 receipts, in memory only."""
from collections import Counter
from collections.abc import Mapping
import math
import re

from .public import (DOMAINS, INVENTORY, METHODS, ORBITS, ORDER, POSITIONS, PROTOCOL,
                     check, compact, seal, sha)


def _pin(v):
    check(type(v) is str and re.fullmatch("[a-f0-9]{64}", v), "digest")
    return v


def _station(row, position, job):
    wanted = dict(schema="E022.image-only.1", role="evaluation", job_sha256=job,
                  position=position, methods=list(METHODS), masks=["common", "fixed", "common6"],
                  pids=["M1098408548RC", "M1098422839RC"], frame="MOON_ME_DE421",
                  reference_radius_m=1737400, height_unit="m", shape=[129, 129],
                  axes=["south", "east"], step_m=1.5, kernel="P1-uniform-disc", diameter_m=5.,
                  pressure_radii_m=[3, 6], pressure_axis_m=[i*.75 for i in range(-8, 9)])
    check(compact(row["binding"]) == compact(wanted) and row["signature"] == seal(wanted), "binding")
    status = row["result"]["status"]
    check(type(status) is str and status, "status")
    if status == "ok":
        _pin(row["projected_images_sha256"])
    else:
        check(row["projected_images_sha256"] is None, "refused station")
    check(set(row["files"]) == {"pressure.npz", "maps.npz"} and
          set(row["files"]["pressure.npz"]["arrays"]) == {"key", "axis_m", "disc_m", "full"},
          "bound files")
    for info in row["files"].values():
        _pin(info["sha256"])
        for digest in info["arrays"].values():
            _pin(digest)
    sizes = [row["center"][d]["n"] for d in ("common", "common6", "fixed")]
    check(all(type(n) is int for n in sizes) and 0 <= sizes[0] <= sizes[1] <= sizes[2] <= 129**2
          and (status == "ok" or not sizes[2]), "station masks")
    edges = row["same_edges"]
    check(type(edges) is list and len(edges) == position["same_edges"], "edge count")
    seen = set()
    for e in edges:
        check(type(e["bin15"]) is type(e["inv_weight"]) is int, "edge type")
        seen.add((e["key_a"], e["key_b"], e["bin15"], e["inv_weight"]))
    check(seen == INVENTORY[position["site"]], "edge identity")
    check(type(row["spots"]) is list and [s["key"] for s in row["spots"]] == position["point_keys"],
          "spot order")
    return status


def _beam(s, station):
    _, frame, slot = map(int, s["key"].split("/"))
    check(type(s["record"]) is type(s["spot"]) is int and
          (s["record"], s["spot"]) == (frame, slot), "slot")
    for d, methods in DOMAINS.items():
        x = s[d]
        for readout in ("point", "disc"):
            full = x[readout + "_full"]
            values = x[readout + "_m"]
            check(type(full) is bool and type(values) is list and len(values) == len(methods), "vector")
            if full:
                check(station["center"][d]["n"] and all(
                    (type(v) is float and math.isfinite(v)) or
                    (type(v) is int and abs(v) <= 2**53) for v in values), "finite endpoint")
            else:
                check(all(v is None for v in values), "missing endpoint")
        check(x["disc_full"] <= x["point_full"] and type(x["reason"]) is str and
              (x["reason"] == "") == x["disc_full"], "point and disc")
    for flag in ("point_full", "disc_full"):
        check(s["common"][flag] <= s["common6"][flag] <= s["fixed"][flag], "nested support")


def read_rows(rows):
    check(type(rows) is list and len(rows) == 364, "receipt count")
    job = _pin(rows[0]["binding"]["job_sha256"])
    spots, statuses, hashes = {}, Counter(), []
    support = {str(o): Counter() for o in (*ORBITS, "all")}
    for row, pos in zip(rows, POSITIONS, strict=True):
        statuses[_station(row, pos, job)] += 1
        hashes.append(seal(row))
        for s in row["spots"]:
            _beam(s, row)
            spots[s["key"]] = s
            for o in (str(pos["orbit"]), "all"):
                support[o]["total"] += 1
                for d in DOMAINS:
                    for f in ("disc", "point"):
                        support[o][d + "_" + f] += s[d][f + "_full"]
    eligible = {k: spots[k]["fixed"]["point_full"] for _, k in ORDER}
    meta = dict(site="EIMMARTA", id="E022", source_trial="E020", engine="aperture_pair",
                independent=False, orbits=list(ORBITS), windows=364, rows=13827,
                protocol_sha256=PROTOCOL, job_sha256=job, statuses=dict(statuses),
                beam_support={k: dict(v) for k, v in support.items()},
                eligible_count=sum(eligible.values()), eligible_sha256=sha(compact(list(eligible.items()))),
                receipts_sha256=sha(compact(hashes)))
    return spots, eligible, meta


def _fields(item, window, key, allowed, mapping):
    if mapping and not isinstance(item, Mapping):
        return item, ("" if item is not None else
                      "unspecified_missing" if allowed else "prediction_missing")
    if mapping and set(item) == {"relative_mm", "reason"}:
        item = dict(window=window, local_id=key, **item)
    check((isinstance(item, Mapping) if mapping else type(item) is dict) and
          set(item) == {"window", "local_id", "relative_mm", "reason"} and
          item["window"] == window and item["local_id"] == key, "record identity")
    check(type(item["reason"]) is str and item["reason"] != "unspecified_missing", "reason code")
    return item["relative_mm"], item["reason"]


def read_records(records, eligible):
    mapping = isinstance(records, Mapping)
    check((mapping or type(records) is list) and len(records) == len(ORDER) and
          (not mapping or set(records) == set(eligible)), "record inventory")
    refs, limits, counts = {}, {}, Counter()
    for i, (w, k) in enumerate(ORDER):
        value, reason = _fields(records[k if mapping else i], w, k, eligible[k], mapping)
        if not eligible[k]:
            check(value is None and reason == "prediction_missing", "forbidden endpoint")
        elif value is None:
            check(reason in ("radius_missing", "radius_nonpositive", "unspecified_missing"), "missing")
        else:
            check(type(value) is int and reason == "" and (w in limits or value == 0), "origin or type")
            low, high = limits.get(w, (0, 0))
            limits[w] = min(low, value), max(high, value)
            check(limits[w][1] - limits[w][0] <= 2**31 - 2, "window range")
        counts[reason or "valid"] += 1
        refs[k] = value
    return refs, dict(counts)
