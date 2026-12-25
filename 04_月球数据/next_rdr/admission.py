"""Local projection replay and public E014 window commitments. No acquisition."""
import argparse
import json

from custody import FRAME, need
from nomination import HERE, ORBITS, digest, git_show, table
from proof import csv_bytes
from scan import LOCK, encode, history, run


def report(windows, products, plan, matches, receipts):
    by_key = {m.point.key: m for m in matches}
    need(len(by_key) == len(matches) == 3148 and tuple(receipts) == ORBITS, "join cardinality")
    unique_records, spots, intervals = set(), [], []
    for x in table(git_show("spots.csv")):
        key = tuple(map(int, x["clock_key"].split("/")))
        m = by_key.pop(key)
        p = m.point
        need(x["window"] == p.site and x["local_id"] == f"{p.orbit}/{p.ordinal}/{p.spot}",
             "window membership")
        span = plan[p.site]
        need(span.orbit == p.orbit and span.first <= m.record <= span.last, "record membership")
        physical = f"{p.orbit}/{m.record}/{p.spot}"
        unique_records.add((p.orbit, m.record))
        spots.append(dict(key=physical, window=p.site, local_id=x["local_id"], clock_key=x["clock_key"],
                          orbit=p.orbit, record=m.record, spot=p.spot, record_in_window_0=m.record-span.first,
                          flag_u32=m.flag_u32, off_u16=m.off_u16))
    need(not by_key and len({r["key"] for r in spots}) == len(spots), "physical key collision")
    for w in windows:
        span = plan[w.site]
        a, b = span.byte_range
        need(w.count * FRAME == b-a+1 and span.product == products[w.orbit].name, "span mismatch")
        intervals.append(dict(window=w.site, orbit=w.orbit, product=span.product, first_record=span.first,
                              last_record=span.last, byte_start=a, byte_end=b, nbytes=b-a+1,
                              frames=w.count, spots=len(w.points)))
    expected = {(s.orbit, i) for s in plan.values() for i in range(s.first, s.last+1)}
    need(unique_records == expected and len(expected) == sum(s.count for s in plan.values()) == 1015,
         "shared, omitted or extra record")
    log = history()
    transfers = []
    for i, x in enumerate(log):
        o = x["orbit"]
        a, b = x["range"]
        gap = int(1000 * (x["start"]-log[i-1]["end"])) if i else None
        if "projected_sha256" in x:
            part = tuple(m for m in matches if m.point.orbit == o)
            need(digest(encode(part)) == x["projected_sha256"], "projection receipt")
            need(x["etag"] and x["modified"], "missing product version")
        transfers.append(dict(attempt=i+1, orbit=o, url=x["url"], byte_start=a, byte_end=b,
                              status=x["status"], charge=x["charge"], min_gap_ms=gap,
                              etag=x.get("etag", ""), last_modified=x.get("modified", ""),
                              projected_sha256=x.get("projected_sha256", ""), failure=x.get("failure", "")))
    tables = {"windows.csv": csv_bytes(intervals), "matches.csv": csv_bytes(spots),
              "scan_requests.csv": csv_bytes(transfers)}
    status = dict(trial="E014", site="JACKSONPK01", side="RR", stage="projection_only",
                  metadata_commit="4be60510ef44e6c1cdd14e7298c6283cf1b2b623", metadata_lock_sha256_lf=LOCK,
                  scan_commit="aa6552eae0e696532a64f4a8c959ace85ada5c26", orbits=list(receipts),
                  windows=len(intervals), frames=len(expected), spots=len(spots),
                  windows_by_frames={str(n): sum(s.count == n for s in plan.values()) for n in (1, 2, 3)},
                  record_origin=1, byte_origin=0, spot_origin=1,
                  exact_clock_and_xy_matches=len(spots), flag_mask_hex="0x4ff",
                  flag_rejections=sum(bool(m.flag_u32 & 0x4ff) for m in matches),
                  off_nadir_checks=len(spots), sites_with_record_gaps=0,
                  requests=len(log), accepted=len(receipts), failures=len(log)-len(receipts),
                  min_gap_ms=min(x["min_gap_ms"] for x in transfers[1:]),
                  charged_bytes=sum(x["charge"] for x in transfers), cap_bytes_inclusive=25_000_000,
                  planned_window_bytes=sum(x["nbytes"] for x in intervals),
                  mixed_segments_saved=0, raw_windows_saved=0, score_authorized=False,
                  output_sha256_lf={name: digest(raw) for name, raw in tables.items()})
    tables["scan_lock.json"] = (json.dumps(status, indent=2) + "\n").encode("ascii")
    return tables


def publish_admission(create=False):
    tables = report(*run(25_000_001, 3, 1.5, fetch=False))
    for name, raw in tables.items():
        path = HERE / name
        if create:
            with path.open("xb") as f:
                f.write(raw)
        else:
            need(path.read_bytes().replace(b"\r\n", b"\n") == raw, "changed " + name)
        print(name, digest(raw))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true")
    publish_admission(parser.parse_args().create)
