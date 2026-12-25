"""Replay the metadata checks. Produce a precommitment, with no RDR request path."""
import argparse
from datetime import datetime
import csv
from io import StringIO
import json
import re

from custody import HZ, frames, need
from metadata import CAP, NODE_PIN, NODES, entries, metadata, prepare
from nomination import HERE, ORBITS, digest, git_show, table
from pds import DE421, FORMAT, PINS, utc


def csv_bytes(rows):
    buffer = StringIO()
    w = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buffer.getvalue().encode("ascii")


def fields(text):
    return {k: v.strip().strip("\"'").strip() for k, v in
            re.findall(r"(?m)^[ \t]*([\^A-Z0-9_:]+)[ \t]*=[ \t]*([^\r\n]+)", text)}


def schema(raw):
    sections = re.split(r"END_OBJECT\s*=\s*COLUMN", raw.decode("ascii"))
    need(len(sections) == 67, "PDS column count")
    cols = {c["NAME"]: c for c in map(fields, sections[:-1])}
    signed, unsigned = "LSB_INTEGER", "LSB_UNSIGNED_INTEGER"
    allowed = [("MET_SECONDS", 1, 4, signed, None, "-1"),
               ("SUBSECONDS", 5, 4, unsigned, None, None),
               ("OFFNADIR_ANGLE", 241, 2, unsigned, "RADIANS * 20,000", "65535")]
    for i in range(1, 6):
        for axis, offset in [("LONGITUDE", 1), ("LATITUDE", 5)]:
            allowed.append((f"{axis}_{i}", 40*i+offset, 4, signed, "DEGREES * (10**7)", "-2147483648"))
        allowed.append((f"SHOT_FLAG_{i}", 40*i+37, 4, unsigned, None, None))
    for name, pos, size, typ, unit, missing in allowed:
        col = cols[name]
        need(col["DATA_TYPE"] == typ and int(col["BYTES"]) == size and int(col["START_BYTE"]) == pos
             and col.get("UNIT") == unit and col.get("MISSING_CONSTANT") == missing, "FMT " + name)
    return {name: pos for name, pos, *_ in allowed}


def nodes_for_pass(raw):
    months = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
    nodes = {}
    for line in raw.splitlines()[2:]:
        fields = line.split(maxsplit=5)
        if len(fields) < 6 or not fields[0].isdigit():
            continue
        orbit = int(fields[0])
        if orbit not in ORBITS and orbit - 1 not in ORBITS:
            continue
        need(orbit not in nodes, "duplicate node")
        nodes[orbit] = datetime(int(fields[1]), months.index(fields[2].decode().upper()) + 1,
                                int(fields[3]), *map(int, fields[4].split(b":")))
    return nodes


def products_table(windows, products, scans, labels, nodes):
    exact = {row["clock_key"]: row["utc"] for row in table(git_show("spots.csv"))}
    result = []
    asc = nodes_for_pass(nodes)
    for o, fs in frames(windows).items():
        p, scan = products[o], scans[o]
        label = labels[o].decode("ascii")
        a = fields(label)
        t0, t1 = asc[o], asc[o+1]
        m0, m1 = (int(a[f"SPACECRAFT_CLOCK_{k}_COUNT"]) for k in ("START", "STOP"))
        need(abs((p.start-t0).total_seconds()) <= 60 and abs((p.stop-t1).total_seconds()) <= 60,
             "label / node offset")
        points = [q for group in fs.values() for q in group]
        need(all(t0 <= q.utc < t1 and m0 <= q.met <= m1 for q in points), "node or MET")
        need(a["SOFTWARE_VERSION_ID"] == "5.0" and a["PRODUCT_RELEASE_DATE"] == "2014-09-15"
             and p.stop < utc(a["PRODUCT_CREATION_TIME"]) < utc(a["PRODUCT_RELEASE_DATE"]), "dates")
        spice = re.search(r"SPICE_FILE_NAME\s*=\s*\{([^}]+)\}", label)[1]
        names = re.findall(r'"([^"]+)"', spice)
        spk, = [n for n in names if n.startswith("LRO_") and n.endswith(".bsp")]
        ck = [n for n in names if n.endswith(".bc")]
        need("de421.bsp" in names and ck, "SPICE identities")
        lo, hi = points[0], points[-1]
        start, stop = (exact["/".join(map(str, q.key))] for q in (lo, hi))
        need(p.start <= utc(start) <= utc(stop) <= p.stop, "index span")
        begin, end = scan.byte_range
        result.append(dict(orbit=o, product=p.name, label_url=p.url("lbl"), label_bytes=len(labels[o]),
                           label_sha256=digest(labels[o]), version=a["PRODUCT_VERSION_ID"],
                           software=a["SOFTWARE_VERSION_ID"], created_utc=a["PRODUCT_CREATION_TIME"],
                           released=a["PRODUCT_RELEASE_DATE"], spk=spk, ck="|".join(ck),
                           node_utc=t0.isoformat(), next_node_utc=t1.isoformat(),
                           product_start=a["START_TIME"], product_stop=a["STOP_TIME"],
                           met_start=m0, met_stop=m1, product_records=scan.rows, file_bytes=scan.rows*256,
                           first_utc=start, last_utc=stop, crosses_midnight=int(lo.utc.date()!=hi.utc.date()),
                           first_met=lo.met, first_tick=lo.tick, last_met=hi.met, last_tick=hi.tick,
                           ticks=hi.clock-lo.clock, windows=len({q.site for q in points}),
                           frames=len(fs), spots=len(points), scan_first_record=scan.first,
                           scan_last_record=scan.last, scan_records=scan.count,
                           byte_start=begin, byte_end=end, scan_bytes=end-begin+1))
    need([r["orbit"] for r in result if r["crosses_midnight"]] == [3475], "midnight straddles")
    return result


def transfer(rows):
    expected = {**PINS, NODES: NODE_PIN}
    expected.update({x["label_url"]: (x["label_bytes"], x["label_sha256"]) for x in rows})
    log = entries()
    accepted, attempts = set(), []
    for i, x in enumerate(log):
        url = x["url"]
        need(url in expected and url not in accepted and 0 < x["charge"] and x["start"] <= x["end"],
             "unlisted or repeated request")
        gap = int((x["start"] - log[i-1]["end"]) * 1000) if i else None
        need(gap is None or gap >= 1500, "metadata pacing")
        if "sha256" in x:
            need(x["status"] == 200 and (x["charge"], x["sha256"]) == expected[url], "receipt mismatch")
            accepted.add(url)
        else:
            need(x.get("failure") and x["charge"] >= expected[url][0], "unaccounted failure")
        attempts.append(dict(attempt=i+1, url=url, status=x["status"], charge=x["charge"],
                             min_gap_ms=gap, sha256=x.get("sha256", ""), failure=x.get("failure", "")))
    charge = sum(x["charge"] for x in log)
    need(accepted == expected.keys() and charge < CAP, "metadata budget or coverage")
    return attempts, dict(requests=len(attempts), success=len(accepted), failures=len(log)-len(accepted),
                          body_charge_bytes=charge, exclusive_cap_bytes=CAP,
                          min_gap_ms=min(x["min_gap_ms"] for x in attempts[1:]))


def publish(create=False):
    windows, lock, products, scans, labels, nodes = prepare()
    positions = schema(metadata(FORMAT))
    rows = products_table(windows, products, scans, labels, nodes)
    attempts, summary = transfer(rows)
    tables = {"scans.csv": csv_bytes(rows), "metadata_requests.csv": csv_bytes(attempts)}
    lock.update(stage="metadata", protocol_commit="11df6de2f52d9bcb003efc7232db15ca53c31cd3",
                metadata=summary, frame=DE421, record_bytes=256, ticks_per_second=HZ,
                allowed_format_starts_1based=positions, ordered_check="integer MET + tick + orbit + slot",
                scans=len(rows), scan_records=sum(x["scan_records"] for x in rows),
                scan_bytes=sum(x["scan_bytes"] for x in rows), planned_archive_bytes=lock["frames"]*256,
                raw_records_read=0, score_authorized=False, scan_authorized_here=False,
                output_sha256_lf={name: digest(data) for name, data in tables.items()})
    tables["metadata_lock.json"] = (json.dumps(lock, ensure_ascii=False, indent=2) + "\n").encode("utf8")
    for name, raw in tables.items():
        path = HERE / name
        if create:
            with path.open("xb") as f:
                f.write(raw)
        else:
            need(path.read_bytes().replace(b"\r\n", b"\n") == raw, name)
    print(summary)
    print("plans", lock["scans"], "bytes", lock["scan_bytes"], "metadata_lock",
          digest(tables["metadata_lock.json"]))
    return windows, products, scans


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true")
    publish(parser.parse_args().create)
