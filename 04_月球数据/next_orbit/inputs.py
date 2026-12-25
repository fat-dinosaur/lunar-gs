"""Pin and verify the dedicated E014 cache. Offline by default."""
import argparse
import csv
import io
import json

if __package__:
    from .reference import CACHE, HERE, PIDS, PLAN, check, digest, pinned
    from .gate import locked
else:
    from reference import CACHE, HERE, PIDS, PLAN, check, digest, pinned
    from gate import locked


def table(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue()


def load(solution="grail", bus="v02"):
    check(solution in ("grail", "regular") and bus in ("v01", "v02"), "kernel selection")
    paths = []
    with (HERE/"inputs.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    check(len({r["file"] for r in rows}) == len(rows), "duplicate input file")
    for row in rows:
        if row["solution"] not in ("both", solution, bus):
            continue
        name = row["file"]
        path = CACHE/name
        check(name == path.name and path.parent == CACHE and not path.is_symlink()
              and path.stat().st_size == int(row["bytes"]) and digest(path) == row["sha256"],
              "changed or missing "+name)
        if row["kind"] != "label":
            paths.append(path)
    check(len(paths) == 12 and paths[-1].name == f"lrosc_2013011_2013021_{bus}.bc", "pool contract")
    return paths


def inventory():
    from acquire import BUS, manifest, checksum
    from transfer import CDR, NAIF, charges, xml_geometry, validate_head
    from runtime import parsed
    _, cams = locked()
    check(not (CACHE/"serial.lock").exists(), "active transfer")
    sums = {f: h for h, f in (s.split() for s in (CACHE/"checksum.tab").read_text(encoding="ascii")
                              .splitlines() if s.strip())}
    rows = []
    def add(sol, kind, name, url, known=None):
        path = CACHE/name
        sha = digest(path)
        check(known is None or sha == known, "reference mismatch "+name)
        md5 = ""
        if url.startswith(NAIF):
            md5 = sums[url.removeprefix(NAIF)]
            checksum(path, md5)
        rows.append(dict(solution=sol, kind=kind, file=name, bytes=path.stat().st_size,
                         sha256=sha, archive_md5=md5, url=url))

    for pid, ref in zip(PIDS, cams, strict=True):
        xml_geometry(pid)
        validate_head((CACHE/(pid+".lbl")).read_bytes()[:2048], pid)
        m = parsed(pid)
        xm = parsed(pid, "xml")
        check(m["PRODUCT_ID"] == ref["pid"] and m["START_TIME"] == ref["start"]
              and m["STOP_TIME"] == ref["stop"] and ref["sclk"] == m["LRO:SPACECRAFT_CLOCK_PREROLL_COUNT"]
              and float(m["LINE_EXPOSURE_DURATION"].split()[0]) == float(ref["label_ms"])
              and abs(float(xm["LINE_EXPOSURE_DURATION"].split()[0])*1.e-3-float(ref["exposure_s"])) < 1e-12,
              "inconsistent scene metadata")
        add("both", "label", pid+".xml", CDR+pid+".xml")
        add("both", "label", pid+".lbl", CDR+pid+".IMG")
    for r in manifest():
        add(r["solution"], r["kind"], r["file"], r["url"], r["sha256"])
    for v in ("v02", "v01"):
        name = BUS.format(v)
        if v == "v01" and not (CACHE/name).exists():
            continue
        add(v, "ck", name, NAIF+"data/ck/"+name)

    log = charges()
    calls = [e for e in log if "time" in e]
    replies = [e for e in log if "end" in e]
    check(len(calls) == len(replies) and len(calls) >= 2, "incomplete charge journal")
    delay = min(c["time"]-p["end"] for c, p in zip(calls[1:], replies[:-1]))
    budget = sum(c["charge"] for c in calls)
    check(delay >= PLAN["transfer"]["delay_s"] and budget < PLAN["transfer"]["strict_upper_bytes"],
          "transfer policy")
    summary = dict(calls=len(calls), min_gap_s=delay, charged_bytes=budget,
                   measured_success_bytes=sum(r.get("read", 0) for r in replies),
                   failed_or_refused=sum("read" not in r for r in replies),
                   img_requests=[[c["url"].split("/")[-1], c["start"], c["limit"], r["status"]]
                                 for c, r in zip(calls, replies) if c["url"].endswith(".IMG")])
    return {"inputs.csv": table(rows), "index.csv": table(cams),
            "transfer.json": json.dumps(summary, indent=2)+"\n"}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    if args.freeze:
        for name, text in inventory().items():
            dest = HERE/name
            if not dest.exists():
                dest.write_text(text, encoding="utf8", newline="\n")
            check(dest.read_text(encoding="utf8") == text, "different "+name)
    locked()
    for sol, ver in (("grail", "v02"), ("regular", "v02"), ("grail", "v01")):
        if ver == "v01" and not (CACHE/"lrosc_2013011_2013021_v01.bc").exists():
            continue
        print(sol, ver, "verified", len(load(sol, ver)))
