"""E020 public-only consistency check. Never opens the archive or the private ledger."""
from datetime import datetime
import json
import sys

from sealed import HERE, PIDS, DAYS, HEADER, ORBITS, TIMING, archive, check, encode, exposure_matches, pair, sha


def identity(products, audit, receipt):
    pair(products, complete=True)
    check(receipt["study"] == audit["study"] == "E020" and
          receipt["products_sha256"] == sha(encode(products)) and
          receipt["starts_by_gate_sha256"][-1] == sha(encode(audit)), "receipt link")
    check(sum(i["bytes"] for i in products) == receipt["img_bytes"] and
          sum(i["label_bytes"] for i in products) == receipt["xml_bytes"] and
          receipt["attached_label_bytes_included_in_img"] == 2*HEADER and
          receipt["reserved_bytes"] <= receipt["budget_bytes"] == 1_500_000_000, "totals")
    observations = []
    for p in products:
        pid, t = p["id"], p["timing"]
        cam = audit["cameras"][pid]
        start, stop, pre = TIMING[pid]
        check(p["url"] == cam["cdr"] == archive(pid, ".IMG") and
              p["label_url"] == archive(pid, ".xml") and
              p["frame"] == cam["frame"] == "RIGHT" and cam["flight"] == "-X" and
              p["version"] == cam["version"] == "v1.9" and
              p["orbit"] == int(cam["orbit"]) == ORBITS[pid] and
              p["bytes"] == HEADER*(1+2*52224) and p["samples"] == p["header_bytes"] == HEADER and
              p["lines"] == 52224, "camera or size")
        lid, vid = p["lidvid"].split("::")
        check(lid == "urn:nasa:pds:lro-l-lroc-3-cdr:lrolrc_1012_data:nac."+pid.lower()
              and vid == "2.0", "detached label version")
        check(pre == t["spacecraft_clock_preroll_count"] == cam["sclk"] and
              exposure_matches(t["line_exposure_duration"], cam["label_ms"], cam["exposure_s"])
              and p["attached_exposure"] == cam["label_ms"]+" <ms>" and
              (t["line_code"], t["line_exposure_code"]) == ("51", "10"), "timing or exposure")
        for key, value in (("start", start), ("stop", stop)):
            utc = datetime.fromisoformat(t[key+"_date_time"])
            check(utc.utcoffset().total_seconds() == 0 and utc.strftime("%Y%j") == DAYS[pid] and
                  utc.replace(tzinfo=None) == datetime.fromisoformat(value) == datetime.fromisoformat(cam[key]),
                  "directory or UTC")
        observations.append(dict(id=pid, orbit=p["orbit"], original_id=p["original_id"],
                                 day=DAYS[pid], pds4_vid=vid, cdr_version=p["version"],
                                 pre_sclk=pre, start_utc=t["start_date_time"], stop_utc=t["stop_date_time"]))
    def interval_ms(first):
        t0 = datetime.fromisoformat(observations[0][first])
        t1 = datetime.fromisoformat(observations[1]["start_utc"])
        delta = t1-t0
        return (delta.days*86400+delta.seconds)*1000+delta.microseconds//1000
    return dict(study="E020", observations=observations, start_spacing_ms=interval_ms("start_utc"),
                idle_between_stop_and_start_ms=interval_ms("stop_utc"), duplicate_keys=[],
                disjoint_fields=["id", "orbit", "original_id", "lidvid", "label_sha256", "header_sha256",
                                 "archive_md5", "image_sha256", "url", "label_url", "utc_day"],
                corresponding_utc_days_distinct=True, products_sha256=receipt["products_sha256"],
                eligibility_sha256=sha(encode(audit)), transfer_sha256=sha(encode(receipt)),
                scope="pair_only_public_manifest_consistency_no_pixel_access")


def main():
    result = encode(identity(*(json.loads((HERE/name).read_bytes()) for name in
                               ("products.json", "eligibility.json", "transfer.json"))))
    dst = HERE/"identity.json"
    if sys.argv[1:] == ["--record"]:
        with dst.open("xb") as out:
            out.write(result)
    else:
        check(not sys.argv[1:] and result == dst.read_bytes(), "public pair changed")
    print(result.decode(), end="")


if __name__ == "__main__":
    main()
