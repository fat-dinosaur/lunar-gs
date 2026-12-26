"""E020 offline reconstruction of this two-product run from the private byte ledger."""
from collections import Counter
from datetime import datetime
import json
import sys

from sealed import HERE, PIDS, HEADER, MAXXML, cache, check, encode, manifest, open_verified, sha


def summarize(raw, products, eligibility, products_sha):
    events = [json.loads(line) for line in raw.splitlines()]
    check(events[0]["event"] == "start" and events[-1]["event"] == "complete", "run incomplete")
    intervals, stops, failures, starts = [], [], [], []
    serial = charged = written = 0
    pending = previous_end = last = None
    xml, headers, body = Counter(), Counter(), Counter()
    labels, verified = [], []
    for event in events:
        kind = event["event"]
        time = datetime.fromisoformat(event["utc"])
        check(time.utcoffset().total_seconds() == 0 and (last is None or time >= last), "timestamp")
        last = time
        if kind == "reserve":
            check(pending is None, "missing outcome")
            if previous_end is not None:
                wait = (time-previous_end).total_seconds()
                check(wait >= 1.5, "request spacing")
                intervals.append(wait)
            serial += 1
            wanted = event["wanted"]
            check(0 < wanted <= 32*1024**2 and event["charge"] == wanted+65536, "reservation")
            charged += event["charge"]
            check(charged == event["total"] <= 1_500_000_000, "budget")
            pending = event
        elif kind in ("received", "failure"):
            check(pending is not None, "orphan request outcome")
            pid, ext, start, n = (pending[k] for k in ("pid", "ext", "start", "wanted"))
            item = products[pid]
            count = event["written"]
            check(0 <= count <= n, "stream length")
            written += count
            previous_end, pending = time, None
            ok = kind == "received"
            if not ok:
                failures.append(event)
            if ext == ".xml":
                check(pid == PIDS[len(xml)] and not headers, "XML order")
                check(start is None and n == MAXXML and not xml[pid], "XML retry or range")
                if ok:
                    check(count == item["label_bytes"] and event["status"] == 200, "XML transfer")
                    xml[pid] += count
            else:
                check(ext == ".IMG" and xml[pid] and start >= 0, "unexpected request")
                if ok:
                    check(event["status"] == 206 and count == n, "partial response")
                check(list(xml) == list(PIDS), "missing pair of XML labels")
                if start < HEADER:
                    check(pid == PIDS[len(labels)], "header order")
                    check((start, n) in ((0, 2048), (2048, 3016)) and headers[pid] == start, "prefix order")
                    if ok:
                        headers[pid] += count
                else:
                    check(labels == list(PIDS) and pid == PIDS[len(verified)], "order")
                    check(start == HEADER+body[pid] and start+n <= item["bytes"], "byte continuity")
                    body[pid] += count
        elif kind == "start":
            check(pending is None, "open request")
            starts.append(event["eligibility"])
        elif kind == "halt":
            stops.append(event)
        elif kind == "labels_verified":
            pid = event["pid"]
            check(event["size"] == products[pid]["bytes"] and headers[pid] == HEADER and event["xml"] == products[pid]["label_sha256"]
                  and event["header"] == products[pid]["header_sha256"], "label receipt")
            if pid not in labels:
                check(pid == PIDS[len(labels)], "label order")
                labels.append(pid)
        elif kind == "verified":
            pid = event["pid"]
            check(headers[pid]+body[pid] == products[pid]["bytes"] == event["size"]
                  and products[pid]["image_sha256"] == event["sha256"], "archive receipt")
            if pid not in verified:
                verified.append(pid)
        else:
            check(kind == "complete" and event == events[-1] and event["total"] == charged
                  and event["products"] == products_sha, "unknown event or manifest")
        check(event["request"] == serial, "sequence")
    check(starts[-1] == eligibility and pending is None and verified == list(PIDS), "final state")
    return dict(study="E020", ledger_sha256=sha(raw), products_sha256=products_sha,
                first_utc=events[0]["utc"], last_utc=events[-1]["utc"], requests=serial,
                min_seconds_after_previous_result=min(intervals), starts_by_gate_sha256=starts,
                request_failures=failures, process_halts=stops, xml_bytes=sum(xml.values()),
                attached_label_bytes_included_in_img=sum(headers.values()), img_bytes=sum(headers.values())+sum(body.values()),
                written_response_bytes=written, reserved_bytes=charged, budget_bytes=1_500_000_000,
                verification_scope="archive_bytes_and_labels_only")


def receipt():
    for pid in PIDS:
        with open_verified(pid) as stream:
            check(stream.tell() == 0 and stream.readable() and not stream.writable(), "read-only interface")
    return encode(summarize(cache("transfer.jsonl").read_bytes(), manifest(),
                            sha((HERE/"eligibility.json").read_bytes()), sha((HERE/"products.json").read_bytes())))


if __name__ == "__main__":
    result = receipt()
    record = HERE/"transfer.json"
    if sys.argv[1:] == ["--record"]:
        with record.open("xb") as f:
            f.write(result)
    else:
        check(not sys.argv[1:] and record.read_bytes() == result, "receipt changed")
    print(result.decode(), end="")
