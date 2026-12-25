"""E014 stage 3. No implicit fetch. Only exact precommitted single ranges, no opaque cache."""
import argparse
from collections import defaultdict
import json
import time

from custody import FRAME, Match, need, project, seal_plan
from nomination import HERE, LOCAL, ORBITS, digest, table
from pds import check_range
from proof import csv_bytes, publish

LOCK = "348e2f2d166c506255251ce684fd5273019363f860b559424bd6383843663dd1"
DIR = LOCAL / "scan"
LOG = DIR / "receipts.jsonl"


def encode(matches):
    return csv_bytes([dict(window=m.point.site, clock_key="/".join(map(str, m.point.key)),
                           record=m.record, flag_u32=m.flag_u32, off_u16=m.off_u16) for m in matches])


def decode(raw, windows):
    matches = []
    ps = {p.key: p for w in windows for p in w.points}
    for r in table(raw):
        key = tuple(map(int, r["clock_key"].split("/")))
        need(key in ps and ps[key].site == r["window"], "unexpected key")
        matches.append(Match(ps[key], int(r["record"]), int(r["flag_u32"]), int(r["off_u16"])))
    need(len(matches) == len(ps) == len({m.point.key for m in matches}) and encode(matches) == raw,
         "partial or noncanonical projection")
    return tuple(matches)


def query(product, span, windows, get):
    """Return only the stream handle. The caller must close it after project()."""
    need(product.orbit == span.orbit and product.name == span.product
         and {w.orbit for w in windows} == {span.orbit}, "wrong pass")
    first, last = span.byte_range
    headers = {"Accept-Encoding": "identity", "Range": f"bytes={first}-{last}",
               "User-Agent": "LunarMetadataVerification/1.0"}
    return get(product.url("dat"), headers=headers, timeout=(12, 90), stream=True, allow_redirects=False)


def read_projection(response, span, windows):
    check_range(response.status_code, response.headers, span)
    return project(response.raw, span, windows)


def path_for(orbit):
    path = DIR / f"{orbit}.csv"
    need(orbit in ORBITS and path.resolve() == path, "projection path")
    return path


def history():
    need(LOG.resolve() == LOG, "receipt path")
    return [json.loads(x) for x in LOG.read_text("ascii").splitlines()] if LOG.is_file() else []


def check_history(log, products, scans, cap, attempts, delay):
    successes = {}
    counts = defaultdict(int)
    charged = 0
    for i, x in enumerate(log):
        o = x["orbit"]
        need(len(successes) < len(ORBITS) and o in scans and o == ORBITS[len(successes)]
             and o not in successes, "unlisted or repeated scan")
        span = scans[o]
        need(x["url"] == products[o].url("dat") and tuple(x["range"]) == span.byte_range
             and x["charge"] == span.count * FRAME and x["start"] <= x["end"], "scan limits")
        need(not i or x["start"]-log[i-1]["end"] >= delay, "scan pacing")
        counts[o] += 1
        charged += x["charge"]
        need(counts[o] <= attempts and charged < cap, "scan budget exhausted")
        if "projected_sha256" in x:
            need(x["status"] == 206 and "failure" not in x, "invalid receipt")
            successes[o] = x
        else:
            need(x.get("failure") and x.get("retryable"), "previous eligibility failure")
    return successes, counts, charged


def retrieve(o, product, span, windows, get):
    """One attempt only. Account the full scheduled response even on failure."""
    record = dict(orbit=o, url=product.url("dat"), range=span.byte_range, start=time.time(),
                  status=0, charge=span.count * FRAME)
    try:
        with query(product, span, windows, get) as r:
            record["status"] = r.status_code
            matches = read_projection(r, span, windows)
            record["etag"] = r.headers.get("ETag", "")
            record["modified"] = r.headers.get("Last-Modified", "")
        data = encode(matches)
        with path_for(o).open("xb") as f:
            f.write(data)
        record["projected_sha256"] = digest(data)
        print("accepted", o, len(matches), flush=True)
        return matches
    except Exception as err:
        record["failure"] = type(err).__name__
        record["retryable"] = (record["status"] in (408, 429, 500, 502, 503, 504)
                              or type(err).__module__.startswith(("requests.", "urllib3.")))
        raise
    finally:
        record["end"] = time.time()
        with LOG.open("a", encoding="ascii") as f:
            f.write(json.dumps(record) + "\n")


def run(cap, attempts, delay, fetch=False):
    need(type(cap) is int and 6429440 < cap <= 25_000_001 and type(attempts) is int
         and 1 <= attempts <= 3 and delay >= 1.5,
         "explicit limits")
    need(digest((HERE/"metadata_lock.json").read_bytes().replace(b"\r\n", b"\n")) == LOCK,
         "changed scan contract")
    windows, products, scans = publish()
    need(tuple(scans) == ORBITS and sum(s.count * FRAME for s in scans.values()) == 6429440, "pass set")
    all_matches = []
    for o in ORBITS:
        group = tuple(w for w in windows if w.orbit == o)
        log = history()
        done, counts, spent = check_history(log, products, scans, cap, attempts, delay)
        target = path_for(o)
        if o in done:
            raw = target.read_bytes()
            need(digest(raw) == done[o]["projected_sha256"], "changed projection")
            found = decode(raw, group)
        else:
            need(fetch and not target.exists() and counts[o] < attempts
                 and spent + scans[o].count * FRAME < cap, "no unapproved, repeated or over-budget scan")
            import requests
            DIR.mkdir(parents=True, exist_ok=True)
            if log:
                time.sleep(max(0, log[-1]["end"] + delay + .05 - time.time()))
            found = retrieve(o, products[o], scans[o], group, requests.get)
        seal_plan(group, {o: scans[o]}, found)
        all_matches.extend(found)
    plan = seal_plan(windows, scans, all_matches)
    done, _, spent = check_history(history(), products, scans, cap, attempts, delay)
    need(tuple(done) == ORBITS and len(plan) == 436 and len(all_matches) == 3148
         and sum(s.count for s in plan.values()) == 1015, "incomplete batch")
    print(len(done), len(plan), len(all_matches), "charged", spent)
    return windows, products, plan, tuple(all_matches), done


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--cap", required=True, type=int)
    a.add_argument("--attempts", required=True, type=int)
    a.add_argument("--delay", required=True, type=float)
    a.add_argument("--approved-scan", action="store_true")
    args = a.parse_args()
    run(args.cap, args.attempts, args.delay, args.approved_scan)
