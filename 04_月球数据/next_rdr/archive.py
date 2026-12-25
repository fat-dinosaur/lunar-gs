"""Stage 4. Single-window custody. Read opaque bodies for size and SHA-256 only."""
import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import re
import subprocess
import time

from custody import Span, need
from pds import BASE, check_range

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "local/next_rdr/opaque"
LOG = CACHE / "journal.jsonl"
FROZEN = "2f9ea3da5825178465046426166da739892e07ef"
WINDOWS = "cedee3cca488445cfcc461e00e145ab2e3d04a2a8a2e8fa5eb38faf23fe45c06"
INPUTS = {"windows.csv": WINDOWS,
          "scans.csv": "bc266307e51e23f998767014d32c0fc8113e70e5ec7f38eff2209eb61d8f6c1f",
          "scan_requests.csv": "ce3cee1669ce18dd2b68522db79bc00016fff3254df669b38dd3159aeb8bd681"}
CAP = 5_000_000
GAP = 1.55
ATTEMPTS = 3


def digest(raw):
    return sha256(raw).hexdigest()


def csv_bytes(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("ascii")


def source(name):
    data = subprocess.check_output(["git", "show", FROZEN+":04_月球数据/next_rdr/"+name], cwd=ROOT)
    need(digest(data) == INPUTS[name] and (HERE/name).read_bytes().replace(b"\r\n", b"\n") == data,
         "frozen input " + name)
    return list(csv.DictReader(StringIO(data.decode("ascii"))))


@dataclass(frozen=True)
class Job:
    window: str
    span: Span
    url: str
    etag: str
    modified: str

    def __post_init__(self):
        need(re.fullmatch(f"{self.span.orbit}-[0-9]+-{self.span.count}", self.window)
             and 1 <= self.span.count <= 3 and self.etag.startswith('"') and self.modified,
             "unlisted window")
        need(re.fullmatch(re.escape(BASE)+r"data/lola_rdr/lro_[a-z0-9_]+/lolardr_[0-9]{9}\.dat", self.url)
             and self.url.endswith("/"+self.span.product.lower()+".dat"), "archive URL")

    @property
    def filename(self):
        return self.window + ".bin"

    @property
    def size(self):
        return self.span.count * 256

    def manifest(self):
        a, b = self.span.byte_range
        return dict(window=self.window, file=self.filename, orbit=self.span.orbit,
                    product=self.span.product, first_record=self.span.first, last_record=self.span.last,
                    byte_start=a, byte_end=b, nbytes=self.size, file_bytes=self.span.rows*256,
                    url=self.url, etag=self.etag, last_modified=self.modified)


def registry(create=False):
    receipts = {r["orbit"]: r for r in source("scan_requests.csv")}
    scans = {r["orbit"]: r for r in source("scans.csv")}
    jobs, occupied = [], set()
    for w in source("windows.csv"):
        o = w["orbit"]
        p, r = scans[o], receipts[o]
        span = Span(int(o), p["product"], int(p["product_records"]),
                    int(w["first_record"]), int(w["last_record"]))
        job = Job(w["window"], span, r["url"], r["etag"], r["last_modified"])
        need(job.url == p["label_url"][:-4] + ".dat" and w["product"] == p["product"]
             and span.byte_range == (int(w["byte_start"]), int(w["byte_end"]))
             and job.size == int(w["nbytes"]) and int(w["frames"]) == span.count
             and int(p["scan_first_record"]) <= span.first <= span.last <= int(p["scan_last_record"]),
             "changed span")
        for i in range(span.first, span.last+1):
            need((o, i) not in occupied, "repeated record")
            occupied.add((o, i))
        jobs.append(job)
    need(len(scans) == len(receipts) == 16 and len(occupied) == 1015
         and len(jobs) == len({j.filename for j in jobs}) == 436 and sum(j.size for j in jobs) == 259840,
         "wrong job set")
    raw = csv_bytes([job.manifest() for job in jobs])
    path = HERE / "archive_plan.csv"
    if create:
        with path.open("xb") as f:
            f.write(raw)
    else:
        need(path.read_bytes().replace(b"\r\n", b"\n") == raw, "wrong custody plan")
    print("sealed plan", len(jobs), digest(raw), flush=True)
    return jobs


def opaque(http, job, result):
    """No body access until exact identity, size and version pass."""
    a, b = job.span.byte_range
    headers = {"Range": f"bytes={a}-{b}", "Accept-Encoding": "identity", "If-Match": job.etag,
               "User-Agent": "LunarRecordCustody/1.0"}
    with http.get(job.url, headers=headers, stream=True, timeout=(12, 60), allow_redirects=False) as r:
        result["status"] = r.status_code
        check_range(r.status_code, r.headers, job.span)
        need(r.headers.get("ETag") == job.etag and r.headers.get("Last-Modified") == job.modified,
             "changed product version")
        raw = r.raw.read(job.size + 1, decode_content=False)
        need(type(raw) is bytes and len(raw) == job.size, "truncated or extra bytes")
        return raw


def local_file(name):
    path = CACHE / name
    need(path.parent == CACHE and path.resolve() == path and not path.is_symlink(), "custody location")
    return path


def verify(job, expected_sha256):
    """Unified verification interface. Return a digest, never scientific values."""
    path = local_file(job.filename)
    need(path.is_file() and path.stat().st_size == job.size, "wrong archive size")
    token = digest(path.read_bytes())
    need(token == expected_sha256, "archive SHA mismatch")
    return token


def log_event(event):
    with local_file(LOG.name).open("a", encoding="ascii") as f:
        f.write(json.dumps(event) + "\n")
        f.flush()
        os.fsync(f.fileno())


def replay(jobs, events, pending_ok=False):
    """Validate the ordered request/response journal, including charged failures."""
    accepted, tries, charged, previous = [], 0, 0, None
    pending = None
    for i, event in enumerate(events):
        need(len(accepted) < len(jobs), "extra request")
        job = jobs[len(accepted)]
        need(event["window"] == job.window and event["attempt"] == i//2+1, "journal order")
        if i % 2 == 0:
            need(event["phase"] == "begin" and event["charge"] == job.size+1
                 and (previous is None or event["start"]-previous >= 1.5), "request gap or charge")
            tries += 1
            charged += event["charge"]
            need(tries <= ATTEMPTS and charged <= CAP, "request budget")
            pending = event
        else:
            need(event["phase"] == "end" and event["end"] >= pending["start"], "response journal")
            if "sha256" in event:
                need(event["status"] == 206 and re.fullmatch("[0-9a-f]{64}", event["sha256"])
                     and "failure" not in event, "success receipt")
                charged -= 1
                accepted.append(event)
                tries = 0
            else:
                need(event.get("failure") and event.get("retryable"), "non-retryable response")
            pending, previous = None, event["end"]
    need(pending is None or pending_ok, "unpaired request")
    return accepted, tries, charged, previous, pending


def read_events():
    path = local_file(LOG.name)
    return [json.loads(x) for x in path.read_text("ascii").splitlines()] if path.exists() else []


def recover(jobs, fetch):
    events = read_events()
    accepted, _, _, _, pending = replay(jobs, events, pending_ok=True)
    if pending:
        need(fetch, "incomplete prior request")
        end = dict(phase="end", attempt=pending["attempt"], window=pending["window"], status=0,
                   failure="Interrupted", retryable=True, end=time.time())
        log_event(end)
        events.append(end)
    for job, entry in zip(jobs, accepted):
        restore(job, entry["sha256"], fetch)
    return events


def restore(job, token, allow_move):
    final = local_file(job.filename)
    partial = local_file(job.filename+".part")
    if allow_move and partial.is_file() and not final.exists():
        need(partial.stat().st_size == job.size and digest(partial.read_bytes()) == token, "partial integrity")
        partial.rename(final)
    verify(job, token)


def obtain(http, job, index):
    final = local_file(job.filename)
    partial = local_file(job.filename+".part")
    need(not final.exists() and not partial.exists(), "custody collision")
    begin = dict(phase="begin", attempt=index, window=job.window, charge=job.size+1, start=time.time())
    end = dict(phase="end", attempt=index, window=job.window, status=0)
    log_event(begin)
    try:
        raw = opaque(http, job, end)
        token = digest(raw)
        with partial.open("xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        end["sha256"] = token
    except KeyboardInterrupt:
        end.update(failure="Interrupted", retryable=True)
        raise
    except Exception as err:
        end["failure"] = type(err).__name__
        end["retryable"] = (end["status"] in (408, 429, 500, 502, 503, 504) or
                            type(err).__module__.startswith(("requests.", "urllib3.")) or
                            str(err) == "truncated or extra bytes")
        if not end["retryable"]:
            raise
    finally:
        end["end"] = time.time()
        log_event(end)
    if "sha256" in end:
        restore(job, end["sha256"], True)
    return begin, end


def acquire():
    import requests
    jobs = registry()
    CACHE.mkdir(parents=True, exist_ok=True)
    need(CACHE.resolve() == CACHE, "unexpected cache")
    events = recover(jobs, True)
    with requests.Session() as session:
        while True:
            accepted, tries, charged, previous, _ = replay(jobs, events)
            if len(accepted) == len(jobs):
                print("complete", len(accepted), "charged", charged, flush=True)
                return
            job = jobs[len(accepted)]
            need(tries < ATTEMPTS and charged+job.size+1 <= CAP, "retry or body budget exhausted")
            if previous is not None:
                time.sleep(max(0, previous+GAP-time.time()))
            begin, end = obtain(session, job, len(events)//2+1)
            events.extend((begin, end))
            if "failure" in end or len(accepted) % 10 == 0:
                print("attempt", end["attempt"], job.window, end["status"],
                      end.get("failure", "ok"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--register", action="store_true")
    mode.add_argument("--approved-archive", action="store_true")
    args = parser.parse_args()
    if args.approved_archive:
        acquire()
    else:
        registry(args.register)
