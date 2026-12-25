"""Stage 2. Serial text-only PDS retrieval. Never requests a DAT product or any Range."""
import argparse
import json
import time

from nomination import LOCAL, ORBITS, contract, digest
from pds import INDEX, FORMAT, PINS, label, locate, need, pin, scan_plan

NODES = "https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/extras/orbnum/lro_v68.nrb"
NODE_PIN = (10386070, "50effd76e26e8d070484bdc60ccfde85304cd078aeb868972f376047d33bf1f9")
META = LOCAL / "metadata"
LOG = META / "receipts.jsonl"
CAP = 180_000_000
GAP = 1.55


def entries():
    need(LOG.resolve() == LOG, "log location")
    return [json.loads(s) for s in LOG.read_text("utf8").splitlines()] if LOG.is_file() else []


def validate(url, body, product):
    if url in PINS:
        pin(url, body)
    elif url == NODES:
        need((len(body), digest(body)) == NODE_PIN, "node snapshot")
    else:
        need(product and product.orbit in ORBITS and url == product.url("lbl"), "label URL")
        label(body, product)


def metadata(url, product=None, fetch=False):
    need(url in (INDEX, FORMAT, NODES) or
         (product and product.orbit in ORBITS and url == product.url("lbl")), "metadata URL")
    path = META / url.rsplit("/", 1)[-1]
    need(path.resolve() == path and path.parent == META, "private path")
    log = entries()
    completed = [s for s in log if s["url"] == url and "sha256" in s]
    if completed or path.exists():
        raw = path.read_bytes()
        need(len(completed) == 1 and completed[0]["sha256"] == digest(raw), "detached receipt")
        validate(url, raw, product)
        return raw
    need(fetch, "uncached metadata")
    import requests
    META.mkdir(parents=True, exist_ok=True)
    limit = {**PINS, NODES: NODE_PIN}.get(url, (64000, None))[0]
    charge = limit + 1
    need(sum(s["charge"] for s in log) + charge < CAP, "text budget")
    if log:
        time.sleep(max(0, log[-1]["end"] + GAP - time.time()))
    record = dict(url=url, start=time.time(), charge=charge, status=0)
    try:
        headers = {"Accept-Encoding": "identity", "User-Agent": "LunarMetadataVerification/1.0"}
        with requests.get(url, headers=headers, timeout=(12, 90), stream=True, allow_redirects=False) as r:
            record["status"] = r.status_code
            need(r.status_code == 200 and r.headers.get("Content-Encoding", "identity") == "identity",
                 "expected unencoded 200 metadata")
            n = int(r.headers.get("Content-Length", 0))
            need(0 <= n <= limit, "oversize metadata")
            body = r.raw.read(limit + 1, decode_content=False)
            need(0 < len(body) <= limit and (not n or len(body) == n), "bad metadata length")
            validate(url, body, product)
            with path.open("xb") as f:
                f.write(body)
            record.update(sha256=digest(body), charge=len(body))
            print(path.name, len(body), flush=True)
            return body
    except Exception as error:
        record["failure"] = type(error).__name__
        raise
    finally:
        record["end"] = time.time()
        with LOG.open("a", encoding="ascii") as f:
            f.write(json.dumps(record) + "\n")


def prepare(fetch=False):
    windows, lock = contract()
    products = locate(metadata(INDEX, fetch=fetch), windows)
    fmt = metadata(FORMAT, fetch=fetch)
    nodes = metadata(NODES, fetch=fetch)
    labels = {o: metadata(p.url("lbl"), p, fetch) for o, p in products.items()}
    scans = scan_plan(windows, products, fmt, labels)
    return windows, lock, products, scans, labels, nodes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-only", action="store_true")
    _, _, _, plans, _, _ = prepare(fetch=parser.parse_args().metadata_only)
    print("passes", len(plans), "planned records", sum(s.count for s in plans.values()))
