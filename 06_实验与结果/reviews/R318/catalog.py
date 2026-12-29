"""R318. Optional read-only audit of NASA catalog records. No image or label files."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import time

HERE = Path(__file__).resolve().parent
LID = "urn:nasa:pds:clps_to_19d_scalpss"
API = "https://pds.mcp.nasa.gov/api/search/1/products/"
VIEW = "https://pds.nasa.gov/ds-view/pds/view"
TOP = ("", ":document", ":data_raw")
DOCS = ":document/members"


def lookup():
    # Fixed catalog allowlist. No raw member enumerations, no links followed.
    import requests
    from bs4 import BeautifulSoup

    def get(path, params=None):
        for attempt in range(2):
            time.sleep(1.0)
            try:
                with requests.get(path, params=params, timeout=(8, 18), stream=True,
                                  allow_redirects=False) as resp:
                    if resp.status_code != 200:
                        raise RuntimeError(f"catalog HTTP {resp.status_code}")
                    raw = bytearray()
                    for part in resp.iter_content(16384):
                        raw.extend(part)
                        if len(raw) > 1_000_000:
                            raise ValueError("unexpected catalog size")
                return bytes(raw)
            except requests.RequestException:
                if attempt:
                    raise
        raise RuntimeError("catalog unavailable")

    data = {}
    for tail in TOP:
        lid = LID+tail
        rec = json.loads(get(API+lid))
        if rec["type"] != ("Product_Collection" if tail else "Product_Bundle"):
            raise ValueError("unexpected record type")
        count = rec["properties"].get("pds:Inventory.pds:records", [None])[0]
        page = VIEW+("Collection" if tail else "Bundle")+".jsp"
        html = get(page, {"identifier": lid, "version": "1.1"})
        txt = " ".join(BeautifulSoup(html, "html.parser").stripped_strings)
        item = re.search(r"IDENTIFIER\s+(\S+)", txt)
        stop = re.search(r"STOP DATE TIME\s+(\S+)", txt)
        if not item or not stop:
            raise ValueError("ds-view layout changed")
        data[lid] = dict(api=rec["id"], api_stop=rec["stop_date_time"],
                         api_inventory=int(count) if count else None,
                         ds_view=item[1], ds_view_stop=stop[1])
    docs = json.loads(get(API+LID+DOCS))["data"]
    if not all(r["id"].startswith(LID+":document:") for r in docs):
        raise ValueError("unexpected membership")
    data["documents"] = {r["id"].removeprefix(LID+":document:"): r["type"] for r in docs}
    return data


def check(data):
    for key in TOP:
        item = data[LID+key]
        if not all(item[k].startswith(LID+key+"::") for k in ("ds_view", "api")):
            raise ValueError("collection identity")
        delta = datetime.fromisoformat(item["api_stop"])-datetime.fromisoformat(item["ds_view_stop"])
        if delta.total_seconds() != 12*3600:
            raise ValueError("time discrepancy changed")
    docs = data["documents"]
    if (len(docs) != data[LID+":document"]["api_inventory"] or
            docs.get("calibration_memo.txt::1.0") != "Product_Document" or
            docs.get("scalpss_1.1_bgm1_pds_surface_captures.csv::1.0") != "Product_Ancillary"):
        raise ValueError("document collection changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true", help="compare fixed NASA catalog endpoints")
    args = p.parse_args()
    saved = json.loads((HERE/"catalog.json").read_text("utf-8"))
    check(saved)
    if args.live:
        current = lookup()
        if current != saved:
            print(json.dumps(current, indent=2, sort_keys=True))
            raise SystemExit("Catalog differs from the snapshot. Reassess versions and claims.")
        print("Matched NASA bundle, two collection headers and document index.")
    else:
        print("Offline snapshot consistency only. No archive calls.")
