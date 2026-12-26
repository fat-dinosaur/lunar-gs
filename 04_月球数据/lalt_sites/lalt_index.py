"""Fetch WKT metadata for 168 LALT daily products, never the data tables."""
from fetch import JAXA, ODE, fetch
import json
import time


def get_page(index):
    params = dict(query="product", target="moon", ihid="SLN", iid="LALT", pt="LALTTS",
                  results="mf", output="json", limit=6, offset=index)
    data = fetch(f"lalt{index:03d}.json", ODE, params, cap=6_000_000)
    products = json.loads(data)["ODEResults"]["Products"]["Product"]
    if len(products) != 6 or any("Footprint_GL_geometry" not in p for p in products):
        raise ValueError(f"unexpected product page {index}")


if __name__ == "__main__":
    fetch("root.html", JAXA)
    meta = fetch("iipt.json", ODE, dict(query="iipt", target="moon", output="json"))
    catalog = json.loads(meta)["ODEResults"]["IIPTSets"]["IIPTSet"]
    item, = (item for item in catalog if item["DataSetId"] == "SLN-L-LALT-4-TOPO-LGT-TS-V2.0")
    if int(item["NumberProducts"]) != 168 or item["ValidFootprints"] != "T":
        raise ValueError("review current inventory before screening")
    for index in range(1, 169, 6):
        try:
            get_page(index)
        except Exception as exc:
            print(index, repr(exc), flush=True)
            time.sleep(4)
