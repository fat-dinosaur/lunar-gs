"""Verify public dual-right phantom identities, denominators and qualification from the frozen ledger."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPORT = HERE/"report"
METHODS = ("plane","stereo","prior","gs","inverse","joint")
PIN = "510bd6689cd3d06aea7bb3c9b5b62f0c112c43b9fe6b4eef7ba4c6732a56728f"


def check(ok):
    if not ok:
        raise ValueError("changed E008 artifact")


def load(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def table(key):
    with (REPORT/(key+".csv")).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def summary():
    pins=load(ROOT/"04_月球数据/lunokhod_sim_seal/manifest.json")["cases"]
    stamp=load(REPORT/"summary.json")
    check(PIN==stamp["prediction_sha256"]==digest(HERE/"pack/prediction.json")
          ==(HERE/"prediction.sha256").read_text().strip())
    for k,h in stamp["tables_sha256"].items():
        check(digest(REPORT/k)==h)
    rows=table("locations")
    receipts=load(HERE/"pack/prediction.json")["cases"]
    qualified=[]
    for i,pin,q,c in zip(range(1,6),pins,rows,receipts,strict=True):
        k=str(i)
        check(k==c["key"]==q["key"] and i==pin["order"])
        path=HERE/"pack"/k/"receipt.json"
        r=load(path)
        check(digest(path)==c["receipt_sha256"] and r["signature"]==c["signature"])
        check(pin["image_sha256"]==r["binding"]["image_sha256"]==q["image_sha256"])
        check(pin["truth_sha256"]==q["truth_sha256"] and q["status"]==r["result"]["status"]=="ok")
        peak=r["result"]["chosen"]
        a=abs(peak["height_m"]-float(q["reference_center_m"]))
        b=abs(peak["bias_px"]-float(q["reference_bias_px"]))
        check(a<=40 and b<=4 and q["dangerous"]=="False")
        ok=a<=20 and b<=1 and int(q["n_common"])>=13313 and q["nominal_full"]=="True"
        check(q["qualified"]==str(ok))
        if ok:
            qualified.append(k)
    check(qualified==["1","3","4","5"] and stamp["proceed"] is True
          and stamp["qualified"]==4 and stamp["n"]==5 and stamp["dangerous"]==0)
    methods=table("methods")
    check(len(methods)==60 and len(table("edges"))==192)
    out={}
    for k in METHODS:
        all_rows=[r for r in methods if r["domain"]=="common" and r["method"]==k]
        kept=[r for r in all_rows if r["key"] in qualified]
        check(len(all_rows)==5 and len(kept)==4 and not all_rows[1]["edge_mae_weighted_m"])
        out[k]=[mean(float(r[name]) for r in batch) for batch,name in (
            (all_rows,"mae_m"), (kept,"mae_m"), (kept,"edge_mae_weighted_m"))]
    return out


if __name__=="__main__":
    for m,row in summary().items():
        print(m,*[round(x,6) for x in row])
