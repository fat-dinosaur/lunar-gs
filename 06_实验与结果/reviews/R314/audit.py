"""离线核验 R314。默认只读。--emit 仅写本目录四份轻量派生表。"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from sensitivity import K, geometry, require, self_test
from windows import aggregate


def eq(actual, saved, path):
    if isinstance(saved, dict):
        require(type(actual) is dict and actual.keys() == saved.keys(), path)
        for key in saved:
            eq(actual[key], saved[key], f"{path}/{key}")
    elif isinstance(saved, list):
        require(type(actual) is list and len(actual) == len(saved), path)
        for i, (x, y) in enumerate(zip(actual, saved, strict=True)):
            eq(x, y, f"{path}/{i}")
    elif isinstance(saved, float):
        require(isinstance(actual, float) and
                math.isclose(actual, saved, rel_tol=2.e-10, abs_tol=2.e-12), path)
    else:
        require(type(actual) is type(saved) and actual == saved, path)


def build():
    hashes = {}

    def read(name):
        data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        hashes[name] = hashlib.sha256(data).hexdigest()
        return data.decode("utf-8-sig")

    receipt = json.loads(read("06_实验与结果/replication/E032/receipt.json"))
    require(set(receipt) == {"M188670665RC", "M188684964RC"}, "not the registered pair")
    for part in receipt.values():
        require(part["partition_rows"] == [512, 701] and
                "full-file digest not computed" in part["scope"], "wrong scope")
    vec = json.loads(read("04_月球数据/ratio_geometry/vectors.json"))
    other = json.loads(read("04_月球数据/pointing_evidence/geometry.json"))
    rows, summary = geometry(vec, other)
    # 保留原始二进制浮点计算，不以另存的十进制简表计算聚合。
    files = {}
    for n in (32, 33, 34, 36, 38, 39, 40):
        name = "windows" if n == 40 else "trials"
        files[n] = list(csv.DictReader(io.StringIO(
            read(f"06_实验与结果/records/E0{n}/{name}.csv"))))
    return rows, {"geometry.json": summary, "history.json": aggregate(files), "inputs.json": hashes}


def save(rows, tables):
    with (HERE/"centers.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: format(v, ".14g") if k != "k" else v for k, v in r.items()})
    for name, tab in tables.items():
        data = json.dumps(tab, ensure_ascii=False, sort_keys=True, allow_nan=False,
                          indent=2, default=float)
        (HERE/name).write_text(data+"\n", encoding="utf-8", newline="\n")


def verify(rows, tables):
    for name, tab in tables.items():
        eq(tab, json.loads((HERE/name).read_text(encoding="utf-8")), name)
    raw = list(csv.DictReader((HERE/"centers.csv").read_text(encoding="utf-8").splitlines()))
    require(tuple(int(r["k"]) for r in raw) == K, "saved keys")
    for x, y in zip(rows, raw, strict=True):
        eq(x, {k: float(v) if k != "k" else int(v) for k, v in y.items()}, f"k={y['k']}")


def smoke(rows, tables):
    broken = list(rows)
    broken[7] = dict(rows[7], du=-rows[7]["du"])
    try:
        verify(broken, tables)
    except ValueError as exc:
        require(str(exc) == "k=0/du", "unexpected sign-test failure")
    else:
        raise ValueError("flipped column sign accepted")
    try:
        verify(rows[:-1], tables)
    except ValueError:
        pass
    else:
        raise ValueError("missing endpoint accepted")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--emit", action="store_true", help="重新生成本目录四份表")
    args = cli.parse_args()
    self_test()
    live, outputs = build()
    if args.emit:
        save(live, outputs)
    verify(live, outputs)
    smoke(live, outputs)
    shared = outputs["geometry.json"]["shared"]
    print("R314 OK: 15 centers, 10 public inputs, 7 archival tables, no image access")
    print("Common-shift maximum residual (px, 1 m linear test)",
          {k: round(s["radius_px"], 10) for k, s in shared.items()})
