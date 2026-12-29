"""R344 无实拍文件的轻量核验。复核封存、分带合并、配对数及预言判定。"""
from pathlib import Path
import csv
import json
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score344 import HERE, FROZEN, decide
from render344 import LEFT, code_hash, need, reload_pass


def check():
    seal = json.loads((HERE/"seal.json").read_bytes())
    out = json.loads((HERE/"results.json").read_bytes())
    need(code_hash(HERE/"seal.json") == out["seal"] == FROZEN, "封存清单变更")
    need(code_hash(HERE/"PLAN.md") == seal["plan"] and
         code_hash(HERE/"render344.py") == seal["code"] and
         code_hash(HERE/"score344.py") == out["score"] and
         code_hash(HERE/"bands.csv") == out["bands"], "代码、预案或表格变更")
    need(reload_pass(seal["cpu_vs_archived"]) == seal["reload_pass"], "重载判定")
    with (HERE/"bands.csv").open("r", encoding="utf8", newline="") as stream:
        table = list(csv.DictReader(stream))
    index = {}
    for row in table:
        id_ = tuple(row[k] for k in ("method", "support", "band"))
        for k in list(row)[3:]:
            row[k] = (float(row[k]) if row[k] else None) if k.endswith("_mm") else int(row[k])
        index[id_] = row
    need(len(index) == len(table) == 24, "行数")
    for m in LEFT:
        for support in ("positive", "half"):
            joint, upper, lower = (index[m, support, b] for b in ("pooled", "480", "672"))
            for field in ("main", "fine", "x4f", "outside"):
                n, cost = field+"_n", field+"_capped_mm"
                for key in (n, field+"_missing", field+"_fail"):
                    need(joint[key] == upper[key]+lower[key], "分带计数错误")
                avg = (upper[n]*upper[cost]+lower[n]*lower[cost])/joint[n]
                need(abs(joint[cost]-avg) < 1.e-9, "分带均值错误")
    for name, contrast in out["paired"].items():
        method, control = name.split("_vs_")
        new, base = (index[m, "positive", "pooled"] for m in (method, control))
        for metric, values in contrast.items():
            need(sum(values[k] for k in ("better", "tied", "worse")) == new[metric+"_n"], "配对数")
            key = metric+"_capped_mm"
            need(abs(values["delta_mm"]-new[key]+base[key]) < 1.e-9, "配对差额")
    for band, domains in out["proxies"].items():
        for key, proxy in domains.items():
            need(proxy["n"] == index["lambda0", "positive", band][key+"_n"], "代理分母")
            need(proxy["n"] == proxy["common"]+proxy["omitted"] and
                 all(proxy["common"] <= n <= proxy["n"] for n in proxy["individual"].values()),
                 "代理支撑")
            need(all(math.isfinite(v) and abs(v) <= 1. for v in proxy["rho"].values()), "相关范围")
    need(decide(table, out["proxies"], out["paired"], seal) == out["decision"], "预言判定")
    print("R344 轻量核验通过，24 行。未重算逐像素相关或渲染。")


if __name__ == "__main__":
    check()
