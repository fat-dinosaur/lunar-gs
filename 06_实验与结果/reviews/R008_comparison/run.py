"""R008 封存后核对。默认只读验证，不启动预测、训练或正式计分器。"""
import argparse
import json
from pathlib import Path

import compare as c
import rounding
import scales
from audit import encode, serialize
from inputs import SITES, file_sha, np, require, sha

SOURCES = ("run.py","compare.py","scales.py","rounding.py","tests.py","design.md")


def tables(root):
    d, provenance = c.inputs(root)
    require(file_sha(c.OUT.parents[2]/"05_算法代码/src/lunargs/visibility.py") ==
            file_sha(root/"05_算法代码/src/lunargs/visibility.py"), "掩膜实现版本不同")
    provenance["r008_readme"] = file_sha(c.R8/"README.md")
    log = json.loads((c.R8/"checks.json").read_bytes())
    orig = json.loads((root/c.RECORD/"summary.json").read_bytes())
    a, b = c.records(root), c.r8_table(d)
    metrics, direct = c.compare(a,b)
    recomputed, external = c.aggregate(a,d.cfg), c.aggregate(b,d.cfg)
    internal = c.summary_checks(orig,recomputed)
    cross = c.summary_checks(orig,external)
    signed = c.signed(a,b,d.cfg)
    require(not internal["different"] and not cross["different"] and not signed["differences"], "离散差")
    rounded = rounding.readme(root/c.RECORD,c.R8,orig,a,external)
    require(all(v["correct"] for v in rounded), "正文舍入错误")
    result = dict(provenance=provenance, rows=direct, paired=signed, from_trials=internal,
                  from_r008=cross, r008_internal=c.verify_r8(d.cfg,log))
    support, blocks, area, probes = [], [], [], []
    for s in SITES:
        arrays, check = d.read_model(s)
        require(check == log[s]["inputs"], "模型或签名不同")
        probes.extend(c.probe(d,s,arrays,log[s],metrics))
        support.extend(c.boundaries(d,s,arrays,log[s],a))
        if s == "g13":
            result["g13_anchor_max_abs_m"] = c.anchor_check(d,arrays,a,log[s])
        per_k, per_width = scales.collect(d,s,arrays,log[s],b)
        blocks.extend(per_k)
        area.extend(per_width)
    means, direction, boxes, excluded = scales.summaries(blocks,area)
    result["excluded_sites_by_k"] = excluded
    files = {"audit.json":encode(result)}
    for name,rows in dict(metrics=metrics, sensitivity=probes, primary=c.primary(a,b), boundaries=support,
                          rounding=rounded, wrong=c.light_switches(a,b), blocks=blocks,
                          scale_means=means, direction=direction, prefilter=area,
                          prefilter_means=boxes).items():
        files[name+".csv"] = serialize(rows)
    files["manifest.json"] = encode(dict(inputs=provenance,
        code={k:file_sha(c.OUT/k) for k in SOURCES},
        output={k:sha(v) for k,v in files.items()}))
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="含 E004 归档和开发区输入的项目根")
    parser.add_argument("--write", action="store_true", help="生成本目录尚不存在的快照，不覆盖")
    args = parser.parse_args()
    from tests import checks
    checks()
    files = tables(args.root.resolve())
    if args.write:
        require(all(not (c.OUT/name).exists() for name in files), "拒绝覆盖")
        for name,data in files.items():
            with (c.OUT/name).open("xb") as f:
                f.write(data)
    for name,data in files.items():
        require((c.OUT/name).read_bytes() == data, f"{name} 逐字节有差异")
    print("核验通过", len(files), "份", "manifest", sha(files["manifest.json"]))


if __name__ == "__main__":
    main()
