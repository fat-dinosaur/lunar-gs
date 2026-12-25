"""独立封存 R008，禁止读取 E004 计分输出。默认复核现存快照。"""
import argparse
import io
import csv
import json
from pathlib import Path
import platform

from inputs import HERE, SITES, Inputs, PROTOCOL, REGISTRY, file_sha, np, require, sha
import light
import terrain


def encode(x):
    return (json.dumps(x, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)+"\n").encode()


def serialize(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".13g") if isinstance(v, float) else v for k, v in row.items()})
    return f.getvalue().encode()


def index(rows, keys):
    result = {tuple(r[k] for k in keys): r for r in rows}
    require(len(result) == len(rows), "重复键")
    return result


def describe(seq):
    a = np.array([v for v in seq if v is not None])
    return dict(n=len(a), mean=float(a.mean()) if a.size else None,
                median=float(np.median(a)) if a.size else None)


def contrast(left, right):
    x = np.array([b-a for a, b in zip(left, right, strict=True) if a is not None and b is not None])
    return dict(**describe(x), down=int((x < 0).sum()), ties=int((x == 0).sum()), up=int((x > 0).sum()))


def summaries(sites, cfg, h, p):
    result = {}
    for left, right in cfg["pairs"]:
        group = left+"+"+right
        rows = [h[s, group, left] for s in sites]
        first = [r["edge_mae_m"] for r in rows]
        last = [h[s, group, right]["edge_mae_m"] for s in sites]
        out = dict(left=left, right=right, left_m=describe(first), right_m=describe(last),
                   edge_delta_m=contrast(first, last), cells=sum(r["n"] for r in rows),
                   edges=sum(r["edges"] for r in rows))
        for level in ("sampleable", "visible", "supported"):
            own = [p[s, group, level, left] for s in sites]
            other = [p[s, group, level, right] for s in sites]
            out[level] = dict(points=sum(r["n"] for r in own),
                              clip_delta=contrast([r["clip_mae"] for r in own],
                                                  [r["clip_mae"] for r in other]))
        result[group] = out
    group = "wrong_rows+refined"
    wrong = {}
    for level in ("sampleable", "visible", "supported"):
        rows = {k: [p[s, group, level, k] for s in sites]
                for k in ("wrong_rows", "wrong_true", "refined")}
        wrong[level] = {}
        for metric in ("raw_mae", "clip_mae", "rect_mae"):
            methods = {k: [r[metric] for r in rr] for k, rr in rows.items()}
            wrong[level][metric] = dict(
                means={k: describe(v) for k, v in methods.items()},
                mirror_minus_refined=contrast(methods["refined"], methods["wrong_rows"]),
                true_minus_refined=contrast(methods["refined"], methods["wrong_true"]))
    own = {}
    for group in ("own", "all"):
        own[group] = {}
        for k in cfg["methods"]:
            rows = [h[s, group, k] for s in sites]
            own[group][k] = dict(edge=describe(r["edge_mae_m"] for r in rows),
                                 mae=describe(r["mae_m"] for r in rows),
                                 bias=describe(r["bias_m"] for r in rows),
                                 rmse=describe(r["rmse_m"] for r in rows),
                                 n=sum(r["n"] for r in rows), edges=sum(r["edges"] for r in rows))
    return dict(n_sites=len(sites), pairs=result, wrong_control=wrong, terrain=own)


def primary(s, h, p, log):
    g, w = "init+refined", "wrong_rows+refined"
    left, right = h[s, g, "init"], h[s, g, "refined"]
    row = dict(site=s, target=left["target"], qualified=left["qualified"], common=left["n"],
               east=left["east"], south=left["south"], edges=left["edges"],
               init_m=left["edge_mae_m"], refined_m=right["edge_mae_m"])
    delta = None if row["init_m"] is None else row["refined_m"]-row["init_m"]
    row.update(delta_m=delta)
    for level in ("sampleable", "visible", "supported"):
        pair = [p[s, w, level, k] for k in ("wrong_rows", "wrong_true", "refined")]
        row["n_"+level] = pair[0]["n"]
        for r in pair:
            row[level+"_"+r["method"]] = r["clip_mae"]
    probe = log[s]["terrain"]["phi_probes"]
    row["probe_same_support"] = int(all((v.get("n"), v.get("edges")) ==
                                        (row["common"], row["edges"]) for v in probe))
    row["probe_max_delta_change_m"] = (max(abs(q["delta_m"]-delta) for q in probe)
                                       if row["probe_same_support"] and delta is not None else None)
    return row


def audit(root):
    d = Inputs(root)
    cfg = d.cfg
    groups = {"+".join(pair): pair for pair in cfg["pairs"]}
    groups["all"] = cfg["methods"]
    groups.update({m: [m] for m in cfg["methods"]})
    # 先核实所有封存数组和原生影像，再访问开发区参考格点。
    ready, log = {}, {}
    for s in SITES:
        arrays, seal = d.read_model(s)
        cams, phi, shear, angles, info = d.calibrate(s, arrays["images"])
        ready[s] = ({m: arrays[m] for m in cfg["methods"]}, cams, phi, shear, angles, arrays["images"])
        log[s] = dict(inputs=seal, projection=info)
    heights, photos = [], []
    for s in SITES:
        pred, cams, phi, shear, angles, images = ready[s]
        pp, log[s]["visibility"] = light.score(s, pred, angles, images, cams, groups)
        hh, log[s]["terrain"] = terrain.score(d, s, pred, phi, shear, groups)
        for row in (*pp, *hh):
            if row["group"] == row["method"] or (row["group"], row["method"]) == ("wrong_rows","wrong_true"):
                row["group"] = "own"
        photos.extend(pp)
        heights.extend(hh)
    h = index(heights, ("site", "group", "method"))
    p = index(photos, ("site", "group", "level", "method"))
    require(len(h) == 25*36 and len(p) == 25*40*3, "方法或配对数变化")
    focus = [primary(s, h, p, log) for s in SITES]
    stats = dict(all25=summaries(SITES, cfg, h, p),
                 without_g13=summaries([s for s in SITES if s != "g13"], cfg, h, p),
                 focus=[r for r in focus if r["site"] in ("g13", "g01", "g25")])
    files = {"terrain.csv": serialize(heights), "light.csv": serialize(photos),
             "core.csv": serialize(focus), "summary.json": encode(stats),
             "checks.json": encode(log)}
    import scipy
    sources = {k: file_sha(HERE / k) for k in ("inputs.py", "terrain.py", "light.py", "audit.py")}
    sources["visibility.py"] = file_sha(HERE.parents[2]/"05_算法代码/src/lunargs/visibility.py")
    files["seal.json"] = encode(dict(protocol=PROTOCOL, predictions=REGISTRY, inputs=d.hashes,
                                     evaluator=sources, output={k: sha(v) for k, v in files.items()},
                                     python=platform.python_version(), numpy=np.__version__,
                                     scipy=scipy.__version__, threads=1))
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="含许可的 E004 输入与开发区数据的项目根目录")
    parser.add_argument("--seal", action="store_true", help="首次封存，不覆盖已有快照")
    args = parser.parse_args()
    files = audit(args.root)
    if args.seal:
        require(all(not (HERE / name).exists() for name in files), "已有封存文件")
        for name, data in files.items():
            with (HERE / name).open("xb") as f:
                f.write(data)
    else:
        for name, data in files.items():
            require((HERE / name).read_bytes() == data, f"复核差异 {name}")
    print("sealed" if args.seal else "verified", sha(files["seal.json"]))
