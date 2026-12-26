"""将 R008 封存值映射到 E004 的全部列，重新聚合两套逐行值，核对正文。"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
R8 = OUT.with_name("R008")
sys.path.insert(0, str(R8))
from inputs import Inputs, SITES, file_sha, np, require, sha, table
from audit import index, summaries, primary as r8_primary

RECORD = "06_实验与结果/records/E004"
LAYERS = ("sampleable", "visible", "supported")
HEIGHT = ("bias_m", "mae_m", "rmse_m", "increment_mae_m")
KEYS = ("site", "comparison", "method")
LABELS = ("case", *KEYS, "status", "image_digest", "model_digest", "signature")
SUPPORTS = ("n_common","n_edges","n_sampleable","n_visible","n_supported")


def inputs(root):
    folder = root / RECORD
    require(file_sha(R8/"seal.json") == "477d1336f7b3208aabcb44a0a5512043edefc9707d68b96851b1a802f56373b3",
            "R008 封存不同")
    seal = json.loads((R8/"seal.json").read_bytes())
    for k, v in seal["output"].items():
        require(file_sha(R8/k) == v, k)
    for k, v in seal["evaluator"].items():
        path = R8/k if k != "visibility.py" else OUT.parents[2]/"05_算法代码/src/lunargs/visibility.py"
        require(file_sha(path) == v, k)
    meta = json.loads((folder/"manifest.json").read_bytes())
    require(meta["id"] == "E004" and meta["rows"] == 675 and meta["dirty_inputs"] is False,
            "正式清单")
    for k in ("summary.json", "trials.csv"):
        require(file_sha(folder/k) == meta["outputs"][k], k)
    for k in ("score_field.py", "apollo.py", "rectify.py", "visibility.py", "fieldstudy.py"):
        name = "05_算法代码/src/lunargs/"+k
        require(file_sha(root/name) == meta["inputs"][name], k)
    require(file_sha(folder/"manifest.json") == "04a5cc46ae9de3bf10addeede8e45ec466cf196acc40265457bb5689a6739603",
            "正式归档版本不同")
    d = Inputs(root)
    require(d.hashes == seal['inputs'], '开发区输入变化')
    require(meta["run"]["registry"] == seal["predictions"] and
            meta["inputs"]["06_实验与结果/protocols/E004.json"] == seal["protocol"], "登记或协议不同")
    return d, dict(r008=file_sha(R8/"seal.json"), revision=meta["revision"],
                   manifest=file_sha(folder/"manifest.json"), readme=file_sha(folder/"README.md"),
                   registry=seal["predictions"], **meta["outputs"])


def records(root):
    official = table(root/RECORD/"trials.csv")
    for row in official:
        for k, val in row.items():
            if k not in LABELS:
                row[k] = None if not val else (int(val) if k.startswith("n_") else float(val))
    return index(official, KEYS)


def r8_table(d):
    t = index(table(R8/"terrain.csv"), ("site","group","method"))
    p = index(table(R8/"light.csv"), ("site","group","level","method"))
    checks = json.loads((R8/"checks.json").read_bytes())
    groups = {"own": d.cfg["methods"], **{"_to_".join(pair):pair for pair in d.cfg["pairs"]}}
    rows = {}
    for s in SITES:
        seal = d.seal[s]
        for comp, names in groups.items():
            g = comp.replace("_to_", "+")
            for m in names:
                a = t[s,g,m]
                v = checks[s]["visibility"][m]
                # n_valid 限合格参考，不能用质量筛选前的 predicted。
                r = dict(case="__".join([s,comp,m]), site=s, comparison=comp, method=m,
                         status=seal["status"], image_digest=seal["images"], model_digest=seal["hashes"][m],
                         signature=checks[s]["inputs"]["signature"], n_target=int(a["target"]),
                         n_reference=int(a["qualified"]), n_common=int(a["n"]), n_edges=int(a["edges"]),
                         n_valid=int(t[s,"own",m]["n"]), n_pixels=1600, n_valid_z=v["counts"]["sampleable"],
                         n_endpoint=v["endpoint"], n_reverse0=v["views"][0]["reversals"],
                         n_reverse1=v["views"][1]["reversals"], increment_mae_m=float(a["edge_mae_m"]),
                         **{k:float(a[k]) for k in HEIGHT[:3]})
                for level in LAYERS:
                    r["n_"+level] = int(p[s,g,level,m]["n"])
                    for view, key in (("native","raw"),("clip","clip"),("ortho","rect"),
                                      ("true","raw"),("true_clip","clip")):
                        method = "wrong_true" if view.startswith("true") and m == "wrong_rows" else m
                        item = p[s,g,level,method]
                        require(int(item["n"]) == r["n_"+level], "错行域不一致")
                        for stat in ("mae","r"):
                            val = item[key+"_"+stat]
                            r[f"{level}_{view}_{stat}"] = float(val) if val else None
                rows[s,comp,m] = r
    return rows


def describe(xs):
    a = [v for v in xs if v is not None]
    return dict(n=len(a), mean=float(np.mean(a)) if a else None, median=float(np.median(a)) if a else None)


def aggregate(rows, cfg):
    """从逐行表重建正式 JSON，包括正确关系重投影列和两种分组。"""
    cols = [k for k in next(iter(rows.values())) if k not in LABELS]
    out = dict(independent=False, reused="g13", product="NAC_DTM_APOLLO11_E008N0234.IMG")
    for label in ("all","excluding_reuse"):
        sites = [s for s in SITES if label == "all" or s != "g13"]
        methods, pairs = {}, {}
        for name in cfg["methods"]:
            methods[name] = {k: describe(rows[s,"own",name][k] for s in sites) for k in cols}
        for left, right in cfg["pairs"]:
            g = left+"_to_"+right
            both = [(rows[s,g,left], rows[s,g,right]) for s in sites]
            report = {}
            for k in cols:
                if k in SUPPORTS:
                    require(all(u[k] == v[k] for u, v in both), "配对分母不一致")
                    report[k] = describe(u[k] for u,v in both)
                elif not k.startswith("n_"):
                    ok = [(u[k], v[k]) for u,v in both if u[k] is not None and v[k] is not None]
                    diff = np.array([b-a for a,b in ok])
                    report[k] = dict(**describe(diff), down=int((diff < 0).sum()),
                                     tied=int((diff == 0).sum()), up=int((diff > 0).sum()),
                                     base_mean=describe(x for x,y in ok)["mean"],
                                     candidate_mean=describe(y for x,y in ok)["mean"])
                    if k in {f"{l}_native_mae" for l in LAYERS}:
                        j = "increment_mae_m"
                        valid = [(u,v) for u,v in both if None not in (u[k],u[j],v[k],v[j])]
                        report[k+"_vs_increment"] = dict(n=len(valid),
                            base_lower_im_higher_diff=sum(u[k]<v[k] and u[j]>v[j] for u,v in valid),
                            candidate_lower_im_higher_diff=sum(u[k]>v[k] and u[j]<v[j] for u,v in valid))
            pairs[g] = report
        out[label] = dict(n=len(sites), methods=methods, pairs=pairs)
    return out


def leaves(obj, path=()):
    if isinstance(obj, dict):
        for key, val in obj.items():
            yield from leaves(val, (*path, key))
    else:
        yield path, obj


def summary_checks(original, computed):
    old, new = dict(leaves(original)), dict(leaves(computed))
    require(old.keys() == new.keys(), "汇总键集合不一致")
    errors = defaultdict(list)
    exact, different = 0, []
    for path, a in old.items():
        b = new[path]
        if isinstance(a, float):
            field = path[-2]
            name = "count" if field.startswith("n_") else ("m" if field in HEIGHT else
                    ("r" if field.endswith("_r") else "brightness"))
            errors[name].append((abs(a-b), "/".join(path)))
        elif a == b:
            exact += 1
        else:
            different.append(["/".join(path), a, b])
    return dict(fields=len(old), exact_discrete=exact, different=different,
                continuous={k:dict(n=len(x), max_abs=max(x)[0], at=max(x)[1])
                            for k,x in errors.items()})


def compare(rows, ref):
    require(rows.keys() == ref.keys() and len(rows) == 675, "逐行键")
    nums = defaultdict(list)
    discrete = Counter()
    blanks = []
    for key, row in rows.items():
        b = ref[key]
        require(row.keys() == b.keys(), "列不一致")
        for k, v in row.items():
            if k in LABELS or k.startswith("n_"):
                require(v == b[k], f"身份或计数差异 {key} {k}: {v} / {b[k]}")
                discrete[k] += 1
            elif v is None or b[k] is None:
                require(v is None and b[k] is None, f"缺测不符 {key} {k}")
                blanks.append((key,k))
            else:
                require(np.isfinite(v) and np.isfinite(b[k]), "非空数值必须有限")
                nums[k].append((abs(v-b[k]), key, v, b[k]))
    out = []
    for k, values in nums.items():
        dif, key, a, b = max(values)
        errors = np.array([x[0] for x in values])
        out.append(dict(metric=k, n=len(values), missing=675-len(values),
                        mean_abs=errors.mean(), p95_abs=np.quantile(errors,.95), max_abs=dif,
                        max_site=key[0], max_group=key[1], max_method=key[2], official=a, r008=b))
    return out, dict(exact=discrete, matched_nulls=blanks, finite=sum(map(len, nums.values())))



def boundaries(d, site, data, log, official):
    """同一套恢复相机下，按射线交点与按投影次序分别求掩膜。"""
    import light
    from lunargs.visibility import common_support
    angles = log["projection"]["angles_deg"]
    masks, vis = {}, {}
    for m in d.cfg["methods"]:
        masks[m], _, detail = light.geometry(data[m], np.deg2rad(angles))
        require(log["visibility"][m] == detail, "与封存掩膜或边界记录不同")
        v = vis[m] = light.stereo_visibility(data[m], angles, .6, margin_px=12, z_max_m=12)
        require(not v.collapsed_edges.any(), "折叠含零宽边，需单列")
        for i, num in enumerate(v.reversed_edges.sum(axis=(1,2))):
            require(num == official[site,"own",m]["n_reverse"+str(i)], "反转边")
    result = []
    for names in ([(m,) for m in d.cfg["methods"]] + d.cfg["pairs"]):
        group = "own" if len(names) == 1 else "_to_".join(names)
        parts = [vis[m] for m in names]
        shared = common_support(parts)
        gap = np.logical_or.reduce([v.unknown_gap.any(0) for v in parts])
        border = np.logical_or.reduce([v.unknown_edge.any(0) for v in parts])
        ok = shared.visible
        row = dict(site=site, group=group, methods="+".join(names),
                   unavailable=int((shared.target & ~shared.sampleable).sum()),
                   hidden=int((shared.sampleable & ~ok).sum()),
                   edge_only=int((ok & border & ~gap).sum()),
                   gap_only=int((ok & gap & ~border).sum()), both=int((ok & gap & border).sum()))
        for level in LAYERS:
            a = getattr(shared, level)[12:52, 12:52]
            b = np.logical_and.reduce([masks[m][level] for m in names])
            row[level] = int(a.sum())
            row["xor_"+level] = int((a ^ b).sum())
            row["count_delta_"+level] = row[level]-official[site,group,names[0]]["n_"+level]
            require(not row["xor_"+level] and not row["count_delta_"+level], "支持差异")
        require(sum(row[k] for k in ("unavailable","hidden","edge_only","gap_only","both","supported"))
                == 1600, "边界损失非互斥完备")
        result.append(row)
    return result


def signed(a, b, cfg):
    counts, minimum, flips, margins = Counter(), {}, [], {}
    for left, right in cfg["pairs"]:
        group = left+"_to_"+right
        for s in SITES:
            u, v = (a[s,group,k] for k in (left,right))
            p, q = (b[s,group,k] for k in (left,right))
            for k in u:
                if k in LABELS or k.startswith("n_") or None in (u[k], v[k]):
                    continue
                x, y = v[k]-u[k], q[k]-p[k]
                kind = "height" if k in HEIGHT else ("r" if k.endswith("_r") else "brightness")
                counts[kind] += 1
                if np.sign(x) != np.sign(y):
                    flips.append([s,group,k,x,y])
                item = [abs(x),s,group,k,x,y]
                if kind not in minimum or item < minimum[kind]:
                    minimum[kind] = item
                if kind not in margins or abs(x-y) > margins[kind][0]:
                    margins[kind] = [abs(x-y),s,group,k,x,y]
    return dict(n=counts, closest=minimum, differences=flips, largest_delta_error=margins)


def wrong_signs(rows):
    result = []
    for s in SITES:
        w, r = (rows[s,"wrong_rows_to_refined",m] for m in ("wrong_rows","refined"))
        for level in LAYERS:
            row = dict(site=s, layer=level, n=w["n_"+level])
            for view in ("native","clip","ortho","true","true_clip"):
                col = level+"_"+view+"_mae"
                row[view] = w[col]-r[col]
            row["clip_change"] = row["clip"]-row["native"]
            result.append(row)
    return result


def primary(a, b):
    rows = []
    for s in SITES:
        row = dict(site=s)
        for label, data in (("official",a), ("r008",b)):
            left, right = (data[s,"init_to_refined",m] for m in ("init","refined"))
            row[label+"_init"] = x = left["increment_mae_m"]
            row[label+"_refined"] = y = right["increment_mae_m"]
            row[label+"_delta"] = y-x
        row["delta_error"] = row["official_delta"]-row["r008_delta"]
        rows.append(row)
    return rows


def anchor_check(d, data, official, sealed):
    import terrain
    phi, shear, theta, _ = d.fixed()
    models = {m:data[m] for m in d.cfg["methods"]}
    rows, detail = terrain.score(d, "g13", models, phi, shear, {m:[m] for m in models})
    import light
    for name, z in models.items():
        _, _, info = light.geometry(z, theta)
        require(info == sealed["visibility"][name], "g13 锚点掩膜不符")
    require(detail["addresses"] == sealed["terrain"]["addresses"], "g13 锚点位置不同")
    return {k: max(abs(official["g13","own",r["method"]][k] -
                      r["edge_mae_m" if k == "increment_mae_m" else k]) for r in rows)
            for k in HEIGHT}



def verify_r8(cfg, log):
    """先用 R008 自有表检查 R008 的派生汇总，包含独有的九法共同域。"""
    def read(name, labels):
        rows = table(R8/(name+".csv"))
        for row in rows:
            for k,v in row.items():
                if k not in labels:
                    row[k] = None if not v else (int(v) if v.isdigit() else float(v))
        return index(rows,labels)
    h = read("terrain", ("site","group","method"))
    p = read("light", ("site","group","level","method"))
    core = read("core", ("site",))
    focus = [r8_primary(s,h,p,log) for s in SITES]
    new = dict(all25=summaries(SITES,cfg,h,p),
               without_g13=summaries([s for s in SITES if s!="g13"],cfg,h,p),
               focus=[v for v in focus if v["site"] in ("g01","g13","g25")])
    old = json.loads((R8/"summary.json").read_bytes())
    old["core"] = [core[s,] for s in SITES]
    new["core"] = focus

    def flatten(x):
        if isinstance(x, dict):
            return {k: flatten(v) for k,v in x.items()}
        if isinstance(x, list):
            return {str(i):flatten(y) for i,y in enumerate(x)}
        return x
    a, b = [dict(leaves(flatten(x))) for x in (old,new)]
    require(a.keys()==b.keys(), "R008 汇总键不符")
    errors = []
    for k,x in a.items():
        if isinstance(x,(float,int)) and x != b[k]:
            errors.append((abs(x-b[k]),"/".join(k)))
        else:
            require(x==b[k], "R008 汇总非数值字段不同")
    dif, worst = max(errors,default=(0,None))
    require(dif < 1e-10, "R008 表内汇总差异")
    return dict(n=len(a), max_abs=dif, at=worst)


def light_switches(official, sealed):
    raw = index(table(R8/"light.csv"), ("site","group","level","method"))
    signs = wrong_signs(official)
    for row, old in zip(signs, wrong_signs(sealed), strict=True):
        s, level = row["site"], row["layer"]
        for m in ("wrong_rows","refined"):
            r = raw[s,"wrong_rows+refined",level,m]
            row[m+"_clipped"] = int(r["clipped_any"])
            row[m+"_clip_reduction"] = float(r["raw_mae"])-float(r["clip_mae"])
        for v in ("native","clip","ortho","true","true_clip"):
            row["r008_"+v] = old[v]
            require(np.sign(row[v]) == np.sign(old[v]), "计分器间排序改变")
    return signs



def probe(d, site, arrays, log, metrics):
    """每列只诊断最大差异所在的键，复用 R008 扰动幅度。无参数搜索。"""
    import terrain
    import light
    selected = [r for r in metrics if r["max_site"] == site]
    if not selected:
        return []
    proj = log["projection"]
    phi, shear = proj["phi"], proj["shear"]
    if any(r["metric"] not in HEIGHT for r in selected):
        cams, _, _, angles, info = d.calibrate(site,arrays["images"])
        require(info == proj, "封存相机恢复参数变化")
    out = []
    for r in selected:
        k, g, m = r["metric"], r["max_group"], r["max_method"]
        names = [m] if g == "own" else g.split("_to_")
        z = {u:arrays[u] for u in names}
        values = []
        step = 1e-5 if k in HEIGHT else 1e-6
        for shift in (0, -step, step):
            if k in HEIGHT:
                rc, base, delta, up = terrain.geometry(d,site,phi+shift,shear)
                require(sha(rc.astype("<i4").tobytes()) == log["terrain"]["addresses"], "地址变动")
                ref, code = terrain.samples(d.root/"local/a11",rc)
                h = {u:terrain.intersect(v,base,delta,up,d.radius) for u,v in z.items()}
                mask = np.isin(code,d.cfg["quality"]) & np.isfinite(list(h.values())).all(axis=0)
                stat = terrain.measure(h[m]-ref,mask,terrain.links(rc))
                if shift == 0:
                    same = mask
                require(np.array_equal(same,mask), "地形扰动后支持变化")
                values.append(stat["edge_mae_m" if k == "increment_mae_m" else k])
            else:
                level, kind = k.split("_",1)
                view, stat = kind.rsplit("_",1)
                key = {"native":"raw","clip":"clip","ortho":"rect","true":"raw","true_clip":"clip"}[view]
                geom = {u:light.geometry(v, angles+[shift,0]) for u,v in z.items()}
                for u in names:
                    require(geom[u][2]["masks"] == log["visibility"][u]["masks"], "角扰动后支持变化")
                mask = np.logical_and.reduce([geom[u][0][level] for u in names])
                mirror = m == "wrong_rows" and not view.startswith("true")
                imgs = light.sample(cams,arrays["images"],geom[m][1],mirror)
                values.append(light.metrics(imgs,mask)[key+"_"+stat])
        require(abs(values[0]-r["r008"]) < 1e-10, "未复现原最大差异位置")
        out.append(dict(metric=k,site=site,group=g,method=m,rad=step,
                        official_minus_r008=r["official"]-r["r008"],
                        negative_shift=values[1]-values[0],positive_shift=values[2]-values[0]))
    return out
