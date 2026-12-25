"""Read-only audit and deterministic report from phase_response tables (standard library)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median

DIR = Path(__file__).resolve().parent
OUT = DIR/"results"
IDS = [(j, a) for j in range(1, 9) for a in (0, 31)]
CASES = ("base", "balanced", "offset", "mixed", "lit", "null")
METHODS = ("gs", "normalized", "inverse")
PHASES = ("early", "late", "integer", "detach")
INITS = ("positive", "negative", "plus", "minus")
TOL = .0001


def expect(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(name):
    with (OUT/(name+".csv")).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def coord(row):
    return int(row["j"]), int(row["angle"])


def select(rows, **kwargs):
    return [r for r in rows if all(r[k] == str(v) for k, v in kwargs.items())]


def avg(rows, key):
    return fmean(float(r[key]) for r in rows)


def avg_abs(rows, key):
    return fmean(abs(float(r[key])) for r in rows)


def maxval(rows, key):
    return max(float(r[key]) for r in rows)


def mm(x):
    return f"{x*1000:.3f}"


def status(ok):
    return "通过" if ok else "未通过"


def audit():
    manifest = json.loads((OUT/"manifest.json").read_bytes())
    timing = json.loads((OUT/"time.json").read_bytes())
    for path, h in manifest["sources_lf_sha256"].items():
        expect(digest(DIR.parents[1]/path) == h, "source changed "+path)
    for path, h in manifest["tables_lf_sha256"].items():
        expect(digest(OUT/path) == h, "changed record "+path)
    expect(digest(OUT/"timing.csv") == timing["timing_lf_sha256"], "timing mismatch")
    data = {k: read(k) for k in manifest["counts"]}
    counts = {"physical": 96, "pairs": 864, "planes": 528, "layer": 48,
              "progress": 64, "timing": 96}
    expect(manifest["counts"] == {k:len(v) for k,v in data.items()} == counts, "counts")
    expect(manifest["solves"] == 1652 and manifest["steps"] == dict(zip(METHODS,(40,49,56))),
           "solver denominator or calibration changed")
    for key, columns in (("physical", ("case",)),
                         ("pairs", ("case", "init", "method", "mode", "steps")),
                         ("planes", ("case", "init", "method", "level_m")),
                         ("layer", ("side",)), ("progress", ("side", "method")),
                         ("timing", ("side", "method"))):
        groups = {}
        for r in data[key]:
            groups.setdefault(tuple(r[c] for c in columns), []).append(coord(r))
        expect(all(sorted(ids) == IDS for ids in groups.values()), "unbalanced design "+key)
    for r in data["physical"]:
        expect((float(r["swap_rms"]) == 0.) == (r["case"] != "lit"), "swap physical")
        expect(float(r["max_residual_m"]) <= 1.e-11, "ray tolerance")
        expect((r["pit_sha256"] == r["flat_sha256"]) == (r["case"] == "null"), "null physical")
    for r in data["pairs"]:
        p, h, b, a, c, s = (float(r[k+"_m"]) for k in
                              ("pit", "hill", "b", "a", "a_const", "a_space"))
        expect(all(math.isfinite(float(v)) for k,v in r.items()
                   if v and k.endswith(("_m", "_response"))), "nonfinite")
        expect(max(abs(p-b-a), abs(h-b+a), abs(a-c-s)) < 5.e-11, "MAE identity")
        if r["case"] == "null":
            expect(r["pit_id"] == r["hill_id"] and float(r["o_response"]) == 0., "null output")
    return data


def diff(g, n, field):
    return avg(n, field)-avg(g, field)


def direction(g, n):
    pit = diff(g, n, "pit_m")
    return pit > TOL and diff(g, n, "hill_m") < -TOL and diff(g, n, "a_m") >= .8*pit


def constant(g, n):
    tol = .2*diff(g, n, "pit_m")
    return direction(g, n) and abs(diff(g, n, "a_space_m")) <= tol and (
        abs(diff(g, n, "pit_less_e_mean_m")) <= tol)


def useful(g, n):
    return (all(diff(g, n, k) > TOL for k in ("b_m", "o_mae_m", "o_shape_m"))
            and min(diff(g, n, k) for k in ("pit_m", "hill_m")) >= -TOL
            and diff(g, n, "o_amplitude_error_m") > 0.)


def detachment(g, d):
    return (avg_abs(d, "a_m") <= .5*avg_abs(g, "a_m")
            and avg(d, "e_rms_m") <= .5*avg(g, "e_rms_m"))


def report():
    data = audit()
    lines = []

    def line(s=""):
        lines.append(s)

    def title(s, fields):
        line()
        line("## "+s)
        line()
        row(*fields)
        row(*(["---"]*len(fields)))

    def row(*items):
        line("|"+"|".join(str(v) for v in items)+"|")

    def group(method, case="base", mode="same", init="zero", t=40):
        rows = select(data["pairs"], method=method, case=case, mode=mode, init=init, steps=t)
        expect(list(map(coord, rows)) == IDS, str((method, case, mode, init, t)))
        return rows

    def both(**kwargs):
        return tuple(group(m, **kwargs) for m in METHODS[:2])

    gs, norm = both()
    detached = group("detach")
    rev = group("reverse", mode="order")
    odd = group("odd", mode="two_fits", t=80)
    g320, n320 = both(mode="trace", t=320)
    cpu = (gs, group("normalized", mode="cpu", t=49))
    for g, r, o in zip(gs, rev, odd, strict=True):
        expect(g["pit_m"] == r["hill_m"] and g["hill_m"] == r["pit_m"], "order contrast")
        expect(g["o_mae_m"] == o["pit_m"] == o["hill_m"], "odd projection")

    line("# 坑丘方向诊断的固定读数")
    line()
    line("由 [report.py](report.py) 核对并生成。依据[事前协议](PROTOCOL.md)，默认每格 8 种材质 × 2 个方向，"
         "每个方向等权。距离单位为 mm，响应系数无量纲。Δ 均为去层减原分层，正值表示原分层误差较小。"
         "表中去均值采用每个地形自己的中心域。阈值按未显示的精度计算。")

    title("主格的单侧误差与形状响应", ("方法","坑","丘","B","A","E 均值","E RMS","E 去均值 RMS",
          "E 对平面 RMS","O 误差","O 去均值误差","O 系数","O 去均值系数","O 环带高差误差"))
    for label, rows in ([(m, group(m)) for m in (*METHODS, *PHASES)]
                        +[("层序反转",rev), ("奇投影两次 40 步",odd),
                          ("gs 80 步",group("gs",mode="trace",t=80))]):
        row(label, *(mm(avg(rows,k)) if rows[0][k] else "—" for k in
                    ("pit_m","hill_m","b_m","a_m","e_mean_m","e_rms_m","e_shape_m","e_vs_flat_m",
                     "o_mae_m","o_shape_m")), f"{avg(rows,'o_response'):.5f}",
            f"{avg(rows,'o_centered_response'):.5f}", mm(avg(rows,"o_amplitude_error_m")))
    line()
    line("B 是两侧 MAE 平均，A 是坑减丘的一半。E 为共同偏移，O 为高程反号分量。"
         "环带高差误差取每对绝对值后平均，反转及奇投影按对称关系构造。")

    def contrast(label, g, n):
        row(label, *(mm(diff(g,n,k)) for k in ("pit_m","hill_m","b_m","a_m","a_const_m","a_space_m",
                     "pit_less_e_mean_m","pit_centered_m","hill_centered_m","o_mae_m","o_shape_m")),
            status(direction(g,n)), status(constant(g,n)), status(useful(g,n)))

    fields = ("条件","Δ坑","Δ丘","ΔB","ΔA","Δ常量项","Δ空间项","仅扣 E 均值后 Δ坑",
              "去均值 Δ坑","去均值 Δ丘","ΔO 误差","ΔO 去均值误差","方向项占优","常量足够","高差获益")
    title("逐材质与逐方向", fields)
    contrast("整体", gs, norm)
    by_material = [(select(gs,j=j), select(norm,j=j)) for j in range(1,9)]
    for j,(g,n) in enumerate(by_material,1):
        contrast(j,g,n)
    for angle in (0,31):
        contrast(str(angle)+"°",select(gs,angle=angle),select(norm,angle=angle))
    line()
    line("逐材质满足方向项占优、常量足够、高差获益的数量依次为 "+
         "、".join(f"{sum(fn(g,n) for g,n in by_material)}/8" for fn in
                  (direction,constant,useful))+"。每种材质仅算一次。")

    title("正交条件与初值", fields)
    for case in CASES:
        contrast(case, *both(case=case))
    for name in INITS:
        for mode in ("same", "mirror"):
            contrast(name+" "+mode, *both(init=name,mode=mode))
    line()
    line("same 让坑丘共用同一初值，mirror 让丘初值反号。定向光下交换不再成立，"
         "同非零初值也不满足反号假设，二者只作数值分解。")

    title("步数与预算", ("步数","gs 坑","去层坑","gs 丘","去层丘","Δ坑","Δ丘","ΔB","ΔA",
          "ΔO 误差","ΔO 去均值误差","gs 的 E 均值","gs 的 E RMS","高差获益"))
    for t in (1,10,40,80,160,319,320,"CPU"):
        g,n = cpu if t == "CPU" else ((gs,norm) if t == 40 else both(mode="trace",t=t))
        row(t, *(mm(avg(v,k)) for k in ("pit_m","hill_m") for v in (g,n)),
            *(mm(diff(g,n,k)) for k in ("pit_m","hill_m","b_m","a_m","o_mae_m","o_shape_m")),
            mm(avg(g,"e_mean_m")),mm(avg(g,"e_rms_m")),status(useful(g,n)))
    line()
    s = data["progress"]
    near = maxval(s,"from160_m") < TOL and maxval(s,"from319_m") < .00001
    line(f"近稳判据{status(near)}。160→320、319→320 步的最大中心变化 RMS 为 "
         f"{1000*maxval(s,'from160_m'):.6g}、{1000*maxval(s,'from319_m'):.6g} mm。")
    title("按 CPU 秒校准的独立调用", ("方法","步数","中位 CPU 秒","相对 gs","坑","丘","B","O 去均值误差"))
    ratios = []
    for m, group_rows in zip(METHODS, (*cpu,group("inverse",mode="cpu",t=56)), strict=True):
        t = select(data["timing"],method=m)
        seconds = median(float(r["cpu_s"]) for r in t)
        ratios.append(seconds)
        row(m, t[0]["steps"], f"{seconds:.5f}", f"{seconds/ratios[0]:.3f}",
            *(mm(avg(group_rows,k)) for k in ("pit_m","hill_m","b_m","o_shape_m")))
    line()
    matched = all(.9 <= v/ratios[0] <= 1.1 for v in ratios)
    line(f"各法各 32 次调用，预算匹配判据{status(matched)}。"
         +("实际进程用时只近似配平。" if not matched else ""))
    line()
    line("40 步、320 步、校准步数三项的坑优势均高于 0.1 mm 的判据"+
         status(all(diff(g,n,"pit_m") > TOL for g,n in ((gs,norm),(g320,n320),cpu)))+
         "。同三项高差获益联合判据"+
         status(all(useful(g,n) for g,n in ((gs,norm),(g320,n320),cpu)))+"。")

    title("反序与层坐标",("侧别","分数层移动 RMS 均值","整层移动 RMS 最大值","可辨数量"))
    for side in ("pit","hill","flat"):
        t = select(data["layer"],side=side)
        row(side,mm(avg(t,"early_late_m")),f"{1000*maxval(t,'integer_m'):.6g}",
            str(sum(int(r["resolved"]) for r in t))+"/16")
    line()
    reverse = [float(r["reversed_rms_m"]) for r in s if r["reversed_rms_m"]]
    expect(len(reverse) == 4 and max(reverse) <= 1.e-5, "reverse check")
    line(f"四个反号相机检查的最大差为 {max(reverse)*1000:.6g} mm。去层 E RMS 最大 "
         f"{maxval(norm,'e_rms_m')*1000:.6g} mm，原分层最小 "
         f"{min(float(r['e_rms_m']) for r in gs)*1000:.6g} mm。"
         f"切断层位置梯度后，平均 |A| 和平均 E RMS 保留比例分别为 "
         f"{avg_abs(detached,'a_m')/avg_abs(gs,'a_m'):.3f}、"
         f"{avg(detached,'e_rms_m')/avg(gs,'e_rms_m'):.3f}，减半判据{status(detachment(gs,detached))}。")

    title("平面对照",("条件","高度 m","方法","MAE","RMS","去均值 RMS","有符号偏差"))
    for case in CASES:
        for level in ((-.4,.4) if case == "offset" else (0.,)):
            for method in (*METHODS,*PHASES) if case == "base" else METHODS:
                t = [r for r in select(data["planes"],case=case,method=method,init="zero")
                     if float(r["level_m"]) == level]
                expect(len(t) == 16, "flat denominator")
                row(case,level,method,*(mm(avg(t,k)) for k in
                    ("mae_m","rms_m","centered_rms_m","mean_error_m")))
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    path = DIR/"readout.md"
    body = report()
    if args.record:
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(body)
    else:
        expect(body == path.read_text(encoding="utf8"), "report mismatch")
    print("verified", digest(OUT/"manifest.json"))
