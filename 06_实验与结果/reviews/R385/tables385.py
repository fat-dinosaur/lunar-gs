"""从封存表重建逐块中文记录。不接触实测数组。"""
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parents[2]/"05_算法代码/ellipsoid_gs"))
import archive77 as a


def fmt(x):
    return "空" if x is None else "%.6f"%x


def make():
    outcome = a.doc(a.HOME/"summary.json")
    runs = a.doc(D/"execution.json")
    r = a.parse((a.HOME/"trials.csv").read_bytes())
    half = {x["method"]:x["missing"] for x in r if x["kind"]=="half" and x["scope"]=="tt"}
    order = ("fine","edge_fine","main","tt","relief")
    keys = ("fine","edge_fine","main_raw","tt_raw","relief")
    out = ["# E077 逐块记录", "",
           "下表由 [tables385.py](tables385.py) 从已锁的[逐项表](../../records/E077/trials.csv)、"
           "[汇总](../../records/E077/summary.json)和[可见性表](execution.json)生成。"
           "所有误差单位为 mm。显示六位，判决使用舍入前数值。八块来自同一照片对。", "",
           "## 准确性、压力与可见性", "",
           "前四项为完整 MAE，起伏为六类封顶均值。答题条件为正有效，五个分母均全答且无超米。"
           "达标为原细层保留双阈值。半缺为附加半透明度门下 tt 的未答。静核左、右、双分别为任一给定"
           "眼失守及两眼同时失守，静失为并集，动失另计。静与动按第 0 步是否改动定义，分母为原可见 1870 核中"
           "该组的数量。第 30 步按重载后的场核查。表内顺序为实际启动序。", ""]
    def table(head):
        out.extend(["|"+"|".join(head)+"|","|"+"---|"*len(head)])
    def row(*cols):
        out.append("|"+"|".join(map(str,cols))+"|")
    table("块 角色 原细 横四 主域 全地形 起伏 达标 半缺 静核左 右 双 静失 动失".split())
    def listing(bl,role,detail):
        c = outcome["cases"][role]
        v = detail["reload"]
        row(bl,role,*(fmt(c[k]["complete_mae_mm" if k!="relief" else "capped_mm"]) for k in order),
            c["fine"]["fine_hits"],half[role],v["lost_l"],v["lost_r"],v["lost_lr"],
            str(v["lost"])+"/"+str(v["old_static"]),str(v["moved_bad"])+"/"+str(v["moved"]) if v["moved"] else "—")
    for role in a.INITIAL:
        listing("起点",role,runs["first"][role])
    for b in a.BLOCKS:
        for role in runs["orders"][b]:
            k = a.block(b,role)
            listing(b,k,runs["runs"][k])
    out.extend(["","## 同期全比较", "",
                "值为对手减本臂，正数有利于本臂。主域、全地形未封顶与封顶增益相等。反转列依次为"
                "两端都不差的边数、其中高差恶化数、其中两端都严格改善数。未过列按 E076 原判据逐项列全，"
                "通过不自动代表跨过双 keep 漂移。起点的 legacy 后缀为原三轮。", "",
                "fine 和 edge_fine 要求严格改善，relief 要求起伏封顶不升，main 与 tt 的 raw、cap 分别要求"
                "未封顶和封顶不升，fine_hits 要求原细达标数不降。其他门见 [代码](../../../05_算法代码/ellipsoid_gs/archive76.py)。", ""])
    def comparison(x,y):
        item = outcome["comparisons"][x+"_vs_"+y]
        e = item["edge"]
        row(x,y,*(fmt(item["gains_mm"][k]) for k in keys),
            "/".join(str(e[k]) for k in ("points_not_worse","edge_reversal","both_better_harm")),
            "、".join(item["failed"]) or "通过")
    head = "本臂 对手 原细 横四 主域 全地形 起伏 反转 未过".split()
    table(head)
    for x,y in a.STATIC:
        comparison(x,y)
    for b in a.BLOCKS:
        out.extend(["","### 第 "+str(b)+" 块",""])
        table(head)
        for x,y in a.WITHIN:
            comparison(a.block(b,x),a.block(b,y))
    out.extend(["", "## 跨块汇总", "",
                "各格给中位数和八块的最小至最大。先逐块相减，再作汇总。仅描述重复波动。", ""])
    def span(d):
        return fmt(d["median"])+" ["+fmt(d["low"])+", "+fmt(d["high"])+"]"
    table("对比 原细 横四 主域 全地形 起伏".split())
    for x,y in a.WITHIN:
        k = x+"_vs_"+y
        g = outcome["contrasts"][k]["gains_mm"]
        row(k,*(span(g[m]) for m in keys))
    out.extend(["","## 相对较好 keep 及稳定的波动门", "",
                "按指标分别找较好 keep。漂移是当块两 keep 之差的绝对值，门用该列全八块最大值加"
                " 10⁻⁸ mm。每个收益格均按原细、横四顺序。要求每块两个量同时严格越线且全部保护通过。", ""])
    table(["块","双 keep 漂移",*a.NEW,"plane 联合对稳定","thin 联合对稳定"])
    for b in a.BLOCKS:
        def pair(d):
            return " / ".join(fmt(d[k]["blocks"][b]) for k in a.DETAIL)
        row(b,pair(outcome["drift_mm"]),*(pair(outcome["vs_keeps"][x]["gain_mm"]) for x in a.NEW),
            *(pair(outcome["vs_stable"][f]["gain_mm"]) for f in a.FAMILIES))
    return ("\n".join(out)+"\n").encode()


if __name__=="__main__":
    path = D/"BLOCKS.md"
    raw = make()
    if sys.argv[1:]==["--save"]:
        with path.open("xb") as f:
            f.write(raw)
    else:
        a.need(not sys.argv[1:] and path.read_bytes()==raw, "tables")
