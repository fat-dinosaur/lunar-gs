"""Build the human-readable tables from sealed statistics only."""
from pathlib import Path
import sys

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parents[2]/"05_算法代码/ellipsoid_gs"))
import archive80 as a


def f(v):
    return "空" if v is None else "%.6f"%v


def make():
    result=a.doc(a.HOME/"summary.json")
    data=a.doc(D/"chain.json")
    aux=a.parse((D/"raw_reach.csv").read_bytes())
    reach={(v["method"],v["part"],v["scope"],v["band"]):v for v in aux}
    trials=a.parse((a.HOME/"trials.csv").read_bytes())
    extra=a.parse((D/"raw_kernels.csv").read_bytes())
    stress={v["method"]:v["missing"] for v in trials if v["kind"]=="half" and v["scope"]=="tt"}
    keys=("fine","edge_fine","main","tt","relief")
    gains=("fine","edge_fine","main_raw","tt_raw","relief")
    out=["# E080 逐块和分带账本","",
         "[程序](tables393.py)依据[汇总](../../records/E080/summary.json)、[执行链](chain.json)与"
         "聚合表制表。轴深误差单位 mm，显示六位，严格门使用原双精度值。8 块均为同一对照片。",""]
    def row(*cols):
        out.append("|"+"|".join(map(str,cols))+"|")
    def head(s):
        row(*s.split())
        row(*(["---"]*len(s.split())))
    out.extend(["## 新增到达了哪些地址","",
                "分母始终由先前协议决定。下表每格给出第 0 步新增核中至少一次命中该分母的颗数和"
                "命中的不重复点、边或模板数。横四任一端命中即可，起伏只计实际三触点。"
                "两带合并时同一颗核不重复计。训练后仍用这份足迹。",""])
    head("角色 带 新增 原细 横四 主域 全地形 起伏 旧无解")
    for role in a.INITIAL:
        for band in a.BANDS:
            hit={v["scope"]:v for v in extra if v["method"]==role and v["band"]==band}
            row(role,band,hit["tt"]["added"],*(str(hit[k]["touch"])+"/"+str(hit[k]["hits"])
                for k in (*keys,"outside")))
    out.extend(["","## 原始几何量、压力与贡献","",
                "原细、横四、主域和 tt 列为完整 MAE，起伏为全量封顶误差。缺/超为 tt 未答及已答超米，"
                "达标为原细层保留数，半缺为 α≥0.5 时 tt 未答。新增核三列为全幅双眼有正贡献、"
                "两训练域有正贡献、两眼均过半的数量。旧失按相对初始 keep 丢失双眼正贡献计。"
                "每块按真实训练次序排列。",""])
    head("时点 角色 原细 横四 主域 tt 起伏 缺/超 达标 半缺 新正 训练 过半 旧失")
    def display(key,label,stats):
        values=result["cases"][key]
        row(label,key,*(f(values[k]["complete_mae_mm" if k!="relief" else "capped_mm"]) for k in keys),
            str(values["tt"]["missing"])+"/"+str(values["tt"]["gt1_answered"]),
            values["fine"]["fine_hits"],stress[key],stats["both"],stats["fit"],stats["half"],stats["old_lost"])
    for role in a.INITIAL:
        display(role,"起点",data["initial"][role])
    for i in a.BLOCKS:
        for role in data["orders"][i]:
            k=a.block(i,role)
            display(k,i,data["runs"][k])
    out.extend(["","## guard 同期配对与未过项","",
                "误差收益一律为对手减 guard。主域与 tt 列是未截断收益，封顶收益和全部判决在汇总中。"
                "反转依次为两端都不差的边数、其中边差恶化数、后者中两端都严格改善数。"
                "波动列按原细和横四顺序，1 表示严格超过对应最大双 keep 漂移加同值线，0 表示未过。"
                "起点不设波动门。实际变动为同答且预测轴深不同的地址数，横四按任一端不同计。","",
                "fine、edge_fine 需严格降低，relief 不升，fine_hits 不降。main、tt 的 complete 要求全答，"
                "raw、cap、bad 各要求完整 MAE、封顶均差及超米数不升，new 要求没有新增超米。",""])
    head("guard时点 对手 原细 横四 主域 tt 起伏 反转 原保护未过项 波动 实变原细/横四/tt")
    for x,y in a.IMPACTS:
        obj=result["comparisons"][x+"_vs_"+y]
        rev=obj["edge"]
        def changed(k):
            return reach[x,y,k,"pooled"]["changed"]
        wave="—" if x=="guard" else "".join(
            str(int(obj["gains_mm"][k] is not None and obj["gains_mm"][k]>result["drift_mm"][k]["maximum"]+a.EPS))
            for k in a.DETAIL)
        row(x,y,*(f(obj["gains_mm"][k]) for k in gains),
            "/".join(str(rev[k]) for k in ("points_not_worse","edge_reversal","both_better_harm")),
            "、".join(obj["failed"]) or "通过",wave,
            "/".join(str(changed(k)) for k in ("fine","edge_fine","tt")))

    out.extend(["","## 两份 keep、同保护 NCC 与原门","",
                "每格依次为原细和横四。双 keep 取当块两份差的绝对值，门为全八块逐列最大值加"
                " 10⁻⁸ mm。另两列分别对该指标较好 keep、同保护 ncc，过门须四个量均严格越线且"
                "同块三个对手全部保护通过。",""])
    head("块 双keep差 较好keep收益 ncc收益 原门与波动齐过")
    def pair(d,i):
        return " / ".join(f(d[k]["blocks"][i]) for k in a.DETAIL)
    for i in a.BLOCKS:
        row(i,pair(result["drift_mm"],i),pair(result["vs_keeps"]["guard"]["gain_mm"],i),
            pair(result["vs_opponents"]["ncc"]["gain_mm"],i),
            "通过" if i in result["required"]["accepted_blocks"] else "未过")
    out.extend(["","## 各对手的重复差","",
                "先在每块计算对手误差减 guard，再给八块中位数和最小至最大。",""])
    head("对手 原细 横四 主域 tt 起伏")
    def span(v):
        return f(v["median"])+" ["+f(v["low"])+", "+f(v["high"])+"]" if v else "空"
    for x,y in a.WITHIN:
        if x=="guard":
            g=result["contrasts"][x+"_vs_"+y]["gains_mm"]
            row(y,*(span(g[k]) for k in gains))
    out.extend(["","## 起点两带的实际差异和足迹内外贡献","",
                "每行按一类独立分母计数。足迹三项为 guard 独有、两者共同、对手独有。实变指二者共同作答中"
                "至少一个被读取点的轴深变化。改善、恶化仅在并集内共同作答地址统计，补、丢计入完整封顶。"
                "内、外贡献分别为足迹内和外对整个分母的封顶增益。",""])
    head("对手 带 域 分母 足迹三项 实变/内 改善/恶化 补/丢 内贡献 外贡献")
    for x,y in a.IMPACTS:
        if x!="guard":
            continue
        for t in a.BANDS:
            for k in (*keys,"outside"):
                v=reach[x,y,k,t]
                def cols(names):
                    return "/".join(str(v[j]) for j in names.split())
                row(y,t,k,v["n"],cols("only_a overlap only_b"),cols("changed inside_changed"),
                    cols("better worse"),cols("add lost"),f(v["part_gain_mm"]),f(v["other_gain_mm"]))
    return ("\n".join(out)+"\n").encode()


if __name__=="__main__":
    raw=make()
    if sys.argv[1:]==["--save"]:
        with (D/"TABLES.md").open("xb") as f:
            f.write(raw)
    else:
        a.need(not sys.argv[1:] and (D/"TABLES.md").read_bytes()==raw,"tables")
