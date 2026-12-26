"""Aggregate-only tables. The paired predictions and individual readings stay in memory."""
from csv import DictWriter
from io import StringIO

from eimmart_score.population import PAIRINGS, PRIMARY, require


def csv_bytes(rows):
    f = StringIO(newline="")
    keys = list(rows[0])
    require(all(r.keys() == rows[0].keys() for r in rows), "inconsistent table")
    writer = DictWriter(f, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode("utf8")


def contrasts(summary):
    rows = []
    for pair in PAIRINGS:
        mask, a, b = pair
        group = summary["groups"]["same_disc"][mask]
        name = a+"_vs_"+b
        record = group["pairs"][name]
        r = record["5"]
        raw, fp = r["exact"], r["binary64"]
        rows.append(dict(mask=mask, comparator=a, candidate=b,
                         scope="primary" if pair == PRIMARY else
                         "extension" if summary["scope"] == "ten" else "diagnostic",
                         original=group["original"], predicted=group["predicted"],
                         available=group["available"], coverage=r["coverage"], orbits=r["orbits"],
                         risk_before_m=group["methods"][a]["service5"],
                         risk_after_m=group["methods"][b]["service5"],
                         cap1_m=record["1"]["net_m"], cap5_m=r["net_m"], cap20_m=record["20"]["net_m"],
                         exact_coverage=raw["coverage"], exact_net_m=raw["net_m"],
                         positive_m=r["positive_m"], negative_m=r["negative_m"],
                         cancellation=r["cancellation"], conditional_raw_m=r["conditional_raw_m"],
                         potential_low_m=r["potential_low_m"], potential_high_m=r["potential_high_m"],
                         leave_min_m=r["leave_one_min_m"], leave_max_m=r["leave_one_max_m"],
                         passes=r["passes"], reverse=r["reverse_passes"], fp_net_m=fp["net_m"],
                         fp_passes=fp["passes"], fp_reverse=fp["reverse_passes"],
                         fp_differs=fp["decision_differs"]))
    return rows


def report(summary, channel, horizontal):
    def verdict(flag):
        return "仅诊断" if flag is None else ("支持" if flag else "不支持")

    def span(values):
        return f"[{values[0]:.6f}, {values[1]:.6f}]"

    gate = summary["conclusions"]
    same = summary["groups"]["same_disc"]
    lines = ["# E022 双右相对高差评分", "",
             "364 窗，883 帧，3,374 点，13 轨。5,648 条同帧边是主分母，8,179 条跨帧边只作诊断。"
             "每类各轨原权均为 1/13。拒判或无有效参照时两法同付上限，条件误差为空时不得解释为零。",
             "", f"原六法 GS 优于 prior 的预定判据为**{verdict(gate['primary'])}**，反向为"
             f"**{verdict(gate['primary_reverse'])}**。十法 p_gs 六项联合为**{verdict(gate['secondary'])}**，"
             f"稳健局部平面四项联合为**{verdict(gate['traditional'])}**。",
             "", "## 同帧直径 5 m 圆盘", "",
             "净增益为对照损失减候选损失，正向支持候选。下表单位为米。主项只用 common6，其余为 common。"
             "按有理数要求原权覆盖至少一半、13 轨各有可评边、增益严格超过 0.010 m 且每次删一轨后严格为正。"
             "反向按相反符号核验。十法未准入时下表的十法判据仅供诊断。",
             "", "|对照 → 候选|可评边|覆盖|净增益|去一轨范围|正向|反向|双精度异判|",
             "|---|---:|---:|---:|---|---|---|---|"]
    for r in contrasts(summary):
        lines.append(f"|{r['comparator']} → {r['candidate']}|{r['available']}|{r['coverage']:.4%}|"
                     f"{r['cap5_m']:.7f}|{span((r['leave_min_m'], r['leave_max_m']))}|"
                     f"{verdict(r['passes'])}|{verdict(r['reverse'])}|{'有' if r['fp_differs'] else '无'}|")
    lines += ["", "逐项精确分数和双精度判定见 summary.json。稳健平面要求分别优于 gs、prior、stereo、p_gs。"
              "折损、正负相消、1/5/20 m 费用、未知潜在差和条件误差见 contrasts.csv。"
              "点读数、跨帧与固定域见汇总及 strata.csv。", "",
              "## 压力诊断", "",
              "下表给出每轨至多一帧任意异常、五通道各自共同偏移、每轨统一水平偏移的增益外界，单位米。"
              "水平压力全部使用 common，第一行也不等同于 common6 主判据。新增三对压力仅诊断。"
              "见证、间隙、全轨单向量及连续域余量见 channel.json 和 horizontal.json。", "",
              "|对照 → 候选|帧异常|通道 ±0.5 m|通道 ±1 m|水平 3 m|水平 6 m|",
              "|---|---|---|---|---|---|"]
    for i, c in enumerate(channel["contrasts"]):
        cells = [c["comparator"]+" → "+c["candidate"], span(c["one_bad_frame"]["outer_m"])]
        cells.extend(span(c["channel"][k]["outer_m"]) for k in ("0.5", "1"))
        for radius in ("3", "6"):
            v = horizontal["radii"][radius]["orbit_disk"]["service_outer_m"]
            cells.append(span([v[0][i], v[1][i]]))
        lines.append("|"+"|".join(cells)+"|")
    lines += ["", f"同帧可评边从六法到十法减少 {same['loss_to_common']['available']} 条。"
              "压力极值不回填主分。相对高差与服务损失不能证明绝对高程精度、轨道独立性或旧臂的实测优劣。"]
    return ("\n".join(lines)+"\n").encode("utf8")
