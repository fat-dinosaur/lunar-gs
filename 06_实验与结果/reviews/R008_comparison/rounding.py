"""按两份 README 的实际展示位数查验每个结果表格及主要正文。"""
from decimal import Decimal, ROUND_HALF_UP
import json
import re
from inputs import require, table


def render(x, token):
    if x is None:
        return ""
    places = len(token.split(".")[1]) if "." in token else 0
    y = Decimal(str(x)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return ("+" if token.startswith("+") and y >= 0 else "") + format(y, "f")


def readme(root, r8, official, trials, other):
    # other 为以封存逐行重建的同结构 JSON，正式表用正式 JSON 全精度值。
    formal = (root/"README.md").read_text(encoding="utf8")
    earlier = (r8/"README.md").read_text(encoding="utf8")
    sealed = json.loads((r8/"summary.json").read_bytes())
    focus = {u["site"]:u for u in sealed["focus"]}
    core = {u["site"]:u for u in table(r8/"core.csv")}
    outputs = []

    def check(source, key, line, values, cross):
        tokens = re.findall(r"(?<![a-zA-Z0-9])[+-]?\d+(?:\.\d+)?", line.replace("−", "-"))
        require(len(tokens) == len(values) == len(cross), f"{key} {tokens} {values}")
        for i, (token, x, y) in enumerate(zip(tokens, values, cross), 1):
            shown, alt = render(x,token), render(y,token)
            outputs.append(dict(readme=source, row=key, position=i, printed=token,
                                own=str(x), rounded=shown, correct=int(shown==token),
                                cross=str(y) if y is not None else "", other_round=alt,
                                other_matches=int(alt==token) if alt else None))

    def lines(doc, prefix):
        return [r for r in doc.splitlines() if r.startswith(prefix)]

    fields = ("increment_mae_m","bias_m","sampleable_native_mae","n_sampleable","n_supported")
    labels = ("固定切平面","影像定常高","稳健匹配拟合的平面","扫描","稳健匹配",
              "直接拟合高斯","立体初始读出","高斯优化后","故意错行扫描")
    models = ("zero","constant","plane","sweep","robust","splat","init","refined","wrong_rows")
    for name,m in zip(labels,models):
        row, = lines(formal, "| "+name+" |")
        check("E004",m,row,*[[o["all"]["methods"][m][k]["mean"] for k in fields]
                              for o in (official,other)])
    height = "increment_mae_m"
    wrong = "wrong_rows_to_refined"
    trio = ("sampleable","visible","supported")

    def prose(o):
        full, held = (o[k]["pairs"] for k in ("all","excluding_reuse"))
        w = full[wrong]
        control = full["sweep_to_wrong_rows"]
        require(control["sampleable_native_mae"]["up"] == control[height]["up"] == 25,
                "正常扫描与错行比较")
        v, h = full["init_to_refined"][height], held["init_to_refined"][height]
        return [
            [v["n"], w["sampleable_native_mae"]["up"], w[height]["down"],
             w["sampleable_true_mae"]["down"]-w["sampleable_native_mae"]["down"]],
            [v["base_mean"], v["candidate_mean"], v["mean"], v["median"], v["down"], v["up"],
             h["n"], h["mean"], h["up"]],
            [w["sampleable_native_mae"]["base_mean"], w["sampleable_native_mae"]["candidate_mean"],
             w["sampleable_true_mae"]["base_mean"], *[w[t+"_native_mae"]["up"] for t in trio],
             control["sampleable_native_mae"]["up"]],
            [o["all"]["methods"]["plane"]["bias_m"]["mean"]]]
    for i, (doc, start) in enumerate((("**能。","在 25"),("**高斯更新","均值从"),
                                     ("**亮度","均值为"),("平面只需","偏离产品"))):
        row, = lines(formal, doc)
        check("E004","text"+str(i+1),row[row.index(start):],prose(official)[i],prose(other)[i])

    def spec(key):
        return official[key]["pairs"]

    for label, old, new in (("全部 25 处","all25","all"),("去掉 g13","without_g13","excluding_reuse")):
        row, = lines(earlier, "| "+label+" |")
        own = sealed[old]["pairs"]["init+refined"]
        change = own["edge_delta_m"]
        rhs = spec(new)["init_to_refined"]
        v = rhs[height]
        denom = [int(round(rhs[col]["mean"]*v["n"])) for col in ("n_common","n_edges")]
        check("R008",old,row.split("|",2)[2],
              [own["cells"],own["edges"],own["left_m"]["mean"],own["right_m"]["mean"],
               *[change[k] for k in ("mean","median","down","ties","up")]],
              [*denom,*[v[k] for k in ("base_mean","candidate_mean","mean","median","down","tied","up")]])
    all25 = sealed["all25"]
    for m in ("zero","constant","plane","robust","splat","sweep","wrong_rows"):
        row, = lines(earlier, "| "+m+" |")
        x = all25["pairs"][m+"+refined"]
        y = spec("all")[m+"_to_refined"]
        check("R008",m,row,[x["edges"],x["left_m"]["mean"],x["right_m"]["mean"],x["edge_delta_m"]["down"]],
              [int(round(y["n_edges"]["mean"]*25)), *[y[height][k] for k in ("base_mean","candidate_mean","down")]])
    for s in ("g01","g13","g25"):
        t, p = lines(earlier,"| "+s+" |")
        d = focus[s]
        a, b = (trials[s,"init_to_refined",m] for m in ("init","refined"))
        check("R008",s+"_terrain",t,[d[k] for k in ("common","east","south","init_m","refined_m","delta_m")],
              [a["n_common"],None,None,a[height],b[height],b[height]-a[height]])
        x, y = (trials[s,wrong,m] for m in ("wrong_rows","refined"))
        check("R008",s+"_light",p,
              [*[d["n_"+k] for k in trio], *[d["sampleable_"+k] for k in ("wrong_rows","wrong_true","refined")],
               d["visible_wrong_rows"], d["visible_refined"]],
              [*[x["n_"+k] for k in trio],x["sampleable_clip_mae"],x["sampleable_true_clip_mae"],
               y["sampleable_clip_mae"],x["visible_clip_mae"],y["visible_clip_mae"]])
    names = ("wrong_rows","wrong_true","refined")
    w = spec("all")[wrong]
    for text,k in zip(("双景可采样","已知折线无阻挡","再排除未知边缘及缺口"),trio):
        row, = lines(earlier,"| "+text)
        d = all25["wrong_control"][k]["clip_mae"]
        b = w[k+"_clip_mae"]
        check("R008",k,row,
              [all25["pairs"]["wrong_rows+refined"][k]["points"],*[d["means"][m]["mean"] for m in names],
               d["mirror_minus_refined"]["down"],d["mirror_minus_refined"]["n"]],
              [int(round(w["n_"+k]["mean"]*25)), b["base_mean"],w[k+"_true_clip_mae"]["base_mean"],
               b["candidate_mean"],b["up"],b["n"]])
    row, = lines(earlier,"唯一反例")
    a,b = (trials["g16","init_to_refined",m] for m in ("init","refined"))
    check("R008","g16",row.split("。")[0],[core["g16"][k] for k in ("common","edges","delta_m")],
          [a["n_common"],a["n_edges"],b[height]-a[height]])
    row, = lines(earlier,"**g13 是")
    d = focus["g13"]
    a,b = (trials["g13",wrong,m] for m in ("wrong_rows","refined"))
    check("R008","g13_change",row.split("。**")[1].split("。")[0],
          [abs(d[q+"_wrong_rows"]-d[q+"_refined"]) for q in trio[:2]],
          [abs(a[q+"_clip_mae"]-b[q+"_clip_mae"]) for q in trio[:2]])
    row, = lines(earlier,"去掉 g13，")
    d = all25["wrong_control"]["sampleable"]
    u = sealed["without_g13"]["wrong_control"]["sampleable"]["clip_mae"]["mirror_minus_refined"]
    v = spec("excluding_reuse")[wrong]["sampleable_clip_mae"]
    check("R008","wrong_means",row.split("详见")[0],
          [u["down"],u["n"],sealed["all25"]["n_sites"],
           *[d[k]["means"][m]["mean"] for k in ("raw_mae","rect_mae") for m in names]],
          [v["up"],v["n"],official["all"]["n"],w["sampleable_native_mae"]["base_mean"],
           w["sampleable_true_mae"]["base_mean"],w["sampleable_native_mae"]["candidate_mean"],
           w["sampleable_ortho_mae"]["base_mean"],None,w["sampleable_ortho_mae"]["candidate_mean"]])
    row, = lines(earlier,"splat 只有")
    check("R008","splat_cells",row.split("。")[0],
          [all25["pairs"]["splat+refined"]["cells"]],
          [int(round(spec("all")["splat_to_refined"]["n_common"]["mean"]*25))])
    row, = lines(earlier,"**在 25")
    init = all25["pairs"]["init+refined"]
    old = all25["wrong_control"]["sampleable"]
    y = spec("all")["init_to_refined"][height]
    check("R008","opening",row,
          [all25["n_sites"],init["edge_delta_m"]["up"],init["left_m"]["mean"],
           init["right_m"]["mean"],old["raw_mae"]["mirror_minus_refined"]["down"],
           old["raw_mae"]["true_minus_refined"]["up"]],
          [y["n"],y["up"],y["base_mean"],y["candidate_mean"],w["sampleable_native_mae"]["up"],
           w["sampleable_true_mae"]["down"]])
    return outputs
