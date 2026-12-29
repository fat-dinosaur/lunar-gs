"""E066 路径、根中心和左视图核查，仅处理封存预测，不导入训练或评分程序。"""
import argparse
import csv
import io
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from locks import ARMS, FB, H, HERE, NATIVE, W, addresses, change_types, count, inspect, need, views

PAIRS = {
    "native": ("local", "paths"),
    "intersection": ("both_local", "both_paths"),
    "keep_local": ("both_local", "geo_paths"),
    "keep_paths": ("geo_local", "both_paths"),
    "only_alpha_local": ("both_local", "alpha_paths"),
    "only_alpha_paths": ("alpha_local", "both_paths"),
}


def avg(x):
    return float(np.mean(x)*1000.) if len(x) else None


def measure(z, s, alpha=None, disparity=None):
    ok = np.isfinite(z) & (z > 0)
    d = (np.divide(FB, z, out=np.zeros_like(z), where=ok)
         if disparity is None else disparity)
    ok &= np.isfinite(d) & (d > 0)
    if alpha is not None:
        ok &= (alpha > 0) & (alpha <= 1) & np.isfinite(alpha)
    delta = z-s["ref"]
    code = np.select([~ok, delta < -1, delta > 1, np.abs(d-s["d"]) <= 1],
                     [0, 1, 2, 4], default=3).astype(np.int8)
    return dict(code=code, z=z, alpha=alpha, ok=ok, error=np.abs(delta),
                loss=np.where(ok, np.minimum(1., np.abs(delta)), 1.))


def stats(a, m):
    c = a["code"][m]
    valid = a["ok"] & m
    miss, near, far, middle, fine = np.bincount(c, minlength=5).tolist()
    raw = avg(a["error"][valid])
    return dict(n=len(c), miss=miss, near=near, far=far, middle=middle, fine=fine,
                failure=miss+near+far, half=count(valid & (a["alpha"] >= .5))
                if a["alpha"] is not None else None,
                cap_mm=avg(a["loss"][m]), complete_mm=None if miss else raw, conditional_mm=raw)


def compare(a, b, m):
    """左为 local，右为 paths。正贡献为局部损失减路径损失。"""
    x, y = a["code"][m], b["code"][m]
    tab = np.bincount(5*x+y, minlength=25).reshape(5, 5)
    both = m & a["ok"] & b["ok"]
    diff = a["error"][both]-b["error"][both]
    delta = a["loss"][m]-b["loss"][m]
    recover, damage = int(tab[:3, 3:].sum()), int(tab[3:, :3].sum())
    gain, lost = int(tab[:4, 4].sum()), int(tab[4, :4].sum())
    need(tab.sum() == count(m) and recover-damage == count(x < 3)-count(y < 3)
         and gain-lost == count(y == 4)-count(x == 4), "flow")
    return dict(n=len(x), transfer=tab.tolist(), recover=recover, damage=damage,
                fine_gain=gain, fine_loss=lost, abs_less=count(diff > 0), abs_more=count(diff < 0),
                abs_same=count(diff == 0), both_answered=len(diff),
                cap_win=count(delta > 0), cap_loss=count(delta < 0),
                abs_gain_mm=avg(diff), cap_gain_mm=avg(delta),
                contribution_mm=float(delta.sum()*1000/len(m)))


def edge_ids(s, fine):
    # 地址并非连续存储，先映回原行，查找右侧 4 px 的另一端。
    lookup = np.full((H, W), -1, int)
    lookup[s["v"][fine], s["u"][fine]] = np.flatnonzero(fine)
    p, q = lookup[:, :-4], lookup[:, 4:]
    has = (p >= 0) & (q >= 0)
    return p[has], q[has]


def scene(a, s, fine, edge):
    p, q = edge
    ok = a["ok"][p] & a["ok"][q]
    rel = np.abs((a["z"][q]-a["z"][p])-(s["ref"][q]-s["ref"][p]))
    ans = stats(a, np.ones_like(fine))
    sub = stats(a, fine)
    for code, tag in ((1, "near"), (2, "far")):
        excess = a["error"][a["code"] == code]-1
        ans[tag+"_excess_mm"] = float(excess.sum()*1000/len(fine))
    if not ans["miss"]:
        total = ans["cap_mm"]+ans["near_excess_mm"]+ans["far_excess_mm"]
        need(abs(total-ans["complete_mm"]) < 1e-9, "tail")
    ans.update(old_fine_cap_mm=sub["cap_mm"], old_fine_complete_mm=sub["complete_mm"],
               old_fine_kept=sub["fine"], x4_n=len(q), x4_miss=count(~ok),
               x4_cap_mm=avg(np.where(ok, np.minimum(rel, 1.), 1.)),
               x4_conditional_mm=avg(rel[ok]))
    return ans


def gate(a, b):
    need(a["n"] == b["n"] and a["x4_n"] == b["x4_n"], "denominator")
    return dict(two_pct=b["cap_mm"] <= .98*a["cap_mm"], failure=b["failure"] <= a["failure"],
                x4=b["x4_cap_mm"] <= a["x4_cap_mm"], half=100*b["half"] >= 99*a["half"],
                half_absolute=100*b["half"] >= 99*b["n"])


def split_roots(arms, s, old):
    left, right = (arms[k] for k in NATIVE)
    i, j = left["idx"][s["key"]], right["idx"][s["key"]]
    common = (i >= 0) & (j >= 0)
    idx = arms["both_local"]["idx"][s["key"]]
    need(np.array_equal(common, idx >= 0), "intersection")
    same_d = left["d"][i] == right["d"][j]
    groups = dict(fixed=common & same_d, changed=common & ~same_d,
                  added=(i < 0) & (j >= 0), removed=(i >= 0) & (j < 0),
                  neither=(i < 0) & (j < 0))
    need(np.all(np.sum(list(groups.values()), axis=0) == 1), "partitions")
    changes = change_types(arms["both_local"], arms["both_paths"], idx[common])
    centers = {}
    for tag, arm, ix in zip(NATIVE, (left, right), (i, j)):
        use = ix >= 0
        z = np.full(len(i), np.nan)
        z[use] = arm["data"]["xyz"][ix[use], 2]
        v = measure(z, s)
        d = arm["d"][ix]
        ideal = measure(np.where(use, FB/d, np.nan), s, disparity=d)
        need(np.array_equal(v["code"], ideal["code"]), "rounding affected class")
        centers[tag] = v
    centers["S"] = old
    masks = dict(all=np.ones_like(common), common=common, local_native=i >= 0,
                 paths_native=j >= 0, **groups)
    summary = {}
    for band, area in (("pooled", masks["all"]), ("480", s["v"]+408 < 544), ("672", s["v"]+408 >= 672)):
        summary[band] = {}
        for g, flag in masks.items():
            m = flag & area
            # 只有真的有根才计原始中心分数。缺根用转移矩阵的第 0 态记录。
            ent = {t: stats(a, m & a["ok"]) for t, a in centers.items()}
            ent["flow"] = compare(centers["local"], centers["paths"], m)
            for t in NATIVE:
                ent["S_to_"+t] = compare(old, centers[t], m & centers[t]["ok"])
            summary[band][g] = ent
    return changes, summary, groups, centers


def near_changes(arms, s):
    # 只作事后空间切片。包含裁区内、主域外的改深中心。
    a, b = arms["both_local"], arms["both_paths"]
    row, col = np.divmod(a["keys"][a["d"] != b["d"]], W)
    canvas = np.zeros((H, W), bool)
    for dx in range(-7, 8):
        for dy in range(-7, 8):
            if dx**2 + dy**2 <= 49:
                x, y = col+dx, row+dy
                ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
                canvas[y[ok], x[ok]] = True
    return canvas[s["v"], s["u"]]


def analyze(base, polar):
    arms, lock, checks = inspect(base, polar)
    s, den = addresses(polar)
    old = measure(FB/s["old"], s, disparity=s["old"])
    fine = old["code"] == 4
    edge = edge_ids(s, fine)
    need((len(fine), count(fine), len(edge[0])) == (75660, 50703, 47778), "R333")
    changes, results, groups, centers = split_roots(arms, s, old)
    proximity = near_changes(arms, s)
    main = np.ones_like(fine)
    frames = {}
    scores = {"S": {"original": scene(old, s, fine, edge)}}
    for name in ARMS:
        frames[name] = {}
        scores[name] = {}
        for t, z, alpha in views(base, lock, name, s):
            a = measure(z, s, alpha)
            frames[name][t] = a
            scores[name][t] = scene(a, s, fine, edge)
    pairs = {}
    for comparison, (l, r) in PAIRS.items():
        a0, b0 = frames[l]["init"], frames[r]["init"]
        same = (a0["z"] == b0["z"]) & (a0["alpha"] == b0["alpha"])
        item = dict(left=l, right=r, gates=gate(scores[l]["final"], scores[r]["final"]))
        for t in ("init", "mid", "final"):
            a, b = frames[l][t], frames[r][t]
            parts = dict(main=main, upper=s["v"]+408 < 544, lower=s["v"]+408 >= 672,
                         init_same=same, init_other=~same, within7=proximity,
                         outside7=~proximity, **groups)
            record = {}
            for k, m in parts.items():
                d = compare(a, b, m)
                d["identical_z_alpha"] = count(m & (a["z"] == b["z"]) & (a["alpha"] == b["alpha"]))
                d["fail_left"] = count(m & (a["code"] < 3))
                d["fail_right"] = count(m & (b["code"] < 3))
                record[k] = d
            need(abs(sum(record[g]["contribution_mm"] for g in groups)
                     - record["main"]["contribution_mm"]) < 1e-9, "additivity")
            item[t] = record
        pairs[comparison] = item
    # 改深根上，按初始中心真实得失分层，统计两套末视图是否同方向。
    x, y = centers["local"], centers["paths"]
    changed = groups["changed"]
    nested, reference = {}, {}
    for label, pick in (("rescued", (x["code"] < 3) & (y["code"] >= 3)),
                        ("harmed", (x["code"] >= 3) & (y["code"] < 3)),
                        ("fine_gain", (x["code"] < 4) & (y["code"] == 4)),
                        ("fine_loss", (x["code"] == 4) & (y["code"] < 4))):
        reference[label] = stats(old, changed & pick)
        nested[label] = {name: compare(frames[l]["final"], frames[r]["final"], changed & pick)
                         for name, (l, r) in PAIRS.items()}
    for k, m in (("reacted", changed | groups["added"]), ("added", groups["added"]),
                 ("changed", changed), ("native_pool", main)):
        reference[k] = {"center": compare(old, y, m & y["ok"])}
        for tag in NATIVE:
            reference[k][tag+"_final"] = compare(old, frames[tag]["final"], m)
    return dict(locks=checks, den=den, center_changes=changes, centers=results,
                pairs=pairs, final_on_changed=nested, against_S=reference), scores


def tables(data, scores):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["arm", "stage", *scores["S"]["original"]],
                            lineterminator="\n")
    writer.writeheader()
    for arm, stages in scores.items():
        for tag, metrics in stages.items():
            writer.writerow(dict(arm=arm, stage=tag, **metrics))
    for name, obj in (("roots", {k: data[k] for k in ("locks", "den", "center_changes", "centers")}),
                      ("effects", {k: data[k] for k in ("pairs", "final_on_changed", "against_S")})):
        yield name+".json", json.dumps(obj, separators=(",", ":"), allow_nan=False, sort_keys=True)+"\n"
    yield "views.csv", buf.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e66", type=Path, required=True)
    p.add_argument("--polar", type=Path, required=True)
    p.add_argument("--out", type=Path, help="导出至新目录。默认与交付表逐字节对照")
    args = p.parse_args()
    data, scores = analyze(args.e66, args.polar)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=False)
    for name, table in tables(data, scores):
        blob = table.encode("utf-8")
        if args.out is None:
            need((HERE/name).read_bytes() == blob, "mismatch "+name)
        else:
            with (args.out/name).open("xb") as f:
                f.write(blob)
    print("R349", "exported" if args.out else "matched", len(scores)-1, "arms")


if __name__ == "__main__":
    main()
