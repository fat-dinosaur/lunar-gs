"""R340 固定分母切片与原址转移。不训练，不读照片。"""
import argparse
import csv
import io
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inputs import (ARMS, FB, HERE, addresses, count, need, roots, seal, views)


class State:
    def __init__(self, s, z, alpha=None, d=None):
        valid_z = np.isfinite(z) & (z > 0)
        if d is None:
            d = np.divide(FB, z, out=np.zeros_like(z), where=valid_z)
        valid = valid_z & np.isfinite(d) & (d > 0)
        if alpha is not None:
            valid &= np.isfinite(alpha) & (alpha > 0) & (alpha <= 1)
        e = z-s["ref"]
        self.code = np.select([~valid, e < -1, e > 1, np.abs(d-s["d"]) <= 1],
                              [0, 1, 2, 4], default=3).astype(np.int8)
        self.loss = np.where(valid, np.minimum(1., np.abs(e)), 1.)
        self.valid = valid
        self.bad = self.code < 3
        self.fine = self.code == 4
        self.half = valid & (alpha >= .5) if alpha is not None else None
        self.z, self.alpha = z, alpha

    def report(self, mask):
        c = self.code[mask]
        n = len(c)
        miss, near, far, mid, fine = np.bincount(c, minlength=5).tolist()
        data = dict(n=n, fail=miss+near+far, miss=miss, near=near, far=far, mid=mid,
                    fine=fine, mean_mm=round(1000*self.loss[mask].mean(), 6) if n else "",
                    half="", half_wrong="")
        if self.half is not None:
            data.update(half=count(mask & self.half), half_wrong=count(mask & self.half & self.bad))
        return data


def change(mask, a, b):
    """0 未答，1 近错，2 远错，3 米内其余，4 细。"""
    tab = np.bincount((5*a.code+b.code)[mask], minlength=25).reshape(5, 5)
    need(tab.sum() == count(mask) and
         int(tab[3:, :3].sum()-tab[:3, 3:].sum()) ==
         count(mask & b.bad)-count(mask & a.bad), "flow")
    return tab.tolist()


def domains(s, r):
    na, nb = (r[t]["ids"][s["key"]] >= 0 for t in ARMS[:2])
    i = r["both_solid"]["ids"][s["key"]]
    j = r["both_sheet"]["ids"][s["key"]]
    common = na & nb
    need(np.array_equal(common, i >= 0) and np.array_equal(i, j), "common")
    x, y = r["both_solid"], r["both_sheet"]
    same = x["k"][i] == y["k"][i]
    shape = x["g2"][i] == y["g2"][i]
    split = {"fixed": common & same & shape, "reshape": common & same & ~shape,
             "redetect": common & ~same, "solid_only": na & ~nb,
             "sheet_only": nb & ~na, "neither": ~na & ~nb}
    need(np.all(np.sum(list(split.values()), axis=0) == 1), "partition")
    alpha = x["a"]["alpha"][i].astype(float)-y["a"]["alpha"][i]
    changes = {}
    for name in ("fixed", "reshape", "redetect"):
        mask = split[name]
        diff = np.abs(alpha[mask])
        changes[name] = dict(n=len(diff), alpha_changed=count(diff > 0),
                             mean_abs_alpha=round(float(diff.mean()), 8))
    return split, changes


def scale_check(s, fields, states):
    """事后排除量程或仅整数视差舍入解释。没有重新匹配。"""
    d, z = s["d"], s["ref"]
    nearest = np.clip(np.rint(d), 64, 367)
    ans = dict(d_px=[float(d.min()), float(d.max())], z_m=[float(z.min()), float(z.max())],
               outside=count((d < 64) | (d > 367)),
               nearest_max_mm=round(float(1000*np.abs(FB/nearest-z).max()), 6))
    for t in ARMS:
        ix = fields[t]["ids"][s["key"]]
        k = fields[t]["k"][ix]
        bad = (ix >= 0) & states[t]["Z0"].bad
        old = states[t]["S"]
        ans[t] = dict(n_bad=count(bad), endpoint_bad=count(bad & ((k == 64) | (k == 367))),
                      old_fine_bad=count(old.fine & bad),
                      d_gap_bad_median_px=round(float(np.median(np.abs(k[bad]-d[bad]))), 6))
    return ans


def csv_text(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue()


def js(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
                      separators=(",", ":")) + "\n"


def collect(s, fields, folder, lock):
    old = State(s, FB/s["old"], d=s["old"])
    masks, changes = domains(s, fields)
    upper = s["v"]+408 < 544
    bands = {"all": np.ones_like(upper), "480": upper, "672": ~upper}
    lattice = ((s["u"]-5) % 3 == 0) & ((s["v"]-4) % 3 == 0)
    rows, flows, states = [], {}, {}
    for arm in ARMS:
        a = fields[arm]
        idx = a["ids"][s["key"]]
        root = idx >= 0
        need(not np.any(root & ~lattice), "grid")
        z = np.full(len(root), np.nan)
        z[root] = a["a"]["xyz"][idx[root], 2]
        stages = dict(S=old, Z0=State(s, z))
        for t, depth, alpha in views(folder, lock, arm, s):
            stages[t] = State(s, depth, alpha)
        states[arm] = stages
        arm_flows = {}
        for band, area in bands.items():
            subsets = {"all": area, "root": area & root, "none": area & ~root}
            if band == "all":
                subsets.update(rejected=lattice & ~root, off_grid=~lattice, **masks)
            for kind, mask in subsets.items():
                for tag, st in stages.items():
                    if tag == "Z0" and np.any(mask & ~root):
                        continue
                    row = st.report(mask)
                    rows.append(dict(arm=arm, band=band, part=kind, stage=tag, **row))
                if kind in ("root", "none", "all") or (band == "all" and kind in masks):
                    pairs = [("S", "init"), ("init", "final"), ("S", "final")]
                    if not np.any(mask & ~root):
                        pairs += [("S", "Z0"), ("Z0", "init"), ("Z0", "final")]
                    arm_flows[band+"_"+kind] = {
                        p+"_"+q: change(mask, stages[p], stages[q]) for p, q in pairs}
            for st in stages.values():
                need(count(st.bad & area) == count(st.bad & area & root)
                     + count(st.bad & area & ~root), "additivity")
        flows[arm] = arm_flows
    for name in ("fixed", "reshape", "redetect"):
        mask = masks[name]
        sa, sh = states["both_solid"], states["both_sheet"]
        changes[name]["solid_to_sheet"] = {
            k: change(mask, sa[k], sh[k]) for k in ("Z0", "init", "final")}
        delta = np.abs(sa["Z0"].z[mask]-sh["Z0"].z[mask])
        changes[name]["center_diff_mm"] = [round(float(x)*1000, 5) for x in
                                           (delta.mean(), np.median(delta), delta.max())]
    return rows, flows, changes, states


def deliver(name, data, into):
    if into is None:
        need((HERE/name).read_bytes() == data.encode("utf-8"), "replay " + name)
    else:
        with (into/name).open("xb") as f:
            f.write(data.encode("utf-8"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--e63", type=Path, required=True, help="E063 根目录，含 run 和 starts")
    p.add_argument("--polar", type=Path, required=True, help="T11 根目录，仅读 A_30 视差与 A 参考")
    p.add_argument("--out", type=Path, help="新目录。省略时逐字节比较已交付小表")
    p.add_argument("--counts-only", action="store_true", help="跳过 CPU 混合重建")
    args = p.parse_args()
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=False)
    birth, lock = seal(args.e63)
    fields, checks = roots(args.e63, birth, lock)
    s, den = addresses(args.polar)
    rows, flows, changes, states = collect(s, fields, args.e63, lock)
    data = dict(den=den, check=checks, common=changes, n_files=len(lock["files"]),
                scale=scale_check(s, fields, states), transitions=flows)
    deliver("audit.json", js(data), args.out)
    deliver("slices.csv", csv_text(rows), args.out)
    if not args.counts_only:
        from mix import probe
        evidence = probe(args.e63, lock, s, fields, states)
        deliver("mixture.json", js(evidence), args.out)
    print("R340", "generated" if args.out else "matched", len(rows), "rows",
          "counts only" if args.counts_only else "with mixture")


if __name__ == "__main__":
    main()
