"""R281 independent reductions. Accumulate integer cells before dividing."""
from source import REC, LAYERS, METHODS, PAIRS, ZONES, load, need, table
from collections import Counter, defaultdict
import math
import numpy as np


def quotient(a, b):
    return a/b if b else None


def masks(code):
    return [(name, code == i) for i, name in enumerate(ZONES[:4])] + [
        ("all", np.ones_like(code, dtype=bool))]


def hits(d, fb):
    m = d["cand"]
    ok = m > 0
    px = abs(m-d["dref"][:, None])
    dz = abs(fb/np.where(ok, m, 1.)-d["truth"][:, None])
    h = {"T_px": (ok & (px <= 1)).any(axis=1), "T_m": (ok & (dz <= 1)).any(axis=1),
         "found": ok.any(axis=1), "complete": ok.all(axis=1)}
    for name, key in (("raw", "d42"), ("photo", "dp")):
        h[name+"_px"] = abs(d[key]-d["dref"]) <= 1
        h[name+"_m"] = abs(d[name]-d["truth"]) <= 1
    for name in ("raw","photo","T"):
        need(not np.any(h[name+"_px"] & ~h[name+"_m"]), "pixel hit implies metre hit")
    for unit in ("px", "m"):
        o = h["old_"+unit] = h["raw_"+unit] | h["photo_"+unit]
        t = h["T_"+unit]
        h["both_"+unit] = o & t
        h["gain_"+unit] = ~o & t
        h["loss_"+unit] = o & ~t
    return h


def metric(d, e, keep):
    a = e[keep]
    before = d["gross"][keep]
    fine = d["fine"][keep]
    after = a > 1
    orig20 = abs(d["raw"][keep]-d["truth"][keep]) <= .02
    return dict(n=len(a), fine=int(fine.sum()), err_m=float(a.sum()),
                fine_err_m=float(a[fine].sum()), orig=int(before.sum()),
                remain=int((before & after).sum()), rescued=int((before & ~after).sum()),
                new=int((~before & after).sum()), gross=int(after.sum()),
                fine_new=int((fine & after).sum()), mid_new=int((~fine & ~before & after).sum()),
                delta=int(after.sum())-int(before.sum()), lt20=int((a <= .02).sum()),
                orig20=int(orig20.sum()), keep20=int((orig20 & (a <= .02)).sum()))


def supply(h, keep):
    z = dict(n=int(keep.sum()), **{k: int(x[keep].sum()) for k, x in h.items()})
    for u in ("px", "m"):
        z["net_"+u] = z["gain_"+u]-z["loss_"+u]
        need(z["net_"+u] == z["T_"+u]-z["old_"+u], "supply partition")
    return z


def roll(scope, rows):
    need(bool(rows), "scope")
    z = {k: sum(r[k] for r in rows) for k in rows[0]}
    if "err_m" in z:
        for field, num in (("", "n"), ("fine_", "fine")):
            cost = field+"err_m"
            z[field+"pooled_mm"] = quotient(1000*z[cost], z[num])
            n = sum(r[num] > 0 for r in rows)
            z[field+"pairs"] = n
            z[field+"equal_mm"] = (1000*math.fsum(r[cost]/r[num] for r in rows)/n
                                    if n == len(rows) else None)
    return dict(scope=scope, **z)


def combine(data, names):
    out = []
    scopes = dict((k, [k]) for k in PAIRS)
    for site in "ABC":
        scopes[site] = [k for k in PAIRS if k[0] == site]
    for light in ("30", "270"):
        scopes[light] = [k for k in PAIRS if k.endswith("_"+light)]
    scopes["ALL"] = PAIRS
    for scope, keys in scopes.items():
        for name in names:
            rows = []
            for zone in ZONES:
                x = roll(scope, [data[key, name, zone] for key in keys])
                rows.append(dict(scope=scope, item=name, zone=zone, **{k: v for k,v in x.items()
                                                                     if k != "scope"}))
            for col in data[keys[0], name, "all"]:
                add = sum(r[col] for r in rows[:4])
                target = rows[4][col]
                need(math.isclose(add, target, rel_tol=2e-13, abs_tol=1e-12)
                     if col.endswith("err_m") else add == target, (scope, name, col))
            out.extend(rows)
    return out


class Audit:
    def __init__(self):
        self.methods, self.supply, self.blobs = {}, {}, []
        self.counts = Counter()
        self.max_abs_diff_m = 0.
        self.controls = defaultdict(list)
        self.trials = {}
        for n in (49, 51, 54, 56):
            lines = table(REC/f"E0{n}"/"trials.csv")
            result = {}
            for row in lines:
                if n == 49 and row["view"] != "center":
                    continue
                key = row["pair"], row.get("init", ""), row["mode"], row["layer"]
                need(key not in result, "duplicate trial")
                result[key] = row
            self.trials[n] = result

    def check(self, n, name, row, vals):
        for col, value in vals.items():
            if col in ("mae", "pooled_mae"):
                diff = abs(float(row[col])-value)
                self.max_abs_diff_m = max(self.max_abs_diff_m, diff)
                need(diff < 1e-12, (n, name, col, diff))
            else:
                need(int(row[col]) == value, (n, name, col, row[col], value))
        self.counts[n] += 1

    def check_methods(self, key, method, d, e, g):
        codes = {"raw": [(49,"sgbm","raw"),(54,"","raw")],
                 "photo": [(49,"photo","raw")],
                 "PC7": [(51,"sgbm","PC"),(54,"","IP")]}
        for layer in ("all","fine","mid","gross"):
            v = metric(d, e, g[layer])
            need(v["fine_new"]+v["mid_new"]==v["new"], "origin of new errors")
            for n, init, mode in codes.get(method, [(54, "", method)]):
                row = self.trials[n][key, init, mode, layer]
                t = {k:v[k] for k in ("n","gross","lt20","orig20","keep20","new")}
                t.update(orig_gross=v["orig"], remain_gross=v["remain"], new_gross=t.pop("new"))
                if init == "photo":
                    # In score49 the origin itself changes. In our table the origin stays raw.
                    t.update(orig20=v["lt20"], keep20=v["lt20"], orig_gross=v["gross"],
                             remain_gross=v["gross"], new_gross=0)
                if t["n"]:
                    t["mae"] = v["err_m"]/t["n"]
                else:
                    t = {"n":0}
                self.check(n, key, row, t)
                self.controls[n,init,mode,layer].append(t)

    def check_supply(self, key, layer, h, mask):
        out = supply(h, mask)
        for name in ("raw", "photo", "old", "T", "old_T"):
            row = self.trials[56][key,"",name,layer]
            if name == "old_T":
                t = dict(n=out["n"], one=out["old_px"]+out["gain_px"],
                         meter=out["old_m"]+out["gain_m"])
            else:
                t = dict(n=out["n"], one=out[name+"_px"], meter=out[name+"_m"])
            if name=="T":
                t.update(found=out["found"], complete=out["complete"])
            self.check(56, key, row, t)
            if not layer.startswith("blob_"):
                self.controls[56,"",name,layer].append(t)
        return out

    def add(self, key, d, g, h):
        regions = masks(d["zone"])
        for method in METHODS:
            e = abs(d[method]-d["truth"])
            self.check_methods(key, method, d, e, g)
            for zone, mask in regions:
                self.methods[key,method,zone] = metric(d, e, mask)
        for name, keep in g.items():
            total = self.check_supply(key, name, h, keep)
            if name not in LAYERS and not name.startswith("blob_"):
                continue
            if name.endswith("_inside"):
                continue
            rows = []
            for zone, mask in regions:
                z = supply(h, mask & keep)
                rows.append(z)
                if name.startswith("blob_"):
                    self.blobs.append(dict(pair=key, block=name, zone=zone, **z))
                else:
                    self.supply[key,name,zone] = z
            need(all(sum(r[k] for r in rows[:4])==v==rows[-1][k] for k,v in total.items()),
                 (key, name, "partition"))

    def finish(self):
        sub = {n: load(REC/f"E0{n}"/"summary.json") for n in self.trials}
        for (n,init,mode,layer), group in self.controls.items():
            need(len(group)==6, "all pairs")
            if n == 49:
                row = sub[n]["means"][init]["center"][mode][layer]
            elif n == 51:
                row = sub[n]["stats"][init][mode][layer]
            else:
                row = sub[n]["stats"][mode][layer]
            vals = {k:sum(r.get(k,0) for r in group) for k in max(group,key=len) if k!="mae"}
            if n!=56 and vals["n"]:
                good = [r for r in group if r["n"]]
                vals["mae"] = math.fsum(r["mae"] for r in good)/len(good)
                if "pooled_mae" in row:
                    vals["pooled_mae"] = math.fsum(r["mae"]*r["n"] for r in good)/vals["n"]
            self.check(n, (init,mode,layer), row, vals)
        need(len(self.blobs) == 25 and sum(x["n"] for x in self.blobs if x["zone"]=="all")
             == 34650, "five blocks")
        return combine(self.methods,METHODS), combine(self.supply,LAYERS)
