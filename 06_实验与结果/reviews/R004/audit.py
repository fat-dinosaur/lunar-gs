"""R004 复核。重训入口独立，常规检查绝不重训或写回主仓。"""
import argparse
import csv
from math import ceil
from pathlib import Path
import hashlib

from refit import HERE, STAGE, JOBS, paths, read_json, digest
import numpy as np
from masks import zone_data, curve
from rays import interval_support, rays, shared_q, probe_q


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(name, table, write):
    def field(x):
        return f"{x:.12g}" if isinstance(x, (float,np.floating)) else str(x)
    target = HERE / (name+".csv")
    data = [{k:field(v) for k,v in row.items()} for row in table]
    if write:
        with target.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, data[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    if rows(target) != data:
        raise ArithmeticError("table mismatch: "+name)
    print(name, len(data))


def eq(x, y, eps=1.e-8):
    if not abs(float(x)-float(y)) <= eps:
        raise ArithmeticError((x,y))


def depth(x, rim):
    return float(np.median(x[rim])-np.median(x[~rim]))


def top(h, keep, rim):
    assert keep.any(axis=1).all()
    z = np.where(rim, np.where(keep,h,-np.inf).max(1), np.where(keep,h,np.inf).min(1))
    return depth(z,rim)


def gap_record(t, h, rim, name, ks, curves, witnesses):
    """两区联合的同掩膜精确值。这里所有有效样例均可证参考在预测上方。"""
    lo, hi = h.min(1), h.max(1)
    assert ks[0] <= rim.sum() and ks[1] <= (~rim).sum()
    zones = zone_data(t,lo,hi,rim)
    joint, separate, records = 0., 0., []
    recorded = []
    for label, z, k, indices in zip(("rim","floor"),zones,ks,(np.where(rim)[0],np.where(~rim)[0])):
        value, selected, _ = z.atleast(k)
        joint += value
        separate += z.fixed(k)[2]
        records.append(len(selected))
        recorded.extend(indices[selected])
        if witnesses is not None:
            witnesses.append(dict(case=name,zone=label,n=z.n,k=k,attained=len(selected),
                                  selected=" ".join(map(str,selected)),gain_m=value))
        if curves is not None:
            for row in curve(z,k):
                curves.append(dict(case=name,zone=label,**row))
    subset = np.array(sorted(recorded))
    ref75 = depth(t[subset],rim[subset])
    pred75 = depth(np.where(rim,hi,lo)[subset],rim[subset])
    eq(ref75-pred75,-joint,1e-12)
    if not -joint+1.e-12 >= -separate > 0:
        raise ArithmeticError("signed optimum no longer certifies absolute error")
    return dict(truth_m=depth(t,rim),hi_m=depth(np.where(rim,hi,lo),rim),
                fixed_gap_m=depth(t,rim)-depth(np.where(rim,hi,lo),rim),
                kr=ks[0],kf=ks[1],nr_best=records[0],nf_best=records[1],
                relaxed75_m=-separate, joint75_m=-joint, truth_at_best_m=ref75,
                readout_at_best_m=pred75)


def original(sources, raw, control, curves):
    mod, rec, _, cache, cfg = sources
    from lunargs.scene import Patch
    sig = read_json(rec/"manifest.json")["run"]["cache_signature"]
    out = []
    for (seed,dm), ref in sorted(control.items()):
        tag = f"t{seed}_wide_d{dm}_P_f11"
        row = raw[seed,dm,"mean"]
        patch = Patch.make(cfg,seed,dm)
        r,f = patch.regions()
        assert (r.sum(),f.sum()) == (int(ref["rim"]),int(ref["floor"]))
        t = patch.ground()
        eq(depth(t[r|f],r[r|f]),ref["truth_m"])
        file = cache/(tag+".npz")
        with np.load(file,allow_pickle=False) as loaded:
            assert str(loaded["signature"]) == sig and str(loaded["case"]) == tag
            fit = {k:loaded[k] for k in ("opacity","mean_m","median_m","mode_m")}
        # 共同域必为此掩膜的子集。和原表计数相同即证明二者相等。
        w = fit["opacity"]
        active = np.zeros_like(w,bool)
        pad = cfg["margin_px"]
        active[pad:-pad,pad:-pad] = True
        active &= w >= cfg["opacity_threshold"]
        for arr in fit.values():
            active &= np.isfinite(arr)
        assert active.sum() == int(row["n_common"])
        take = (r|f)&active
        rim = r[take]
        assert (rim.sum(),(~rim).sum()) == (int(row["n_rim"]),int(row["n_floor"]))
        ks = tuple(ceil(.75*u.sum()) for u in (r,f))
        ok = rim.sum()>=ks[0] and (~rim).sum()>=ks[1]
        assert ok == bool(int(row["measured"]))
        h, low, high, diag = interval_support(w, fit["mode_m"], take)
        assert h.shape[1] == 25
        outputs = hashlib.sha256()
        for arr in fit.values():
            assert arr.shape==(64,64) and arr.dtype==np.float32
            outputs.update(arr.tobytes())
        meta = dict(seed=seed, diameter_m=dm, measured=int(ok), strict=row["strict_status"],
                    nr=int(rim.sum()), nf=int((~rim).sum()),**diag,output_hash=outputs.hexdigest())
        # 仅用已存的测区算子核对原表，不补测缺失行。
        if ok:
            for method in ("mean","median","mode"):
                record = raw[seed,dm,method]
                eq(depth(t[take],rim),record["truth_m"])
                # 原表先做 float32 中位数，再转 float。
                eq(depth(fit[method+"_m"][take],rim),record["depth_m"])
            values = gap_record(t[take],h,rim,tag,ks,curves,None)
            values.update(strong_hi_lower_m=top(h,low>=.01,rim),
                          strong_hi_upper_m=top(h,high>=.01,rim))
        else:
            assert not row["truth_m"] and not row["depth_m"]
            keys = ("truth_m hi_m fixed_gap_m kr kf nr_best nf_best relaxed75_m joint75_m "
                    "truth_at_best_m readout_at_best_m strong_hi_lower_m strong_hi_upper_m")
            values = {k:"" for k in keys.split()}
        out.append(dict(**meta,**values))
    print("original min margin",min(d["min_win_margin"] for d in out))
    assert len(out)==24 and sum(v["measured"] for v in out)==16
    return out


def table_audit(rec, sup):
    raw = {(int(r["texture"]),int(r["diameter_m"]),r["method"]):r for r in rows(rec/"trials.csv")
           if (r["views"],r["kind"],r["init"]) == ("wide","P","11")}
    control = {(int(r["seed"]),int(r["diameter_m"])):r for r in rows(sup/"controlled.csv")
               if (r["view"],r["kind"]) == ("large","P")}
    assert len(raw)==120 and len(control)==24
    for row in rows(sup/"e001_summary.csv"):
        group = [r for (s,d,m),r in raw.items() if m==row["method"] and row["diameter_m"] in (str(d),"all")]
        ok = [r for r in group if r["measured"]=="1"]
        assert len(group)==int(row["n"]) and len(ok)==int(row["measured"])
        assert sum(r["strict_status"]=="ok" for r in ok)==int(row["strict"])
        t,p = np.array([[float(r[k]) for r in ok] for k in ("truth_m","depth_m")])
        for value,k in zip((t.mean(),p.mean(),abs(t-p).mean(),(p/t).max(),np.sum(t-p>.1)),
                           ("mean_truth_m","mean_readout_m","mae_m","max_fraction_readout","under_by_more_than_010")):
            eq(value,row[k])
    for key,c in control.items():
        v = lambda k:float(c[k])
        eq(v("any75_gap_m"),v("any75_truth_lo_m")-v("any75_hi_m"))
        eq(v("gap_m"),v("truth_m")-v("subset_hi_m"))
        assert v("gap_m") >= v("any75_gap_m") > 0
        assert v("strong_hi_m")<=v("subset_hi_m") and v("q_hi_m")<=v("subset_hi_m")
        assert int(c["wide_measured"])==int(raw[key+("mean",)]["measured"])
    order = sorted((float(c["any75_gap_m"]),key) for key,c in control.items())
    print("two lowest reported relaxations",order[:2])
    return raw,control,order[1][0]


def refit_tables(sources, control, curves):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from lunargs.scene import Patch
    _, _, _, cache, cfg = sources
    results, witnesses, points = [], [], []
    with np.load(STAGE,allow_pickle=False) as buf:
        for seed,dm,chunk in JOBS:
            tag = f"{seed}_{dm}_{chunk}"
            fit = {name[len(tag)+1:]:buf[name] for name in buf.files if name.startswith(tag+"_")}
            z = fit["z"]
            patch = Patch.make(cfg,seed,dm)
            r,f = patch.regions()
            take = r | f
            rim = r[take]
            t = patch.ground()[take]
            ks = tuple(ceil(.75*m.sum()) for m in (r,f))
            h,w = rays(z,fit["a"],take)
            p = w/w.sum(1,keepdims=True)
            # 交叉验证原场的不透明度夹界，在三个重拟合样例核实所有点。
            hh, low, high, _ = interval_support(fit["opacity"],fit["mode_m"],take)
            np.testing.assert_array_equal(hh,h)
            np.testing.assert_array_equal(fit["mode_m"],z)
            assert np.all((low <= p) & (p <= high))
            assert np.all(fit["opacity"][8:-8,8:-8]>=.1)
            assert w.min()>0 and p.max(1).min()>.55
            np.testing.assert_array_equal(fit["median_m"][take],fit["mode_m"][take])
            mean = (h*p).sum(1)
            mean_diff = abs(mean-fit["mean_m"][take]).max()
            assert mean_diff < 1.e-6
            exact = gap_record(t,h,rim,tag,ks,curves,witnesses)
            strong = p>=.01
            dropped = (p*(~strong)).sum(1)
            mean1 = (h*p*strong).sum(1)/(1-dropped)
            # 先保留所有正贡献，逐片精确遍历；再对原权重做 1% 单项筛选。
            qs = shared_q(h,w,rim)
            reported = control[seed,dm]["q_at_hi"] if chunk==16 else ""
            qs.update(probe_q(h,w,rim,qs,reported))
            row = dict(case=tag, input_hash=str(fit["input"]), bad_order_max=float(fit["bad_order_max"]),
                       image_rmse=float(fit["rmse"]), nr=int(r.sum()), nf=int(f.sum()),
                       **exact, **qs, strong_hi_m=top(h,strong,rim),
                       min_peak=p.max(1).min(), dropped_max=dropped.max(),
                       weak_min_mass=p.min(), max_mean_shift_m=abs(mean-mean1).max(),
                       mean_check_m=mean_diff, mean_m=depth(mean,rim),
                       median_m=depth(fit["median_m"][take].astype(float),rim))
            with np.load(cache/f"t{seed}_wide_d{dm}_P_f11.npz",allow_pickle=False) as old:
                for k in ("mode_m","mean_m","opacity","median_m","spread_m"):
                    row["orig_maxdiff_"+k]=abs(old[k].astype(float)-fit[k]).max()
                row["orig_mode_diff_px"]=int(np.count_nonzero(old["mode_m"]!=fit["mode_m"]))
            if chunk == 16:
                c = control[seed,dm]
                for key in ("truth_m","min_peak","dropped_max","strong_hi_m","mean_m",
                            "median_m","q_hi_m","q_lo_m"):
                    eq(row[key],c[key])
                eq(row["fixed_gap_m"],c["gap_m"])
                eq(row["hi_m"],c["subset_hi_m"])
                eq(row["relaxed75_m"],c["any75_gap_m"])
                # 单独复算 02 的两个松界分量。
                eq(row["printed_double_m"],c["q_hi_m"])
                eq(row["printed_exact_m"],c["q_hi_m"])
                pred_hi = np.median(np.sort(h[rim].max(1))[-ks[0]:])-np.median(np.sort(h[~rim].min(1))[:ks[1]])
                eq(pred_hi,c["any75_hi_m"])
                truth_lo = np.median(np.sort(t[rim])[:ks[0]])-np.median(np.sort(t[~rim])[-ks[1]:])
                eq(truth_lo,c["any75_truth_lo_m"])
                eq(truth_lo-pred_hi,row["relaxed75_m"])
            results.append(row)
            for label, zone in zip(("rim","floor"),(rim,~rim)):
                for j, i in enumerate(np.where(zone)[0]):
                    points.append(dict(case=tag,zone=label,index=j,reference_m=t[i],
                                       endpoint_m=h[i,0 if label=="rim" else -1]))
            print(tag,"joint75",row["joint75_m"],"relaxed",row["relaxed75_m"])
    return results,witnesses,points


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo",type=Path)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--replay",action="store_true",help="use three saved local refits")
    opt = parser.parse_args()
    sources = paths(opt.repo)
    raw, control, runner_up = table_audit(*sources[1:3])
    curves = []
    cases = original(sources,raw,control,curves)
    assert sum(v["strict"]=="ok" for v in cases)==10
    for v in cases:
        if v["measured"]:
            eq(v["strong_hi_lower_m"],v["strong_hi_upper_m"],1.e-12)
    check("original",cases,opt.write)
    check("original_curve",curves,opt.write)
    if opt.replay:
        full = []
        refits, witnesses, points = refit_tables(sources,control,full)
        assert refits[0]["joint75_m"] < runner_up
        eq(refits[0]["joint75_m"],refits[0]["relaxed75_m"],1.e-12)
        assert refits[0]["orig_mode_diff_px"]>0
        assert all(v==0 for key,v in refits[1].items() if key.startswith("orig_maxdiff_"))
        check("refits",refits,opt.write)
        check("refit_curve",full,opt.write)
        check("witnesses",witnesses,opt.write)
        check("pairs",points,opt.write)
    # 检查结果输入仍与原清单一致。
    paths(opt.repo)
    print("audit complete")


if __name__ == "__main__":
    main()
