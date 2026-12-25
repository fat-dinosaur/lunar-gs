"""Two paired audits on archived E003 and E004 trials, no refitting."""
from collections import defaultdict
import csv
from pathlib import Path

from plot_depth import (BLUE, RED, INK, MUTED, GRID, ROOT, RECORDS, np, plt,
                        theme, save, label, read_json, verify_record)
from lunargs.records import write_json


def data(run):
    folder = RECORDS/run
    verify_record(folder)
    with (folder/"trials.csv").open(encoding="utf8",newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len({r["case"] for r in rows}) == len(rows)
    return rows, read_json(folder/"summary.json")


def simulation():
    rows, s = data("E003")
    grouped = defaultdict(dict)
    bysize = defaultdict(list)
    for r in rows:
        if r["condition"]!="main":
            continue
        key = int(r["texture"]),int(r["diameter_m"])
        if r["kind"]=="P" and r["method"] in ("init_mean","refined"):
            assert r["status"]=="ok" and float(r["coverage"])==1.
            grouped[key][r["method"]] = float(r["mae_m"])
        if r["kind"]=="pair" and r["baseline"]=="init_mean" and r["method"]=="refined":
            assert r["status"]=="ok" and float(r["coverage"])==1.
            grouped[key].update({k:float(r[k]) for k in ("loss_m","pit_m","mimic_m","flat_m")})
            bysize[key[1]].append(float(r["loss_m"]))
    seeds = sorted(set(k[0] for k in grouped))
    assert len(seeds)==32 and len(grouped)==64
    def diff(r):
        return [r["refined"]-r["init_mean"],r["pit_m"],r["loss_m"],r["mimic_m"],r["flat_m"]]
    blocks = np.array([[diff(grouped[k,d]) for d in (8,12)] for k in seeds]).mean(axis=1)
    surface,pit,loss,mimic,flat = blocks.T
    pair = "init_mean_to_refined"
    delta = s["conditions"]["main"]["pairs"][pair]["change"]
    assert np.isclose(loss.mean(),delta["loss_m"]["mean"],rtol=1e-10,atol=1e-11)
    fig = plt.figure(figsize=(183/25.4,79/25.4))
    a,b = fig.subplots(1,2,gridspec_kw=dict(width_ratios=[1.05,1.20]))
    fig.subplots_adjust(left=.088,right=.977,top=.822,bottom=.221,wspace=.53)
    label(a,"a","Opposite signs in every block",-.21)
    a.axvline(0,c=INK,lw=.65)
    a.axhline(0,c=INK,lw=.65)
    a.grid(True,color=GRID,lw=.45)
    a.scatter(surface,pit,c=BLUE,edgecolor="white",s=21,lw=.4)
    a.scatter(surface.mean(),pit.mean(),marker="D",s=38,c=RED,lw=.5,edgecolor="white",zorder=5)
    a.set(xlabel="Change in grid MAE (m)",ylabel="Change in pit depth error (m)",
          ylim=(-.03,.47),xlim=(min(-.21,surface.min()-.01),.017))
    a.text(.06,.88,"32 / 32",transform=a.transAxes,color=BLUE,weight="bold")
    a.text(.06,.78,"terrain blocks",transform=a.transAxes,color=MUTED)
    label(b,"b","Change in error after optimization",-.31)
    b.axvline(0,c=INK,lw=.65)
    for k,(text,key) in enumerate([("Contrast","loss_m"),("Real pit","pit_m"),
                                  ("Mimic","mimic_m"),("Background","flat_m"),
                                  ("Albedo only","paint_m")]):
        group = delta[key]
        y = 4-k
        c = BLUE if group["mean"]<0 else RED
        b.plot([group["low"],group["high"]],[y,y],c=c,lw=1.6)
        b.scatter(group["mean"],y,c=c,s=29,lw=.6,edgecolor="white",zorder=4)
        b.text(group["high"]+.012 if group["mean"]>0 else group["low"]-.012,y,
               f'{group["mean"]:+.3f}',color=c,va="center",
               ha="right" if group["mean"]<0 else "left",fontsize=7)
    b.set(xlim=(-.31,.37),ylim=(-.55,4.55),yticks=range(5),
          yticklabels=["Albedo only","Background","Mimic","Real pit","Contrast"],
          xticks=[-.2,-.1,0,.1,.2,.3],xlabel="Updated − initial error (m)")
    b.tick_params(axis="y",length=0,pad=5)
    b.spines["left"].set_visible(False)
    b.grid(axis="y",color=GRID,lw=.45)
    save(fig,"counterfactual","E003")
    return dict(n=len(blocks),grid_lower_pit_higher=int(((surface<0)&(pit>0)).sum()),
                grid_lower_contrast_higher=int(((surface<0)&(loss>0)).sum()),
                min_change_pit_m=float(pit.min()),min_change_contrast_m=float(loss.min()),
                mean_change_by_diameter_m={str(k):float(np.mean(v)) for k,v in bysize.items()})


def observation():
    rows, s = data("E004")
    assert s["independent"] is False
    index = {(r["site"],r["comparison"],r["method"]):r for r in rows}
    sites = sorted({k[0] for k in index})
    assert len(sites)==25
    def series(key,m,comp):
        return np.array([float(index[i,comp,m][key]) for i in sites])
    def field(key,m):
        return series(key,m,"init_to_refined")
    z = "increment_mae_m"
    x,y = field(z,"init"),field(z,"refined")
    comp = "wrong_rows_to_refined"
    def image_change(layer,key):
        return (series(layer+"_"+key+"_mae","wrong_rows",comp)-
                series(layer+"_native_mae","refined",comp))
    assert (series(z,"wrong_rows",comp)>series(z,"refined",comp)).all()
    raw = image_change("sampleable","native")
    real = image_change("sampleable","true")
    vis = image_change("visible","native")
    assert int((raw<0).sum()) == s["all"]["pairs"][comp]["sampleable_native_mae_vs_increment"][
        "base_lower_im_higher_diff"]
    fig = plt.figure(figsize=(183/25.4,82/25.4))
    a,b = fig.subplots(1,2,gridspec_kw=dict(width_ratios=[1,1.26]))
    fig.subplots_adjust(left=.09,right=.98,top=.811,bottom=.223,wspace=.4)
    label(a,"a","Neighbour differences at 2 m spacing",-.217)
    lim = max(x.max(),y.max())*1.06
    a.set(xlim=(0,lim),ylim=(0,lim),xlabel="Initial MAE vs product A (m)",
          ylabel="Updated MAE vs product A (m)")
    a.plot([0,lim],[0,lim],color=MUTED,ls="--",lw=.8)
    a.scatter(x,y,c=np.where(y>x,RED,BLUE),s=23,linewidth=.5,edgecolor="white")
    a.text(.05,.9,f"{(y>x).sum()} / 25 higher",transform=a.transAxes,color=RED,weight="bold")
    a.grid(True,color=GRID,lw=.45)
    label(b,"b","Reversing the second image",-.19)
    order = np.argsort(raw)
    rank = np.arange(1,len(order)+1)
    b.axhline(0,c=INK,lw=.7)
    b.vlines(rank,raw[order],real[order],colors=GRID,lw=.85,zorder=1)
    b.scatter(rank,raw[order],c=RED,s=14,marker="o",label="Reversed pairing",zorder=3)
    b.scatter(rank,real[order],c=BLUE,s=17,marker="^",label="Correct pairing",zorder=3)
    b.set(xlim=(0,26),xticks=[1,5,10,15,20,25],xlabel="Sites ranked by reversed-pair residual change",
          ylabel="Brightness MAE minus updated fit",ylim=(min(-.036,raw.min()-.006),real.max()+.018))
    b.legend(loc="upper left",bbox_to_anchor=(-.04,1.06),ncol=2,handletextpad=.2,columnspacing=.65,
             markerscale=1.1,fontsize=6.9)
    b.text(.975,.058,f"{(raw<0).sum()} sites below zero",transform=b.transAxes,
           color=RED,ha="right",fontsize=7)
    save(fig,"native_audit","E004")
    return dict(n=len(sites),increment_mae_increased=int((y>x).sum()),
                reversal_improves_brightness=int((raw<0).sum()),
                on_visible=int((vis<0).sum()),on_correct_pairing=int((real<0).sum()),
                on_supported=int((image_change("supported","native")<0).sum()))


if __name__=="__main__":
    theme()
    out = {"E003":simulation(),"E004":observation()}
    print(out)
    write_json(Path(__file__).with_name("paired_audit.json"),out)
