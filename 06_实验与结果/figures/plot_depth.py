"""Depth transfer and selection in E001 and same-source agreement in E002.

Conclusion: radiometry, surface smoothness and morphology can rank methods
differently. Give missing cases equal visibility. No confidence is inferred
from the number of pixels. Plots are drawn from archived data only.
"""
import csv
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"05_算法代码/src"))
from lunargs.records import RECORDS, config, read_json, verify_record
from lunargs.scene import Patch

BLUE, RED, INK, MUTED = "#126E81", "#AF4E24", "#22303D", "#697889"
GRID = "#DCE2E7"


def theme():
    mpl.rcParams.update({"font.size":7.4, "font.family":"sans-serif",
                         "font.sans-serif":["Arial","Liberation Sans","DejaVu Sans"],
                         "axes.linewidth":.6, "axes.spines.right":False, "axes.spines.top":False,
                         "axes.edgecolor":INK, "text.color":INK, "axes.labelcolor":INK,
                         "xtick.color":INK, "ytick.color":INK,
                         "xtick.major.width":.6, "ytick.major.width":.6,
                         "xtick.major.size":2.5, "ytick.major.size":2.5,
                         "svg.fonttype":"none", "pdf.fonttype":42, "legend.frameon":False,
                         "legend.fontsize":7, "lines.markersize":4.5, "axes.axisbelow":True})


def label(ax, panel, title, left=-.21):
    ax.text(left,1.08,panel, weight="bold", transform=ax.transAxes,fontsize=10)
    ax.text(0,1.08,title, weight="bold", transform=ax.transAxes,fontsize=8)


def save(fig, name, run):
    out=ROOT/f"local/04_训练输出/{run}/graphics"
    out.mkdir(exist_ok=True,parents=True)
    for ext in ("pdf","svg","png"):
        fig.savefig(out/f"{name}.{ext}",dpi=400,facecolor="white")
    fig.savefig(Path(__file__).with_name(name+".png"),dpi=230)
    plt.close(fig)


def experiment1():
    cfg = config("E001")
    folder = RECORDS/"E001"
    verify_record(folder)
    with (folder/"trials.csv").open(encoding="utf8",newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["views"]=="wide"
                and int(r["init"])==cfg["fits"][0]]
    true = [r for r in rows if r["kind"]=="P"]
    seeds = sorted({int(r["texture"]) for r in true})
    sizes = cfg["diameter_m"]
    fig = plt.figure(figsize=(183/25.4,83/25.4))
    a,b,c = fig.subplots(1,3,gridspec_kw=dict(width_ratios=[1.3,1.06,.92]))
    fig.subplots_adjust(left=.078,right=.989,top=.824,bottom=.235,wspace=.53)
    label(a,"a","Recovered pit depth",-.245)
    label(b,"b","False relief",-.30)
    label(c,"c","Floor support",-.32)
    yy = [-.22, .15]
    for j,(method,key,name,color,marker) in enumerate([
        ("mean","truth_m","Reference",INK,"_"),
        ("sweep","depth_m","Plane sweep",RED,"^"),
        ("mean","depth_m","Gaussian",BLUE,"o")]):
        points = []
        for k,d in enumerate(sizes):
            data = [float(r[key]) for r in true if r["method"]==method and
                    int(r["diameter_m"])==d and r["measured"]=="1"]
            points.append(np.mean(data))
            x = k+(j-1)*.15
            a.vlines(x,min(data),max(data),color=color,lw=.85)
            a.plot(x,points[-1],marker=marker,ms=7 if j==0 else 4.5,color=color,
                   linestyle="none",label=name if k==0 else None)
    a.set(xticks=range(3),xticklabels=["4\n4/8","8\n4/8","16\n8/8"],
          xlim=(-.48,2.5),ylim=(-.4,2.56),ylabel="Rim minus floor (m)",
          yticks=[0,.5,1,1.5,2,2.5],xlabel="Diameter (m) and usable pairs")
    a.legend(loc="upper left",handletextpad=.15,borderpad=0,bbox_to_anchor=(-.04,1.01))
    a.grid(axis="y",color=GRID,lw=.6)
    for i, kind in enumerate(("M","F")):
        for j, m in enumerate(("mean","sweep")):
            x = i+yy[j]
            vals = [float(r["depth_ae_m"]) for r in rows if r["kind"]==kind
                    and r["method"]==m and r["measured"]=="1"]
            assert len(vals)==24
            v = np.mean(vals)
            color = [BLUE,RED][j]
            b.bar(x,v,width=.305,color=color)
            b.text(x,v+.013,f"{v:.3f}",ha="center",va="bottom",fontsize=6.9,color=color)
    b.set(xlim=(-.57,1.53),ylim=(0,.54),xticks=[-.03,.97],
          xticklabels=["Look-alike\nflat","Ordinary\nflat"],
          ylabel="Mean absolute relief (m)",xlabel="Control surface")
    b.grid(axis="y",color=GRID,lw=.6)
    indexed = {(int(r["texture"]),int(r["diameter_m"])): r for r in true if r["method"]=="mean"}
    for i,t in enumerate(seeds):
        for j,d in enumerate(sizes):
            row = indexed[t,d]
            floor = Patch.make(cfg,t,d).regions()[1]
            success = row["measured"]=="1"
            c.add_patch(Rectangle((j-.5,i-.5),1,1,fc="#E6F1F0" if success else "#F6D4C0",
                                  ec="white",lw=1))
            c.text(j,i,f"{row['n_floor']}/{floor.sum()}",ha="center",va="center",
                   fontsize=6.5, color=INK if success else "#843514",
                   weight="normal" if success else "bold")
    c.set(xticks=[0,1,2],xticklabels=sizes,yticks=np.arange(len(seeds)),yticklabels=seeds,
          xlim=(-.5,2.5),ylim=(7.5,-.5),xlabel="Diameter (m)",ylabel="Texture seed")
    c.spines[:].set_visible(False)
    c.tick_params(length=0)
    c.text(.5,-.26,"Orange cells fail the 75% rule",ha="center",transform=c.transAxes,
           fontsize=6.6,color="#843514")
    save(fig,"depth","E001")


def experiment2():
    folder = RECORDS/"E002"
    verify_record(folder)
    s = read_json(folder/"summary.json")
    fig = plt.figure(figsize=(183/25.4,78/25.4))
    a,b,c = fig.subplots(1,3,gridspec_kw=dict(width_ratios=[1.08,.86,1.1]))
    fig.subplots_adjust(left=.080,right=.982,top=.812,bottom=.245,wspace=.52)
    label(a,"a","Image agreement",-.24)
    label(b,"b","Height offset",-.30)
    label(c,"c","Local height change",-.24)
    methods = ["zero","mean","sweep"]
    labels = ["Plane","Gaussian","Sweep"]
    colors = [MUTED,BLUE,RED]
    for ax,data,field,ylabel,limits in [
        (a,"stereo","correlation","Correlation of paired intensities",(0.,1.04)),
        (b,"native","bias_m","Mean prediction minus A (m)",(0.,2.38)),
        (c,"native","increment_mae_m","Adjacent difference MAE (m)",(0.,3.82))]:
        for i,m in enumerate(methods):
            value = s[data]["methods"][m][field]
            ax.bar(i,value,width=.62,color=colors[i])
            ax.text(i,value+.028*limits[1],f"{value:.3f}",color=colors[i],ha="center",
                    fontsize=7.2)
        ax.grid(axis="y",color=GRID,lw=.55)
        ax.set(xlim=(-.58,2.58),ylim=limits,xticks=[0,1,2],xticklabels=labels,ylabel=ylabel)
        ax.tick_params(axis="x",length=0,labelsize=7)
    note=(f"Apollo 11   /   {s['stereo']['n_common']:,} paired pixels     "
          f"{s['native']['n_common']} common grid cells     {s['native']['n_edges']} adjacent pairs"
          "     A shares input images")
    fig.text(.5,.049,note,ha="center",fontsize=7.2,color=INK)
    save(fig,"agreement","E002")


if __name__=="__main__":
    theme()
    experiment1()
    experiment2()
